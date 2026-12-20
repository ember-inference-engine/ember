//! The multi-lane wave's pinned staging: one locked batch per round, enqueued
//! once, so every frame H2D is a real asynchronous copy out of locked memory.
//!
//! The single-request runner stages its round through a
//! [`crate::session::RoundUploadArena`] and keeps the pageable copies only as a
//! fallback (`run_mtp`). The grouped/wide wave used to call
//! [`Serving::enqueue_spec_frame`] for every round: one pageable
//! `cuMemcpyHtoDAsync` per write, and a fresh zero `Vec` per writeless write.
//! This module gives that path the same arena, with the same rule: the arena is
//! reset only after the serving stream's sync proved the previous round's
//! copies consumed. A round that cannot prove that reuse takes the pageable
//! path instead; the wave never refuses to serve over a missing lock.
use std::cell::RefCell;
use std::collections::BTreeMap;

use anyhow::{Context, Result};
use ember_core::frame::Frame;
use ember_core::stage_contract::SlotMask;

use crate::serve::Serving;
#[cfg(test)]
use crate::session::staging_va;
use crate::session::RoundUploadArena;

pub(crate) mod admission_resident;
mod c1_upload;
mod direct;
#[cfg(test)]
mod direct_resident_tests;
mod local;
pub(crate) mod local_resident;
#[cfg(test)]
mod page_table_tests;
#[cfg(test)]
mod prefill_resident_tests;
mod resident_cache;
pub(in crate::serve) mod simd_diff;

pub(super) use c1_upload::finish_c1_pageable;
pub(crate) use resident_cache::is_resident_eligible;

#[cfg(test)]
use local_resident::{diff_subrange_appended, diff_subrange_patched};
use resident_cache::{
    decode_canonical_live_state_row, fill_live_state_row_bytes, LiveStateTableCache,
    UniformTableCache,
};

#[cfg(test)]
use simd_diff::first_not_byte_scalar;
use simd_diff::{first_diff_bytes, first_not_byte, is_all_byte, last_diff_bytes, last_not_byte};

/// Where a speculative wave's host staging bytes already live when
/// [`Serving::wave_frame`] returns to [`Serving::stage_spec_wave`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PackedSlot {
    /// Not pre-packed: `enqueue_wave_frame` packs `frame` into `wave_upload`.
    None,
    /// Pre-packed into `self.wide_stage.upload` during the previous device
    /// window; `enqueue_wave_frame` swaps it into `self.wave_upload`.
    Window,
    /// Directly packed into `self.wave_upload` at the boundary without
    /// allocating a `Frame`; `enqueue_wave_frame` submits `self.wave_upload`
    /// directly.
    Active,
}

/// Compact shadow of a resident device-memory span.
///
/// Unconstrained `sampling_grammar_mask` (up to 517,120 B on DSV4.1) and copy
/// no-proposal rows store only their uniform fill kind and byte length rather
/// than duplicating half a megabyte of `0xFF` bytes on the host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ResidentValue {
    AllOnes(usize),
    AllZeros(usize),
    /// Inline canonical `request_state_rows` entry (`state_slot + c` for
    /// `0..live_cols`, zero-padded to `len` bytes, with `state_slot >= 0`),
    /// avoiding per-slot heap `Vec<u8>` allocations and `memcmp` scans.
    LiveStateRow {
        state_slot: i64,
        live_cols: u32,
        len: u32,
    },
    /// Compact padded `page_tables[slot]` row: `prefix` bytes (active page IDs,
    /// typically `16..=256 B`) followed by `0xFF` (`-1i32`) padding out to
    /// `total_len` (`8,192 B` on DSV4.1), avoiding 8 KiB host copies and
    /// `0xFF`-tail scans on every local-state burst, prefill, and decode step.
    PaddedOnes {
        prefix: Vec<u8>,
        total_len: usize,
    },
    Bytes(Vec<u8>),
}

impl ResidentValue {
    fn from_slice(bytes: &[u8]) -> Self {
        match bytes.first().copied() {
            None => Self::AllOnes(0),
            Some(0xFF) if is_all_byte(bytes, 0xFF) => Self::AllOnes(bytes.len()),
            Some(0x00) if is_all_byte(bytes, 0x00) => Self::AllZeros(bytes.len()),
            _ => Self::Bytes(bytes.to_vec()),
        }
    }

    pub(super) fn from_live_state_slice(bytes: &[u8]) -> Self {
        if let Some((state_slot, live_cols, len)) = decode_canonical_live_state_row(bytes) {
            return Self::LiveStateRow {
                state_slot,
                live_cols,
                len,
            };
        }
        Self::from_slice(bytes)
    }

    #[inline]
    fn uniform_kind(&self) -> Option<(u8, usize)> {
        match *self {
            Self::AllOnes(len) => Some((0xFF, len)),
            Self::AllZeros(len) => Some((0x00, len)),
            Self::LiveStateRow { .. } | Self::PaddedOnes { .. } | Self::Bytes(_) => None,
        }
    }

    #[inline]
    fn live_state_tuple(&self) -> Option<(i64, u32, u32)> {
        match *self {
            Self::LiveStateRow {
                state_slot,
                live_cols,
                len,
            } => Some((state_slot, live_cols, len)),
            Self::AllOnes(_) | Self::AllZeros(_) | Self::PaddedOnes { .. } | Self::Bytes(_) => None,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::AllOnes(n) | Self::AllZeros(n) => *n,
            Self::LiveStateRow { len, .. } => *len as usize,
            Self::PaddedOnes { total_len, .. } => *total_len,
            Self::Bytes(v) => v.len(),
        }
    }

    /// Minimal byte range `[lo, hi)` of `new` that differs from `self`, or
    /// `None` if every byte of `new` is already resident in `self`.
    fn diff_subrange(&self, new: &[u8]) -> Option<(usize, usize)> {
        if new.is_empty() {
            return None;
        }
        match self {
            Self::AllOnes(prev_len) => diff_uniform(*prev_len, 0xFF, new),
            Self::AllZeros(prev_len) => diff_uniform(*prev_len, 0x00, new),
            Self::LiveStateRow {
                state_slot,
                live_cols,
                len,
            } => {
                let prev_len = *len as usize;
                if prev_len <= 256 {
                    let mut buf = [0u8; 256];
                    fill_live_state_row_bytes(
                        &mut buf[..prev_len],
                        *state_slot,
                        *live_cols as usize,
                    );
                    diff_bytes_slices(&buf[..prev_len], new)
                } else {
                    let mut buf = vec![0u8; prev_len];
                    fill_live_state_row_bytes(&mut buf, *state_slot, *live_cols as usize);
                    diff_bytes_slices(&buf, new)
                }
            }
            Self::PaddedOnes { prefix, total_len } => {
                local_resident::diff_padded_ones(prefix, *total_len, new)
            }
            Self::Bytes(prev) => diff_bytes_slices(prev, new),
        }
    }
}

fn diff_bytes_slices(prev: &[u8], new: &[u8]) -> Option<(usize, usize)> {
    let common = prev.len().min(new.len());
    match first_diff_bytes(&prev[..common], &new[..common]) {
        None => {
            if new.len() <= prev.len() {
                None
            } else {
                Some((prev.len(), new.len()))
            }
        }
        Some(first) => {
            let last = if new.len() > prev.len() {
                new.len()
            } else {
                first + last_diff_bytes(&prev[first..common], &new[first..common]) + 1
            };
            Some((first, last))
        }
    }
}

fn diff_uniform(prev_len: usize, fill: u8, new: &[u8]) -> Option<(usize, usize)> {
    let common = prev_len.min(new.len());
    match first_not_byte(&new[..common], fill) {
        None => {
            if new.len() <= prev_len {
                None
            } else {
                Some((prev_len, new.len()))
            }
        }
        Some(first) => {
            let last = if new.len() > prev_len {
                new.len()
            } else {
                first + last_not_byte(&new[first..common], fill) + 1
            };
            Some((first, last))
        }
    }
}

/// Compact byte payload for resident `Append` / `Patch` deltas.
///
/// Up to 32 bytes (up to 8 KV page-table entries or 256-bit mask patches) stay
/// inline with zero heap allocation; larger deltas spill to `Vec<u8>`.
/// Reinterpret a slice of `i32` values as its native little-endian byte slice
/// with zero copying.
#[cfg(target_endian = "little")]
#[inline]
pub(super) fn le_i32_bytes(vals: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding or uninitialized bytes, `u8` has alignment 1,
    // `std::mem::size_of_val(vals) <= isize::MAX` for any live Rust slice, and
    // little-endian memory representation matches `i32::to_le_bytes`.
    unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) }
}

#[cfg(target_endian = "little")]
#[inline]
pub(super) fn le_u32_bytes(vals: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding or uninitialized bytes, `u8` has alignment 1,
    // `std::mem::size_of_val(vals) <= isize::MAX` for any live Rust slice, and
    // little-endian memory representation matches `u32::to_le_bytes`.
    unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), std::mem::size_of_val(vals)) }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DeltaBytes {
    Inline { len: u8, buf: [u8; 32] },
    Heap(Vec<u8>),
}

impl DeltaBytes {
    #[inline]
    pub(super) fn from_slice(bytes: &[u8]) -> Self {
        if bytes.len() <= 32 {
            let mut buf = [0u8; 32];
            buf[..bytes.len()].copy_from_slice(bytes);
            Self::Inline {
                len: bytes.len() as u8,
                buf,
            }
        } else {
            Self::Heap(bytes.to_vec())
        }
    }

    #[inline]
    pub(super) fn from_le_i32s(vals: &[i32]) -> Self {
        #[cfg(target_endian = "little")]
        {
            Self::from_slice(le_i32_bytes(vals))
        }
        #[cfg(not(target_endian = "little"))]
        {
            let byte_len = vals.len() * 4;
            if byte_len <= 32 {
                let mut buf = [0u8; 32];
                for (slot, &v) in buf[..byte_len].chunks_exact_mut(4).zip(vals) {
                    slot.copy_from_slice(&v.to_le_bytes());
                }
                Self::Inline {
                    len: byte_len as u8,
                    buf,
                }
            } else {
                let mut out = vec![0u8; byte_len];
                for (slot, &v) in out.chunks_exact_mut(4).zip(vals) {
                    slot.copy_from_slice(&v.to_le_bytes());
                }
                Self::Heap(out)
            }
        }
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => usize::from(*len),
            Self::Heap(v) => v.len(),
        }
    }
}

/// Update queued by a packed wave and committed into [`WaveResident`] only
/// after the serving-stream sync proves those copies consumed.
#[derive(Clone, Debug)]
pub(super) enum PendingResidentOp {
    Set(u64, ResidentValue),
    /// In-place subrange patch over an existing same-length `ResidentValue::Bytes`
    /// entry in `committed`, avoiding full-buffer allocation and copy for small
    /// per-round deltas (such as localized grammar-mask updates).
    Patch {
        va: u64,
        full_len: usize,
        offset: usize,
        bytes: DeltaBytes,
    },
    /// In-place tail append onto an existing `ResidentValue::Bytes` entry in
    /// `committed`, avoiding full-row clone and uniform re-scan when a lane
    /// appends newly allocated KV page-table entries (`+4 B` per page).
    Append {
        va: u64,
        prev_len: usize,
        tail: DeltaBytes,
    },
    /// Conservative invalidation of any existing resident span overlapping
    /// `[va, va + len)` when a frame wrote overlapping ranges.
    ClearOverlap(u64, usize),
}

/// Overlay entry for the round currently on the serving stream.
#[derive(Debug)]
pub(super) enum InFlightEntry {
    Full(ResidentValue),
    Patch {
        full_len: usize,
        offset: usize,
        bytes: DeltaBytes,
    },
    Append {
        prev_len: usize,
        tail: DeltaBytes,
    },
    /// Hidden from in-flight window pre-packs because a `ClearOverlap` touched
    /// the key's old `committed` tail, while still committing the shrunk
    /// in-flight update sequentially on `commit_synced`.
    TombstonedForPrepack(Box<InFlightEntry>),
    Cleared,
}

impl InFlightEntry {
    fn span_len(&self) -> Option<usize> {
        match self {
            Self::Full(v) => Some(v.len()),
            Self::Patch { full_len, .. } => Some(*full_len),
            Self::Append { prev_len, tail } => Some(prev_len.saturating_add(tail.len())),
            Self::TombstonedForPrepack(inner) => inner.span_len(),
            Self::Cleared => None,
        }
    }
}

/// Result of a single-descent resident lookup + overlap check for `[va, va + len)`.
enum LookupView<'a> {
    /// Another resident span at a different base VA overlaps `[va, va + len)`.
    OtherOverlap,
    /// No resident span overlaps `[va, va + len)`.
    Absent,
    /// Resident span at `va` exists and no other base VA overlaps `[va, va + len)`.
    Present(EffectiveRef<'a>),
}

/// Linear-merge cursor over `WaveResident::committed` for ascending,
/// non-wrapping, pairwise-disjoint `(va, len)` queries — avoids `O(W log R)`
/// per-write BTree root-to-leaf descents in steady multi-lane waves and
/// re-seeks in `O(log R)` after table-level skipped runs.
struct CommittedCursor<'a> {
    committed: &'a BTreeMap<u64, ResidentValue>,
    iter: std::iter::Peekable<std::collections::btree_map::Range<'a, u64, ResidentValue>>,
    prev_end: u64,
    pending_skips: usize,
}

impl<'a> CommittedCursor<'a> {
    fn new(committed: &'a BTreeMap<u64, ResidentValue>) -> Self {
        Self {
            committed,
            iter: committed.range(..).peekable(),
            prev_end: 0,
            pending_skips: 0,
        }
    }

    #[inline]
    pub(super) fn note_skipped(&mut self, count: usize) {
        self.pending_skips = self.pending_skips.saturating_add(count);
    }

    #[inline]
    fn lookup(&mut self, va: u64, len: usize) -> LookupView<'a> {
        let end = va.saturating_add(len as u64);
        if self.pending_skips >= 32 {
            self.pending_skips = 0;
            if self.iter.peek().is_some_and(|(&k, _)| k < va) {
                self.iter = self.committed.range(va..).peekable();
                self.prev_end = self
                    .committed
                    .range(..va)
                    .next_back()
                    .map_or(0, |(&k, v)| k.saturating_add(v.len() as u64));
            }
        }
        while let Some(&(&k, _)) = self.iter.peek() {
            if k < va {
                let (k, v) = self.iter.next().expect("peeked entry exists");
                self.prev_end = self.prev_end.max(k.saturating_add(v.len() as u64));
            } else {
                break;
            }
        }
        let prev_overlap = self.prev_end > va;
        if let Some(&(&k, _)) = self.iter.peek() {
            if k == va {
                let (k, v) = self.iter.next().expect("peeked entry exists");
                let this_end = k.saturating_add(v.len() as u64);
                let next_overlap = self.iter.peek().is_some_and(|(&nk, _)| nk < end);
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
        if prev_overlap {
            LookupView::OtherOverlap
        } else {
            LookupView::Absent
        }
    }
}

/// Borrowed view of an effective (`in_flight` overlaid on `committed`) resident
/// buffer, without cloning or materializing patched or appended buffers during
/// window pre-pack diffing.
pub(super) enum EffectiveRef<'a> {
    Value(&'a ResidentValue),
    Patched {
        base: &'a [u8],
        offset: usize,
        patch: &'a [u8],
    },
    PatchedPaddedOnes {
        prefix: &'a [u8],
        total_len: usize,
        offset: usize,
        patch: &'a [u8],
    },
    Appended {
        base: &'a [u8],
        tail: &'a [u8],
    },
}

impl<'a> EffectiveRef<'a> {
    fn diff_subrange(&self, new: &[u8]) -> Option<(usize, usize)> {
        match self {
            Self::Value(v) => v.diff_subrange(new),
            Self::Patched {
                base,
                offset,
                patch,
            } => local_resident::diff_subrange_patched(base, *offset, patch, new),
            Self::PatchedPaddedOnes {
                prefix,
                total_len,
                offset,
                patch,
            } => local_resident::diff_subrange_patched_padded_ones(
                prefix, *total_len, *offset, patch, new,
            ),
            Self::Appended { base, tail } => {
                local_resident::diff_subrange_appended(base, tail, new)
            }
        }
    }
}

/// Return whether any disjoint span in `map` with key `k != va` overlaps
/// `[va, end)`.
fn btree_has_other_overlap<V>(
    map: &BTreeMap<u64, V>,
    end_of: impl Fn(u64, &V) -> u64,
    va: u64,
    end: u64,
) -> bool {
    if let Some((&k, v)) = map.range(..end).next_back() {
        if k != va {
            if end_of(k, v) > va {
                return true;
            }
        } else if let Some((&prev_k, prev_v)) = map.range(..va).next_back() {
            if end_of(prev_k, prev_v) > va {
                return true;
            }
        }
    }
    false
}

/// Collect every key `k` in `map` whose disjoint span `[k, end_of(k, v))`
/// overlaps `[va, end)`.
fn btree_collect_overlapping<V>(
    map: &BTreeMap<u64, V>,
    end_of: impl Fn(u64, &V) -> u64,
    va: u64,
    end: u64,
    out: &mut Vec<u64>,
) {
    out.clear();
    if let Some((&prev_k, prev_v)) = map.range(..va).next_back() {
        if end_of(prev_k, prev_v) > va {
            out.push(prev_k);
        }
    }
    for (&k, v) in map.range(va..end) {
        if end_of(k, v) > va {
            out.push(k);
        }
    }
}

/// Confirmed device-resident shadow of whitelisted host-written-only
/// speculative wave control buffers.
///
/// Safety invariants:
/// 1. Only buffers named in [`is_resident_eligible`] enter this shadow.
/// 2. Round `k`'s writes sit in `in_flight` while round `k` executes and move
///    into `committed` only on [`Self::commit_synced`] after the serving
///    stream drains cleanly.
/// 3. Window pre-packs for round `k+1` diff against `effective(k)`
///    (`in_flight` overlaid on `committed`) and tag the pre-pack with
///    [`Self::epoch`]; any intervening invalidation bumps `epoch`, preventing
///    stale adoption.
/// 4. Every non-wave staging write (prefill, dense decode, init/restore,
///    single-request contract/MTP, pageable fallback, wave begin/abort, or any
///    copy/launch/sync failure) calls [`Self::invalidate`].
#[derive(Debug)]
pub(crate) struct WaveResident {
    committed: BTreeMap<u64, ResidentValue>,
    /// Ascending-VA sorted overlay for the round currently on the serving
    /// stream (`Full`, `Patch`, `Append`, `TombstonedForPrepack`, or `Cleared`).
    /// Typically holds only the ~4-20 entries modified in the active round,
    /// allowing zero-hash lockstep merge with `committed` and eliminating a
    /// duplicate 2,560-node `effective_spans` BTreeMap.
    in_flight: Vec<(u64, InFlightEntry)>,
    /// Second-slot FIFO overlay for depth-2 pipelined direct prefills: when
    /// rung `k` is in `in_flight` and rung `k + 1` is packed against
    /// `committed + in_flight` and enqueued before rung `k`'s event completes,
    /// rung `k + 1`'s raw ops wait here until `commit_one_in_flight` or
    /// `commit_synced` promotes `in_flight` into `committed` first.
    next_in_flight: Option<Vec<PendingResidentOp>>,
    /// Number of uncommitted direct prefill / wave uploads currently tracked
    /// (`0`, `1`, or `2`), ensuring even a zero-op elided rung occupies its
    /// FIFO slot across depth-2 event retirements.
    in_flight_depth: u8,
    /// Incrementally maintained per-table caches for uniform (`0xFF` / `0x00`)
    /// `REQUEST_ROW` buffers in `committed`.
    uniform_caches: RefCell<UniformTableCache>,
    /// Lazily allocated slot-indexed cache for canonical `request_state_rows`
    /// entries in `committed`.
    live_state_cache: RefCell<Option<LiveStateTableCache>>,
    /// Reusable scratch buffer for overlap-victim VA collection.
    victims_scratch: Vec<u64>,
    epoch: u64,
    /// Monotonic counter incremented only on non-dense invalidations
    /// (`invalidate`), NOT on dense-decode resets (`invalidate_for_dense`).
    /// `DenseResident` watches this counter so consecutive dense steps stay
    /// resident while any prefill, MTP, contract, abort, or external write
    /// still invalidates the dense shadow immediately.
    non_dense_epoch: u64,
    /// Monotonic counter incremented only when `clear_entries()` resets the
    /// resident FIFO (`invalidate`, `invalidate_for_dense`, or fail-closed
    /// `invalidate_spans`/`record_prefill_in_flight`), never on normal pushes.
    invalidation_epoch: u64,
    admission: admission_resident::AdmissionResident,
    pending_local: Option<local_resident::LocalStateBurstShadow>,
    enabled: bool,
}

impl Default for WaveResident {
    fn default() -> Self {
        Self::new(true)
    }
}

impl WaveResident {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            committed: BTreeMap::new(),
            in_flight: Vec::new(),
            next_in_flight: None,
            in_flight_depth: 0,
            uniform_caches: RefCell::new(UniformTableCache::default()),
            live_state_cache: RefCell::new(None),
            victims_scratch: Vec::new(),
            epoch: 1,
            non_dense_epoch: 1,
            invalidation_epoch: 1,
            admission: admission_resident::AdmissionResident::default(),
            pending_local: None,
            enabled,
        }
    }

    /// Boot constructor: enabled on all non-deterministic boots.
    pub(crate) fn from_boot(deterministic: bool) -> Self {
        Self::new(!deterministic)
    }

    pub(crate) fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    pub(crate) fn non_dense_epoch(&self) -> u64 {
        self.non_dense_epoch
    }

    pub(super) fn invalidation_epoch(&self) -> u64 {
        self.invalidation_epoch
    }

    /// Whether any uncommitted upload overlay is currently in flight.
    #[inline]
    pub(super) fn has_in_flight(&self) -> bool {
        !self.in_flight.is_empty()
    }

    /// Whether a direct prefill/resume/zero-live packer can safely diff
    /// against `WaveResident` (resident elision enabled and at most one rung
    /// currently in flight, since `DirectWavePacker` overlays `in_flight` on
    /// `committed`).
    #[inline]
    pub(super) fn can_diff_prefill_in_flight(&self) -> bool {
        self.enabled && self.in_flight_depth <= 1 && self.next_in_flight.is_none()
    }

    #[inline]
    pub(super) fn in_flight_get(&self, va: u64) -> Option<&InFlightEntry> {
        let slice = self.in_flight.as_slice();
        let first = slice.first()?.0;
        if va < first || va > slice[slice.len() - 1].0 {
            return None;
        }
        slice
            .binary_search_by_key(&va, |&(k, _)| k)
            .ok()
            .map(|i| &slice[i].1)
    }

    #[inline]
    fn in_flight_upsert(&mut self, va: u64, entry: InFlightEntry) {
        if self.in_flight.last().is_none_or(|&(k, _)| va > k) {
            self.in_flight.push((va, entry));
            return;
        }
        match self.in_flight.binary_search_by_key(&va, |&(k, _)| k) {
            Ok(idx) => self.in_flight[idx].1 = entry,
            Err(idx) => self.in_flight.insert(idx, (va, entry)),
        }
    }

    /// Resolve a single `in_flight` entry against its optional `committed`
    /// base, returning `(visible_end, EffectiveRef)` if visible to pre-packs.
    #[inline]
    fn resolve_in_flight<'a>(
        va: u64,
        entry: &'a InFlightEntry,
        committed_val: Option<&'a ResidentValue>,
    ) -> Option<(u64, EffectiveRef<'a>)> {
        match entry {
            InFlightEntry::Full(val) => Some((
                va.saturating_add(val.len() as u64),
                EffectiveRef::Value(val),
            )),
            InFlightEntry::Patch {
                full_len,
                offset,
                bytes,
            } => match committed_val {
                Some(ResidentValue::Bytes(base))
                    if base.len() == *full_len
                        && offset.saturating_add(bytes.len()) <= base.len() =>
                {
                    Some((
                        va.saturating_add(*full_len as u64),
                        EffectiveRef::Patched {
                            base: base.as_slice(),
                            offset: *offset,
                            patch: bytes.as_slice(),
                        },
                    ))
                }
                Some(ResidentValue::PaddedOnes { prefix, total_len })
                    if *total_len == *full_len
                        && offset.saturating_add(bytes.len()) <= *total_len =>
                {
                    Some((
                        va.saturating_add(*full_len as u64),
                        EffectiveRef::PatchedPaddedOnes {
                            prefix: prefix.as_slice(),
                            total_len: *total_len,
                            offset: *offset,
                            patch: bytes.as_slice(),
                        },
                    ))
                }
                _ => None,
            },
            InFlightEntry::Append { prev_len, tail } => match committed_val {
                Some(ResidentValue::Bytes(base)) if base.len() == *prev_len => Some((
                    va.saturating_add(prev_len.saturating_add(tail.len()) as u64),
                    EffectiveRef::Appended {
                        base: base.as_slice(),
                        tail: tail.as_slice(),
                    },
                )),
                _ => None,
            },
            InFlightEntry::TombstonedForPrepack(_) | InFlightEntry::Cleared => None,
        }
    }

    #[inline]
    pub(super) fn in_flight_visible_end(&self, va: u64, entry: &InFlightEntry) -> Option<u64> {
        match entry {
            InFlightEntry::Full(val) => Some(va.saturating_add(val.len() as u64)),
            InFlightEntry::Patch {
                full_len,
                offset,
                bytes,
            } => {
                let valid = match self.committed.get(&va) {
                    Some(ResidentValue::Bytes(base)) => {
                        base.len() == *full_len && offset.saturating_add(bytes.len()) <= base.len()
                    }
                    Some(ResidentValue::PaddedOnes { total_len, .. }) => {
                        *total_len == *full_len && offset.saturating_add(bytes.len()) <= *total_len
                    }
                    _ => false,
                };
                valid.then(|| va.saturating_add(*full_len as u64))
            }
            InFlightEntry::Append { prev_len, tail } => matches!(
                self.committed.get(&va),
                Some(ResidentValue::Bytes(base)) if base.len() == *prev_len
            )
            .then(|| va.saturating_add(prev_len.saturating_add(tail.len()) as u64)),
            InFlightEntry::TombstonedForPrepack(_) | InFlightEntry::Cleared => None,
        }
    }

    /// Return the rightmost visible effective `(va, end_va, view)` with
    /// `va < limit`, merging `committed` and `in_flight` without a duplicate
    /// span map.
    pub(super) fn rightmost_effective_before(
        &self,
        limit: u64,
    ) -> Option<(u64, u64, EffectiveRef<'_>)> {
        let pos = self.in_flight.partition_point(|&(k, _)| k < limit);
        let mut best_if: Option<(u64, u64, EffectiveRef<'_>)> = None;
        for &(k, ref entry) in self.in_flight[..pos].iter().rev() {
            let committed_val = match entry {
                InFlightEntry::Patch { .. } | InFlightEntry::Append { .. } => {
                    self.committed.get(&k)
                }
                _ => None,
            };
            if let Some((end, view)) = Self::resolve_in_flight(k, entry, committed_val) {
                best_if = Some((k, end, view));
                break;
            }
        }
        let min_k = best_if.as_ref().map_or(0, |&(k, _, _)| k);
        for (&k, v) in self.committed.range(..limit).rev() {
            if best_if.is_some() && k <= min_k {
                break;
            }
            if self.in_flight_get(k).is_none() {
                return Some((k, k.saturating_add(v.len() as u64), EffectiveRef::Value(v)));
            }
        }
        best_if
    }

    /// Drop every resident assumption and bump both epochs so neither a
    /// speculative pre-packed window nor the dense shadow can survive across a
    /// non-dense write or failure.
    pub(crate) fn invalidate(&mut self) {
        self.clear_entries();
        self.epoch = self.epoch.wrapping_add(1);
        self.non_dense_epoch = self.non_dense_epoch.wrapping_add(1);
    }

    /// Surgically clear only resident entries whose byte span overlaps any
    /// `(va, _, len)` range written by a prefill or reply-snapshot upload,
    /// keeping untouched lanes' resident `sampling_grammar_mask`, `page_tables`,
    /// `request_state_rows`, and `copy_*` shadows intact across joiner prefills.
    ///
    /// Always bumps both `epoch` (invalidating any pre-packed speculative
    /// window built before the prefill) and `non_dense_epoch` (invalidating
    /// `DenseResident`), and fails closed to full [`Self::invalidate`] if an
    /// in-flight speculative round is still uncommitted or any span overflows.
    pub(crate) fn invalidate_spans(&mut self, spans: &[(u64, usize, usize)]) {
        if self.in_flight_depth > 0 || !self.in_flight.is_empty() || self.next_in_flight.is_some() {
            self.invalidate();
            return;
        }
        if !self.committed.is_empty() {
            let mut uniform_caches = self.uniform_caches.borrow_mut();
            let mut live_state_cache = self.live_state_cache.borrow_mut();
            for &(va, _, len) in spans {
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
                for &k in &self.victims_scratch {
                    self.committed.remove(&k);
                    uniform_caches.update_committed(k, None);
                    if let Some(cache) = live_state_cache.as_mut() {
                        cache.update_committed(k, None);
                    }
                }
            }
        }
        self.admission.invalidate_spans(spans);
        self.pending_local = None;
        self.epoch = self.epoch.wrapping_add(1);
        self.non_dense_epoch = self.non_dense_epoch.wrapping_add(1);
    }

    /// Drop every speculative wave assumption because a dense decode step is
    /// about to write dense inputs, without bumping [`Self::non_dense_epoch`]
    /// so consecutive dense steps retain their own `DenseResident` shadow.
    pub(crate) fn invalidate_for_dense(&mut self) {
        self.clear_entries();
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn clear_entries(&mut self) {
        if !self.committed.is_empty() || !self.in_flight.is_empty() {
            self.committed.clear();
            self.in_flight.clear();
        }
        self.next_in_flight = None;
        self.in_flight_depth = 0;
        self.invalidation_epoch = self.invalidation_epoch.wrapping_add(1);
        self.uniform_caches.borrow_mut().clear();
        *self.live_state_cache.borrow_mut() = None;
        self.admission.clear();
        self.pending_local = None;
    }

    #[cfg(test)]
    fn effective(&self, va: u64, include_in_flight: bool) -> Option<&ResidentValue> {
        if include_in_flight {
            if let Some(entry) = self.in_flight_get(va) {
                return match entry {
                    InFlightEntry::Full(val) => Some(val),
                    InFlightEntry::Patch { .. }
                    | InFlightEntry::Append { .. }
                    | InFlightEntry::TombstonedForPrepack(_)
                    | InFlightEntry::Cleared => None,
                };
            }
        }
        self.committed.get(&va)
    }

    fn effective_view(&self, va: u64, include_in_flight: bool) -> Option<EffectiveRef<'_>> {
        if include_in_flight {
            if let Some(entry) = self.in_flight_get(va) {
                let committed_val = match entry {
                    InFlightEntry::Patch { .. } | InFlightEntry::Append { .. } => {
                        self.committed.get(&va)
                    }
                    _ => None,
                };
                return Self::resolve_in_flight(va, entry, committed_val).map(|(_, view)| view);
            }
        }
        self.committed.get(&va).map(EffectiveRef::Value)
    }

    /// Single-descent lookup combining `has_other_va_overlap` and
    /// `effective_view` into one BTree probe when `in_flight` is empty (or
    /// excluded), cutting 3 BTree descents per write down to 1.
    fn lookup_disjoint_view(&self, va: u64, len: usize, include_in_flight: bool) -> LookupView<'_> {
        let end = va.saturating_add(len as u64);
        if !include_in_flight || self.in_flight.is_empty() {
            let mut rev = self.committed.range(..end).rev();
            match rev.next() {
                None => LookupView::Absent,
                Some((&k, v)) if k == va => {
                    if rev
                        .next()
                        .is_some_and(|(&pk, pv)| pk.saturating_add(pv.len() as u64) > va)
                    {
                        LookupView::OtherOverlap
                    } else {
                        LookupView::Present(EffectiveRef::Value(v))
                    }
                }
                Some((&k, v)) => {
                    if k.saturating_add(v.len() as u64) > va {
                        LookupView::OtherOverlap
                    } else {
                        LookupView::Absent
                    }
                }
            }
        } else {
            match self.rightmost_effective_before(end) {
                None => LookupView::Absent,
                Some((k, _, view)) if k == va => {
                    if self
                        .rightmost_effective_before(va)
                        .is_some_and(|(_, pe, _)| pe > va)
                    {
                        LookupView::OtherOverlap
                    } else {
                        LookupView::Present(view)
                    }
                }
                Some((_, k_end, _)) => {
                    if k_end > va {
                        LookupView::OtherOverlap
                    } else {
                        LookupView::Absent
                    }
                }
            }
        }
    }

    fn has_other_va_overlap(&self, va: u64, len: usize, include_in_flight: bool) -> bool {
        let end = va.saturating_add(len as u64);
        if !include_in_flight || self.in_flight.is_empty() {
            btree_has_other_overlap(
                &self.committed,
                |k, v| k.saturating_add(v.len() as u64),
                va,
                end,
            )
        } else {
            match self.rightmost_effective_before(end) {
                None => false,
                Some((k, _, _)) if k == va => self
                    .rightmost_effective_before(va)
                    .is_some_and(|(_, pe, _)| pe > va),
                Some((_, k_end, _)) => k_end > va,
            }
        }
    }

    /// Record the writes enqueued on `self.stream` for the round just
    /// launched, taking ownership by draining `ops` with zero clones and
    /// preserving `ops`'s capacity for the next round.
    pub(super) fn set_in_flight_drain(&mut self, ops: &mut Vec<PendingResidentOp>) {
        if self.next_in_flight.is_some() || self.in_flight_depth > 1 {
            ops.clear();
            self.invalidate();
            return;
        }
        self.pending_local = None;
        self.apply_in_flight_ops(ops);
        self.in_flight_depth = u8::from(!self.in_flight.is_empty());
    }

    fn apply_in_flight_ops(&mut self, ops: &mut Vec<PendingResidentOp>) {
        self.in_flight.clear();
        for op in ops.drain(..) {
            match op {
                PendingResidentOp::Set(va, val) => {
                    self.in_flight_upsert(va, InFlightEntry::Full(val));
                }
                PendingResidentOp::Patch {
                    va,
                    full_len,
                    offset,
                    bytes,
                } => {
                    let matches_committed = match self.committed.get(&va) {
                        Some(ResidentValue::Bytes(base)) => {
                            base.len() == full_len
                                && offset.saturating_add(bytes.len()) <= base.len()
                        }
                        Some(ResidentValue::PaddedOnes { total_len, .. }) => {
                            *total_len == full_len
                                && offset.saturating_add(bytes.len()) <= *total_len
                        }
                        _ => false,
                    };
                    if matches_committed && self.in_flight_get(va).is_none() {
                        self.in_flight_upsert(
                            va,
                            InFlightEntry::Patch {
                                full_len,
                                offset,
                                bytes,
                            },
                        );
                    } else {
                        self.in_flight_upsert(va, InFlightEntry::Cleared);
                    }
                }
                PendingResidentOp::Append { va, prev_len, tail } => {
                    let matches_committed = matches!(
                        self.committed.get(&va),
                        Some(ResidentValue::Bytes(base)) if base.len() == prev_len
                    );
                    if matches_committed && self.in_flight_get(va).is_none() {
                        self.in_flight_upsert(va, InFlightEntry::Append { prev_len, tail });
                    } else {
                        self.in_flight_upsert(va, InFlightEntry::Cleared);
                    }
                }
                PendingResidentOp::ClearOverlap(va, len) => {
                    let end = va.saturating_add(len as u64);
                    // 1. Clear any currently visible `in_flight` span overlapping `[va, end)`.
                    let hi = self.in_flight.partition_point(|&(k, _)| k < end);
                    for i in 0..hi {
                        let k = self.in_flight[i].0;
                        if self
                            .in_flight_visible_end(k, &self.in_flight[i].1)
                            .is_some_and(|k_end| k_end > va)
                        {
                            self.in_flight[i].1 = InFlightEntry::Cleared;
                        }
                    }
                    // 2. Clear or tombstone any `committed` span overlapping `[va, end)`.
                    btree_collect_overlapping(
                        &self.committed,
                        |k, v| k.saturating_add(v.len() as u64),
                        va,
                        end,
                        &mut self.victims_scratch,
                    );
                    for &k in &self.victims_scratch {
                        match self.in_flight.binary_search_by_key(&k, |&(ek, _)| ek) {
                            Ok(pos) => {
                                let existing = std::mem::replace(
                                    &mut self.in_flight[pos].1,
                                    InFlightEntry::Cleared,
                                );
                                match existing {
                                    existing @ (InFlightEntry::Full(_)
                                    | InFlightEntry::Patch { .. }
                                    | InFlightEntry::Append { .. }
                                    | InFlightEntry::TombstonedForPrepack(_)) => {
                                        let overlaps_new =
                                            existing.span_len().is_some_and(|new_len| {
                                                let k_end = k.saturating_add(new_len as u64);
                                                k < end && k_end > va
                                            });
                                        if !overlaps_new {
                                            let wrapped = match existing {
                                                InFlightEntry::TombstonedForPrepack(inner) => {
                                                    InFlightEntry::TombstonedForPrepack(inner)
                                                }
                                                other => InFlightEntry::TombstonedForPrepack(
                                                    Box::new(other),
                                                ),
                                            };
                                            self.in_flight[pos].1 = wrapped;
                                        }
                                    }
                                    InFlightEntry::Cleared => {}
                                }
                            }
                            Err(pos) => {
                                self.in_flight.insert(pos, (k, InFlightEntry::Cleared));
                            }
                        }
                    }
                }
            }
        }
    }

    /// Record the writes enqueued on `self.stream` for the round just
    /// launched.
    #[cfg(test)]
    fn set_in_flight(&mut self, mut ops: Vec<PendingResidentOp>) {
        self.set_in_flight_drain(&mut ops);
    }

    /// Record a resident-tracked direct prefill/resume/zero-live upload just
    /// enqueued on `self.stream`, supporting depth-2 pipelining (`in_flight` +
    /// `next_in_flight`). Always invalidates overlapping `AdmissionResident`
    /// spans and bumps both epochs so pre-packed speculative windows and
    /// `DenseResident` never survive across a prefill upload.
    pub(super) fn record_prefill_in_flight(
        &mut self,
        ops: &mut Vec<PendingResidentOp>,
        copies: &[(u64, usize, usize)],
    ) {
        if !self.enabled {
            ops.clear();
            self.invalidate_spans(copies);
            return;
        }
        match self.in_flight_depth {
            0 => {
                self.apply_in_flight_ops(ops);
                self.in_flight_depth = 1;
            }
            1 if self.next_in_flight.is_none() => {
                let mut queued = Vec::new();
                std::mem::swap(&mut queued, ops);
                self.next_in_flight = Some(queued);
                self.in_flight_depth = 2;
            }
            _ => {
                ops.clear();
                self.invalidate();
                return;
            }
        }
        self.admission.invalidate_spans(copies);
        self.pending_local = None;
        self.epoch = self.epoch.wrapping_add(1);
        self.non_dense_epoch = self.non_dense_epoch.wrapping_add(1);
    }

    /// One depth-2 pipelined prefill rung finished cleanly on its CUDA event:
    /// promote the oldest in-flight overlay (`in_flight`) into `committed`,
    /// then install any second-slot `next_in_flight` ops as the new `in_flight`
    /// overlay against the freshly committed base.
    pub(crate) fn commit_one_in_flight(&mut self) {
        if self.in_flight_depth == 0 && self.in_flight.is_empty() && self.next_in_flight.is_none() {
            return;
        }
        self.commit_current_in_flight();
        if let Some(mut next) = self.next_in_flight.take() {
            self.apply_in_flight_ops(&mut next);
            self.in_flight_depth = 1;
        } else {
            self.in_flight_depth = self.in_flight_depth.saturating_sub(1);
        }
    }

    /// The serving-stream sync succeeded: promote `in_flight` (and any queued
    /// depth-2 `next_in_flight` overlay) directly into `committed` without
    /// bumping `epoch` and without cloning resident buffers.
    pub(crate) fn commit_synced(&mut self) {
        self.commit_current_in_flight();
        if let Some(mut next) = self.next_in_flight.take() {
            self.apply_in_flight_ops(&mut next);
            self.commit_current_in_flight();
        }
        self.in_flight_depth = 0;
        self.commit_pending_local_state();
    }

    fn commit_current_in_flight(&mut self) {
        if self.in_flight.is_empty() {
            return;
        }
        let mut in_flight = std::mem::take(&mut self.in_flight);
        let mut uniform_caches = self.uniform_caches.borrow_mut();
        let mut live_state_cache = self.live_state_cache.borrow_mut();
        for (va, entry) in in_flight.drain(..) {
            let entry = match entry {
                InFlightEntry::TombstonedForPrepack(inner) => *inner,
                other => other,
            };
            match entry {
                InFlightEntry::Full(val) => {
                    let uniform = val.uniform_kind();
                    let live_row = val.live_state_tuple();
                    self.committed.insert(va, val);
                    uniform_caches.update_committed(va, uniform);
                    if let Some(cache) = live_state_cache.as_mut() {
                        cache.update_committed(va, live_row);
                    }
                }
                InFlightEntry::Patch {
                    full_len,
                    offset,
                    bytes,
                } => {
                    match self.committed.get_mut(&va) {
                        Some(ResidentValue::Bytes(dst))
                            if dst.len() == full_len
                                && offset.saturating_add(bytes.len()) <= dst.len() =>
                        {
                            dst[offset..offset + bytes.len()].copy_from_slice(bytes.as_slice());
                            continue;
                        }
                        Some(ResidentValue::PaddedOnes { prefix, total_len })
                            if *total_len == full_len
                                && offset.saturating_add(bytes.len()) <= *total_len =>
                        {
                            let end = offset + bytes.len();
                            if end > prefix.len() {
                                prefix.resize(end, 0xFF);
                            }
                            prefix[offset..end].copy_from_slice(bytes.as_slice());
                            continue;
                        }
                        _ => {}
                    }
                    self.committed.remove(&va);
                    uniform_caches.update_committed(va, None);
                    if let Some(cache) = live_state_cache.as_mut() {
                        cache.update_committed(va, None);
                    }
                }
                InFlightEntry::Append { prev_len, tail } => {
                    if let Some(ResidentValue::Bytes(dst)) = self.committed.get_mut(&va) {
                        if dst.len() == prev_len {
                            dst.extend_from_slice(tail.as_slice());
                            continue;
                        }
                    }
                    self.committed.remove(&va);
                    uniform_caches.update_committed(va, None);
                    if let Some(cache) = live_state_cache.as_mut() {
                        cache.update_committed(va, None);
                    }
                }
                InFlightEntry::TombstonedForPrepack(_) | InFlightEntry::Cleared => {
                    self.committed.remove(&va);
                    uniform_caches.update_committed(va, None);
                    if let Some(cache) = live_state_cache.as_mut() {
                        cache.update_committed(va, None);
                    }
                }
            }
        }
        drop(uniform_caches);
        drop(live_state_cache);
        self.in_flight = in_flight;
    }

    fn all_ones_mask_for_table(
        &self,
        base_va: u64,
        row_bytes: usize,
        slots: u64,
        include_in_flight: bool,
    ) -> SlotMask {
        self.uniform_table_mask(base_va, row_bytes, slots, 0xFF, include_in_flight)
    }

    /// O(1) indexed version of [`Self::resident_all_ones_mask_slots`] using the
    /// session's precomputed [`crate::session::StagingIndex`].
    pub(crate) fn resident_all_ones_mask_slots_indexed(
        &self,
        staging: &crate::session::StagingIndex,
        include_in_flight: bool,
    ) -> SlotMask {
        let Some((base_va, row_bytes, slots)) = staging.grammar_mask else {
            return SlotMask::EMPTY;
        };
        self.all_ones_mask_for_table(base_va, row_bytes, slots, include_in_flight)
    }

    /// Bitmask of physical slots `< 512` whose `sampling_grammar_mask` row in
    /// device memory is already confirmed `AllOnes(row_bytes)`.
    #[cfg(test)]
    pub(crate) fn resident_all_ones_mask_slots(
        &self,
        plan: &ember_core::LoadPlan,
        include_in_flight: bool,
    ) -> SlotMask {
        if !self.enabled {
            return SlotMask::EMPTY;
        }
        let Some(buffer) = plan
            .buffers
            .iter()
            .find(|b| b.name == "sampling_grammar_mask")
        else {
            return SlotMask::EMPTY;
        };
        let (Some(device), Some(offset)) = (buffer.device.as_deref(), buffer.offset) else {
            return SlotMask::EMPTY;
        };
        let Some(alloc) = plan.allocations.iter().find(|a| a.name == device) else {
            return SlotMask::EMPTY;
        };
        let width = ember_core::plan::dtype_width(&buffer.dtype);
        if !matches!(width, 1 | 4 | 8) {
            return SlotMask::EMPTY;
        }
        let row = buffer
            .shape
            .get(1..)
            .map_or(1, |s| s.iter().product::<u64>())
            .max(1);
        let Some(row_bytes_u64) = row.checked_mul(width) else {
            return SlotMask::EMPTY;
        };
        let Ok(row_bytes) = usize::try_from(row_bytes_u64) else {
            return SlotMask::EMPTY;
        };
        if row_bytes == 0 || row_bytes_u64 > buffer.capacity {
            return SlotMask::EMPTY;
        }
        let base_va = alloc.va + offset;
        let slots = plan.concurrency.min(SlotMask::CAPACITY as u64);
        self.all_ones_mask_for_table(base_va, row_bytes, slots, include_in_flight)
    }
}

/// Reusable pack piece descriptor referencing a write in `frame.writes` so
/// `pack_frame_resident_with` reuses one scratch `Vec` across rounds with zero
/// heap allocation.
#[derive(Clone, Copy)]
enum PackPiece {
    Bytes {
        write_idx: usize,
        lo: usize,
        hi: usize,
    },
    Zero(usize),
}

/// One round's host-to-device staging, as the `[ batch ] spec round` trace
/// reports it: `uploads` copies enqueued after merging adjacent destinations,
/// `skipped` frame writes left out because the device-resident shadow already
/// holds their bytes (always 0 on the pageable path), and `staged_bytes`
/// enqueued in total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UploadCounts {
    pub(crate) uploads: usize,
    pub(crate) skipped: usize,
    pub(crate) staged_bytes: usize,
}

/// One owned, lazily locked staging arena for the grouped/wide wave.
#[derive(Default)]
pub(crate) struct WaveUpload {
    /// Locked host staging, created on the first packed round. `None` until
    /// that attempt, and forever after a failed one.
    arena: Option<RoundUploadArena>,
    /// The one lazy lock attempt failed. Keeping the verdict avoids retrying a
    /// CUDA host allocation on every round; the wave stays pageable instead.
    lock_failed: bool,
    /// One zero fill, grown to the widest `None` write and reused every round.
    zero: Vec<u8>,
    /// This round's enqueued copies: `(device va, arena offset, len)`, with
    /// adjacent destinations merged into one copy.
    copies: Vec<(u64, usize, usize)>,
    /// Resident shadow updates to promote into `WaveResident::in_flight` when
    /// this packed batch is enqueued on the serving stream.
    pending_resident: Vec<PendingResidentOp>,
    /// Scratch buffer holding the writes selected for packing in this round.
    pack_scratch: Vec<(u64, PackPiece)>,
    /// Reusable diffed-bytes buffer for zero-allocation direct compiled packing.
    direct_bytes: Vec<u8>,
    /// Reusable piece descriptor buffer for direct compiled packing.
    direct_pieces: Vec<direct::DirectPiece>,
    /// Reusable staging scratch buffer passed to `CompiledGraphStage`.
    stage_scratch: Vec<u8>,
    /// Reusable fallback diff scratch buffer for non-fast-path direct diffs.
    diff_scratch: Vec<u8>,
    /// Reusable `(device_va, byte_len, write_idx)` scratch for resolving and
    /// sorting launch-0 writes in `pack_frame_resident_with` without per-round
    /// allocation or `seen_ranges` `BTreeMap` churn on disjoint rounds.
    resolved_scratch: Vec<(u64, usize, usize)>,
    /// Reusable `(device_va, byte_len, source_tag)` scratch used to coalesce
    /// disjoint out-of-VA-order prefill writes without per-rung allocation.
    pack_order: Vec<(u64, usize, usize)>,
    /// Merged pairwise-disjoint VA intervals written earlier in the current
    /// round, reused across rounds for O(log W) same-round overlap checks.
    seen_ranges: BTreeMap<u64, u64>,
    /// Scratch buffer for removing merged intervals during rare overlaps.
    overlap_scratch: Vec<u64>,
    /// This round's frame writes the resident diff left out because the
    /// device-resident shadow already holds every one of their bytes. Reset
    /// with `copies` when a round begins.
    skipped: usize,
    /// Arena copies were enqueued and no successful serving-stream sync has
    /// proven them consumed since. A round that starts in this state must not
    /// reset the arena: the previous round's bytes may still be in flight.
    unsynced: bool,
    /// Whether the direct prefill/resume/zero-live copies currently packed in
    /// this upload were diffed against `WaveResident` (`pending_resident` holds
    /// the matching updates for `record_prefill_in_flight`).
    resident_tracked: bool,
    /// `WaveResident::epoch()` observed when `resident_tracked` was packed.
    resident_epoch: u64,
    /// `WaveResident::epoch()` pushed into `WaveResident`'s in-flight FIFO
    /// when this bank was enqueued (`None` for non-direct/untracked banks).
    resident_in_flight_epoch: Option<u64>,
    #[cfg(test)]
    pub(in crate::serve) leak_witness: Option<std::rc::Rc<()>>,
}

impl WaveUpload {
    #[inline]
    pub(super) fn clear_resident_tracking(&mut self) {
        self.pending_resident.clear();
        self.resident_tracked = false;
        self.resident_epoch = 0;
        self.resident_in_flight_epoch = None;
    }
}

impl Drop for WaveUpload {
    fn drop(&mut self) {
        // If copies from the persistent pinned arena were enqueued and never
        // proven consumed by a stream sync, leak the arena rather than calling
        // `cuMemFreeHost` while DMA may still read it (#563).
        if self.unsynced {
            std::mem::forget(self.arena.take());
        }
    }
}

/// One event-fenced pinned staging slot in the two-slot single-lane pipelined
/// upload ring (`during_flight == true`).
///
/// Copies enqueued out of `upload` on `spec_upload_stream` are followed by
/// recording `done_event` on that stream. Before reusing this slot,
/// `cuEventQuery(done_event) == Ok(true)` proves the prior DMA read from
/// `upload`'s pinned arena completed without blocking the host thread.
#[derive(Default)]
pub(super) struct C1PinnedSlot {
    pub(super) upload: WaveUpload,
    pub(super) done_event: Option<u64>,
}

/// Reorder `(va, len, orig_idx, payload)` upload descriptors into ascending
/// device-VA order whenever all intervals are non-wrapping and strictly
/// pairwise disjoint so contiguous writes merge into one `cuMemcpyHtoDAsync`
/// call. Restores exact original order (`orig_idx`) if any interval wraps `u64`
/// or any two writes overlap so last-write-wins semantics remain bit-identical.
pub(crate) fn sort_disjoint_va_ops<T>(ops: &mut [(u64, usize, usize, T)]) {
    if ops.len() < 2 {
        return;
    }
    let already_sorted = ops.windows(2).all(|w| w[0].0 <= w[1].0);
    if !already_sorted {
        ops.sort_unstable_by_key(|&(va, _, orig, _)| (va, orig));
    }
    let all_non_wrapping = ops
        .iter()
        .all(|&(va, len, _, _)| va.checked_add(len as u64).is_some());
    let pairwise_disjoint = all_non_wrapping
        && ops.windows(2).all(|w| {
            w[0].0
                .checked_add(w[0].1 as u64)
                .is_some_and(|end| end <= w[1].0)
        });
    if !pairwise_disjoint && !already_sorted {
        ops.sort_unstable_by_key(|&(_, _, orig, _)| orig);
    }
}

/// Append `(va, offset, len)` to `copies`, coalescing with the previous entry
/// when both device VA and arena/buffer offset are contiguous without wrapping.
#[inline]
pub(crate) fn push_coalesced_copy(
    copies: &mut Vec<(u64, usize, usize)>,
    va: u64,
    offset: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    if let Some((prev_va, prev_off, prev_len)) = copies.last_mut() {
        if (*prev_va).checked_add(*prev_len as u64) == Some(va)
            && (*prev_off).checked_add(*prev_len) == Some(offset)
        {
            *prev_len += len;
            return;
        }
    }
    copies.push((va, offset, len));
}

/// Whether a copy at `(va, offset)` begins exactly at the end of a previous
/// copy `(prev_va, prev_offset, prev_len)` in both device and host ranges,
/// rejecting any range whose end would wrap `u64` or `usize`.
#[inline]
pub(super) fn copies_are_contiguous(
    prev_va: u64,
    prev_offset: usize,
    prev_len: usize,
    va: u64,
    offset: usize,
) -> bool {
    prev_va.checked_add(prev_len as u64) == Some(va)
        && prev_offset.checked_add(prev_len) == Some(offset)
}

/// Enqueue `writes` with disjoint ascending VA sorting and contiguous run
/// coalescing while avoiding redundant host copies of unmerged frame payloads.
///
/// - Any standalone `Some(data)` write that does not coalesce with an adjacent
///   VA is submitted directly from `writes[idx].data` (zero extra CPU copy,
///   avoiding copying isolated 128-512 KiB grammar masks or page tables).
/// - All zero-fill writes and multi-write coalesced VA runs pack into one
///   contiguous `Vec<u8>`, collapsing `N` zero-buffer allocations into at most
///   one and merging adjacent control scalars into one `cuMemcpyHtoDAsync`.
///
/// Returns `(packed_opt, None)` on success (caller keeps `packed_opt` and
/// `writes` alive until the stream/event completes), or `(enqueued_packed_opt,
/// Some(err))` on error so the caller drains the stream or leaks the packed
/// buffer per `#563` if the drain fails.
pub(crate) fn enqueue_writes_coalesced_pageable_with<F, G>(
    writes: &[&ember_core::frame::FrameWrite],
    mut resolve: F,
    mut copy: G,
) -> (Option<Vec<u8>>, Option<anyhow::Error>)
where
    F: FnMut(&ember_core::frame::FrameWrite) -> Result<u64>,
    G: FnMut(u64, &[u8]) -> Result<()>,
{
    let mut ops: Vec<(u64, usize, usize, usize)> = Vec::with_capacity(writes.len());
    for (idx, &write) in writes.iter().enumerate() {
        let va = match resolve(write) {
            Ok(va) => va,
            Err(error) => return (None, Some(error)),
        };
        let len = write.data.as_ref().map_or(write.len, Vec::len);
        if len == 0 {
            continue;
        }
        ops.push((va, len, idx, idx));
    }
    if ops.is_empty() {
        return (None, None);
    }
    sort_disjoint_va_ops(&mut ops);

    // Group contiguous non-wrapping VA runs first so isolated `Some(data)`
    // writes stream zero-copy directly from `writes`, while zero-fills and
    // merged multi-write runs pack into one single `Vec<u8>`.
    enum PlannedCopy {
        Direct { va: u64, write_idx: usize },
        Packed { va: u64, offset: usize, len: usize },
    }
    let mut runs: Vec<(usize, usize, u64, usize)> = Vec::with_capacity(ops.len());
    let mut packed_bytes = 0usize;
    let mut i = 0usize;
    while i < ops.len() {
        let run_va = ops[i].0;
        let mut run_len = ops[i].1;
        let mut j = i + 1;
        while j < ops.len() && run_va.checked_add(run_len as u64) == Some(ops[j].0) {
            run_len = match run_len.checked_add(ops[j].1) {
                Some(next) => next,
                None => {
                    return (
                        None,
                        Some(anyhow::anyhow!("speculative frame upload length overflows")),
                    );
                }
            };
            j += 1;
        }
        let is_direct_singleton = j == i + 1 && writes[ops[i].3].data.is_some();
        if !is_direct_singleton {
            packed_bytes = match packed_bytes.checked_add(run_len) {
                Some(next) => next,
                None => {
                    return (
                        None,
                        Some(anyhow::anyhow!("speculative frame upload length overflows")),
                    );
                }
            };
        }
        runs.push((i, j, run_va, run_len));
        i = j;
    }

    let mut packed = if packed_bytes > 0 {
        Some(Vec::with_capacity(packed_bytes))
    } else {
        None
    };
    let mut planned: Vec<PlannedCopy> = Vec::with_capacity(runs.len());
    for &(start, end, run_va, run_len) in &runs {
        if end == start + 1 && writes[ops[start].3].data.is_some() {
            planned.push(PlannedCopy::Direct {
                va: run_va,
                write_idx: ops[start].3,
            });
        } else {
            let buf = packed.as_mut().expect("packed_bytes > 0 allocated packed");
            let off = buf.len();
            for &(_, len, _, idx) in &ops[start..end] {
                match writes[idx].data.as_deref() {
                    Some(data) => buf.extend_from_slice(data),
                    None => buf.resize(buf.len() + len, 0),
                }
            }
            planned.push(PlannedCopy::Packed {
                va: run_va,
                offset: off,
                len: run_len,
            });
        }
    }

    let mut packed_enqueued = false;
    for step in &planned {
        let res = match *step {
            PlannedCopy::Direct { va, write_idx } => {
                let data = writes[write_idx]
                    .data
                    .as_deref()
                    .expect("Direct step checked data.is_some()");
                copy(va, data)
            }
            PlannedCopy::Packed { va, offset, len } => {
                packed_enqueued = true;
                let buf = packed.as_deref().expect("Packed step requires packed");
                copy(va, &buf[offset..offset + len])
            }
        };
        if let Err(error) = res {
            return (if packed_enqueued { packed } else { None }, Some(error));
        }
    }
    (packed, None)
}

impl WaveUpload {
    /// Minimum initial locked arena size (1 MiB covers C1 through C64
    /// speculative waves and wide prefill rungs up front without triggering
    /// mid-serve `cuMemHostAlloc` global CUDA synchronization stalls; any
    /// later growth refusal still falls back to pageable copies).
    const CAPACITY: usize = 1 << 20;

    /// A successful serving-stream sync proved this round's copies consumed.
    pub(crate) fn synced(&mut self) {
        self.unsynced = false;
        self.resident_in_flight_epoch = None;
    }

    /// Whether the pinned staging arena has already been locked and is ready
    /// for resident-delta packing without falling back to pageable copies.
    pub(super) fn has_arena(&self) -> bool {
        self.arena.is_some()
    }

    pub(crate) fn is_unsynced(&self) -> bool {
        self.unsynced
    }

    /// Enqueue this packed round's coalesced pinned H2D copies onto `stream`.
    ///
    /// Marks `self.unsynced = true` before the first driver copy so any partial
    /// enqueue error leaves `WaveUpload::drop` leaking the arena rather than
    /// freeing host memory DMA may still read (#563).
    pub(super) fn enqueue_copies_on(
        &mut self,
        cuda: &ember_cuda::Cuda,
        stream: u64,
        label: &'static str,
    ) -> Result<()> {
        if self.copies.is_empty() {
            return Ok(());
        }
        self.unsynced = true;
        let arena = self
            .arena
            .as_ref()
            .expect("the round was packed into the arena");
        cuda.copy_htod_batch_async(stream, arena.staged_bytes(), &self.copies)
            .context(label)
    }

    pub(super) fn take_pending_resident(&mut self) -> Vec<PendingResidentOp> {
        std::mem::take(&mut self.pending_resident)
    }

    pub(super) fn clear_pending_resident(&mut self) {
        self.pending_resident.clear();
    }

    /// The last packed round's staging counts. Read after a successful pack
    /// (or the pre-packed swap); a pack that returned `false` left them stale.
    pub(crate) fn counts(&self) -> UploadCounts {
        UploadCounts {
            uploads: self.copies.len(),
            skipped: self.skipped,
            staged_bytes: self.copies.iter().map(|&(_, _, len)| len).sum(),
        }
    }

    /// Start one round, reserving `total` arena bytes.
    ///
    /// `false` means the caller must take the pageable path: no arena could be
    /// locked, arena growth for an oversized round was refused, or the previous
    /// round's copies have not been proven consumed. The existing arena is not
    /// touched in any of those cases.
    fn begin_round(&mut self, total: usize) -> Result<bool> {
        self.begin_round_with(total, RoundUploadArena::begin_round)
    }

    fn begin_round_with(
        &mut self,
        total: usize,
        begin: impl FnOnce(&mut RoundUploadArena, usize) -> Result<()>,
    ) -> Result<bool> {
        if self.unsynced {
            return Ok(false);
        }
        if self.arena.is_none() {
            if self.lock_failed {
                return Ok(false);
            }
            let min_bytes = total.max(Self::CAPACITY);
            let initial = min_bytes.checked_next_power_of_two().unwrap_or(min_bytes);
            match RoundUploadArena::new(initial) {
                Ok(arena) => self.arena = Some(arena),
                Err(_) => {
                    self.lock_failed = true;
                    return Ok(false);
                }
            }
        }
        let arena = self.arena.as_mut().expect("the arena was just checked");
        if begin(arena, total).is_err() {
            // Treat a growth refusal like an initial lock refusal: retain the
            // existing arena for smaller rounds and let this round take the
            // pageable fallback instead of failing the request.
            return Ok(false);
        }
        self.copies.clear();
        self.skipped = 0;
        self.resident_tracked = false;
        self.resident_epoch = 0;
        self.resident_in_flight_epoch = None;
        Ok(true)
    }

    /// Pack one write into the arena and extend this round's copy list.
    ///
    /// A destination exactly contiguous with the previous copy's end (the
    /// arena offsets are contiguous by construction) extends that copy instead
    /// of issuing a second `cuMemcpyHtoDAsync`. Frame order is preserved: a
    /// later overlapping write becomes a later copy, so it still lands last.
    fn put(&mut self, va: u64, data: Option<&[u8]>, len: usize) -> Result<()> {
        if data.is_none() && self.zero.len() < len {
            self.zero.resize(len, 0);
        }
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("wave upload arena used before its round began"))?;
        let bytes = match data {
            Some(data) => data,
            None => &self.zero[..len],
        };
        if bytes.is_empty() {
            return Ok(());
        }
        let offset = arena.put(bytes)?;
        if let Some((prev_va, prev_offset, prev_len)) = self.copies.last_mut() {
            // `cuMemcpyHtoDAsync` sources are contiguous in the arena, so a
            // merged copy reads one locked range and writes one device range.
            if copies_are_contiguous(*prev_va, *prev_offset, *prev_len, va, offset) {
                *prev_len += bytes.len();
                return Ok(());
            }
        }
        self.copies.push((va, offset, bytes.len()));
        Ok(())
    }

    /// Pack one generated write of `len` bytes directly into the arena via
    /// `fill` (zero intermediate heap buffer) and extend this round's copy list.
    fn put_with(&mut self, va: u64, len: usize, fill: impl FnOnce(&mut [u8])) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("wave upload arena used before its round began"))?;
        let offset = arena.put_with(len, fill)?;
        if let Some((prev_va, prev_offset, prev_len)) = self.copies.last_mut() {
            if copies_are_contiguous(*prev_va, *prev_offset, *prev_len, va, offset) {
                *prev_len += len;
                return Ok(());
            }
        }
        self.copies.push((va, offset, len));
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn pack_frame(
        &mut self,
        frame: &Frame,
        plan: &ember_core::LoadPlan,
        dir: &ember_core::Directory,
    ) -> Result<bool> {
        self.pending_resident.clear();
        let writes = frame.writes.iter().filter(|write| write.launch == 0);
        let total = writes.clone().fold(0usize, |n, w| {
            n.saturating_add(w.data.as_ref().map_or(w.len, Vec::len))
        });
        self.pack(
            total,
            writes.map(|w| Ok((staging_va(w, plan, dir)?, w.data.as_deref(), w.len))),
        )
    }

    /// Pack launch-0 writes of a speculative wave, eliding any whitelisted
    /// host-written-only control bytes (or matching prefix/suffix sub-ranges)
    /// already confirmed resident in `resident`.
    ///
    /// When `include_in_flight` is true (window pre-pack for round `k+1` while
    /// round `k` executes on the device), diffs run against `resident`'s
    /// post-`k` image (`in_flight` overlaid on `committed`). Any resident
    /// shadow updates are queued on `self.pending_resident` and promoted into
    /// `resident` only when this batch is actually enqueued on the stream.
    pub(super) fn pack_frame_resident_indexed(
        &mut self,
        frame: &Frame,
        staging: &crate::session::StagingIndex,
        resident: &WaveResident,
        include_in_flight: bool,
    ) -> Result<bool> {
        self.pack_frame_resident_with(frame, resident, include_in_flight, |w| {
            staging.staging_va(w)
        })
    }

    #[cfg(test)]
    pub(super) fn pack_frame_resident(
        &mut self,
        frame: &Frame,
        plan: &ember_core::LoadPlan,
        dir: &ember_core::Directory,
        resident: &WaveResident,
        include_in_flight: bool,
    ) -> Result<bool> {
        self.pack_frame_resident_with(frame, resident, include_in_flight, |w| {
            staging_va(w, plan, dir)
        })
    }

    fn pack_frame_resident_with<F>(
        &mut self,
        frame: &Frame,
        resident: &WaveResident,
        include_in_flight: bool,
        mut resolve: F,
    ) -> Result<bool>
    where
        F: FnMut(&ember_core::frame::FrameWrite) -> Result<u64>,
    {
        self.pending_resident.clear();
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(false);
        }
        if !resident.is_enabled() {
            return self.pack_launch_with(frame, 0, None, resolve);
        }
        self.pack_scratch.clear();
        self.resolved_scratch.clear();
        let mut all_non_wrapping = true;
        let mut already_va_sorted = true;
        let mut prev_va = 0u64;
        for (write_idx, w) in frame.writes.iter().enumerate() {
            if w.launch != 0 {
                continue;
            }
            let len = w.data.as_ref().map_or(w.len, Vec::len);
            if len == 0 {
                continue;
            }
            let va = resolve(w)?;
            if va.checked_add(len as u64).is_none() {
                all_non_wrapping = false;
            }
            if !self.resolved_scratch.is_empty() && va < prev_va {
                already_va_sorted = false;
            }
            prev_va = va;
            self.resolved_scratch.push((va, len, write_idx));
        }

        let mut total = 0usize;
        let mut skipped = 0usize;

        let all_disjoint = if all_non_wrapping {
            if !already_va_sorted {
                self.resolved_scratch
                    .sort_unstable_by_key(|&(va, _, idx)| (va, idx));
            }
            let disjoint = self
                .resolved_scratch
                .windows(2)
                .all(|w| w[0].0 + w[0].1 as u64 <= w[1].0);
            if !disjoint && !already_va_sorted {
                self.resolved_scratch
                    .sort_unstable_by_key(|&(_, _, idx)| idx);
            }
            disjoint
        } else {
            false
        };

        if all_disjoint {
            // Fast path: all writes in this round are non-wrapping, pairwise
            // disjoint, and sorted in ascending device-VA order, so no two
            // writes in this round overlap (`seen_ranges` skipped), committed
            // lookups merge in a single O(R + W) leaf sweep, and emitted
            // pieces land in ascending VA order to coalesce contiguous DMA runs.
            let mut committed_cursor = ((!include_in_flight || resident.in_flight.is_empty())
                && self.resolved_scratch.len() >= 16)
                .then(|| CommittedCursor::new(&resident.committed));
            for idx in 0..self.resolved_scratch.len() {
                let (va, len, write_idx) = self.resolved_scratch[idx];
                let w = &frame.writes[write_idx];
                let view = match committed_cursor.as_mut() {
                    Some(cursor) => cursor.lookup(va, len),
                    None => resident.lookup_disjoint_view(va, len, include_in_flight),
                };
                if is_resident_eligible(&w.buffer) {
                    match view {
                        LookupView::OtherOverlap => {
                            self.pending_resident
                                .push(PendingResidentOp::ClearOverlap(va, len));
                            total = total.saturating_add(len);
                            match w.data.as_deref() {
                                Some(data) => self.pack_scratch.push((
                                    va,
                                    PackPiece::Bytes {
                                        write_idx,
                                        lo: 0,
                                        hi: data.len(),
                                    },
                                )),
                                None => self.pack_scratch.push((va, PackPiece::Zero(len))),
                            }
                        }
                        LookupView::Present(prev) => match w.data.as_deref() {
                            Some(data) => {
                                let Some((lo, hi)) = prev.diff_subrange(data) else {
                                    skipped += 1;
                                    continue;
                                };
                                let delta = hi - lo;
                                total = total.saturating_add(delta);
                                self.pack_scratch
                                    .push((va + lo as u64, PackPiece::Bytes { write_idx, lo, hi }));
                                let (prev_bytes_len, can_append) = match prev {
                                    EffectiveRef::Value(ResidentValue::Bytes(b)) => {
                                        (Some(b.len()), true)
                                    }
                                    EffectiveRef::Value(ResidentValue::PaddedOnes {
                                        total_len,
                                        ..
                                    }) => (Some(*total_len), false),
                                    EffectiveRef::Patched { base, .. } => (Some(base.len()), true),
                                    EffectiveRef::PatchedPaddedOnes { total_len, .. } => {
                                        (Some(total_len), false)
                                    }
                                    EffectiveRef::Appended { base, tail } => {
                                        (Some(base.len() + tail.len()), true)
                                    }
                                    _ => (None, false),
                                };
                                if let Some(prev_len) = prev_bytes_len {
                                    if can_append
                                        && lo == prev_len
                                        && hi == data.len()
                                        && data.len() > prev_len
                                    {
                                        // Pure tail append onto an existing non-uniform
                                        // `Bytes` entry (e.g. +4 B KV page-table growth).
                                        self.pending_resident.push(PendingResidentOp::Append {
                                            va,
                                            prev_len,
                                            tail: DeltaBytes::from_slice(&data[lo..hi]),
                                        });
                                        continue;
                                    }
                                    if data.len() <= prev_len
                                        && hi <= prev_len
                                        && delta * 2 < prev_len
                                    {
                                        let patch_slice = &data[lo..hi];
                                        let maybe_becomes_uniform = data.len() == prev_len
                                            && ((data[0] == 0xFF
                                                && patch_slice[0] == 0xFF
                                                && is_all_byte(patch_slice, 0xFF))
                                                || (data[0] == 0x00
                                                    && patch_slice[0] == 0x00
                                                    && is_all_byte(patch_slice, 0x00)));
                                        if !maybe_becomes_uniform {
                                            self.pending_resident.push(PendingResidentOp::Patch {
                                                va,
                                                full_len: prev_len,
                                                offset: lo,
                                                bytes: DeltaBytes::from_slice(patch_slice),
                                            });
                                            continue;
                                        }
                                    }
                                }
                                self.pending_resident.push(PendingResidentOp::Set(
                                    va,
                                    ResidentValue::from_slice(data),
                                ));
                            }
                            None => {
                                if let EffectiveRef::Value(ResidentValue::AllZeros(prev_len)) = prev
                                {
                                    if len <= *prev_len {
                                        skipped += 1;
                                        continue;
                                    }
                                    let delta = len - *prev_len;
                                    total = total.saturating_add(delta);
                                    self.pack_scratch
                                        .push((va + *prev_len as u64, PackPiece::Zero(delta)));
                                    self.pending_resident.push(PendingResidentOp::Set(
                                        va,
                                        ResidentValue::AllZeros(len),
                                    ));
                                } else {
                                    total = total.saturating_add(len);
                                    self.pack_scratch.push((va, PackPiece::Zero(len)));
                                    self.pending_resident.push(PendingResidentOp::Set(
                                        va,
                                        ResidentValue::AllZeros(len),
                                    ));
                                }
                            }
                        },
                        LookupView::Absent => match w.data.as_deref() {
                            Some(data) => {
                                total = total.saturating_add(data.len());
                                self.pack_scratch.push((
                                    va,
                                    PackPiece::Bytes {
                                        write_idx,
                                        lo: 0,
                                        hi: data.len(),
                                    },
                                ));
                                self.pending_resident.push(PendingResidentOp::Set(
                                    va,
                                    ResidentValue::from_slice(data),
                                ));
                            }
                            None => {
                                total = total.saturating_add(len);
                                self.pack_scratch.push((va, PackPiece::Zero(len)));
                                self.pending_resident
                                    .push(PendingResidentOp::Set(va, ResidentValue::AllZeros(len)));
                            }
                        },
                    }
                } else {
                    // Non-whitelisted buffer (`submission_sequence`, `frame_index`,
                    // etc.): always upload verbatim, and conservatively clear any
                    // overlapping resident entry.
                    if !matches!(view, LookupView::Absent) {
                        self.pending_resident
                            .push(PendingResidentOp::ClearOverlap(va, len));
                    }
                    total = total.saturating_add(len);
                    match w.data.as_deref() {
                        Some(data) => self.pack_scratch.push((
                            va,
                            PackPiece::Bytes {
                                write_idx,
                                lo: 0,
                                hi: data.len(),
                            },
                        )),
                        None => self.pack_scratch.push((va, PackPiece::Zero(len))),
                    }
                }
            }
        } else {
            self.seen_ranges.clear();
            for idx in 0..self.resolved_scratch.len() {
                let (va, len, write_idx) = self.resolved_scratch[idx];
                let w = &frame.writes[write_idx];
                let end = va.saturating_add(len as u64);
                let mut same_round_overlap = false;
                let mut merged_start = va;
                let mut merged_end = end;
                self.overlap_scratch.clear();
                if let Some((&prev_a, &prev_b)) = self.seen_ranges.range(..va).next_back() {
                    if prev_b > va {
                        same_round_overlap = true;
                        merged_start = merged_start.min(prev_a);
                        merged_end = merged_end.max(prev_b);
                        self.overlap_scratch.push(prev_a);
                    }
                }
                for (&a, &b) in self.seen_ranges.range(va..end) {
                    if b > va {
                        same_round_overlap = true;
                        merged_end = merged_end.max(b);
                        self.overlap_scratch.push(a);
                    }
                }
                for k in &self.overlap_scratch {
                    self.seen_ranges.remove(k);
                }
                self.seen_ranges.insert(merged_start, merged_end);

                if is_resident_eligible(&w.buffer) {
                    let other_va_overlap = same_round_overlap
                        || resident.has_other_va_overlap(va, len, include_in_flight);
                    if other_va_overlap {
                        self.pending_resident
                            .push(PendingResidentOp::ClearOverlap(va, len));
                        total = total.saturating_add(len);
                        match w.data.as_deref() {
                            Some(data) => self.pack_scratch.push((
                                va,
                                PackPiece::Bytes {
                                    write_idx,
                                    lo: 0,
                                    hi: data.len(),
                                },
                            )),
                            None => self.pack_scratch.push((va, PackPiece::Zero(len))),
                        }
                        continue;
                    }
                    let existing = resident.effective_view(va, include_in_flight);
                    match w.data.as_deref() {
                        Some(data) => {
                            if let Some(prev) = existing {
                                let Some((lo, hi)) = prev.diff_subrange(data) else {
                                    skipped += 1;
                                    continue;
                                };
                                let delta = hi - lo;
                                total = total.saturating_add(delta);
                                self.pack_scratch
                                    .push((va + lo as u64, PackPiece::Bytes { write_idx, lo, hi }));
                                let (prev_bytes_len, can_append) = match prev {
                                    EffectiveRef::Value(ResidentValue::Bytes(b)) => {
                                        (Some(b.len()), true)
                                    }
                                    EffectiveRef::Value(ResidentValue::PaddedOnes {
                                        total_len,
                                        ..
                                    }) => (Some(*total_len), false),
                                    EffectiveRef::Patched { base, .. } => (Some(base.len()), true),
                                    EffectiveRef::PatchedPaddedOnes { total_len, .. } => {
                                        (Some(total_len), false)
                                    }
                                    EffectiveRef::Appended { base, tail } => {
                                        (Some(base.len() + tail.len()), true)
                                    }
                                    _ => (None, false),
                                };
                                if let Some(prev_len) = prev_bytes_len {
                                    if can_append
                                        && lo == prev_len
                                        && hi == data.len()
                                        && data.len() > prev_len
                                    {
                                        self.pending_resident.push(PendingResidentOp::Append {
                                            va,
                                            prev_len,
                                            tail: DeltaBytes::from_slice(&data[lo..hi]),
                                        });
                                        continue;
                                    }
                                    if data.len() <= prev_len
                                        && hi <= prev_len
                                        && delta * 2 < prev_len
                                    {
                                        let patch_slice = &data[lo..hi];
                                        let maybe_becomes_uniform = data.len() == prev_len
                                            && ((data[0] == 0xFF
                                                && patch_slice[0] == 0xFF
                                                && is_all_byte(patch_slice, 0xFF))
                                                || (data[0] == 0x00
                                                    && patch_slice[0] == 0x00
                                                    && is_all_byte(patch_slice, 0x00)));
                                        if !maybe_becomes_uniform {
                                            self.pending_resident.push(PendingResidentOp::Patch {
                                                va,
                                                full_len: prev_len,
                                                offset: lo,
                                                bytes: DeltaBytes::from_slice(patch_slice),
                                            });
                                            continue;
                                        }
                                    }
                                }
                                self.pending_resident.push(PendingResidentOp::Set(
                                    va,
                                    ResidentValue::from_slice(data),
                                ));
                            } else {
                                total = total.saturating_add(data.len());
                                self.pack_scratch.push((
                                    va,
                                    PackPiece::Bytes {
                                        write_idx,
                                        lo: 0,
                                        hi: data.len(),
                                    },
                                ));
                                self.pending_resident.push(PendingResidentOp::Set(
                                    va,
                                    ResidentValue::from_slice(data),
                                ));
                            }
                        }
                        None => {
                            if let Some(EffectiveRef::Value(ResidentValue::AllZeros(prev_len))) =
                                existing
                            {
                                if len <= *prev_len {
                                    skipped += 1;
                                    continue;
                                }
                                let delta = len - *prev_len;
                                total = total.saturating_add(delta);
                                self.pack_scratch
                                    .push((va + *prev_len as u64, PackPiece::Zero(delta)));
                                self.pending_resident
                                    .push(PendingResidentOp::Set(va, ResidentValue::AllZeros(len)));
                            } else {
                                total = total.saturating_add(len);
                                self.pack_scratch.push((va, PackPiece::Zero(len)));
                                self.pending_resident
                                    .push(PendingResidentOp::Set(va, ResidentValue::AllZeros(len)));
                            }
                        }
                    }
                } else {
                    if same_round_overlap
                        || resident.has_other_va_overlap(va, len, include_in_flight)
                        || resident.effective_view(va, include_in_flight).is_some()
                    {
                        self.pending_resident
                            .push(PendingResidentOp::ClearOverlap(va, len));
                    }
                    total = total.saturating_add(len);
                    match w.data.as_deref() {
                        Some(data) => self.pack_scratch.push((
                            va,
                            PackPiece::Bytes {
                                write_idx,
                                lo: 0,
                                hi: data.len(),
                            },
                        )),
                        None => self.pack_scratch.push((va, PackPiece::Zero(len))),
                    }
                }
            }
        }

        if !self.begin_round(total)? {
            self.pending_resident.clear();
            return Ok(false);
        }
        self.skipped = skipped;
        for i in 0..self.pack_scratch.len() {
            let (va, piece) = self.pack_scratch[i];
            match piece {
                PackPiece::Bytes { write_idx, lo, hi } => {
                    let data = frame.writes[write_idx]
                        .data
                        .as_deref()
                        .expect("slice piece came from Some(data)");
                    self.put(va, Some(&data[lo..hi]), hi - lo)?;
                }
                PackPiece::Zero(len) => self.put(va, None, len)?,
            }
        }
        Ok(true)
    }

    #[cfg(test)]
    pub(super) fn pack_launch_indexed(
        &mut self,
        frame: &Frame,
        launch: usize,
        extra: Option<(u64, &[u8])>,
        staging: &crate::session::StagingIndex,
    ) -> Result<bool> {
        self.pack_launch_with_page_table_indexed(frame, launch, None, extra, staging)
    }

    #[cfg(test)]
    pub(super) fn pack_launch_with_page_table_indexed(
        &mut self,
        frame: &Frame,
        launch: usize,
        page_table: Option<(u64, &[i32], usize)>,
        extra: Option<(u64, &[u8])>,
        staging: &crate::session::StagingIndex,
    ) -> Result<bool> {
        self.pack_launch_with_page_table(frame, launch, page_table, extra, |w| {
            staging.staging_va(w)
        })
    }

    #[cfg(test)]
    pub(super) fn pack_writes_indexed(
        &mut self,
        writes: &[&ember_core::frame::FrameWrite],
        extra: Option<(u64, &[u8])>,
        staging: &crate::session::StagingIndex,
    ) -> Result<bool> {
        self.pack_writes_with(writes, extra, |w| staging.staging_va(w))
    }

    /// Reorder `self.pack_order` into ascending device-VA order whenever all
    /// staged intervals are non-wrapping and strictly pairwise disjoint so
    /// contiguous buffers emitted out of address order merge into one
    /// `cuMemcpyHtoDAsync` call (worst-case `O(W log W)` for out-of-order
    /// writes, `O(W)` when already ascending). If any interval wraps `u64`
    /// (including the last interval) or any two writes overlap, restore exact
    /// original frame order (`tag`) so last-write-wins semantics remain
    /// bit-identical.
    fn coalesce_pack_order(&mut self) {
        if self.pack_order.len() < 2 {
            return;
        }
        let already_va_sorted = self.pack_order.windows(2).all(|w| w[0].0 <= w[1].0);
        if already_va_sorted {
            return;
        }
        self.pack_order
            .sort_unstable_by_key(|&(va, _, tag)| (va, tag));
        let all_non_wrapping = self
            .pack_order
            .iter()
            .all(|&(va, len, _)| va.checked_add(len as u64).is_some());
        let pairwise_disjoint = all_non_wrapping
            && self.pack_order.windows(2).all(|w| {
                w[0].0
                    .checked_add(w[0].1 as u64)
                    .is_some_and(|end| end <= w[1].0)
            });
        if !pairwise_disjoint {
            self.pack_order.sort_unstable_by_key(|&(_, _, tag)| tag);
        }
    }

    #[cfg(test)]
    fn pack_writes_with<F>(
        &mut self,
        writes: &[&ember_core::frame::FrameWrite],
        extra: Option<(u64, &[u8])>,
        mut resolve: F,
    ) -> Result<bool>
    where
        F: FnMut(&ember_core::frame::FrameWrite) -> Result<u64>,
    {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(false);
        }
        self.pack_order.clear();
        let mut total = 0usize;
        for (idx, w) in writes.iter().enumerate() {
            let va = resolve(w)?;
            let len = w.data.as_ref().map_or(w.len, Vec::len);
            if len == 0 {
                continue;
            }
            total = total.saturating_add(len);
            self.pack_order.push((va, len, idx));
        }
        if let Some((va, bytes)) = extra {
            if !bytes.is_empty() {
                total = total.saturating_add(bytes.len());
                self.pack_order.push((va, bytes.len(), usize::MAX));
            }
        }
        if !self.begin_round(total)? {
            return Ok(false);
        }
        self.coalesce_pack_order();
        for i in 0..self.pack_order.len() {
            let (va, len, tag) = self.pack_order[i];
            if tag == usize::MAX {
                let (_, bytes) = extra.expect("extra tag requires extra slice");
                self.put(va, Some(bytes), bytes.len())?;
            } else {
                let w = writes[tag];
                self.put(va, w.data.as_deref(), len)?;
            }
        }
        Ok(true)
    }

    fn pack_launch_with<F>(
        &mut self,
        frame: &Frame,
        launch: usize,
        extra: Option<(u64, &[u8])>,
        resolve: F,
    ) -> Result<bool>
    where
        F: FnMut(&ember_core::frame::FrameWrite) -> Result<u64>,
    {
        self.pack_launch_with_page_table(frame, launch, None, extra, resolve)
    }

    fn pack_launch_with_page_table<F>(
        &mut self,
        frame: &Frame,
        launch: usize,
        page_table: Option<(u64, &[i32], usize)>,
        extra: Option<(u64, &[u8])>,
        mut resolve: F,
    ) -> Result<bool>
    where
        F: FnMut(&ember_core::frame::FrameWrite) -> Result<u64>,
    {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(false);
        }
        self.pack_order.clear();
        let mut total = 0usize;
        if let Some((va, _, entries)) = page_table {
            let len = entries.saturating_mul(4);
            if len > 0 {
                total = total.saturating_add(len);
                self.pack_order.push((va, len, 0));
            }
        }
        for (idx, w) in frame.writes.iter().enumerate() {
            if w.launch != launch {
                continue;
            }
            let va = resolve(w)?;
            let len = w.data.as_ref().map_or(w.len, Vec::len);
            if len == 0 {
                continue;
            }
            total = total.saturating_add(len);
            self.pack_order.push((va, len, idx + 1));
        }
        if let Some((va, bytes)) = extra {
            if !bytes.is_empty() {
                total = total.saturating_add(bytes.len());
                self.pack_order.push((va, bytes.len(), usize::MAX));
            }
        }
        if !self.begin_round(total)? {
            return Ok(false);
        }
        self.coalesce_pack_order();
        for i in 0..self.pack_order.len() {
            let (va, len, tag) = self.pack_order[i];
            if tag == 0 {
                let (_, pages, entries) = page_table.expect("tag 0 requires page_table");
                self.put_with(va, len, |dst| {
                    crate::session::fill_page_table_row_bytes(pages, entries, dst);
                })?;
            } else if tag == usize::MAX {
                let (_, bytes) = extra.expect("extra tag requires extra slice");
                self.put(va, Some(bytes), bytes.len())?;
            } else {
                let w = &frame.writes[tag - 1];
                self.put(va, w.data.as_deref(), len)?;
            }
        }
        Ok(true)
    }

    /// The packing step: reserve the round, put every write's bytes and build
    /// the merged copy list.
    ///
    /// `writes` is `(device va, `Some` bytes or `None` for zeros, zero length)`
    /// in frame order. `total` is the sum of the bytes the writes will stage.
    /// `false` is the pageable fallback described on [`Self::begin_round`].
    #[cfg(test)]
    fn pack<'a, I>(&mut self, total: usize, writes: I) -> Result<bool>
    where
        I: IntoIterator<Item = Result<(u64, Option<&'a [u8]>, usize)>>,
    {
        if !self.begin_round(total)? {
            return Ok(false);
        }
        for write in writes {
            let (va, data, len) = write?;
            self.put(va, data, len)?;
        }
        Ok(true)
    }
}

/// Host-owned backing for asynchronous pageable prefill uploads (#563).
///
/// Copies *every* submitted slice (nonzero frame payloads, local grammar masks,
/// zero fills, and any trailing state override) into one contiguous host buffer
/// so no `cuMemcpyHtoDAsync` call ever borrows caller-local `Vec`s or `Frame`
/// storage. Dropping an owner before [`Self::mark_drained`] proves the stream
/// synced leaks that buffer via `std::mem::forget` instead of freeing host
/// memory DMA may still be reading.
#[derive(Debug)]
pub(crate) struct PageableUploadOwner {
    bytes: Option<Vec<u8>>,
    enqueued: bool,
}

impl PageableUploadOwner {
    pub(crate) fn empty() -> Self {
        Self {
            bytes: None,
            enqueued: false,
        }
    }

    pub(crate) fn is_enqueued(&self) -> bool {
        self.enqueued
    }

    /// The serving stream sync proved every asynchronous copy out of this
    /// buffer consumed; releasing it on drop is now safe.
    pub(crate) fn mark_drained(&mut self) {
        self.enqueued = false;
        self.bytes = None;
    }
}

impl Drop for PageableUploadOwner {
    fn drop(&mut self) {
        if self.enqueued {
            std::mem::forget(self.bytes.take());
        }
    }
}

/// Pack and enqueue a pageable asynchronous prefill batch into a single
/// [`PageableUploadOwner`] owning 100% of submitted bytes (nonzero payloads,
/// zero fills, and optional trailing override).
///
/// Adjacent contiguous device destinations merge into one copy. Before the
/// first `copy` call runs, `owner.enqueued` is armed. On any mid-loop driver
/// error, the armed owner is returned alongside the error so the caller can
/// reclaim the buffer if a bounded recovery drain succeeds, while still
/// leaking automatically via [`Drop`] if the drain is skipped or fails (#563).
#[cfg(test)]
fn enqueue_prefill_pageable_with<'a, F, G>(
    writes: impl IntoIterator<Item = &'a ember_core::frame::FrameWrite>,
    extra: Option<(u64, [u8; 4])>,
    resolve: F,
    copy: G,
) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)>
where
    F: FnMut(&ember_core::frame::FrameWrite) -> Result<u64>,
    G: FnMut(u64, &[u8]) -> Result<()>,
{
    enqueue_prefill_pageable_with_page_table(writes, None, extra, resolve, copy)
}

fn enqueue_prefill_pageable_with_page_table<'a, F, G>(
    writes: impl IntoIterator<Item = &'a ember_core::frame::FrameWrite>,
    page_table: Option<(u64, &[i32], usize)>,
    extra: Option<(u64, [u8; 4])>,
    mut resolve: F,
    mut copy: G,
) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)>
where
    F: FnMut(&ember_core::frame::FrameWrite) -> Result<u64>,
    G: FnMut(u64, &[u8]) -> Result<()>,
{
    let mut staged: Vec<(u64, Option<&'a [u8]>, usize)> = Vec::new();
    let mut total = 0usize;
    let first_is_pt = page_table.is_some_and(|(_, _, entries)| entries > 0);
    if let Some((va, _, entries)) = page_table {
        let len = entries.saturating_mul(4);
        if len > 0 {
            total = total.saturating_add(len);
            staged.push((va, None, len));
        }
    }
    for write in writes {
        let va = match resolve(write) {
            Ok(va) => va,
            Err(error) => return Err((PageableUploadOwner::empty(), error)),
        };
        let len = write.data.as_ref().map_or(write.len, Vec::len);
        if len == 0 {
            continue;
        }
        total = total.saturating_add(len);
        staged.push((va, write.data.as_deref(), len));
    }
    if let Some((va, bytes)) = extra {
        total = total.saturating_add(bytes.len());
        staged.push((va, None, bytes.len()));
    }
    if staged.is_empty() {
        return Ok(PageableUploadOwner::empty());
    }
    let mut bytes = Vec::with_capacity(total);
    let mut copies: Vec<(u64, usize, usize)> = Vec::with_capacity(staged.len());
    let last_is_extra = extra.is_some();
    let last_idx = staged.len() - 1;
    for (idx, (va, data, len)) in staged.into_iter().enumerate() {
        let offset = bytes.len();
        if first_is_pt && idx == 0 {
            let (_, pages, entries) = page_table.expect("first_is_pt requires page_table");
            bytes.resize(offset + len, 0);
            crate::session::fill_page_table_row_bytes(
                pages,
                entries,
                &mut bytes[offset..offset + len],
            );
        } else if last_is_extra && idx == last_idx {
            let (_, extra_bytes) = extra.expect("last_is_extra requires extra");
            bytes.extend_from_slice(&extra_bytes);
        } else if let Some(slice) = data {
            bytes.extend_from_slice(slice);
        } else {
            bytes.resize(offset + len, 0);
        }
        if let Some((prev_va, prev_off, prev_len)) = copies.last_mut() {
            if copies_are_contiguous(*prev_va, *prev_off, *prev_len, va, offset) {
                *prev_len += len;
                continue;
            }
        }
        copies.push((va, offset, len));
    }
    let owner = PageableUploadOwner {
        bytes: Some(bytes),
        enqueued: true,
    };
    let copy_err = {
        let backing = owner.bytes.as_deref().expect("owner holds packed bytes");
        let mut failed = None;
        for &(va, offset, len) in &copies {
            // Return the armed owner alongside the error so the caller can
            // reclaim it if a recovery drain succeeds or let `Drop` leak it.
            if let Err(error) = copy(va, &backing[offset..offset + len]) {
                failed = Some(error);
                break;
            }
        }
        failed
    };
    match copy_err {
        None => Ok(owner),
        Some(error) => Err((owner, error)),
    }
}

/// Settle a pageable upload result using a stop-aware bounded `drain` before
/// returning, so callers (`mtp.rs`, `reply_continue.rs`) never hold an unproven
/// pageable buffer across subsequent `ensure_built`, launch, or tail-drain
/// errors (#563). Reclaims the buffer on a successful recovery drain after a
/// partial enqueue error; leaks via `Drop` if `drain` fails or is skipped.
fn settle_pageable_prefill_with_drain(
    staged: std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)>,
    mut drain: impl FnMut() -> Result<()>,
    mut on_drained: impl FnMut(),
) -> Result<()> {
    match staged {
        Ok(mut owner) => {
            if owner.is_enqueued() {
                drain()?;
                owner.mark_drained();
                on_drained();
            }
            Ok(())
        }
        Err((mut owner, error)) => {
            if owner.is_enqueued() && drain().is_ok() {
                owner.mark_drained();
                on_drained();
            }
            Err(error)
        }
    }
}

impl Serving {
    /// Enqueue one grouped/wide wave frame's writes on the serving stream.
    ///
    /// The arena path packs the frame into one locked batch and enqueues the
    /// merged copies once; the returned vector is empty because the zero bytes
    /// live in [`WaveUpload`] until the round's sync. When the arena cannot be
    /// reused, [`Self::enqueue_spec_frame`]'s pageable copies run instead and
    /// their zero buffers are returned for the caller to keep alive.
    pub(crate) fn enqueue_wave_frame(
        &mut self,
        frame: &Frame,
        packed_slot: PackedSlot,
        packed_epoch: u64,
    ) -> Result<Vec<Vec<u8>>> {
        let t_upload = std::time::Instant::now();
        self.spec_upload_counts = UploadCounts::default();
        let staged = self.stage_wave_upload(frame, packed_slot, packed_epoch);
        self.spec_upload_us = u64::try_from(t_upload.elapsed().as_micros()).unwrap_or(u64::MAX);
        staged
    }

    fn stage_wave_upload(
        &mut self,
        frame: &Frame,
        packed_slot: PackedSlot,
        packed_epoch: u64,
    ) -> Result<Vec<Vec<u8>>> {
        match packed_slot {
            PackedSlot::Window
                if packed_epoch == self.wave_resident.epoch() && !self.wave_upload.unsynced =>
            {
                // The committed key selected this exact frame and no resident
                // invalidation occurred since it was pre-packed. Swap arenas
                // without rebuilding either Vec.
                std::mem::swap(&mut self.wave_upload, &mut self.wide_stage.upload);
            }
            PackedSlot::Active
                if packed_epoch == self.wave_resident.epoch() && !self.wave_upload.unsynced =>
            {
                // Directly packed into `self.wave_upload` at the boundary.
            }
            _ => {
                if !self.wave_upload.pack_frame_resident_indexed(
                    frame,
                    &self.s.staging,
                    &self.wave_resident,
                    false,
                )? {
                    self.wave_resident.invalidate();
                    let (zeros, counts) = self.enqueue_spec_frame(frame)?;
                    self.spec_upload_counts = counts;
                    return Ok(zeros);
                }
            }
        }
        if self.trace_batch {
            // Only the `[ batch ] spec round` trace reads the counts; the
            // byte sum walks the copies, so untraced rounds skip it.
            self.spec_upload_counts = self.wave_upload.counts();
        }
        if let Err(err) =
            self.wave_upload
                .enqueue_copies_on(&self.s.cuda, self.stream, "MTP wave staging")
        {
            self.wave_upload.pending_resident.clear();
            self.wave_resident.invalidate();
            return Err(err);
        }
        self.wave_resident
            .set_in_flight_drain(&mut self.wave_upload.pending_resident);
        Ok(Vec::new())
    }

    /// Enqueue one prefill or reply-snapshot launch's frame writes on the
    /// serving stream using the persistent pinned [`WaveUpload`] arena.
    ///
    /// Contiguous device destinations merge before batched submission from
    /// locked host memory, and no pre-launch stream sync runs: `self.stream`
    /// FIFO-orders these copies before the launch graph, and the
    /// post-launch serving-stream drain proves the arena consumed before the
    /// next rung resets it. An optional trailing `(va, bytes)` override (for
    /// legacy `stage_state_words`) is packed in the same stream-ordered batch.
    /// When the arena cannot be locked or a previous launch did not finish its
    /// sync, the pageable fallback owns all submitted bytes and joins
    /// `self.stream` via a stop-aware bounded sync before returning so no
    /// unproven host pointer escapes into callers (`mtp.rs`, `reply_continue.rs`)
    /// across subsequent `ensure_built`, launch, or tail-drain errors (#563).
    pub(crate) fn enqueue_prefill_frame_with_page_table(
        &mut self,
        frame: &Frame,
        launch: usize,
        page_table: Option<(usize, &[i32])>,
        extra: Option<(u64, [u8; 4])>,
        label: &'static str,
    ) -> Result<Vec<Vec<u8>>> {
        let pt_target = match page_table {
            Some((slot, pages)) => crate::session::page_table_row_target(&self.s, slot, pages)?
                .map(|(va, entries)| (va, pages, entries)),
            None => None,
        };
        let extra_slice = extra.as_ref().map(|(va, bytes)| (*va, bytes.as_slice()));
        let mut adm_shadow = self.wave_resident.begin_admission_burst();
        let packed = match self
            .prefill_upload
            .pack_launch_with_page_table_indexed_admission(
                frame,
                launch,
                pt_target,
                extra_slice,
                &self.s.staging,
                &mut adm_shadow,
            ) {
            Ok(packed) => packed,
            Err(error) => {
                self.wave_resident.invalidate();
                return Err(error);
            }
        };
        if !packed {
            self.wave_resident.invalidate();
            let staged = self.enqueue_prefill_iter_pageable(
                frame.writes.iter().filter(|write| write.launch == launch),
                pt_target,
                extra,
                label,
            );
            let mut synced_stream = false;
            let settled = settle_pageable_prefill_with_drain(
                staged,
                || {
                    if super::super::shutdown::requested() {
                        anyhow::bail!(
                            "{label}: shutdown requested while pageable staging in flight"
                        );
                    }
                    self.sync_stream_watched(label, super::super::stall::RoundShape::prefill(None))
                },
                || {
                    synced_stream = true;
                },
            );
            if synced_stream {
                self.prefill_upload.synced();
            }
            settled?;
            return Ok(Vec::new());
        }
        if let Err(error) = self
            .prefill_upload
            .enqueue_copies_on(&self.s.cuda, self.stream, label)
        {
            self.wave_resident.invalidate();
            return Err(error);
        }
        // Only clear resident shadows whose VA span overlaps the copies this
        // prefill or reply-snapshot actually wrote, keeping untouched lanes'
        // `sampling_grammar_mask`, `page_tables`, `request_state_rows`, and
        // `copy_*` rows resident while bumping both epochs.
        self.wave_resident
            .invalidate_spans(&self.prefill_upload.copies);
        self.wave_resident.set_pending_admission(adm_shadow);
        Ok(Vec::new())
    }

    pub(crate) fn enqueue_prefill_writes(
        &mut self,
        writes: &[&ember_core::frame::FrameWrite],
        extra: Option<(u64, [u8; 4])>,
        label: &'static str,
    ) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)> {
        self.enqueue_prefill_writes_with_page_table(writes, None, extra, label)
    }

    pub(crate) fn enqueue_prefill_writes_with_page_table(
        &mut self,
        writes: &[&ember_core::frame::FrameWrite],
        page_table: Option<(usize, &[i32])>,
        extra: Option<(u64, [u8; 4])>,
        label: &'static str,
    ) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)> {
        let pt_target = match page_table {
            Some((slot, pages)) => {
                match crate::session::page_table_row_target(&self.s, slot, pages) {
                    Ok(target) => target.map(|(va, entries)| (va, pages, entries)),
                    Err(error) => {
                        self.wave_resident.invalidate();
                        return Err((PageableUploadOwner::empty(), error));
                    }
                }
            }
            None => None,
        };
        let extra_slice = extra.as_ref().map(|(va, bytes)| (*va, bytes.as_slice()));
        let mut adm_shadow = self.wave_resident.begin_admission_burst();
        let packed = match self
            .prefill_upload
            .pack_writes_with_page_table_indexed_admission(
                writes,
                pt_target,
                extra_slice,
                &self.s.staging,
                &mut adm_shadow,
            ) {
            Ok(packed) => packed,
            Err(error) => {
                self.wave_resident.invalidate();
                return Err((PageableUploadOwner::empty(), error));
            }
        };
        if !packed {
            self.wave_resident.invalidate();
            return self.enqueue_prefill_iter_pageable(
                writes.iter().copied(),
                pt_target,
                extra,
                label,
            );
        }
        if let Err(error) = self
            .prefill_upload
            .enqueue_copies_on(&self.s.cuda, self.stream, label)
        {
            self.wave_resident.invalidate();
            return Err((PageableUploadOwner::empty(), error));
        }
        self.wave_resident
            .invalidate_spans(&self.prefill_upload.copies);
        self.wave_resident.set_pending_admission(adm_shadow);
        Ok(PageableUploadOwner::empty())
    }

    fn enqueue_prefill_iter_pageable<'a>(
        &self,
        writes: impl IntoIterator<Item = &'a ember_core::frame::FrameWrite>,
        page_table: Option<(u64, &[i32], usize)>,
        extra: Option<(u64, [u8; 4])>,
        label: &'static str,
    ) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)> {
        enqueue_prefill_pageable_with_page_table(
            writes,
            page_table,
            extra,
            |write| self.s.staging.staging_va(write),
            |va, data| {
                self.s
                    .cuda
                    .copy_htod_async(self.stream, va, data)
                    .with_context(|| format!("{label} at {va:#x}"))
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    type DeviceImage = BTreeMap<u64, u8>;

    fn apply(image: &mut DeviceImage, va: u64, bytes: &[u8]) {
        for (index, byte) in bytes.iter().enumerate() {
            image.insert(va + index as u64, *byte);
        }
    }

    fn apply_zero(image: &mut DeviceImage, va: u64, len: usize) {
        for index in 0..len {
            image.insert(va + index as u64, 0);
        }
    }

    /// The CPU arena is a `Vec`-backed stub; a host without a CUDA context
    /// cannot lock, and then the wave is deliberately pageable. Skip there,
    /// like the arena's own test in `session`.
    fn arena_available() -> bool {
        RoundUploadArena::new(64).is_ok()
    }

    fn pack(wave: &mut WaveUpload, writes: &[(u64, Option<&[u8]>, usize)]) -> bool {
        let total = writes.iter().fold(0usize, |total, &(_, data, len)| {
            total.saturating_add(data.map_or(len, <[u8]>::len))
        });
        wave.pack(
            total,
            writes
                .iter()
                .map(|&(va, data, len)| Ok::<_, anyhow::Error>((va, data, len))),
        )
        .expect("the CPU arena packs the round")
    }

    /// Apply the writes the way the pageable path does, then the merged copies
    /// the way `enqueue_wave_frame` would, and report whether the arena ran.
    fn stage_round(
        wave: &mut WaveUpload,
        writes: &[(u64, Option<&[u8]>, usize)],
        reference: &mut DeviceImage,
        arena_image: &mut DeviceImage,
    ) -> bool {
        for &(va, data, len) in writes {
            match data {
                Some(bytes) => apply(reference, va, bytes),
                None => apply_zero(reference, va, len),
            }
        }
        let packed = pack(wave, writes);
        if packed {
            let arena = wave.arena.as_ref().expect("the pack allocated an arena");
            for &(va, offset, len) in &wave.copies {
                apply(arena_image, va, arena.get(offset, len));
            }
        }
        packed
    }

    /// The arena batch must put exactly the pageable bytes on the device:
    /// contiguous writes merge, a gap and a later overlap stay separate, and a
    /// later zero write cannot inherit the previous round's arena contents.
    #[test]
    fn the_wave_arena_stages_the_pageable_bytes() {
        if !arena_available() {
            return;
        }
        let mut wave = WaveUpload::default();
        let mut reference = DeviceImage::new();
        let mut arena_image = DeviceImage::new();

        // Round one: two contiguous writes (merge), a gap (no merge), a later
        // overlapping write (lands last), and a zero-length write (no copy).
        let first = b"ABCDEFGH".to_vec();
        let second = b"1234".to_vec();
        let gap = b"gap!".to_vec();
        let overlap = b"WXYZ".to_vec();
        let round_one: Vec<(u64, Option<&[u8]>, usize)> = vec![
            (0x1000, Some(&first), first.len()),
            (0x1008, Some(&second), second.len()),
            (0x2000, Some(&gap), gap.len()),
            (0x1004, Some(&overlap), overlap.len()),
            (0x3000, None, 0),
        ];
        assert!(stage_round(
            &mut wave,
            &round_one,
            &mut reference,
            &mut arena_image
        ));
        assert_eq!(
            wave.copies,
            vec![(0x1000, 0, 12), (0x2000, 12, 4), (0x1004, 16, 4)],
            "contiguous writes merge; the gap and the later overlap stay separate"
        );
        assert!(
            wave.copies.len() < round_one.len(),
            "merging must issue fewer copies than the frame has writes"
        );
        assert_eq!(
            arena_image, reference,
            "the arena batch stages the pageable bytes"
        );

        // Round two: a zero write over round one's non-zero bytes (stale arena
        // catches a missing reset), its contiguous neighbour (merges), and a
        // write larger than the initial capacity (the arena must grow).
        let large: Vec<u8> = (0..(WaveUpload::CAPACITY + (64 << 10)))
            .map(|index| index as u8)
            .collect();
        assert!(large.len() > WaveUpload::CAPACITY);
        let after = b"5555".to_vec();
        let round_two: Vec<(u64, Option<&[u8]>, usize)> = vec![
            (0x1000, None, first.len()),
            (0x1008, Some(&after), after.len()),
            (0x4000, Some(&large), large.len()),
        ];
        assert!(stage_round(
            &mut wave,
            &round_two,
            &mut reference,
            &mut arena_image
        ));
        assert_eq!(
            wave.copies,
            vec![(0x1000, 0, 12), (0x4000, 12, large.len())],
            "the zero write merges with its contiguous neighbour; the large write grows the arena"
        );
        assert_eq!(arena_image.get(&0x1000), Some(&0));
        assert_eq!(arena_image.get(&0x1007), Some(&0));
        assert_eq!(
            arena_image, reference,
            "a zero write over an address the previous round staged proves the arena reset"
        );
    }

    /// A round whose copies were enqueued but whose sync did not run must not
    /// reset the arena under them: the next round takes the pageable path until
    /// a successful sync clears the flag.
    #[test]
    fn an_unsynced_arena_is_not_reused() {
        if !arena_available() {
            return;
        }
        let mut wave = WaveUpload::default();
        let data = b"first round".to_vec();
        let round: Vec<(u64, Option<&[u8]>, usize)> = vec![(0x8000, Some(&data), data.len())];
        assert!(pack(&mut wave, &round), "the first round packs");
        // `enqueue_wave_frame` sets this before its first copy; the CPU test
        // cannot issue the copy, so it applies the same transition.
        wave.unsynced = true;
        assert!(
            !pack(&mut wave, &round),
            "an unproven round must take the pageable path"
        );
        wave.synced();
        assert!(
            pack(&mut wave, &round),
            "a successful sync proves the arena reusable"
        );
    }

    /// `pack_launch` packs only the requested launch's writes, preserves an
    /// optional trailing state-word override in frame order, and leaves other
    /// launches untouched.
    #[test]
    fn pack_launch_filters_by_launch_and_appends_extra_override() {
        if !arena_available() {
            return;
        }
        use ember_core::frame::FrameWrite;
        let write = |launch, buffer: &str, addr, data: Option<&[u8]>, len| FrameWrite {
            launch,
            buffer: buffer.into(),
            offset: 0,
            alloc: None,
            data: data.map(<[u8]>::to_vec),
            len,
            addr,
            synchronous: false,
            stream: None,
        };
        let frame = Frame {
            launches: 3,
            writes: vec![
                write(0, "other", 0x1000, Some(b"AAAA"), 4),
                write(1, "tok", 0x2000, Some(b"BBBB"), 4),
                write(1, "zero", 0x2004, None, 4),
                write(2, "later", 0x3000, Some(b"CCCC"), 4),
            ],
            host: Vec::new(),
            launch_streams: Vec::new(),
            unresolved: Vec::new(),
        };
        let mut wave = WaveUpload::default();
        let override_bytes = 1i32.to_le_bytes();
        assert!(wave
            .pack_launch_with(&frame, 1, Some((0x2004, &override_bytes)), |w| Ok(w.addr))
            .expect("pack launch 1"));
        // Launch 1 writes 0x2000..0x2008 (merged) and then overrides 0x2004..0x2008.
        assert_eq!(wave.copies, vec![(0x2000, 0, 8), (0x2004, 8, 4)]);
        let mut image = DeviceImage::new();
        let arena = wave.arena.as_ref().expect("arena");
        for &(va, offset, len) in &wave.copies {
            apply(&mut image, va, arena.get(offset, len));
        }
        assert!(!image.contains_key(&0x1000), "launch 0 must not be packed");
        assert!(!image.contains_key(&0x3000), "launch 2 must not be packed");
        assert_eq!(image.get(&0x2000), Some(&b'B'));
        assert_eq!(image.get(&0x2004), Some(&override_bytes[0]));
        assert_eq!(image.get(&0x2007), Some(&override_bytes[3]));
    }

    fn make_frame_write(
        buffer: &str,
        addr: u64,
        data: Option<Vec<u8>>,
        len: usize,
    ) -> ember_core::frame::FrameWrite {
        ember_core::frame::FrameWrite {
            launch: 0,
            buffer: buffer.into(),
            offset: 0,
            alloc: None,
            data,
            len,
            addr,
            synchronous: false,
            stream: None,
        }
    }

    fn frame_from(writes: Vec<ember_core::frame::FrameWrite>) -> Frame {
        Frame {
            launches: 1,
            writes,
            host: Vec::new(),
            launch_streams: Vec::new(),
            unresolved: Vec::new(),
        }
    }

    fn apply_reference(image: &mut DeviceImage, frame: &Frame) {
        for w in frame.writes.iter().filter(|w| w.launch == 0) {
            match w.data.as_deref() {
                Some(bytes) => apply(image, w.addr, bytes),
                None => apply_zero(image, w.addr, w.len),
            }
        }
    }

    fn apply_wave_copies(image: &mut DeviceImage, wave: &WaveUpload) -> usize {
        if wave.copies.is_empty() {
            return 0;
        }
        let arena = wave.arena.as_ref().expect("packed wave has arena");
        let mut total = 0usize;
        for &(va, offset, len) in &wave.copies {
            apply(image, va, arena.get(offset, len));
            total += len;
        }
        total
    }

    #[test]
    fn wave_resident_elides_steady_c16_and_subrange_diffs_page_tables() {
        if !arena_available() {
            return;
        }
        const LANES: usize = 16;
        const MASK_BYTES: usize = 4040 * 4;
        const PAGE_ROW_STRIDE: u64 = 1024 * 4;
        let build_c16 = |seq: i64, frame_idx: i32, lane5_extra_page: Option<i32>| {
            let mut writes = Vec::new();
            for slot in 0..LANES {
                writes.push(make_frame_write(
                    "sampling_grammar_mask",
                    0x10_0000 + (slot as u64) * (MASK_BYTES as u64),
                    Some(vec![0xFFu8; MASK_BYTES]),
                    MASK_BYTES,
                ));
                let mut pages = Vec::with_capacity(129 * 4);
                for p in 0..128i32 {
                    pages.extend_from_slice(&(slot as i32 * 256 + p).to_le_bytes());
                }
                if slot == 5 {
                    if let Some(extra) = lane5_extra_page {
                        pages.extend_from_slice(&extra.to_le_bytes());
                    }
                }
                let len = pages.len();
                writes.push(make_frame_write(
                    "page_tables",
                    0x200_0000 + (slot as u64) * PAGE_ROW_STRIDE,
                    Some(pages),
                    len,
                ));
            }
            writes.push(make_frame_write(
                "submission_sequence",
                0x900_0000,
                Some(seq.to_le_bytes().to_vec()),
                8,
            ));
            writes.push(make_frame_write(
                "frame_index",
                0x900_0100,
                Some(frame_idx.to_le_bytes().to_vec()),
                4,
            ));
            frame_from(writes)
        };

        let mut resident = WaveResident::new(true);
        let mut wave = WaveUpload::default();
        let mut ref_vram = DeviceImage::new();
        let mut got_vram = DeviceImage::new();

        // Round 1: full cold upload.
        let f1 = build_c16(1, 0, None);
        apply_reference(&mut ref_vram, &f1);
        assert!(wave
            .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
            .unwrap());
        let r1_bytes = apply_wave_copies(&mut got_vram, &wave);
        assert!(r1_bytes > 260_000);
        assert_eq!(got_vram, ref_vram);
        let pending = std::mem::take(&mut wave.pending_resident);
        resident.set_in_flight(pending);
        resident.commit_synced();

        // Round 2: steady decode — only submission_sequence (8 B) + frame_index (4 B).
        let f2 = build_c16(2, 1, None);
        apply_reference(&mut ref_vram, &f2);
        assert!(wave
            .pack_frame_resident_with(&f2, &resident, false, |w| Ok(w.addr))
            .unwrap());
        let r2_bytes = apply_wave_copies(&mut got_vram, &wave);
        assert_eq!(wave.copies.len(), 2);
        assert_eq!(r2_bytes, 12);
        assert_eq!(got_vram, ref_vram);
        let pending = std::mem::take(&mut wave.pending_resident);
        resident.set_in_flight(pending);
        resident.commit_synced();

        // Round 3: lane 5 appends 1 KV page — uploads ONLY the 4-byte new page
        // ID at va + 512 plus the 12-byte sequence/frame pair (16 B total).
        let f3 = build_c16(3, 2, Some(7777));
        apply_reference(&mut ref_vram, &f3);
        assert!(wave
            .pack_frame_resident_with(&f3, &resident, false, |w| Ok(w.addr))
            .unwrap());
        let r3_bytes = apply_wave_copies(&mut got_vram, &wave);
        assert_eq!(wave.copies.len(), 3);
        assert_eq!(r3_bytes, 16);
        assert_eq!(wave.copies[0].0, 0x200_0000 + 5 * PAGE_ROW_STRIDE + 128 * 4);
        assert_eq!(wave.copies[0].2, 4);
        assert_eq!(got_vram, ref_vram);
    }

    /// The `[ batch ] spec round` staging counts: a cold pack uploads every
    /// write (adjacent destinations merged into one copy), and the same
    /// control bytes against the resident shadow are skipped, not re-staged.
    #[test]
    fn wave_upload_counts_merges_and_resident_skips() {
        if !arena_available() {
            return;
        }
        let build = |seq: i64| {
            frame_from(vec![
                make_frame_write("sampling_grammar_mask", 0x1000, Some(vec![0xFF; 16]), 16),
                // Contiguous with the mask: one merged copy.
                make_frame_write("page_tables", 0x1010, Some((1u8..=8).collect()), 8),
                make_frame_write("copy_token_count", 0x3000, None, 4),
                make_frame_write(
                    "submission_sequence",
                    0x4000,
                    Some(seq.to_le_bytes().to_vec()),
                    8,
                ),
            ])
        };
        let mut resident = WaveResident::new(true);
        let mut wave = WaveUpload::default();
        let mut ref_vram = DeviceImage::new();
        let mut got_vram = DeviceImage::new();

        let first = build(1);
        apply_reference(&mut ref_vram, &first);
        assert!(wave
            .pack_frame_resident_with(&first, &resident, false, |w| Ok(w.addr))
            .unwrap());
        let first_bytes = apply_wave_copies(&mut got_vram, &wave);
        assert_eq!(got_vram, ref_vram);
        assert_eq!(
            wave.counts(),
            UploadCounts {
                uploads: 3,
                skipped: 0,
                staged_bytes: 16 + 8 + 4 + 8,
            },
            "a cold pack uploads every write; the adjacent mask and page row merge"
        );
        assert_eq!(wave.counts().staged_bytes, first_bytes);
        assert!(wave.counts().uploads < first.writes.len());
        let pending = std::mem::take(&mut wave.pending_resident);
        resident.set_in_flight(pending);
        resident.commit_synced();

        let second = build(2);
        apply_reference(&mut ref_vram, &second);
        assert!(wave
            .pack_frame_resident_with(&second, &resident, false, |w| Ok(w.addr))
            .unwrap());
        let second_bytes = apply_wave_copies(&mut got_vram, &wave);
        assert_eq!(got_vram, ref_vram);
        assert_eq!(
            wave.counts(),
            UploadCounts {
                uploads: 1,
                skipped: 3,
                staged_bytes: 8,
            },
            "resident mask, page row and zero fill are skipped; only the sequence uploads"
        );
        assert_eq!(wave.counts().staged_bytes, second_bytes);
        assert!(second_bytes < first_bytes);
    }

    #[test]
    fn wave_resident_window_prepack_handles_aba_flip_and_epoch_invalidation() {
        if !arena_available() {
            return;
        }
        let make_limits = |seq: i64, limits: [i32; 2]| {
            let mut bytes = Vec::with_capacity(8);
            for v in limits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            frame_from(vec![
                make_frame_write("speculative_prefix_limits", 0x5000, Some(bytes), 8),
                make_frame_write(
                    "submission_sequence",
                    0x6000,
                    Some(seq.to_le_bytes().to_vec()),
                    8,
                ),
            ])
        };

        let mut resident = WaveResident::new(true);
        let mut active = WaveUpload::default();
        let mut window = WaveUpload::default();
        let mut ref_vram = DeviceImage::new();
        let mut got_vram = DeviceImage::new();

        // Round k-1 commits [8, 8].
        let f1 = make_limits(1, [8, 8]);
        apply_reference(&mut ref_vram, &f1);
        assert!(active
            .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
            .unwrap());
        apply_wave_copies(&mut got_vram, &active);
        let ops = std::mem::take(&mut active.pending_resident);
        resident.set_in_flight(ops);
        resident.commit_synced();
        assert_eq!(got_vram, ref_vram);

        // Round k enqueues [4, 8] (in flight, NOT yet synced).
        let f2 = make_limits(2, [4, 8]);
        apply_reference(&mut ref_vram, &f2);
        assert!(active
            .pack_frame_resident_with(&f2, &resident, false, |w| Ok(w.addr))
            .unwrap());
        apply_wave_copies(&mut got_vram, &active);
        let ops = std::mem::take(&mut active.pending_resident);
        resident.set_in_flight(ops);

        // During round k's device window, pre-pack round k+1 with [8, 8]
        // (`include_in_flight = true`). Without the in-flight overlay this
        // A->B->A flip would wrongly elide [8, 8] against committed [8, 8].
        let epoch_at_pack = resident.epoch();
        let f3 = make_limits(3, [8, 8]);
        assert!(window
            .pack_frame_resident_with(&f3, &resident, true, |w| Ok(w.addr))
            .unwrap());
        assert!(
            window.copies.iter().any(|&(va, _, _)| va == 0x5000),
            "A->B->A flip must upload the changed limit byte"
        );

        // Round k finishes sync; round k+1 adopts `window` and executes.
        resident.commit_synced();
        assert_eq!(resident.epoch(), epoch_at_pack);
        apply_reference(&mut ref_vram, &f3);
        apply_wave_copies(&mut got_vram, &window);
        let ops = std::mem::take(&mut window.pending_resident);
        resident.set_in_flight(ops);
        resident.commit_synced();
        assert_eq!(got_vram, ref_vram);

        // Intervening invalidation bumps the epoch and clears resident memory.
        resident.invalidate();
        assert_ne!(resident.epoch(), epoch_at_pack);
        assert!(active
            .pack_frame_resident_with(&f3, &resident, false, |w| Ok(w.addr))
            .unwrap());
        assert!(
            active
                .copies
                .iter()
                .any(|&(va, _, len)| va == 0x5000 && len == 8),
            "after invalidation, full write must be re-uploaded"
        );
    }

    #[test]
    fn wave_resident_200_round_randomized_shadow_vram_fuzz() {
        if !arena_available() {
            return;
        }
        let mut seed = 0x5EED_CAFE_BABEu64;
        let mut next = || -> u64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed >> 16
        };

        let mut resident = WaveResident::new(true);
        let mut active = WaveUpload::default();
        let mut window = WaveUpload::default();
        let mut ref_vram = DeviceImage::new();
        let mut got_vram = DeviceImage::new();

        let mut slot_pages: [Vec<i32>; 4] =
            [vec![1, 2, 3], vec![10, 11], vec![20, 21, 22, 23], vec![30]];
        let mut build_round = |seq: i64, rng: &mut dyn FnMut() -> u64| -> Frame {
            let mut writes = Vec::new();
            for (slot, pages) in slot_pages.iter_mut().enumerate() {
                match rng() % 5 {
                    0 if pages.len() < 16 => pages.push((seq as i32) * 10 + slot as i32),
                    1 => {
                        let new_len = ((rng() % 5) + 1) as usize;
                        pages.clear();
                        for p in 0..new_len {
                            pages.push((rng() % 500) as i32 + p as i32);
                        }
                    }
                    _ => {}
                }
                let mut page_bytes = Vec::with_capacity(pages.len() * 4);
                for &p in pages.iter() {
                    page_bytes.extend_from_slice(&p.to_le_bytes());
                }
                let plen = page_bytes.len();
                writes.push(make_frame_write(
                    "page_tables",
                    0x10_0000 + (slot as u64) * 256,
                    Some(page_bytes),
                    plen,
                ));
                let mask_va = 0x20_0000 + (slot as u64) * 64;
                if rng().is_multiple_of(6) {
                    let mut m = vec![0xFFu8; 64];
                    m[(rng() % 64) as usize] = (rng() & 0xFF) as u8;
                    writes.push(make_frame_write(
                        "sampling_grammar_mask",
                        mask_va,
                        Some(m),
                        64,
                    ));
                } else {
                    writes.push(make_frame_write(
                        "sampling_grammar_mask",
                        mask_va,
                        Some(vec![0xFFu8; 64]),
                        64,
                    ));
                }
            }
            // Zero-fill write with varying length.
            let zlen = (((rng() % 4) + 1) * 8) as usize;
            writes.push(make_frame_write("copy_token_count", 0x30_0000, None, zlen));
            // Occasional same-round overlapping write.
            if rng().is_multiple_of(7) {
                let patch = ((rng() & 0xFFFF) as u16).to_le_bytes().to_vec();
                writes.push(make_frame_write("page_tables", 0x10_0002, Some(patch), 2));
            }
            // Occasional non-whitelisted overlapping write.
            if rng().is_multiple_of(11) {
                let patch = ((rng() & 0xFFFF) as u16).to_le_bytes().to_vec();
                writes.push(make_frame_write(
                    "custom_non_resident",
                    0x20_0004,
                    Some(patch),
                    2,
                ));
            }
            writes.push(make_frame_write(
                "submission_sequence",
                0x90_0000,
                Some(seq.to_le_bytes().to_vec()),
                8,
            ));
            writes.push(make_frame_write(
                "frame_index",
                0x90_0010,
                Some(((seq % 8) as i32).to_le_bytes().to_vec()),
                4,
            ));
            frame_from(writes)
        };

        let mut prepacked: Option<(Frame, u64)> = None;
        for round in 1..=500i64 {
            let use_prepack = prepacked.take();
            let frame = match use_prepack {
                Some((f, ep)) if ep == resident.epoch() => {
                    std::mem::swap(&mut active, &mut window);
                    f
                }
                _ => {
                    let f = build_round(round, &mut next);
                    assert!(active
                        .pack_frame_resident_with(&f, &resident, false, |w| Ok(w.addr))
                        .unwrap());
                    f
                }
            };
            apply_reference(&mut ref_vram, &frame);
            apply_wave_copies(&mut got_vram, &active);
            assert_eq!(got_vram, ref_vram, "VRAM mismatch at round {round}");

            let ops = std::mem::take(&mut active.pending_resident);
            resident.set_in_flight(ops);

            // Half the rounds pre-pack round+1 during round's device window.
            if next().is_multiple_of(2) {
                let next_frame = build_round(round + 1, &mut next);
                let ep = resident.epoch();
                assert!(window
                    .pack_frame_resident_with(&next_frame, &resident, true, |w| Ok(w.addr))
                    .unwrap());
                prepacked = Some((next_frame, ep));
            }

            // Simulate occasional sync failure / intervening non-wave write.
            if next().is_multiple_of(13) {
                resident.invalidate();
            } else {
                resident.commit_synced();
                if next().is_multiple_of(17) {
                    resident.invalidate();
                }
            }
        }
    }

    /// On ABI-6 packed speculative graphs, `PreparedCausalPrefixAllocation`
    /// writes the admitted lengths directly into device `query_lengths`. A
    /// width-one -> packed -> width-one transition without an intervening
    /// prefill must therefore never elide `query_lengths`.
    #[test]
    fn wave_resident_never_elides_query_lengths_across_packed_device_mutation() {
        assert!(
            !is_resident_eligible("query_lengths"),
            "query_lengths is device-written on packed speculative graphs"
        );
        if !arena_available() {
            return;
        }
        const QUERY_LEN_VA: u64 = 0x7000;
        const PREFIX_LIMIT_VA: u64 = 0x7100;
        const SEQ_VA: u64 = 0x7200;

        let width_one = |seq: i64, qlen: i32| {
            frame_from(vec![
                make_frame_write(
                    "query_lengths",
                    QUERY_LEN_VA,
                    Some(qlen.to_le_bytes().to_vec()),
                    4,
                ),
                make_frame_write(
                    "submission_sequence",
                    SEQ_VA,
                    Some(seq.to_le_bytes().to_vec()),
                    8,
                ),
            ])
        };
        let packed = |seq: i64, limit: i32| {
            frame_from(vec![
                make_frame_write(
                    "speculative_prefix_limits",
                    PREFIX_LIMIT_VA,
                    Some(limit.to_le_bytes().to_vec()),
                    4,
                ),
                make_frame_write(
                    "submission_sequence",
                    SEQ_VA,
                    Some(seq.to_le_bytes().to_vec()),
                    8,
                ),
            ])
        };

        let mut resident = WaveResident::new(true);
        let mut wave = WaveUpload::default();
        let mut ref_vram = DeviceImage::new();
        let mut got_vram = DeviceImage::new();

        // Round 1: width-one stages query_lengths = [1].
        let r1 = width_one(1, 1);
        apply_reference(&mut ref_vram, &r1);
        assert!(wave
            .pack_frame_resident_with(&r1, &resident, false, |w| Ok(w.addr))
            .unwrap());
        apply_wave_copies(&mut got_vram, &wave);
        assert_eq!(got_vram, ref_vram);
        let ops = std::mem::take(&mut wave.pending_resident);
        resident.set_in_flight(ops);
        resident.commit_synced();

        // Round 2: packed stages speculative_prefix_limits = [4] and the GPU
        // kernel overwrites device query_lengths in place with admitted = [4].
        let r2 = packed(2, 4);
        apply_reference(&mut ref_vram, &r2);
        assert!(wave
            .pack_frame_resident_with(&r2, &resident, false, |w| Ok(w.addr))
            .unwrap());
        apply_wave_copies(&mut got_vram, &wave);
        // Simulate GPU PreparedCausalPrefixAllocation writing query_lengths = 4.
        let device_admitted = 4i32.to_le_bytes();
        apply(&mut ref_vram, QUERY_LEN_VA, &device_admitted);
        apply(&mut got_vram, QUERY_LEN_VA, &device_admitted);
        assert_eq!(got_vram, ref_vram);
        let ops = std::mem::take(&mut wave.pending_resident);
        resident.set_in_flight(ops);
        resident.commit_synced();

        // Round 3: width-one again with query_lengths = [1]. Must upload
        // query_lengths verbatim so VRAM does not keep the packed graph's 4.
        let r3 = width_one(3, 1);
        apply_reference(&mut ref_vram, &r3);
        assert!(wave
            .pack_frame_resident_with(&r3, &resident, false, |w| Ok(w.addr))
            .unwrap());
        assert!(
            wave.copies
                .iter()
                .any(|&(va, _, len)| va == QUERY_LEN_VA && len == 4),
            "query_lengths must be uploaded verbatim on width-1 after packed"
        );
        apply_wave_copies(&mut got_vram, &wave);
        assert_eq!(got_vram, ref_vram);
        let final_qlen = [
            got_vram[&QUERY_LEN_VA],
            got_vram[&(QUERY_LEN_VA + 1)],
            got_vram[&(QUERY_LEN_VA + 2)],
            got_vram[&(QUERY_LEN_VA + 3)],
        ];
        assert_eq!(i32::from_le_bytes(final_qlen), 1);
    }

    /// When the arena is unsynced or its lazy lock already failed,
    /// `pack_frame_resident_with` must bail before resolving any VA or
    /// scanning frame writes.
    #[test]
    fn pack_frame_resident_bails_before_resolve_when_unsynced_or_lock_failed() {
        let resident = WaveResident::new(true);
        let frame = frame_from(vec![
            make_frame_write("sampling_grammar_mask", 0x1000, Some(vec![0xFF; 64]), 64),
            make_frame_write(
                "submission_sequence",
                0x2000,
                Some(1i64.to_le_bytes().to_vec()),
                8,
            ),
        ]);

        let mut unsynced = WaveUpload::default();
        unsynced.unsynced = true;
        let mut calls = 0usize;
        let packed = unsynced
            .pack_frame_resident_with(&frame, &resident, false, |w| {
                calls += 1;
                Ok(w.addr)
            })
            .unwrap();
        assert!(!packed);
        assert_eq!(calls, 0, "unsynced arena must bail before resolving VAs");

        let mut lock_failed = WaveUpload::default();
        lock_failed.lock_failed = true;
        let packed = lock_failed
            .pack_frame_resident_with(&frame, &resident, false, |w| {
                calls += 1;
                Ok(w.addr)
            })
            .unwrap();
        assert!(!packed);
        assert_eq!(calls, 0, "failed lock must bail before resolving VAs");
    }

    #[test]
    fn btree_resident_overlap_and_clear_match_committed_and_in_flight_invariants() {
        let mut resident = WaveResident::new(true);
        // Commit two disjoint spans: [0x1000, 0x1040) and [0x1080, 0x10c0).
        resident.set_in_flight(vec![
            PendingResidentOp::Set(0x1000, ResidentValue::AllOnes(64)),
            PendingResidentOp::Set(0x1080, ResidentValue::AllZeros(64)),
        ]);
        resident.commit_synced();
        assert!(!resident.has_other_va_overlap(0x1040, 64, false));
        assert!(resident.has_other_va_overlap(0x1030, 32, false));
        assert!(resident.has_other_va_overlap(0x1000, 140, false));

        // Shrink [0x1000, 0x1040) to 16 bytes in-flight, then ClearOverlap at 0x1020..0x1090:
        // must tombstone both 0x1000 (hits committed tail) and 0x1080 in-flight, while
        // commit_synced applies ops sequentially (keeping shrunk 0x1000 and removing 0x1080).
        resident.set_in_flight(vec![
            PendingResidentOp::Set(0x1000, ResidentValue::AllOnes(16)),
            PendingResidentOp::ClearOverlap(0x1020, 0x70),
        ]);
        assert!(resident.effective(0x1000, true).is_none());
        assert!(resident.effective(0x1080, true).is_none());
        assert!(!resident.has_other_va_overlap(0x1000, 128, true));

        resident.commit_synced();
        assert_eq!(
            resident.effective(0x1000, false),
            Some(&ResidentValue::AllOnes(16))
        );
        assert!(resident.effective(0x1080, false).is_none());
        assert!(!resident.has_other_va_overlap(0x1010, 128, false));
        assert!(resident.has_other_va_overlap(0x1008, 16, false));
    }

    #[test]
    fn in_flight_page_append_allows_shorter_equal_or_changed_page_prefix() {
        let base = [1, 0, 0, 0, 2, 0, 0, 0];
        let tail = [3, 0, 0, 0];
        assert_eq!(diff_subrange_appended(&base, &tail, &base[..4]), None);
        assert_eq!(
            diff_subrange_appended(&base, &tail, &[7, 0, 0, 0]),
            Some((0, 1))
        );
    }

    #[test]
    fn wide_diff_subrange_matches_byte_oracle_across_alignments() {
        fn oracle_diff(prev: &ResidentValue, new: &[u8]) -> Option<(usize, usize)> {
            if new.is_empty() {
                return None;
            }
            let prev_bytes: Vec<u8> = match prev {
                ResidentValue::AllOnes(n) => vec![0xFF; *n],
                ResidentValue::AllZeros(n) => vec![0x00; *n],
                ResidentValue::LiveStateRow {
                    state_slot,
                    live_cols,
                    len,
                } => {
                    let mut out = vec![0u8; *len as usize];
                    fill_live_state_row_bytes(&mut out, *state_slot, *live_cols as usize);
                    out
                }
                ResidentValue::PaddedOnes { prefix, total_len } => {
                    let mut out = vec![0xFFu8; *total_len];
                    let n = prefix.len().min(*total_len);
                    out[..n].copy_from_slice(&prefix[..n]);
                    out
                }
                ResidentValue::Bytes(v) => v.clone(),
            };
            let common = prev_bytes.len().min(new.len());
            let first = prev_bytes[..common]
                .iter()
                .zip(&new[..common])
                .position(|(a, b)| a != b);
            match first {
                None => (new.len() > prev_bytes.len()).then_some((prev_bytes.len(), new.len())),
                Some(lo) => {
                    let hi = if new.len() > prev_bytes.len() {
                        new.len()
                    } else {
                        prev_bytes[..common]
                            .iter()
                            .zip(&new[..common])
                            .rposition(|(a, b)| a != b)
                            .unwrap()
                            + 1
                    };
                    Some((lo, hi))
                }
            }
        }

        // Sweep every length 0..=97 (covering 0..32, 32..64, 64..97 + 8-byte tails)
        // with diffs at every single byte position for AllOnes, AllZeros, and Bytes.
        for len in 0..=97usize {
            let ones = vec![0xFFu8; len];
            let zeros = vec![0x00u8; len];
            let pattern: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
            let rv_ones = ResidentValue::from_slice(&ones);
            let rv_zeros = ResidentValue::from_slice(&zeros);
            let rv_bytes = ResidentValue::from_slice(&pattern);

            assert_eq!(rv_ones.diff_subrange(&ones), oracle_diff(&rv_ones, &ones));
            assert_eq!(
                rv_zeros.diff_subrange(&zeros),
                oracle_diff(&rv_zeros, &zeros)
            );
            assert_eq!(
                rv_bytes.diff_subrange(&pattern),
                oracle_diff(&rv_bytes, &pattern)
            );

            for pos in [
                0,
                1,
                7,
                8,
                15,
                31,
                32,
                33,
                63,
                64,
                65,
                len.saturating_sub(1),
            ] {
                if pos >= len {
                    continue;
                }
                let mut m_ones = ones.clone();
                m_ones[pos] ^= 0x01;
                assert_eq!(
                    rv_ones.diff_subrange(&m_ones),
                    oracle_diff(&rv_ones, &m_ones),
                    "AllOnes len={len} pos={pos}"
                );

                let mut m_zeros = zeros.clone();
                m_zeros[pos] ^= 0x80;
                assert_eq!(
                    rv_zeros.diff_subrange(&m_zeros),
                    oracle_diff(&rv_zeros, &m_zeros),
                    "AllZeros len={len} pos={pos}"
                );

                let mut m_pat = pattern.clone();
                m_pat[pos] ^= 0x42;
                assert_eq!(
                    rv_bytes.diff_subrange(&m_pat),
                    oracle_diff(&rv_bytes, &m_pat),
                    "Bytes len={len} pos={pos}"
                );
            }

            // Length-growth and shrink cases.
            let mut longer = pattern.clone();
            longer.extend_from_slice(&[0xAB, 0xCD, 0xEF]);
            assert_eq!(
                rv_bytes.diff_subrange(&longer),
                oracle_diff(&rv_bytes, &longer)
            );
            if len > 3 {
                let mut shorter = ones[..len - 3].to_vec();
                shorter[0] = 0x10;
                assert_eq!(
                    rv_ones.diff_subrange(&shorter),
                    oracle_diff(&rv_ones, &shorter)
                );
            }
        }
    }

    #[test]
    fn wave_resident_in_place_patch_matches_full_copy_and_uniform_transitions() {
        use ember_core::frame::{Frame, FrameWrite};

        // Exhaustive parity of `diff_subrange_patched` against a materialized patched Vec.
        let base: Vec<u8> = (0..128u8)
            .map(|i| i.wrapping_mul(7).wrapping_add(3))
            .collect();
        for &(patch_off, patch_len) in &[(0, 4), (17, 9), (64, 32), (120, 8)] {
            let patch: Vec<u8> = (0..patch_len as u8)
                .map(|i| i.wrapping_mul(13).wrapping_add(0x5A))
                .collect();
            let mut materialized = base.clone();
            materialized[patch_off..patch_off + patch_len].copy_from_slice(&patch);
            let oracle = ResidentValue::Bytes(materialized.clone());

            // Identical, single-byte flip before/inside/after patch, grow, shrink.
            assert_eq!(
                diff_subrange_patched(&base, patch_off, &patch, &materialized),
                oracle.diff_subrange(&materialized)
            );
            for pos in [0, 3, patch_off, patch_off + patch_len / 2, 100, 127] {
                let mut mutated = materialized.clone();
                mutated[pos] ^= 0xFF;
                assert_eq!(
                    diff_subrange_patched(&base, patch_off, &patch, &mutated),
                    oracle.diff_subrange(&mutated),
                    "patch_off={patch_off} patch_len={patch_len} pos={pos}"
                );
            }
            let mut longer = materialized.clone();
            longer.extend_from_slice(&[1, 2, 3, 4]);
            assert_eq!(
                diff_subrange_patched(&base, patch_off, &patch, &longer),
                oracle.diff_subrange(&longer)
            );
            let shorter = materialized[..96].to_vec();
            assert_eq!(
                diff_subrange_patched(&base, patch_off, &patch, &shorter),
                oracle.diff_subrange(&shorter)
            );
        }

        // Verify localized Patch + in-flight window pre-pack + uniform upgrade to AllOnes/AllZeros.
        let make_frame = |buf: &str, va: u64, data: Vec<u8>| Frame {
            writes: vec![FrameWrite {
                launch: 0,
                buffer: buf.to_string(),
                offset: va,
                alloc: None,
                len: data.len(),
                data: Some(data),
                addr: va,
                synchronous: false,
                stream: None,
            }],
            host: Vec::new(),
            launch_streams: vec![None],
            launches: 1,
            unresolved: Vec::new(),
        };
        let mut upload = WaveUpload::default();
        let mut resident = WaveResident::new(true);

        // Round 1: seed non-uniform 256-byte grammar mask.
        let mut mask = vec![0xFFu8; 256];
        mask[100] = 0x55;
        assert!(upload
            .pack_frame_resident_with(
                &make_frame("sampling_grammar_mask", 0x10000, mask.clone()),
                &resident,
                false,
                |w| Ok(w.addr),
            )
            .unwrap());
        resident.set_in_flight_drain(&mut upload.pending_resident);
        resident.commit_synced();
        upload.synced();

        // Round 2: localized non-uniform 4-byte edit takes `Patch` path.
        mask[40..44].copy_from_slice(&[1, 2, 3, 4]);
        assert!(upload
            .pack_frame_resident_with(
                &make_frame("sampling_grammar_mask", 0x10000, mask.clone()),
                &resident,
                false,
                |w| Ok(w.addr),
            )
            .unwrap());
        assert!(matches!(
            upload.pending_resident.as_slice(),
            [PendingResidentOp::Patch {
                va: 0x10000,
                offset: 40,
                ..
            }]
        ));
        resident.set_in_flight_drain(&mut upload.pending_resident);
        // While round 2's Patch is in flight, pre-packing an identical frame must elide 100%.
        let mut window_upload = WaveUpload::default();
        assert!(window_upload
            .pack_frame_resident_with(
                &make_frame("sampling_grammar_mask", 0x10000, mask.clone()),
                &resident,
                true,
                |w| Ok(w.addr),
            )
            .unwrap());
        assert!(window_upload.copies.is_empty());
        resident.commit_synced();
        upload.synced();

        // Round 3: restoring mask back to all-0xFF must compact to `ResidentValue::AllOnes(256)`.
        let all_ones = vec![0xFFu8; 256];
        assert!(upload
            .pack_frame_resident_with(
                &make_frame("sampling_grammar_mask", 0x10000, all_ones),
                &resident,
                false,
                |w| Ok(w.addr),
            )
            .unwrap());
        resident.set_in_flight_drain(&mut upload.pending_resident);
        resident.commit_synced();
        upload.synced();
        assert_eq!(
            resident.effective(0x10000, false),
            Some(&ResidentValue::AllOnes(256))
        );
    }

    #[test]
    fn pack_writes_and_launch_coalesce_disjoint_va_and_preserve_overlap_order() {
        use ember_core::frame::FrameWrite;

        // 1. Out-of-VA-order disjoint writes across 3 contiguous device regions
        //    plus a trailing override contiguous with region A must collapse to
        //    3 coalesced copies while reproducing the exact byte image of
        //    uncoalesced frame-order staging.
        let mut writes = Vec::with_capacity(32);
        for i in 0..32usize {
            let slot = (i * 11 + 5) % 32;
            let (va, len, is_zero) = if slot < 16 {
                (0x1000_0000u64 + (slot as u64) * 64, 64usize, slot % 5 == 0)
            } else if slot < 24 {
                let j = slot - 16;
                (0x2000_0000u64 + (j as u64) * 128, 128usize, j == 3)
            } else {
                let j = slot - 24;
                (0x3000_0000u64 + (j as u64) * 256, 256usize, j == 6)
            };
            let data = if is_zero {
                None
            } else {
                Some(
                    (0..len)
                        .map(|b| ((slot * 17 + b) & 0xFF) as u8)
                        .collect::<Vec<_>>(),
                )
            };
            writes.push(FrameWrite {
                launch: 2,
                buffer: format!("buf_{slot}"),
                offset: 0,
                alloc: None,
                len,
                data,
                addr: va,
                synchronous: false,
                stream: None,
            });
        }
        // Include a zero-length write and an unrelated launch-0 write to verify
        // both are handled cleanly.
        writes.push(FrameWrite {
            launch: 2,
            buffer: "empty".to_string(),
            offset: 0,
            alloc: None,
            len: 0,
            data: Some(Vec::new()),
            addr: 0x5000_0000,
            synchronous: false,
            stream: None,
        });
        writes.push(FrameWrite {
            launch: 0,
            buffer: "other_launch".to_string(),
            offset: 0,
            alloc: None,
            len: 16,
            data: Some(vec![0xAA; 16]),
            addr: 0x6000_0000,
            synchronous: false,
            stream: None,
        });

        let extra: Option<(u64, &[u8])> = Some((0x1000_0000 + 16 * 64, &[1, 0, 0, 0]));
        let frame = Frame {
            writes,
            host: Vec::new(),
            launch_streams: vec![None; 3],
            launches: 3,
            unresolved: Vec::new(),
        };
        let launch_writes: Vec<&FrameWrite> =
            frame.writes.iter().filter(|w| w.launch == 2).collect();

        let mut expected = DeviceImage::new();
        for w in &launch_writes {
            match w.data.as_deref() {
                Some(bytes) => apply(&mut expected, w.addr, bytes),
                None => apply_zero(&mut expected, w.addr, w.len),
            }
        }
        if let Some((va, bytes)) = extra {
            apply(&mut expected, va, bytes);
        }

        let mut upload = WaveUpload::default();
        assert!(upload
            .pack_writes_with(&launch_writes, extra, |w| Ok(w.addr))
            .unwrap());
        assert_eq!(
            upload.copies.len(),
            3,
            "32 out-of-order writes + contiguous override across 3 regions must coalesce to 3 copies"
        );
        let mut got_writes = DeviceImage::new();
        {
            let arena = upload.arena.as_ref().unwrap();
            for &(va, off, len) in &upload.copies {
                apply(&mut got_writes, va, arena.get(off, len));
            }
        }
        assert_eq!(got_writes, expected);
        upload.synced();

        assert!(upload
            .pack_launch_with(&frame, 2, extra, |w| Ok(w.addr))
            .unwrap());
        assert_eq!(upload.copies.len(), 3);
        let mut got_launch = DeviceImage::new();
        {
            let arena = upload.arena.as_ref().unwrap();
            for &(va, off, len) in &upload.copies {
                apply(&mut got_launch, va, arena.get(off, len));
            }
        }
        assert_eq!(got_launch, expected);
        upload.synced();

        // 2. Overlapping out-of-VA-order writes (and a trailing override that
        //    overlaps an earlier write) must keep exact last-write-wins order.
        let overlap = [
            make_frame_write("b", 0x4000_0020, Some(vec![0x11; 32]), 32),
            make_frame_write("a", 0x4000_0000, Some(vec![0x22; 48]), 48),
            make_frame_write("c", 0x4000_0010, None, 24),
        ];
        let overlap_extra: Option<(u64, &[u8])> = Some((0x4000_0018, &[0xDE, 0xAD, 0xBE, 0xEF]));
        let overlap_refs: Vec<&FrameWrite> = overlap.iter().collect();
        let mut expected_ov = DeviceImage::new();
        for w in &overlap_refs {
            match w.data.as_deref() {
                Some(bytes) => apply(&mut expected_ov, w.addr, bytes),
                None => apply_zero(&mut expected_ov, w.addr, w.len),
            }
        }
        if let Some((va, bytes)) = overlap_extra {
            apply(&mut expected_ov, va, bytes);
        }
        assert!(upload
            .pack_writes_with(&overlap_refs, overlap_extra, |w| Ok(w.addr))
            .unwrap());
        let mut got_ov = DeviceImage::new();
        {
            let arena = upload.arena.as_ref().unwrap();
            for &(va, off, len) in &upload.copies {
                apply(&mut got_ov, va, arena.get(off, len));
            }
        }
        assert_eq!(got_ov, expected_ov);
        upload.synced();

        // 3. Unsynced / lock-failed guards bail before invoking `resolve`.
        let mut resolve_calls = 0usize;
        upload.unsynced = true;
        assert!(upload.is_unsynced());
        assert!(!upload
            .pack_writes_with(&launch_writes, None, |w| {
                resolve_calls += 1;
                Ok(w.addr)
            })
            .unwrap());
        assert_eq!(resolve_calls, 0);
        // Dropping an unsynced `WaveUpload` leaks its pinned arena safely (#563).
        drop(upload);

        let mut lock_failed = WaveUpload::default();
        lock_failed.lock_failed = true;
        assert!(!lock_failed
            .pack_writes_with(&launch_writes, None, |w| {
                resolve_calls += 1;
                Ok(w.addr)
            })
            .unwrap());
        assert_eq!(resolve_calls, 0);
    }

    #[test]
    fn pageable_upload_owner_owns_nonzero_payloads_across_drop_and_failures() {
        // 1. Nonzero payload (e.g. local `sampling_grammar_mask` Vec) + zero
        //    fill + trailing override are copied into `PageableUploadOwner` so
        //    no submitted slice borrows caller storage, and all bytes stay owned
        //    through either `mark_drained()` or an unproven drop (#563).
        let mut submitted_ptrs: Vec<(usize, usize, u64, Vec<u8>)> = Vec::new();
        let owner = {
            let grammar_mask = vec![0xA5u8; 4096];
            let mask_ptr = grammar_mask.as_ptr() as usize;
            let writes = [
                make_frame_write(
                    "sampling_grammar_mask",
                    0x2000_0000,
                    Some(grammar_mask),
                    4096,
                ),
                make_frame_write("zero_pad", 0x2000_1000, None, 128),
            ];
            let refs: Vec<&ember_core::frame::FrameWrite> = writes.iter().collect();
            let extra = Some((0x3000_0000u64, [1, 0, 0, 0]));
            // `writes` (and `grammar_mask`) drop right here while `owner` lives.
            enqueue_prefill_pageable_with(
                refs,
                extra,
                |w| Ok(w.addr),
                |va, data| {
                    // Must NEVER point at the caller's `grammar_mask` Vec!
                    assert_ne!(data.as_ptr() as usize, mask_ptr);
                    submitted_ptrs.push((data.as_ptr() as usize, data.len(), va, data.to_vec()));
                    Ok(())
                },
            )
            .unwrap()
        };
        assert!(owner.is_enqueued());
        // Adjacent 0x2000_0000 (4096 B) + 0x2000_1000 (128 B) coalesced into 1 copy,
        // plus separate 0x3000_0000 override = 2 copies.
        assert_eq!(submitted_ptrs.len(), 2);
        assert_eq!(submitted_ptrs[0].2, 0x2000_0000);
        assert_eq!(submitted_ptrs[0].1, 4096 + 128);
        assert!(submitted_ptrs[0].3[..4096].iter().all(|&b| b == 0xA5));
        assert!(submitted_ptrs[0].3[4096..].iter().all(|&b| b == 0));
        assert_eq!(submitted_ptrs[1].2, 0x3000_0000);
        assert_eq!(submitted_ptrs[1].3, vec![1, 0, 0, 0]);
        // Every submitted pointer lies inside `owner`'s owned buffer.
        let backing = owner.bytes.as_ref().unwrap();
        let base = backing.as_ptr() as usize;
        let end = base + backing.len();
        for &(ptr, len, _, _) in &submitted_ptrs {
            assert!(ptr >= base && ptr + len <= end);
        }

        // Simulate a failing tail drain: `mark_drained()` is NOT called, so
        // dropping `owner` leaves the backing leaked rather than freeing under DMA.
        drop(owner);

        // 2. Clean drain path: `mark_drained()` clears `is_enqueued` and releases
        //    the owned buffer normally.
        let w = [make_frame_write(
            "payload",
            0x4000_0000,
            Some(vec![0x5Au8; 64]),
            64,
        )];
        let mut drained =
            enqueue_prefill_pageable_with(w.iter(), None, |w| Ok(w.addr), |_, _| Ok(())).unwrap();
        assert!(drained.is_enqueued());
        assert!(drained.bytes.is_some());
        drained.mark_drained();
        assert!(!drained.is_enqueued());
        assert!(drained.bytes.is_none());

        // 3. Partial mid-loop copy failure returns the armed owner alongside
        //    the error so a successful recovery drain reclaims it cleanly, while
        //    a failed drain leaves it armed to leak safely via `Drop` (#563).
        let w2 = [
            make_frame_write("first_nonzero", 0x5000_0000, Some(vec![0x33u8; 512]), 512),
            make_frame_write("second_nonzero", 0x6000_0000, Some(vec![0x44u8; 512]), 512),
        ];
        let mut seen = 0usize;
        let (mut failed_owner, err) = enqueue_prefill_pageable_with(
            w2.iter(),
            None,
            |w| Ok(w.addr),
            |_, _| {
                seen += 1;
                if seen == 2 {
                    anyhow::bail!("injected second copy failure");
                }
                Ok(())
            },
        )
        .expect_err("second copy failure must return Err");
        assert!(err.to_string().contains("injected second copy failure"));
        assert_eq!(seen, 2);
        assert!(failed_owner.is_enqueued());
        assert!(failed_owner.bytes.is_some());
        // Recovery drain succeeds -> caller reclaims the allocation cleanly.
        failed_owner.mark_drained();
        assert!(!failed_owner.is_enqueued());
        assert!(failed_owner.bytes.is_none());

        // 4. `settle_pageable_prefill_with_drain` (`enqueue_prefill_frame`
        //    pageable fallback for `mtp.rs` and `reply_continue.rs`):
        //    (a) Successful enqueue + successful drain proves consumption before
        //        returning, so a subsequent caller `ensure_built`/launch error
        //        cannot drop any unproven host buffer.
        let mut drained_callbacks = 0usize;
        let ok_staged =
            enqueue_prefill_pageable_with(w.iter(), None, |w| Ok(w.addr), |_, _| Ok(()));
        settle_pageable_prefill_with_drain(ok_staged, || Ok(()), || drained_callbacks += 1)
            .unwrap();
        assert_eq!(drained_callbacks, 1);

        //    (b) Successful enqueue + failing drain does not invoke `on_drained`
        //        and leaks the armed owner safely on drop.
        let ok_staged =
            enqueue_prefill_pageable_with(w.iter(), None, |w| Ok(w.addr), |_, _| Ok(()));
        let drain_err = settle_pageable_prefill_with_drain(
            ok_staged,
            || anyhow::bail!("injected pageable drain failure"),
            || drained_callbacks += 1,
        )
        .unwrap_err();
        assert!(drain_err
            .to_string()
            .contains("injected pageable drain failure"));
        assert_eq!(drained_callbacks, 1);

        //    (c) Partial enqueue error + successful recovery drain reclaims the
        //        owner (`on_drained` runs) and preserves the original copy error.
        let mut seen_c = 0usize;
        let partial_ok_drain = enqueue_prefill_pageable_with(
            w2.iter(),
            None,
            |w| Ok(w.addr),
            |_, _| {
                seen_c += 1;
                if seen_c == 2 {
                    anyhow::bail!("partial copy err C");
                }
                Ok(())
            },
        );
        let err_c = settle_pageable_prefill_with_drain(
            partial_ok_drain,
            || Ok(()),
            || drained_callbacks += 1,
        )
        .unwrap_err();
        assert!(err_c.to_string().contains("partial copy err C"));
        assert_eq!(drained_callbacks, 2);

        //    (d) Partial enqueue error + failing recovery drain skips
        //        `on_drained`, leaks the armed owner, and preserves copy error.
        let mut seen_d = 0usize;
        let partial_fail_drain = enqueue_prefill_pageable_with(
            w2.iter(),
            None,
            |w| Ok(w.addr),
            |_, _| {
                seen_d += 1;
                if seen_d == 2 {
                    anyhow::bail!("partial copy err D");
                }
                Ok(())
            },
        );
        let err_d = settle_pageable_prefill_with_drain(
            partial_fail_drain,
            || anyhow::bail!("recovery drain failed"),
            || drained_callbacks += 1,
        )
        .unwrap_err();
        assert!(err_d.to_string().contains("partial copy err D"));
        assert_eq!(drained_callbacks, 2);
    }

    #[test]
    fn gb202_prefill4096_indexed_packer_and_pageable_match_frame_order_reference() {
        use ember_core::{LoadPlan, Metadata};

        const GB202: &[u8] = include_bytes!("../../../../../fixtures/gb202-manifest.bin");
        let meta = Metadata::parse(GB202, u64::MAX).expect("gb202 manifest");
        let model = meta.model_contract().expect("model contract");
        let dir = meta.directory().expect("directory");
        let plan = LoadPlan::build(&dir).expect("load plan");
        let pkg = crate::contract_stage::PackageContracts {
            path: std::path::PathBuf::from("gb202"),
            model,
            frontend: Default::default(),
            max_sequence_tokens: 0,
            serving_page_tokens: 0,
            serving_concurrency: 0,
            serving_model_id: String::new(),
            serving_snapshots: 0,
            prefill_chunk_size: 0,
        };
        let ids: Vec<u32> = (0..4096).collect();
        let names = ["prefill4096"];
        let (frame, reports) = crate::contract_stage::ladder(
            &pkg,
            &plan,
            &names,
            &ids,
            None,
            8,
            &ember_core::stage::Sampling::default(),
            &[],
            &[Some((0, 4096))],
            crate::contract_stage::Placement::default(),
        )
        .expect("real gb202 prefill4096 ladder stages");
        assert_eq!(reports.len(), 1);

        // Reference device image in exact frame order via `staging_va`.
        let mut expected = DeviceImage::new();
        let block = frame.block(0);
        assert_eq!(block.len(), 17);
        for w in &block {
            let va = staging_va(w, &plan, &dir).expect("frame write resolves");
            match w.data.as_deref() {
                Some(bytes) => apply(&mut expected, va, bytes),
                None => apply_zero(&mut expected, va, w.len),
            }
        }
        assert_eq!(expected.len(), 179_436);

        // Production `StagingIndex` + `LaunchIndex` + `pack_writes_indexed`.
        let staging = crate::session::StagingIndex::new(&plan, &dir);
        let launch_index = frame.launch_index();
        let indexed_writes: Vec<&ember_core::frame::FrameWrite> = launch_index
            .indices(0)
            .iter()
            .map(|&i| &frame.writes[i])
            .collect();
        let mut upload = WaveUpload::default();
        assert!(upload
            .pack_writes_indexed(&indexed_writes, None, &staging)
            .unwrap());
        let mut got_indexed = DeviceImage::new();
        {
            let arena = upload.arena.as_ref().unwrap();
            for &(va, off, len) in &upload.copies {
                apply(&mut got_indexed, va, arena.get(off, len));
            }
        }
        assert_eq!(got_indexed, expected);
        assert!(upload.copies.len() <= block.len());
        upload.synced();

        // Production `StagingIndex` + `pack_launch_indexed`.
        assert!(upload
            .pack_launch_indexed(&frame, 0, None, &staging)
            .unwrap());
        let mut got_launch = DeviceImage::new();
        {
            let arena = upload.arena.as_ref().unwrap();
            for &(va, off, len) in &upload.copies {
                apply(&mut got_launch, va, arena.get(off, len));
            }
        }
        assert_eq!(got_launch, expected);
        upload.synced();

        // Production `StagingIndex` + `enqueue_prefill_pageable_with` owning all bytes.
        let mut got_pageable = DeviceImage::new();
        let mut owner = enqueue_prefill_pageable_with(
            indexed_writes,
            None,
            |w| staging.staging_va(w),
            |va, data| {
                apply(&mut got_pageable, va, data);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(got_pageable, expected);
        owner.mark_drained();
    }

    #[test]
    fn wave_upload_growth_refusal_falls_back_to_pageable_and_keeps_arena() {
        let mut upload = WaveUpload::default();
        // Initial lock succeeds (256 KiB).
        assert!(upload.begin_round(1024).unwrap());
        assert!(upload.has_arena());
        upload.synced();

        // Simulated OOM on an oversized growth request returns `Ok(false)`
        // (pageable fallback) rather than erroring, and retains the existing
        // arena for subsequent smaller rounds.
        assert!(!upload
            .begin_round_with(1 << 24, |_, _| anyhow::bail!("cuMemHostAlloc OOM"))
            .unwrap());
        assert!(upload.has_arena());
        assert!(!upload.lock_failed);
        assert!(upload.begin_round(4096).unwrap());
    }

    #[test]
    fn coalesce_pack_order_checks_last_interval_wrap_and_restores_frame_order() {
        // Out-of-VA-order writes where the highest-VA (last after sort) interval
        // wraps `u64`: `coalesce_pack_order` must detect the wrap on the last
        // element and restore exact original frame order (`tag`).
        let mut upload = WaveUpload::default();
        upload.pack_order = vec![(u64::MAX - 4, 16, 0), (0x1000, 32, 1), (0x1020, 32, 2)];
        upload.coalesce_pack_order();
        let tags: Vec<usize> = upload.pack_order.iter().map(|&(_, _, tag)| tag).collect();
        assert_eq!(
            tags,
            vec![0, 1, 2],
            "a wrapping last interval must fall back to exact original frame order"
        );
    }

    #[test]
    fn coalesced_pageable_upload_merges_disjoint_vas_preserves_overlap_and_returns_enqueued_buf_on_error(
    ) {
        let mk = |buf: &str, va: u64, len: usize, data: Option<Vec<u8>>| ember_core::FrameWrite {
            launch: 0,
            buffer: buf.to_string(),
            offset: 0,
            alloc: None,
            data,
            len,
            addr: va,
            synchronous: false,
            stream: None,
        };
        // Out-of-order adjacent scalars (0x1008, 0x1000) + adjacent zero fills
        // (0x2000, 0x2040) + isolated large payload (0x10000, 4096 B).
        let writes = [
            mk("b1", 0x1008, 8, Some(vec![2u8; 8])),
            mk("b0", 0x1000, 8, Some(vec![1u8; 8])),
            mk("z0", 0x2000, 64, None),
            mk("z1", 0x2040, 64, None),
            mk("mask", 0x10000, 4096, Some(vec![0xFFu8; 4096])),
        ];
        let refs: Vec<&ember_core::FrameWrite> = writes.iter().collect();
        let mut copies: Vec<(u64, Vec<u8>)> = Vec::new();
        let (packed, err) = enqueue_writes_coalesced_pageable_with(
            &refs,
            |w| Ok(w.addr),
            |va, data| {
                copies.push((va, data.to_vec()));
                Ok(())
            },
        );
        assert!(err.is_none());
        let packed = packed.expect("merged scalars and zeros need one packed buffer");
        // Isolated 4096 B mask streamed zero-copy directly from `writes`, so
        // `packed` holds only 16 B scalars + 128 B zeros = 144 B.
        assert_eq!(packed.len(), 16 + 128);
        assert_eq!(
            copies.len(),
            3,
            "5 writes must merge into 3 coalesced copies"
        );
        assert_eq!(copies[0].0, 0x1000);
        assert_eq!(copies[0].1, [&[1u8; 8][..], &[2u8; 8][..]].concat());
        assert_eq!(copies[1].0, 0x2000);
        assert_eq!(copies[1].1, vec![0u8; 128]);
        assert_eq!(copies[2].0, 0x10000);
        assert_eq!(copies[2].1, vec![0xFFu8; 4096]);

        // Overlapping writes must preserve exact last-write-wins order.
        let overlap = [
            mk("a", 0x3004, 4, Some(vec![0xAA; 4])),
            mk("b", 0x3000, 8, Some(vec![0xBB; 8])),
        ];
        let orefs: Vec<&ember_core::FrameWrite> = overlap.iter().collect();
        let mut mem = [0u8; 16];
        let (_, err) = enqueue_writes_coalesced_pageable_with(
            &orefs,
            |w| Ok(w.addr),
            |va, data| {
                let off = (va - 0x3000) as usize;
                mem[off..off + data.len()].copy_from_slice(data);
                Ok(())
            },
        );
        assert!(err.is_none());
        assert_eq!(&mem[..8], &[0xBB; 8]);

        // Mid-loop error after a packed copy was enqueued must return `Some(buf)`
        // so callers can drain or leak it per #563.
        let mut calls = 0usize;
        let (buf, err) = enqueue_writes_coalesced_pageable_with(
            &refs,
            |w| Ok(w.addr),
            |_, _| {
                calls += 1;
                if calls == 2 {
                    anyhow::bail!("injected copy failure");
                }
                Ok(())
            },
        );
        assert!(err.is_some());
        assert!(
            buf.is_some(),
            "enqueued packed buffer must be returned for #563 drain"
        );

        // Up-front VA resolution failure returns `(None, Some(err))` with 0 copies.
        let mut va_calls = 0usize;
        let (buf, err) = enqueue_writes_coalesced_pageable_with(
            &refs,
            |_| anyhow::bail!("bad VA"),
            |_, _| {
                va_calls += 1;
                Ok(())
            },
        );
        assert!(err.is_some());
        assert!(buf.is_none());
        assert_eq!(va_calls, 0);
    }

    #[test]
    fn pack_frame_resident_sorts_disjoint_va_coalesces_shuffled_slots_and_preserves_overlap_order()
    {
        if !arena_available() {
            return;
        }
        const SLOTS: [u64; 8] = [5, 1, 7, 0, 4, 2, 6, 3];
        let mut writes = Vec::new();
        for &s in &SLOTS {
            writes.push(make_frame_write(
                "request_state_rows",
                0x10_0000 + s * 4,
                Some((s as i32 + 10).to_le_bytes().to_vec()),
                4,
            ));
            writes.push(make_frame_write(
                "copy_token_count",
                0x20_0000 + s * 4,
                None,
                4,
            ));
        }
        // Adjacent non-whitelisted scalars emitted in reverse VA order.
        writes.push(make_frame_write(
            "frame_index",
            0x30_0008,
            Some(9i32.to_le_bytes().to_vec()),
            4,
        ));
        writes.push(make_frame_write(
            "submission_sequence",
            0x30_0000,
            Some(42i64.to_le_bytes().to_vec()),
            8,
        ));
        let frame = frame_from(writes);

        let mut resident = WaveResident::new(true);
        let mut wave = WaveUpload::default();
        let mut ref_vram = DeviceImage::new();
        let mut got_vram = DeviceImage::new();
        apply_reference(&mut ref_vram, &frame);

        assert!(wave
            .pack_frame_resident_with(&frame, &resident, false, |w| Ok(w.addr))
            .unwrap());
        // 18 out-of-order disjoint writes coalesce into exactly 3 contiguous DMA runs:
        // 0x10_0000 (32 B), 0x20_0000 (32 B), and 0x30_0000 (12 B).
        assert_eq!(wave.copies.len(), 3, "copies={:?}", wave.copies);
        apply_wave_copies(&mut got_vram, &wave);
        assert_eq!(got_vram, ref_vram);
        resident.set_in_flight_drain(&mut wave.pending_resident);
        resident.commit_synced();
        wave.synced();

        // Same-round overlapping writes MUST fall back to exact frame order (last write wins).
        let overlap_frame = frame_from(vec![
            make_frame_write("request_state_rows", 0x10_0000, Some(vec![0x11; 8]), 8),
            make_frame_write("request_state_rows", 0x10_0004, Some(vec![0x22; 8]), 8),
        ]);
        apply_reference(&mut ref_vram, &overlap_frame);
        assert!(wave
            .pack_frame_resident_with(&overlap_frame, &resident, false, |w| Ok(w.addr))
            .unwrap());
        apply_wave_copies(&mut got_vram, &wave);
        assert_eq!(got_vram, ref_vram);
    }

    #[test]
    fn wave_resident_invalidate_spans_preserves_untouched_lanes_and_fails_closed() {
        if !arena_available() {
            return;
        }
        const LANES: usize = 8;
        const MASK_BYTES: usize = 256;
        let build_wave = |seq: i64| {
            let mut writes = Vec::new();
            for s in 0..LANES as u64 {
                writes.push(make_frame_write(
                    "sampling_grammar_mask",
                    0x10_0000 + s * MASK_BYTES as u64,
                    Some(vec![0xFF; MASK_BYTES]),
                    MASK_BYTES,
                ));
                writes.push(make_frame_write(
                    "request_state_rows",
                    0x20_0000 + s * 4,
                    Some((s as i32 + 1).to_le_bytes().to_vec()),
                    4,
                ));
            }
            writes.push(make_frame_write(
                "submission_sequence",
                0x30_0000,
                Some(seq.to_le_bytes().to_vec()),
                8,
            ));
            writes.push(make_frame_write(
                "live_rows",
                0x30_0008,
                Some((LANES as i32).to_le_bytes().to_vec()),
                4,
            ));
            frame_from(writes)
        };

        let mut resident = WaveResident::new(true);
        let mut wave = WaveUpload::default();
        let f0 = build_wave(1);
        assert!(wave
            .pack_frame_resident_with(&f0, &resident, false, |w| Ok(w.addr))
            .unwrap());
        resident.set_in_flight_drain(&mut wave.pending_resident);
        resident.commit_synced();
        wave.synced();

        let epoch_before = resident.epoch();
        let non_dense_before = resident.non_dense_epoch();
        // Prefill overwrites only slot 3's mask + state row and shared `live_rows`.
        let prefill_spans = vec![
            (0x10_0000 + 3 * MASK_BYTES as u64, 0, MASK_BYTES),
            (0x20_0000 + 3 * 4, 0, 4),
            (0x30_0008, 0, 4),
        ];
        resident.invalidate_spans(&prefill_spans);
        assert_eq!(resident.epoch(), epoch_before.wrapping_add(1));
        assert_eq!(
            resident.non_dense_epoch(),
            non_dense_before.wrapping_add(1),
            "prefill span invalidation must still bump non_dense_epoch for DenseResident"
        );
        // Slot 3 and `live_rows` cleared; the other 7 lanes remain resident.
        assert!(resident
            .effective(0x10_0000 + 3 * MASK_BYTES as u64, false)
            .is_none());
        assert!(resident.effective(0x20_0000 + 3 * 4, false).is_none());
        assert!(resident.effective(0x30_0008, false).is_none());
        for s in 0..LANES as u64 {
            if s == 3 {
                continue;
            }
            assert!(resident
                .effective(0x10_0000 + s * MASK_BYTES as u64, false)
                .is_some());
            assert!(resident.effective(0x20_0000 + s * 4, false).is_some());
        }

        // Next wave only re-uploads slot 3's mask + state row + submission_sequence + live_rows.
        let f1 = build_wave(2);
        assert!(wave
            .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
            .unwrap());
        let bytes: usize = wave.copies.iter().map(|&(_, _, l)| l).sum();
        assert_eq!(bytes, MASK_BYTES + 4 + 8 + 4);
        resident.set_in_flight_drain(&mut wave.pending_resident);

        // Fail-closed #1: calling `invalidate_spans` while `in_flight` is non-empty clears all.
        resident.invalidate_spans(&[(0x30_0000, 0, 8)]);
        assert!(resident.committed.is_empty() && resident.in_flight.is_empty());

        // Fail-closed #2: overflowing span `u64::MAX + 8` clears all.
        wave.synced();
        assert!(wave
            .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
            .unwrap());
        resident.set_in_flight_drain(&mut wave.pending_resident);
        resident.commit_synced();
        assert!(!resident.committed.is_empty());
        resident.invalidate_spans(&[(u64::MAX - 2, 0, 8)]);
        assert!(resident.committed.is_empty());
    }

    #[test]
    fn wave_resident_in_place_append_and_pipelined_chained_append_match_vram() {
        if !arena_available() {
            return;
        }
        let make_pages = |vals: &[i32]| -> Frame {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let len = bytes.len();
            frame_from(vec![make_frame_write(
                "page_tables",
                0x50_0000,
                Some(bytes),
                len,
            )])
        };

        let mut resident = WaveResident::new(true);
        let mut active = WaveUpload::default();
        let mut next = WaveUpload::default();
        let mut ref_vram = DeviceImage::new();
        let mut got_vram = DeviceImage::new();

        // Round 0: base non-uniform page table (4 pages = 16 B).
        let f0 = make_pages(&[10, 20, 30, 40]);
        apply_reference(&mut ref_vram, &f0);
        assert!(active
            .pack_frame_resident_with(&f0, &resident, false, |w| Ok(w.addr))
            .unwrap());
        apply_wave_copies(&mut got_vram, &active);
        resident.set_in_flight_drain(&mut active.pending_resident);
        resident.commit_synced();
        active.synced();

        // Round 1: pure +4 B append -> must emit PendingResidentOp::Append!
        let f1 = make_pages(&[10, 20, 30, 40, 50]);
        apply_reference(&mut ref_vram, &f1);
        assert!(active
            .pack_frame_resident_with(&f1, &resident, false, |w| Ok(w.addr))
            .unwrap());
        assert!(matches!(
            active.pending_resident.as_slice(),
            [PendingResidentOp::Append { prev_len: 16, tail, .. }] if tail.len() == 4
        ));
        assert_eq!(active.copies, vec![(0x50_0010, 0, 4)]);
        apply_wave_copies(&mut got_vram, &active);
        assert_eq!(got_vram, ref_vram);
        resident.set_in_flight_drain(&mut active.pending_resident);

        // Round 2 pre-packed while Round 1's Append is still in flight (`include_in_flight = true`):
        // chained +4 B append diffs against EffectiveRef::Appended and uploads ONLY 4 B at +20!
        let f2 = make_pages(&[10, 20, 30, 40, 50, 60]);
        apply_reference(&mut ref_vram, &f2);
        assert!(next
            .pack_frame_resident_with(&f2, &resident, true, |w| Ok(w.addr))
            .unwrap());
        assert!(matches!(
            next.pending_resident.as_slice(),
            [PendingResidentOp::Append { prev_len: 20, tail, .. }] if tail.len() == 4
        ));
        assert_eq!(next.copies, vec![(0x50_0014, 0, 4)]);
        resident.commit_synced();
        active.synced();
        std::mem::swap(&mut active, &mut next);
        apply_wave_copies(&mut got_vram, &active);
        assert_eq!(got_vram, ref_vram);
        resident.set_in_flight_drain(&mut active.pending_resident);

        // Round 3 pre-packed while Round 2's Append is in flight: edit inside base + tail.
        let f3 = make_pages(&[10, 99, 30, 40, 50, 77]);
        apply_reference(&mut ref_vram, &f3);
        assert!(next
            .pack_frame_resident_with(&f3, &resident, true, |w| Ok(w.addr))
            .unwrap());
        resident.commit_synced();
        active.synced();
        std::mem::swap(&mut active, &mut next);
        apply_wave_copies(&mut got_vram, &active);
        assert_eq!(got_vram, ref_vram);
        resident.set_in_flight_drain(&mut active.pending_resident);
        resident.commit_synced();
        assert_eq!(
            resident.effective(0x50_0000, false),
            Some(&ResidentValue::Bytes(
                f3.writes[0].data.as_ref().unwrap().clone()
            ))
        );
    }

    #[test]
    fn first_not_byte_and_first_diff_bytes_memcmp_fast_path_match_scalar() {
        for len in [
            0usize, 1, 31, 32, 63, 64, 65, 16_383, 16_384, 16_385, 33_000,
        ] {
            for fill in [0x00u8, 0xFFu8, 0xAAu8] {
                let mut buf = vec![fill; len];
                assert_eq!(first_not_byte(&buf, fill), None);
                assert_eq!(first_diff_bytes(&buf, &buf), None);
                if len > 0 {
                    let mut positions = vec![0usize, len - 1];
                    for p in [63usize, 64, 16_383, 16_384] {
                        if p < len {
                            positions.push(p);
                        }
                    }
                    for pos in positions {
                        let mut mutated = buf.clone();
                        mutated[pos] ^= 0x01;
                        assert_eq!(
                            first_not_byte(&mutated, fill),
                            first_not_byte_scalar(&mutated, fill),
                            "len={len} fill={fill:#x} pos={pos}"
                        );
                        assert_eq!(first_not_byte(&mutated, fill), Some(pos));
                        assert_eq!(first_diff_bytes(&buf, &mutated), Some(pos));
                        buf[pos] = fill;
                    }
                }
            }
        }
    }
}

#[cfg(all(test, not(feature = "cuda")))]
mod direct_spec_override_tests;
#[cfg(all(test, not(feature = "cuda")))]
mod window_test;
