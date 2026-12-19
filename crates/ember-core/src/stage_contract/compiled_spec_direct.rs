//! Zero-allocation VA-ordered per-slot override support for direct compiled
//! speculative staging (`sampling_grammar_mask` overrides for Narrow split and
//! Wide width-1 DSML waves, plus one-shot `request_pending_token` post-restore
//! seeds).
//!
//! Compile-time VA-disjointness proofs mirror
//! [`super::compiled_prefill_direct::DirectPrefillPlan`], keeping the plain
//! unmasked speculative path completely branch-free while streaming overridden
//! slots in strictly ascending, pairwise-disjoint device-VA order without
//! intermediate `FrameWrite` or 16 KiB `Vec<u8>` allocations.

use std::collections::HashMap;

use crate::contract::{ContractInput, GraphContract};
use crate::plan::{Allocation, BufferBinding};
use crate::stage::admission_top_k;

use super::compiled::{
    push_scalar_le, write_submission_scalars, CompiledGraphStage, CompiledInput,
    CompiledScalarTarget, CompiledTarget, DirectStageOutcome, DirectStageSummary, StagedPayload,
    StagedWrite, VaOrderEntry,
};
use super::{indexing, Lane, SlotMask, StageCtx, ValueSource};

/// Small stack sort tier for unsorted waves (`<= 64` lanes) so common waves
/// avoid touching 4 KiB of stack storage.
const INLINE_LANES_SMALL: usize = 64;

/// Wide inline stack capacity for unsorted lane sorting, covering up to C512
/// concurrent speculative requests without heap allocation (parity with
/// `compiled_prefill_direct`).
const INLINE_LANES: usize = 512;

/// Maximum slot value that fits alongside a 16-bit lane/override index in a
/// single `u64` Schwartzian sort key `((slot as u64) << 16) | (idx as u64)`.
const PACKED_KEY_MAX_SLOT: u64 = (1u64 << 48) - 1;

/// Borrowed view over a sorted lane order, supporting zero-indirection packed
/// `u64` keys (`(slot << 16) | idx`) or fallback `usize` indices.
#[derive(Clone, Copy)]
pub(super) enum OrderSlice<'a> {
    Ascending,
    Packed(&'a [u64]),
    Indices(&'a [usize]),
}

impl<'a> OrderSlice<'a> {
    #[inline]
    pub(super) fn get(self, pos: usize) -> usize {
        match self {
            Self::Ascending => pos,
            Self::Packed(keys) => (keys[pos] & 0xFFFF) as usize,
            Self::Indices(idxs) => idxs[pos],
        }
    }
}

#[inline]
pub(super) fn for_each_ordered_lane_fast<E>(
    lanes: &[Lane<'_>],
    order: OrderSlice<'_>,
    mut f: impl FnMut(&Lane<'_>) -> Result<usize, E>,
) -> Result<usize, E> {
    let mut emitted_bytes = 0usize;
    match order {
        OrderSlice::Ascending => {
            for lane in lanes {
                emitted_bytes = emitted_bytes.saturating_add(f(lane)?);
            }
        }
        OrderSlice::Packed(keys) => {
            for &key in keys {
                let idx = (key & 0xFFFF) as usize;
                emitted_bytes = emitted_bytes.saturating_add(f(&lanes[idx])?);
            }
        }
        OrderSlice::Indices(idxs) => {
            for &idx in idxs {
                emitted_bytes = emitted_bytes.saturating_add(f(&lanes[idx])?);
            }
        }
    }
    Ok(emitted_bytes)
}

/// Streaming sink for direct compiled speculative staging with optional
/// table-level resident skip queries (`uniform_table_mask` /
/// `prepare_live_state_table` + `live_state_row_resident`).
///
/// The default skip methods return empty / `false`, preserving exact
/// full-emission behavior for callers that only supply an [`emit`](Self::emit)
/// callback.
pub trait DirectSpecSink<E> {
    /// Receive one ascending-VA staged write.
    fn emit(&mut self, write: StagedWrite<'_>) -> Result<(), E>;

    /// Bitmask of physical slots `< 512` whose `[base_va + slot*row_bytes,
    /// +row_bytes)` row is already confirmed resident with uniform `byte`
    /// (`0x00` or `0xFF`) and no overlapping foreign span.
    #[inline]
    fn uniform_table_mask(
        &mut self,
        _buffer: &str,
        _base_va: u64,
        _row_bytes: usize,
        _slots: u64,
        _byte: u8,
    ) -> SlotMask {
        SlotMask::EMPTY
    }

    /// Prepare table-level residency checks for `request_state_rows`
    /// (`LiveStateRows`). Returning `false` disables per-lane residency queries
    /// for this table.
    #[inline]
    fn prepare_live_state_table(
        &mut self,
        _buffer: &str,
        _base_va: u64,
        _row_bytes: usize,
        _slots: u64,
    ) -> bool {
        false
    }

    /// Whether `slot` (`< 512`) in the table prepared by
    /// [`prepare_live_state_table`](Self::prepare_live_state_table) already
    /// holds the exact canonical `(state_slot, live_cols)` row with no
    /// overlapping foreign span.
    #[inline]
    fn live_state_row_resident(
        &mut self,
        _slot: usize,
        _state_slot: i64,
        _live_cols: usize,
    ) -> bool {
        false
    }

    /// Record `count` skipped writes so the caller's resident cursor and skip
    /// counters stay synchronized with un-emitted table rows.
    #[inline]
    fn note_skipped(&mut self, _count: usize) {}
}

pub(super) struct ClosureSpecSink<F>(pub(super) F);

impl<E, F: FnMut(StagedWrite<'_>) -> Result<(), E>> DirectSpecSink<E> for ClosureSpecSink<F> {
    #[inline]
    fn emit(&mut self, write: StagedWrite<'_>) -> Result<(), E> {
        (self.0)(write)
    }
}

/// Caller-supplied per-slot overrides streamed inline during
/// [`super::CompiledGraphStage::stage_direct_speculative_va_ordered_with_overrides`].
#[derive(Debug, Clone, Copy, Default)]
pub struct DirectSpecOverrides<'a> {
    /// Declared `sampling_grammar_mask` row width in `u32` words
    /// (`byte_len = grammar_words * 4`). Ignored when `grammar_masks` is empty.
    pub grammar_words: usize,
    /// `(slot, mask_words)` per-slot `sampling_grammar_mask` overrides. Each
    /// slice must have length `grammar_words`. Slots need not be sorted;
    /// duplicate slots fall back to the legacy `Frame` path.
    pub grammar_masks: &'a [(usize, &'a [u32])],
    /// `(slot, token)` one-shot `request_pending_token` seed overrides written
    /// as little-endian `i64`s (DSV4.1 post-`restore*` speculative launch).
    /// Slots need not be sorted; duplicate slots fall back.
    pub pending_seeds: &'a [(usize, u32)],
}

impl DirectSpecOverrides<'_> {
    /// Whether no grammar or pending-token overrides are attached.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.grammar_masks.is_empty() && self.pending_seeds.is_empty()
    }
}

/// Pre-resolved external buffer target (not bound as a contract input on this
/// graph) proven non-wrapping and strictly VA-disjoint from every entry in the
/// compiled speculative `va_order`.
#[derive(Debug, Clone)]
pub(super) struct ExternalSpecTarget {
    pub(super) device: String,
    pub(super) offset: u64,
    pub(super) alloc_va: u64,
    pub(super) alloc_size: u64,
    pub(super) base_va: u64,
    pub(super) capacity: u64,
    pub(super) va_insert_pos: usize,
}

/// Compile-time metadata enabling inline grammar-mask and pending-token
/// overrides on a direct-eligible speculative graph.
#[derive(Debug, Clone)]
pub(super) struct DirectSpecExtras {
    pub(super) contract_grammar_mask_input: Option<usize>,
    pub(super) multiple_contract_grammar_masks: bool,
    pub(super) external_grammar_mask: Option<ExternalSpecTarget>,
    pub(super) external_pending_token: Option<ExternalSpecTarget>,
    pub(super) external_pair_disjoint: bool,
}

impl DirectSpecExtras {
    /// Resolve contract-bound or VA-disjoint external `sampling_grammar_mask`
    /// and `request_pending_token` targets once during
    /// [`super::CompiledGraphStage::compile`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compile(
        va_order: &[VaOrderEntry],
        inputs: &[CompiledInput],
        buffer_map: &HashMap<&str, (usize, &BufferBinding)>,
        alloc_map: &HashMap<&str, &Allocation>,
        binds_pending: bool,
        submission_sequence: Option<&CompiledScalarTarget>,
        frame_index: Option<&CompiledScalarTarget>,
    ) -> Option<Self> {
        let mut contract_grammar_mask_input: Option<usize> = None;
        let mut multiple_contract_grammar_masks = false;
        for (idx, compiled) in inputs.iter().enumerate() {
            if compiled.is_reserved_executor {
                continue;
            }
            if compiled.indexing == indexing::REQUEST_ROW
                && compiled.source == ValueSource::GrammarMask
            {
                if contract_grammar_mask_input.is_some() {
                    contract_grammar_mask_input = None;
                    multiple_contract_grammar_masks = true;
                    break;
                }
                contract_grammar_mask_input = Some(idx);
            }
        }

        let mut bases = Vec::with_capacity(va_order.len());
        for &entry in va_order {
            let base = match entry {
                VaOrderEntry::SubmissionSequence => {
                    let Some(t) = submission_sequence else {
                        continue;
                    };
                    t.alloc_va.checked_add(t.offset)?
                }
                VaOrderEntry::FrameIndex => {
                    let Some(t) = frame_index else {
                        continue;
                    };
                    t.alloc_va.checked_add(t.offset)?
                }
                VaOrderEntry::Input(idx) => {
                    let t = inputs[idx].target.as_ref()?;
                    t.alloc_va.checked_add(t.offset)?
                }
            };
            bases.push((entry, base));
        }

        let external_grammar_mask =
            if contract_grammar_mask_input.is_none() && !multiple_contract_grammar_masks {
                resolve_disjoint_external(
                    "sampling_grammar_mask",
                    &bases,
                    inputs,
                    buffer_map,
                    alloc_map,
                )
            } else {
                None
            };

        let external_pending_token = if !binds_pending {
            resolve_disjoint_external(
                "request_pending_token",
                &bases,
                inputs,
                buffer_map,
                alloc_map,
            )
        } else {
            None
        };

        let external_pair_disjoint = match (&external_grammar_mask, &external_pending_token) {
            (Some(g), Some(p)) => {
                let g_end = g.base_va.checked_add(g.capacity);
                let p_end = p.base_va.checked_add(p.capacity);
                match (g_end, p_end) {
                    (Some(ge), Some(pe)) => {
                        if g.base_va < p.base_va {
                            ge <= p.base_va
                        } else {
                            pe <= g.base_va
                        }
                    }
                    _ => false,
                }
            }
            _ => true,
        };

        Some(Self {
            contract_grammar_mask_input,
            multiple_contract_grammar_masks,
            external_grammar_mask,
            external_pending_token,
            external_pair_disjoint,
        })
    }
}

fn resolve_disjoint_external(
    name: &str,
    bases: &[(VaOrderEntry, u64)],
    inputs: &[CompiledInput],
    buffer_map: &HashMap<&str, (usize, &BufferBinding)>,
    alloc_map: &HashMap<&str, &Allocation>,
) -> Option<ExternalSpecTarget> {
    let &(_, buffer) = buffer_map.get(name)?;
    let device = buffer.device.as_ref()?;
    let offset = buffer.offset?;
    let allocation = *alloc_map.get(device.as_str())?;
    let ext_base = allocation.va.checked_add(offset)?;
    let ext_end = ext_base.checked_add(buffer.capacity)?;
    if offset.checked_add(buffer.capacity)? > allocation.size {
        return None;
    }
    let disjoint = bases.iter().all(|&(entry, base)| {
        let cap = match entry {
            VaOrderEntry::FrameIndex => 4u64,
            VaOrderEntry::SubmissionSequence => 8u64,
            VaOrderEntry::Input(idx) => {
                inputs[idx].target.as_ref().map_or(u64::MAX, |t| t.capacity)
            }
        };
        if base < ext_base {
            base.checked_add(cap).is_some_and(|end| end <= ext_base)
        } else {
            ext_end <= base
        }
    });
    if !disjoint {
        return None;
    }
    let va_insert_pos = bases.partition_point(|&(_, base)| base < ext_base);
    Some(ExternalSpecTarget {
        device: device.clone(),
        offset,
        alloc_va: allocation.va,
        alloc_size: allocation.size,
        base_va: ext_base,
        capacity: buffer.capacity,
        va_insert_pos,
    })
}

const INLINE_OVERRIDES: usize = 128;

/// Stack-backed (up to 128 slots inline via packed `u64` keys, zero bytes
/// initialized when empty) ascending slot-sorted table of `(slot, idx)` pairs,
/// rejecting duplicate slots.
#[allow(clippy::large_enum_variant)]
pub(super) enum SortedSlotMap {
    Empty,
    PackedSmall {
        stack: [u64; INLINE_OVERRIDES],
        len: usize,
    },
    HeapPacked(Vec<u64>),
    HeapPairs(Vec<(usize, usize)>),
}

/// Borrowed view over a [`SortedSlotMap`].
#[derive(Clone, Copy)]
pub(super) enum SortedSlotsRef<'a> {
    Empty,
    Packed(&'a [u64]),
    Pairs(&'a [(usize, usize)]),
}

impl<'a> SortedSlotsRef<'a> {
    #[inline]
    pub(super) fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub(super) fn len(self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Packed(keys) => keys.len(),
            Self::Pairs(pairs) => pairs.len(),
        }
    }

    #[inline]
    pub(super) fn get(self, pos: usize) -> Option<(usize, usize)> {
        match self {
            Self::Empty => None,
            Self::Packed(keys) => keys
                .get(pos)
                .map(|&k| ((k >> 16) as usize, (k & 0xFFFF) as usize)),
            Self::Pairs(pairs) => pairs.get(pos).copied(),
        }
    }

    #[inline]
    fn for_each<E>(self, mut f: impl FnMut(usize, usize) -> Result<(), E>) -> Result<(), E> {
        match self {
            Self::Empty => Ok(()),
            Self::Packed(keys) => {
                for &k in keys {
                    f((k >> 16) as usize, (k & 0xFFFF) as usize)?;
                }
                Ok(())
            }
            Self::Pairs(pairs) => {
                for &(slot, orig_idx) in pairs {
                    f(slot, orig_idx)?;
                }
                Ok(())
            }
        }
    }
}

impl SortedSlotMap {
    /// Build ascending `(slot, orig_idx)` entries from `slots`. Returns `None`
    /// if any two entries name the same `slot`.
    pub(super) fn from_slots(
        count: usize,
        mut slot_at: impl FnMut(usize) -> usize,
    ) -> Option<Self> {
        if count == 0 {
            return Some(Self::Empty);
        }
        if count <= INLINE_OVERRIDES {
            let mut stack = [0u64; INLINE_OVERRIDES];
            let mut ascending = true;
            let mut prev = 0usize;
            for i in 0..count {
                let s = slot_at(i);
                if (s as u64) > PACKED_KEY_MAX_SLOT {
                    return Self::from_slots_pairs_after(count, &stack[..i], s, i, slot_at);
                }
                if i > 0 && s <= prev {
                    ascending = false;
                }
                prev = s;
                stack[i] = ((s as u64) << 16) | (i as u64);
            }
            if !ascending {
                stack[..count].sort_unstable();
                if stack[..count]
                    .windows(2)
                    .any(|w| (w[0] >> 16) == (w[1] >> 16))
                {
                    return None;
                }
            }
            Some(Self::PackedSmall { stack, len: count })
        } else if count <= 65_536 {
            let mut heap = Vec::with_capacity(count);
            let mut ascending = true;
            let mut prev = 0usize;
            for i in 0..count {
                let s = slot_at(i);
                if (s as u64) > PACKED_KEY_MAX_SLOT {
                    return Self::from_slots_pairs_after(count, &heap, s, i, slot_at);
                }
                if i > 0 && s <= prev {
                    ascending = false;
                }
                prev = s;
                heap.push(((s as u64) << 16) | (i as u64));
            }
            if !ascending {
                heap.sort_unstable();
                if heap.windows(2).any(|w| (w[0] >> 16) == (w[1] >> 16)) {
                    return None;
                }
            }
            Some(Self::HeapPacked(heap))
        } else {
            let mut heap = Vec::with_capacity(count);
            let mut ascending = true;
            let mut prev = 0usize;
            for i in 0..count {
                let s = slot_at(i);
                if i > 0 && s <= prev {
                    ascending = false;
                }
                prev = s;
                heap.push((s, i));
            }
            if !ascending {
                heap.sort_unstable_by_key(|&(s, _)| s);
                if heap.windows(2).any(|w| w[0].0 == w[1].0) {
                    return None;
                }
            }
            Some(Self::HeapPairs(heap))
        }
    }

    #[cold]
    fn from_slots_pairs_after(
        count: usize,
        packed_prefix: &[u64],
        cur_slot: usize,
        cur_idx: usize,
        mut slot_at: impl FnMut(usize) -> usize,
    ) -> Option<Self> {
        let mut heap = Vec::with_capacity(count);
        for &k in packed_prefix {
            heap.push(((k >> 16) as usize, (k & 0xFFFF) as usize));
        }
        heap.push((cur_slot, cur_idx));
        for i in (cur_idx + 1)..count {
            heap.push((slot_at(i), i));
        }
        let ascending = heap.windows(2).all(|w| w[0].0 < w[1].0);
        if !ascending {
            heap.sort_unstable_by_key(|&(s, _)| s);
            if heap.windows(2).any(|w| w[0].0 == w[1].0) {
                return None;
            }
        }
        Some(Self::HeapPairs(heap))
    }

    #[inline]
    pub(super) fn as_ref(&self) -> SortedSlotsRef<'_> {
        match self {
            Self::Empty => SortedSlotsRef::Empty,
            Self::PackedSmall { stack, len } => SortedSlotsRef::Packed(&stack[..*len]),
            Self::HeapPacked(heap) => SortedSlotsRef::Packed(heap.as_slice()),
            Self::HeapPairs(heap) => SortedSlotsRef::Pairs(heap.as_slice()),
        }
    }

    #[inline]
    pub(super) fn max_slot(&self) -> Option<usize> {
        let r = self.as_ref();
        r.len()
            .checked_sub(1)
            .and_then(|last| r.get(last))
            .map(|(s, _)| s)
    }
}

/// Emit a contract-bound `sampling_grammar_mask` (`REQUEST_ROW`,
/// `ValueSource::GrammarMask`) in strictly ascending VA order by merge-joining
/// the slot-ordered wave lanes with `sorted_grammar`, substituting
/// `StagedPayload::LeU32s(mask)` on overridden slots and `Uniform { 0xFF }` on
/// non-overridden live slots (eliding any non-overridden slot present in
/// `skip_uniform`).
///
/// Returns the contract-lane byte total (counting each live lane's row bytes
/// once, matching the un-overridden contract `Report.bytes`).
#[allow(clippy::too_many_arguments)]
fn emit_contract_grammar_mask_with_overrides<E>(
    target: &CompiledTarget,
    input: &ContractInput,
    lanes: &[Lane<'_>],
    lane_order: OrderSlice<'_>,
    sorted_grammar: SortedSlotsRef<'_>,
    grammar_masks: &[(usize, &[u32])],
    skip_uniform: SlotMask,
    sink: &mut impl DirectSpecSink<E>,
) -> Result<usize, E> {
    let row_bytes = target.row_bytes.expect("validated row_bytes");
    let len = row_bytes as usize;
    let lane_count = lanes.len();
    let mut li = 0usize;
    let mut gi = 0usize;
    let mut emitted_bytes = 0usize;

    while li < lane_count || gi < sorted_grammar.len() {
        let lane_slot = if li < lane_count {
            let idx = lane_order.get(li);
            Some(lanes[idx].slot as usize)
        } else {
            None
        };
        let ov_entry = sorted_grammar.get(gi);
        let ov_slot = ov_entry.map(|(s, _)| s);

        match (lane_slot, ov_slot) {
            (Some(ls), Some(gs)) if ls == gs => {
                let (_, orig_idx) = ov_entry.expect("ov_slot matched Some");
                let mask = grammar_masks[orig_idx].1;
                let at = target.offset + (ls as u64) * row_bytes;
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: at,
                    addr: target.alloc_va + at,
                    payload: StagedPayload::LeU32s(mask),
                })?;
                emitted_bytes = emitted_bytes.saturating_add(len);
                li += 1;
                gi += 1;
            }
            (Some(ls), Some(gs)) if ls < gs => {
                if skip_uniform.contains(ls) {
                    sink.note_skipped(1);
                } else {
                    let at = target.offset + (ls as u64) * row_bytes;
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::Uniform { byte: 0xFF, len },
                    })?;
                }
                emitted_bytes = emitted_bytes.saturating_add(len);
                li += 1;
            }
            (Some(ls), None) => {
                if skip_uniform.contains(ls) {
                    sink.note_skipped(1);
                } else {
                    let at = target.offset + (ls as u64) * row_bytes;
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::Uniform { byte: 0xFF, len },
                    })?;
                }
                emitted_bytes = emitted_bytes.saturating_add(len);
                li += 1;
            }
            (_, Some(gs)) => {
                let (_, orig_idx) = ov_entry.expect("ov_slot matched Some");
                let mask = grammar_masks[orig_idx].1;
                let at = target.offset + (gs as u64) * row_bytes;
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: at,
                    addr: target.alloc_va + at,
                    payload: StagedPayload::LeU32s(mask),
                })?;
                gi += 1;
            }
            (None, None) => break,
        }
    }

    Ok(emitted_bytes)
}

/// Emit external (non-contract-bound) `sampling_grammar_mask` rows in
/// strictly ascending slot / device-VA order.
pub(super) fn emit_external_grammar_masks<E>(
    ext: &ExternalSpecTarget,
    row_bytes: u64,
    sorted_grammar: SortedSlotsRef<'_>,
    grammar_masks: &[(usize, &[u32])],
    sink: &mut impl DirectSpecSink<E>,
) -> Result<(), E> {
    sorted_grammar.for_each(|slot, orig_idx| {
        let mask = grammar_masks[orig_idx].1;
        let at = ext.offset + (slot as u64) * row_bytes;
        sink.emit(StagedWrite {
            buffer: "sampling_grammar_mask",
            alloc: &ext.device,
            alloc_va: ext.alloc_va,
            alloc_size: ext.alloc_size,
            offset: at,
            addr: ext.alloc_va + at,
            payload: StagedPayload::LeU32s(mask),
        })
    })
}

/// Emit external one-shot `request_pending_token` seed rows (`i64` LE) in
/// strictly ascending slot / device-VA order.
pub(super) fn emit_external_pending_seeds<E>(
    ext: &ExternalSpecTarget,
    sorted_seeds: SortedSlotsRef<'_>,
    pending_seeds: &[(usize, u32)],
    sink: &mut impl DirectSpecSink<E>,
) -> Result<(), E> {
    sorted_seeds.for_each(|slot, orig_idx| {
        let tok = pending_seeds[orig_idx].1;
        let bytes = i64::from(tok).to_le_bytes();
        let at = ext.offset + (slot as u64) * 8;
        sink.emit(StagedWrite {
            buffer: "request_pending_token",
            alloc: &ext.device,
            alloc_va: ext.alloc_va,
            alloc_size: ext.alloc_size,
            offset: at,
            addr: ext.alloc_va + at,
            payload: StagedPayload::Bytes(&bytes),
        })
    })
}

/// Emit any active external targets (`sampling_grammar_mask` and/or
/// `request_pending_token`) scheduled at `va_order` position `pos`, ordered by
/// ascending `base_va` when both share the same insertion slot.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_externals_at_pos<E>(
    pos: usize,
    ext_grammar: Option<(&ExternalSpecTarget, u64)>,
    sorted_grammar: SortedSlotsRef<'_>,
    grammar_masks: &[(usize, &[u32])],
    ext_pending: Option<&ExternalSpecTarget>,
    sorted_seeds: SortedSlotsRef<'_>,
    pending_seeds: &[(usize, u32)],
    sink: &mut impl DirectSpecSink<E>,
) -> Result<(), E> {
    let g = ext_grammar.filter(|(t, _)| t.va_insert_pos == pos);
    let p = ext_pending.filter(|t| t.va_insert_pos == pos);
    match (g, p) {
        (Some((gt, g_row_bytes)), Some(pt)) => {
            if gt.base_va < pt.base_va {
                emit_external_grammar_masks(gt, g_row_bytes, sorted_grammar, grammar_masks, sink)?;
                emit_external_pending_seeds(pt, sorted_seeds, pending_seeds, sink)?;
            } else {
                emit_external_pending_seeds(pt, sorted_seeds, pending_seeds, sink)?;
                emit_external_grammar_masks(gt, g_row_bytes, sorted_grammar, grammar_masks, sink)?;
            }
        }
        (Some((gt, g_row_bytes)), None) => {
            emit_external_grammar_masks(gt, g_row_bytes, sorted_grammar, grammar_masks, sink)?;
        }
        (None, Some(pt)) => {
            emit_external_pending_seeds(pt, sorted_seeds, pending_seeds, sink)?;
        }
        (None, None) => {}
    }
    Ok(())
}

#[inline]
pub(super) fn target_fits_alloc_for_slots(
    target: &CompiledTarget,
    row_bytes: u64,
    slots: u64,
) -> bool {
    if target.alloc_size == 0 {
        return true;
    }
    slots
        .checked_mul(row_bytes)
        .and_then(|span| target.offset.checked_add(span))
        .is_some_and(|end| end <= target.alloc_size)
}

#[allow(clippy::too_many_arguments)]
fn emit_direct_input_to_sink<E>(
    compiled: &CompiledInput,
    target: &CompiledTarget,
    input: &ContractInput,
    ctx: &StageCtx,
    state_rows_per_request: u64,
    out_submission_rows: usize,
    max_slot: u64,
    wave_slot_mask: Option<SlotMask>,
    lane_order: OrderSlice<'_>,
    scratch: &mut Vec<u8>,
    sink: &mut impl DirectSpecSink<E>,
) -> Result<usize, E> {
    use ValueSource::*;
    let row_bytes = target.row_bytes.expect("validated row_bytes");
    let lanes = ctx.lanes;

    match compiled.indexing {
        indexing::REQUEST_ROW => match compiled.source {
            GrammarMask | CopyTokenIds | CopyConsumedTokens | CopyGrammarMask => {
                emit_uniform_request_row(
                    target,
                    input,
                    lanes,
                    row_bytes,
                    0xFF,
                    max_slot,
                    wave_slot_mask,
                    lane_order,
                    sink,
                )
            }
            CopyTokenCount | CopyGeneration | CopyGrammarCount => {
                let byte = if compiled.padding == 0 {
                    0x00u8
                } else {
                    0xFFu8
                };
                emit_uniform_request_row(
                    target,
                    input,
                    lanes,
                    row_bytes,
                    byte,
                    max_slot,
                    wave_slot_mask,
                    lane_order,
                    sink,
                )
            }
            LiveStateRows => {
                let len = row_bytes as usize;
                let occupied = ctx.execution_rows.max(state_rows_per_request).max(1);
                let live_cols = (occupied as usize).min(target.row as usize);
                let slots_bound = max_slot.saturating_add(1);
                let can_skip = target_fits_alloc_for_slots(target, row_bytes, slots_bound)
                    && sink.prepare_live_state_table(
                        &input.name,
                        target.alloc_va + target.offset,
                        len,
                        slots_bound,
                    );
                for_each_ordered_lane_fast(lanes, lane_order, |lane| {
                    if can_skip
                        && (lane.slot as u64) < SlotMask::CAPACITY as u64
                        && sink.live_state_row_resident(
                            lane.slot as usize,
                            lane.state_slot,
                            live_cols,
                        )
                    {
                        sink.note_skipped(1);
                        return Ok(len);
                    }
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    scratch.clear();
                    scratch.resize(len, 0);
                    for (c, dst) in scratch[..live_cols * 8].chunks_exact_mut(8).enumerate() {
                        let v = lane.state_slot + c as i64;
                        dst.copy_from_slice(&v.to_le_bytes());
                    }
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::Bytes(&scratch[..len]),
                    })?;
                    Ok(len)
                })
            }
            PageTable => {
                let page_offset = target.page_offset;
                let max_row = target.row as usize;
                for_each_ordered_lane_fast(lanes, lane_order, |lane| {
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    let slice = lane.pages.get(page_offset..).unwrap_or(&[]);
                    let n = slice.len().min(max_row);
                    let vals = &slice[..n];
                    let len = n * 4;
                    sink.emit(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::LeI32s(vals),
                    })?;
                    Ok(len)
                })
            }
            _ => unreachable!("direct_spec_eligible validated REQUEST_ROW source"),
        },
        indexing::SUBMISSION_ROW => {
            let width = target.width;
            let nbytes = out_submission_rows * (width as usize);
            if compiled.source == GrammarEnabled && compiled.padding == 0 {
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform {
                        byte: 0x00,
                        len: nbytes,
                    },
                })?;
                return Ok(nbytes);
            }
            if compiled.source == GrammarEnabled {
                scratch.clear();
                if compiled.padding == -1 {
                    scratch.resize(nbytes, 0xFF);
                    let w = width as usize;
                    if scratch.len() >= w {
                        scratch[..w].fill(0);
                    }
                } else {
                    scratch.reserve(nbytes);
                    push_scalar_le(scratch, width, 0);
                    for _ in 1..out_submission_rows {
                        push_scalar_le(scratch, width, compiled.padding);
                    }
                }
            } else if compiled.is_spec_prefix_limit {
                write_submission_scalars(
                    scratch,
                    width,
                    lanes,
                    out_submission_rows,
                    compiled.padding,
                    |l| l.tokens.len() as i64,
                );
            } else {
                match compiled.source {
                    RequestSlot => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.slot,
                    ),
                    RequestGeneration => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.generation,
                    ),
                    LiveStateRow => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.state_slot,
                    ),
                    SampleEnabled => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| i64::from(l.sample),
                    ),
                    ConsumedTokens | SnapshotConsumedTokens => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.consumed,
                    ),
                    QueryLength => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.tokens.len() as i64,
                    ),
                    PendingToken => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.pending,
                    ),
                    SamplingSeed => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.seed as i64,
                    ),
                    SamplingTopK => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| i64::from(admission_top_k(l.top_k)),
                    ),
                    _ => unreachable!("direct_spec_eligible validated SUBMISSION_ROW"),
                }
            }
            sink.emit(StagedWrite {
                buffer: &input.name,
                alloc: &target.device,
                alloc_va: target.alloc_va,
                alloc_size: target.alloc_size,
                offset: target.offset,
                addr: target.alloc_va + target.offset,
                payload: StagedPayload::Bytes(&scratch[..nbytes]),
            })?;
            Ok(nbytes)
        }
        indexing::SCALAR => {
            let width = target.width;
            if compiled.source == LiveRows {
                let len = width as usize;
                let mut buf = [0u8; 8];
                match width {
                    8 => buf.copy_from_slice(&(lanes.len() as i64).to_le_bytes()),
                    4 => buf[..4].copy_from_slice(&(lanes.len() as i32).to_le_bytes()),
                    _ => unreachable!("validated LiveRows width 4|8"),
                }
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Bytes(&buf[..len]),
                })?;
                return Ok(len);
            }
            let elems = target.row as usize;
            let len = elems * (width as usize);
            if compiled.padding == 0 {
                sink.emit(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform { byte: 0x00, len },
                })?;
                return Ok(len);
            }
            scratch.clear();
            if compiled.padding == -1 {
                scratch.resize(len, 0xFF);
                let w = width as usize;
                if scratch.len() >= w {
                    scratch[..w].fill(0);
                }
            } else {
                scratch.reserve(len);
                push_scalar_le(scratch, width, 0);
                for _ in 1..elems {
                    push_scalar_le(scratch, width, compiled.padding);
                }
            }
            sink.emit(StagedWrite {
                buffer: &input.name,
                alloc: &target.device,
                alloc_va: target.alloc_va,
                alloc_size: target.alloc_size,
                offset: target.offset,
                addr: target.alloc_va + target.offset,
                payload: StagedPayload::Bytes(&scratch[..len]),
            })?;
            Ok(len)
        }
        _ => unreachable!("direct_spec_eligible validated indexing"),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn emit_uniform_request_row<E>(
    target: &CompiledTarget,
    input: &ContractInput,
    lanes: &[Lane<'_>],
    row_bytes: u64,
    byte: u8,
    max_slot: u64,
    wave_slot_mask: Option<SlotMask>,
    lane_order: OrderSlice<'_>,
    sink: &mut impl DirectSpecSink<E>,
) -> Result<usize, E> {
    let len = row_bytes as usize;
    let slots_bound = max_slot.saturating_add(1);
    let skip_mask = if target_fits_alloc_for_slots(target, row_bytes, slots_bound) {
        sink.uniform_table_mask(
            &input.name,
            target.alloc_va + target.offset,
            len,
            slots_bound,
            byte,
        )
    } else {
        SlotMask::EMPTY
    };
    if skip_mask.any() {
        if let Some(wave_mask) = wave_slot_mask {
            if wave_mask.is_subset_of(skip_mask) {
                sink.note_skipped(lanes.len());
                return Ok(lanes.len().saturating_mul(len));
            }
        }
        return for_each_ordered_lane_fast(lanes, lane_order, |lane| {
            if skip_mask.contains_i64(lane.slot) {
                sink.note_skipped(1);
                return Ok(len);
            }
            let at = target.offset + (lane.slot as u64) * row_bytes;
            sink.emit(StagedWrite {
                buffer: &input.name,
                alloc: &target.device,
                alloc_va: target.alloc_va,
                alloc_size: target.alloc_size,
                offset: at,
                addr: target.alloc_va + at,
                payload: StagedPayload::Uniform { byte, len },
            })?;
            Ok(len)
        });
    }
    for_each_ordered_lane_fast(lanes, lane_order, |lane| {
        let at = target.offset + (lane.slot as u64) * row_bytes;
        sink.emit(StagedWrite {
            buffer: &input.name,
            alloc: &target.device,
            alloc_va: target.alloc_va,
            alloc_size: target.alloc_size,
            offset: at,
            addr: target.alloc_va + at,
            payload: StagedPayload::Uniform { byte, len },
        })?;
        Ok(len)
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_direct_grammar_rows<E>(
    ov: super::compiled_prefill_direct::DirectGrammarOverride<'_>,
    gram_order: OrderSlice<'_>,
    gram_byte_len: usize,
    max_gram_row: u64,
    gram_all_disabled: bool,
    gram_slot_mask: Option<SlotMask>,
    buffer: &str,
    device: &str,
    alloc_va: u64,
    alloc_size: u64,
    base_offset: u64,
    sink: &mut impl DirectSpecSink<E>,
) -> Result<usize, E> {
    use super::compiled_prefill_direct::DirectGrammarRow;

    let count = ov.rows.len();
    if count == 0 {
        return Ok(0);
    }
    let slots_bound = max_gram_row.saturating_add(1);
    let fits_alloc = alloc_size == 0
        || slots_bound
            .checked_mul(gram_byte_len as u64)
            .and_then(|span| base_offset.checked_add(span))
            .is_some_and(|end| end <= alloc_size);
    let skip_mask = if fits_alloc {
        sink.uniform_table_mask(
            buffer,
            alloc_va + base_offset,
            gram_byte_len,
            slots_bound,
            0xFF,
        )
    } else {
        SlotMask::EMPTY
    };
    if gram_all_disabled
        && skip_mask.any()
        && gram_slot_mask.is_some_and(|m| m.is_subset_of(skip_mask))
    {
        sink.note_skipped(count);
        return Ok(count.saturating_mul(gram_byte_len));
    }
    let mut written = 0usize;
    for pos in 0..count {
        let (row, entry) = ov.rows[gram_order.get(pos)];
        if matches!(entry, DirectGrammarRow::Disabled) && skip_mask.contains(row) {
            sink.note_skipped(1);
            written = written.saturating_add(gram_byte_len);
            continue;
        }
        let at = base_offset + (row as u64) * (gram_byte_len as u64);
        let payload = match entry {
            DirectGrammarRow::Disabled => StagedPayload::Uniform {
                byte: 0xFF,
                len: gram_byte_len,
            },
            DirectGrammarRow::Mask(words) => StagedPayload::LeU32s(words),
        };
        sink.emit(StagedWrite {
            buffer,
            alloc: device,
            alloc_va,
            alloc_size,
            offset: at,
            addr: alloc_va + at,
            payload,
        })?;
        written = written.saturating_add(gram_byte_len);
    }
    Ok(written)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_uniform_request_rows_prefill<E>(
    target: &CompiledTarget,
    input_name: &str,
    lanes: &[Lane<'_>],
    row_bytes: u64,
    byte: u8,
    max_slot: u64,
    wave_slot_mask: Option<SlotMask>,
    lane_order: OrderSlice<'_>,
    skip_grammar_slots: SlotMask,
    sink: &mut impl DirectSpecSink<E>,
) -> Result<usize, E> {
    if skip_grammar_slots.any()
        && wave_slot_mask.is_some_and(|w| w.is_subset_of(skip_grammar_slots))
    {
        return Ok(0);
    }
    let len = row_bytes as usize;
    let slots_bound = max_slot.saturating_add(1);
    let skip_mask = if target_fits_alloc_for_slots(target, row_bytes, slots_bound) {
        sink.uniform_table_mask(
            input_name,
            target.alloc_va + target.offset,
            len,
            slots_bound,
            byte,
        )
    } else {
        SlotMask::EMPTY
    };
    if !skip_grammar_slots.any()
        && skip_mask.any()
        && wave_slot_mask.is_some_and(|w| w.is_subset_of(skip_mask))
    {
        sink.note_skipped(lanes.len());
        return Ok(lanes.len().saturating_mul(len));
    }
    for_each_ordered_lane_fast(lanes, lane_order, |lane| {
        if skip_grammar_slots.contains_i64(lane.slot) {
            return Ok(0);
        }
        if skip_mask.contains_i64(lane.slot) {
            sink.note_skipped(1);
            return Ok(len);
        }
        let at = target.offset + (lane.slot as u64) * row_bytes;
        sink.emit(StagedWrite {
            buffer: input_name,
            alloc: &target.device,
            alloc_va: target.alloc_va,
            alloc_size: target.alloc_size,
            offset: at,
            addr: target.alloc_va + at,
            payload: StagedPayload::Uniform { byte, len },
        })?;
        Ok(len)
    })
}

impl CompiledGraphStage {
    /// Stream every write of a batched speculative launch—plus any optional
    /// per-slot `sampling_grammar_mask` and one-shot `request_pending_token`
    /// seed overrides—directly to a [`DirectSpecSink`] in strictly ascending,
    /// pairwise-disjoint, non-wrapping device-VA order, allowing the sink to
    /// skip resident uniform `REQUEST_ROW` tables and canonical
    /// `request_state_rows` entries without per-lane emission.
    pub fn stage_direct_speculative_va_ordered_with_sink<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        overrides: DirectSpecOverrides<'_>,
        scratch: &mut Vec<u8>,
        sink: &mut impl DirectSpecSink<E>,
    ) -> Result<DirectStageOutcome, E> {
        if !self.direct_spec_eligible
            || !self.direct_static_valid
            || ctx.lanes.is_empty()
            || ctx.compact_request_rows
            || ctx.grammar.is_some_and(|(_, on)| on)
        {
            return Ok(DirectStageOutcome::Fallback);
        }

        let mut contract_grammar_idx: Option<usize> = None;
        let mut ext_grammar_target = None;
        let mut sorted_grammar: Option<SortedSlotMap> = None;
        let mut ext_pending_target = None;
        let mut sorted_seeds: Option<SortedSlotMap> = None;

        if !overrides.is_empty() {
            let Some(ref extras) = self.direct_spec_extras else {
                return Ok(DirectStageOutcome::Fallback);
            };
            if !overrides.grammar_masks.is_empty() {
                if extras.multiple_contract_grammar_masks || overrides.grammar_words == 0 {
                    return Ok(DirectStageOutcome::Fallback);
                }
                let Some(row_bytes) = u64::try_from(overrides.grammar_words)
                    .ok()
                    .and_then(|w| w.checked_mul(4))
                else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                if overrides
                    .grammar_masks
                    .iter()
                    .any(|&(_, mask)| mask.len() != overrides.grammar_words)
                {
                    return Ok(DirectStageOutcome::Fallback);
                }
                let Some(sorted) = SortedSlotMap::from_slots(overrides.grammar_masks.len(), |i| {
                    overrides.grammar_masks[i].0
                }) else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                let max_ov_slot = sorted.max_slot().unwrap_or(0) as u64;
                if let Some(g_idx) = extras.contract_grammar_mask_input {
                    let Some(ref target) = self.inputs[g_idx].target else {
                        return Ok(DirectStageOutcome::Fallback);
                    };
                    if target.row_bytes != Some(row_bytes) {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                    let Some(end_off) = max_ov_slot
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(row_bytes))
                    else {
                        return Ok(DirectStageOutcome::Fallback);
                    };
                    if max_ov_slot
                        .checked_add(1)
                        .is_none_or(|slots| slots > self.direct_max_slots)
                        || end_off > target.capacity
                        || (target.alloc_size != 0
                            && target
                                .offset
                                .checked_add(end_off)
                                .is_none_or(|e| e > target.alloc_size))
                    {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                    contract_grammar_idx = Some(g_idx);
                } else {
                    let Some(ref ext) = extras.external_grammar_mask else {
                        return Ok(DirectStageOutcome::Fallback);
                    };
                    let Some(end_off) = max_ov_slot
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(row_bytes))
                    else {
                        return Ok(DirectStageOutcome::Fallback);
                    };
                    if end_off > ext.capacity {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                    ext_grammar_target = Some((ext, row_bytes));
                }
                sorted_grammar = Some(sorted);
            }

            if !overrides.pending_seeds.is_empty() {
                if ext_grammar_target.is_some() && !extras.external_pair_disjoint {
                    return Ok(DirectStageOutcome::Fallback);
                }
                let Some(ref ext) = extras.external_pending_token else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                let Some(sorted) = SortedSlotMap::from_slots(overrides.pending_seeds.len(), |i| {
                    overrides.pending_seeds[i].0
                }) else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                let max_seed_slot = sorted.max_slot().unwrap_or(0) as u64;
                let Some(end_off) = max_seed_slot.checked_add(1).and_then(|n| n.checked_mul(8))
                else {
                    return Ok(DirectStageOutcome::Fallback);
                };
                if end_off > ext.capacity {
                    return Ok(DirectStageOutcome::Fallback);
                }
                ext_pending_target = Some(ext);
                sorted_seeds = Some(sorted);
            }
        }

        // Compute max physical slot, build wave SlotMask for slots < 512,
        // verify non-negative slots (and non-empty page tables when required),
        // and detect whether lanes are already strictly ascending by slot in
        // one single pass.
        let lanes = ctx.lanes;
        let mut max_slot = 0u64;
        let mut slots_ascending = true;
        let mut prev_slot = -1i64;
        let mut wave_mask = SlotMask::EMPTY;
        let has_page_table = self.direct_has_page_table;
        for lane in lanes {
            if lane.slot < 0 || (has_page_table && lane.pages.is_empty()) {
                return Ok(DirectStageOutcome::Fallback);
            }
            if lane.slot <= prev_slot {
                slots_ascending = false;
            }
            prev_slot = lane.slot;
            let slot_u64 = lane.slot as u64;
            max_slot = max_slot.max(slot_u64);
            if slot_u64 < SlotMask::CAPACITY as u64 {
                wave_mask.set(slot_u64 as usize);
            }
        }
        let wave_slot_mask = (max_slot < SlotMask::CAPACITY as u64).then_some(wave_mask);

        // O(1) capacity & pairwise-disjoint VA proof against compile-time caps
        // computed once in `CompiledGraphStage::compile`.
        let live_n = lanes.len();
        let out_submission_rows = if ctx.padded_submission_rows {
            usize::try_from(ctx.concurrency.max(1))
                .unwrap_or(usize::MAX)
                .max(live_n)
        } else {
            live_n
        };
        if out_submission_rows == usize::MAX
            || out_submission_rows > self.direct_max_submission_rows
            || max_slot
                .checked_add(1)
                .is_none_or(|slots| slots > self.direct_max_slots)
        {
            return Ok(DirectStageOutcome::Fallback);
        }

        if self.direct_page_table_needs_len_check {
            for &entry in &self.va_order {
                let VaOrderEntry::Input(idx) = entry else {
                    continue;
                };
                let compiled = &self.inputs[idx];
                if compiled.indexing != indexing::REQUEST_ROW
                    || compiled.source != ValueSource::PageTable
                {
                    continue;
                }
                let target = compiled
                    .target
                    .as_ref()
                    .expect("validated direct target exists");
                for lane in lanes {
                    let n = lane
                        .pages
                        .len()
                        .saturating_sub(target.page_offset)
                        .min(target.row as usize);
                    let Some(nb) = (n as u64).checked_mul(4) else {
                        return Ok(DirectStageOutcome::Fallback);
                    };
                    if nb > target.capacity {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                }
            }
        }

        let sorted_grammar_ref = sorted_grammar
            .as_ref()
            .map_or(SortedSlotsRef::Empty, SortedSlotMap::as_ref);
        let sorted_seeds_ref = sorted_seeds
            .as_ref()
            .map_or(SortedSlotsRef::Empty, SortedSlotMap::as_ref);

        // Avoid initializing any stack sort buffer on steady-state ascending
        // waves by dispatching directly with `OrderSlice::Ascending`.
        if slots_ascending {
            self.emit_direct_speculative_ordered(
                contract,
                ctx,
                overrides,
                out_submission_rows,
                max_slot,
                wave_slot_mask,
                OrderSlice::Ascending,
                contract_grammar_idx,
                ext_grammar_target,
                sorted_grammar_ref,
                ext_pending_target,
                sorted_seeds_ref,
                scratch,
                sink,
            )
        } else if lanes.len() <= INLINE_LANES_SMALL && max_slot <= PACKED_KEY_MAX_SLOT {
            let mut stack_keys = [0u64; INLINE_LANES_SMALL];
            for (i, lane) in lanes.iter().enumerate() {
                stack_keys[i] = ((lane.slot as u64) << 16) | (i as u64);
            }
            let keys = &mut stack_keys[..lanes.len()];
            keys.sort_unstable();
            if keys.windows(2).any(|w| (w[0] >> 16) == (w[1] >> 16)) {
                return Ok(DirectStageOutcome::Fallback);
            }
            self.emit_direct_speculative_ordered(
                contract,
                ctx,
                overrides,
                out_submission_rows,
                max_slot,
                wave_slot_mask,
                OrderSlice::Packed(keys),
                contract_grammar_idx,
                ext_grammar_target,
                sorted_grammar_ref,
                ext_pending_target,
                sorted_seeds_ref,
                scratch,
                sink,
            )
        } else if lanes.len() <= INLINE_LANES && max_slot <= PACKED_KEY_MAX_SLOT {
            let mut stack_keys = [0u64; INLINE_LANES];
            for (i, lane) in lanes.iter().enumerate() {
                stack_keys[i] = ((lane.slot as u64) << 16) | (i as u64);
            }
            let keys = &mut stack_keys[..lanes.len()];
            keys.sort_unstable();
            if keys.windows(2).any(|w| (w[0] >> 16) == (w[1] >> 16)) {
                return Ok(DirectStageOutcome::Fallback);
            }
            self.emit_direct_speculative_ordered(
                contract,
                ctx,
                overrides,
                out_submission_rows,
                max_slot,
                wave_slot_mask,
                OrderSlice::Packed(keys),
                contract_grammar_idx,
                ext_grammar_target,
                sorted_grammar_ref,
                ext_pending_target,
                sorted_seeds_ref,
                scratch,
                sink,
            )
        } else if lanes.len() <= 65_536 && max_slot <= PACKED_KEY_MAX_SLOT {
            let mut heap_keys: Vec<u64> = lanes
                .iter()
                .enumerate()
                .map(|(i, lane)| ((lane.slot as u64) << 16) | (i as u64))
                .collect();
            heap_keys.sort_unstable();
            if heap_keys.windows(2).any(|w| (w[0] >> 16) == (w[1] >> 16)) {
                return Ok(DirectStageOutcome::Fallback);
            }
            self.emit_direct_speculative_ordered(
                contract,
                ctx,
                overrides,
                out_submission_rows,
                max_slot,
                wave_slot_mask,
                OrderSlice::Packed(&heap_keys),
                contract_grammar_idx,
                ext_grammar_target,
                sorted_grammar_ref,
                ext_pending_target,
                sorted_seeds_ref,
                scratch,
                sink,
            )
        } else {
            let mut heap_order: Vec<usize> = (0..lanes.len()).collect();
            heap_order.sort_unstable_by_key(|&i| lanes[i].slot);
            if heap_order
                .windows(2)
                .any(|w| lanes[w[0]].slot == lanes[w[1]].slot)
            {
                return Ok(DirectStageOutcome::Fallback);
            }
            self.emit_direct_speculative_ordered(
                contract,
                ctx,
                overrides,
                out_submission_rows,
                max_slot,
                wave_slot_mask,
                OrderSlice::Indices(&heap_order),
                contract_grammar_idx,
                ext_grammar_target,
                sorted_grammar_ref,
                ext_pending_target,
                sorted_seeds_ref,
                scratch,
                sink,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_direct_speculative_ordered<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        overrides: DirectSpecOverrides<'_>,
        out_submission_rows: usize,
        max_slot: u64,
        wave_slot_mask: Option<SlotMask>,
        lane_order: OrderSlice<'_>,
        contract_grammar_idx: Option<usize>,
        ext_grammar_target: Option<(&ExternalSpecTarget, u64)>,
        sorted_grammar_ref: SortedSlotsRef<'_>,
        ext_pending_target: Option<&ExternalSpecTarget>,
        sorted_seeds_ref: SortedSlotsRef<'_>,
        scratch: &mut Vec<u8>,
        sink: &mut impl DirectSpecSink<E>,
    ) -> Result<DirectStageOutcome, E> {
        let lanes = ctx.lanes;
        let has_externals = ext_grammar_target.is_some() || ext_pending_target.is_some();
        let mut total_bytes = 0usize;
        for (pos, &entry) in self.va_order.iter().enumerate() {
            if has_externals {
                emit_externals_at_pos(
                    pos,
                    ext_grammar_target,
                    sorted_grammar_ref,
                    overrides.grammar_masks,
                    ext_pending_target,
                    sorted_seeds_ref,
                    overrides.pending_seeds,
                    sink,
                )?;
            }
            match entry {
                VaOrderEntry::SubmissionSequence => {
                    let Some(ref t) = self.submission_sequence else {
                        continue;
                    };
                    let bytes = ctx.seq.to_le_bytes();
                    total_bytes = total_bytes.saturating_add(bytes.len());
                    sink.emit(StagedWrite {
                        buffer: t.name,
                        alloc: &t.device,
                        alloc_va: t.alloc_va,
                        alloc_size: t.alloc_size,
                        offset: t.offset,
                        addr: t.alloc_va + t.offset,
                        payload: StagedPayload::Bytes(&bytes),
                    })?;
                }
                VaOrderEntry::FrameIndex => {
                    let Some(ref t) = self.frame_index else {
                        continue;
                    };
                    let bytes = (self.completion_frame(ctx.seq) as i32).to_le_bytes();
                    total_bytes = total_bytes.saturating_add(bytes.len());
                    sink.emit(StagedWrite {
                        buffer: t.name,
                        alloc: &t.device,
                        alloc_va: t.alloc_va,
                        alloc_size: t.alloc_size,
                        offset: t.offset,
                        addr: t.alloc_va + t.offset,
                        payload: StagedPayload::Bytes(&bytes),
                    })?;
                }
                VaOrderEntry::Input(idx) => {
                    let compiled = &self.inputs[idx];
                    let input = &contract.inputs[compiled.input_idx];
                    let target = compiled
                        .target
                        .as_ref()
                        .expect("validated direct target exists");
                    let written =
                        if contract_grammar_idx == Some(idx) && !sorted_grammar_ref.is_empty() {
                            let row_bytes = target.row_bytes.expect("validated row_bytes");
                            let slots_bound = max_slot.saturating_add(1);
                            let skip_uniform =
                                if target_fits_alloc_for_slots(target, row_bytes, slots_bound) {
                                    sink.uniform_table_mask(
                                        &input.name,
                                        target.alloc_va + target.offset,
                                        row_bytes as usize,
                                        slots_bound,
                                        0xFF,
                                    )
                                } else {
                                    SlotMask::EMPTY
                                };
                            emit_contract_grammar_mask_with_overrides(
                                target,
                                input,
                                lanes,
                                lane_order,
                                sorted_grammar_ref,
                                overrides.grammar_masks,
                                skip_uniform,
                                sink,
                            )?
                        } else {
                            emit_direct_input_to_sink(
                                compiled,
                                target,
                                input,
                                ctx,
                                self.state_rows_per_request,
                                out_submission_rows,
                                max_slot,
                                wave_slot_mask,
                                lane_order,
                                scratch,
                                sink,
                            )?
                        };
                    total_bytes = total_bytes.saturating_add(written);
                }
            }
        }
        if has_externals {
            emit_externals_at_pos(
                self.va_order.len(),
                ext_grammar_target,
                sorted_grammar_ref,
                overrides.grammar_masks,
                ext_pending_target,
                sorted_seeds_ref,
                overrides.pending_seeds,
                sink,
            )?;
        }

        Ok(DirectStageOutcome::Staged(DirectStageSummary {
            total_bytes,
            completion_frame: self.completion_frame(ctx.seq),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::contract::{CacheContract, ContractInput, GraphContract};
    use crate::plan::{Allocation, BufferBinding, LoadPlan};
    use crate::stage::Sampling;
    use crate::stage_contract::{
        indexing, plan_graph_skip_resident_masks, CompiledGraphStage, DirectSpecOverrides,
        DirectStageOutcome, Lane, SlotMask, StageCtx, StagedPayload, SPECULATIVE_KIND,
    };

    fn make_spec_contract_and_plan(
        bind_grammar_mask: bool,
        pending_before_grammar: bool,
        overlap_external: bool,
        conc: u64,
        mask_words: u64,
    ) -> (GraphContract, LoadPlan, CacheContract) {
        let mut buffers = Vec::new();
        let mut off = 0x1000u64;
        let mut add = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64, back: u64| {
            let cur = off.saturating_sub(back);
            buffers.push(BufferBinding {
                name: name.to_string(),
                capacity: cap,
                dtype: dtype.to_string(),
                shape,
                device: Some("device-0".to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
            off = (cur + cap.max(64) + 63) & !63;
        };

        add("row_slot_ids", "int32", vec![conc], conc * 4, 0);
        add("row_generations", "int64", vec![conc], conc * 8, 0);
        add("live_rows", "int32", vec![1], 4, 0);
        add("sample_enabled", "int32", vec![conc], conc * 4, 0);
        add(
            crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
            "int32",
            vec![conc],
            conc * 4,
            0,
        );
        add("request_state_rows", "int64", vec![conc, 8], conc * 64, 0);
        add("page_tables", "int32", vec![conc, 16], conc * 64, 0);

        let mask_cap = conc * mask_words * 4;
        let pend_cap = conc * 8;
        let overlap_back = if overlap_external { 64 } else { 0 };
        if pending_before_grammar {
            add("request_pending_token", "int64", vec![conc], pend_cap, 0);
            add(
                "sampling_grammar_mask",
                "int32",
                vec![conc, mask_words],
                mask_cap,
                overlap_back,
            );
        } else {
            add(
                "sampling_grammar_mask",
                "int32",
                vec![conc, mask_words],
                mask_cap,
                0,
            );
            add(
                "request_pending_token",
                "int64",
                vec![conc],
                pend_cap,
                overlap_back,
            );
        }

        add(
            "completion_records",
            "int64",
            vec![2, conc, 32],
            2 * conc * 32 * 8,
            0,
        );
        add("submission_sequence", "int64", vec![1], 8, 0);
        add("frame_index", "int32", vec![1], 4, 0);

        let mut inputs = vec![
            ContractInput {
                name: "row_slot_ids".into(),
                source: 2,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "row_generations".into(),
                source: 3,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "live_rows".into(),
                source: 4,
                indexing: indexing::SCALAR,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "sample_enabled".into(),
                source: 6,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.into(),
                source: crate::contract::SPECULATIVE_PREFIX_LIMIT,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "request_state_rows".into(),
                source: 15,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "page_tables".into(),
                source: 14,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
        ];
        if bind_grammar_mask {
            inputs.push(ContractInput {
                name: "sampling_grammar_mask".into(),
                source: 29,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            });
        }

        let contract = GraphContract {
            name: "narrow-packed-proposal8x8-drafts7".into(),
            kind: SPECULATIVE_KIND,
            inputs,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: Some("request_pending_token".into()),
        };
        let total_size = (off + 4096) & !4095;
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "device-0".into(),
                va: 0x7f00_0000_0000,
                size: total_size,
                declared: total_size,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency: conc,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        (contract, plan, CacheContract::default())
    }

    fn collect_direct_vram(
        compiled: &CompiledGraphStage,
        contract: &GraphContract,
        ctx: &StageCtx<'_>,
        overrides: DirectSpecOverrides<'_>,
    ) -> Result<(BTreeMap<u64, u8>, usize), DirectStageOutcome> {
        let mut scratch = Vec::new();
        let mut vram = BTreeMap::new();
        let mut prev_end = 0u64;
        let outcome = compiled
            .stage_direct_speculative_va_ordered_with_overrides(
                contract,
                ctx,
                overrides,
                &mut scratch,
                |w| -> Result<(), ()> {
                    let len = w.payload.byte_len();
                    if len == 0 {
                        return Ok(());
                    }
                    let va = w.alloc_va + w.offset;
                    assert!(
                        va >= prev_end,
                        "non-monotonic or overlapping VA: {va:#x} < {prev_end:#x} ({})",
                        w.buffer
                    );
                    prev_end = va + len as u64;
                    match w.payload {
                        StagedPayload::Bytes(bytes) => {
                            for (i, &b) in bytes.iter().enumerate() {
                                vram.insert(va + i as u64, b);
                            }
                        }
                        StagedPayload::Uniform { byte, len } => {
                            for i in 0..len {
                                vram.insert(va + i as u64, byte);
                            }
                        }
                        StagedPayload::LeI32s(vals) => {
                            for (idx, &v) in vals.iter().enumerate() {
                                for (j, b) in v.to_le_bytes().into_iter().enumerate() {
                                    vram.insert(va + (idx * 4 + j) as u64, b);
                                }
                            }
                        }
                        StagedPayload::LeU32s(vals) => {
                            for (idx, &v) in vals.iter().enumerate() {
                                for (j, b) in v.to_le_bytes().into_iter().enumerate() {
                                    vram.insert(va + (idx * 4 + j) as u64, b);
                                }
                            }
                        }
                        StagedPayload::LeU32sAsI64(_) => unreachable!(),
                    }
                    Ok(())
                },
            )
            .unwrap();
        match outcome {
            DirectStageOutcome::Staged(summary) => Ok((vram, summary.total_bytes)),
            other => Err(other),
        }
    }

    fn collect_reference_vram(
        contract: &GraphContract,
        plan: &LoadPlan,
        ctx: &StageCtx<'_>,
        overrides: DirectSpecOverrides<'_>,
    ) -> BTreeMap<u64, u8> {
        let mut skip = SlotMask::EMPTY;
        for &(slot, _) in overrides.grammar_masks {
            skip.set(slot);
        }
        let planned = plan_graph_skip_resident_masks(contract, plan, ctx, 0, skip);
        let mut vram = BTreeMap::new();
        for w in &planned.writes {
            match w.data.as_deref() {
                Some(bytes) => {
                    for (i, &b) in bytes.iter().enumerate() {
                        vram.insert(w.addr + i as u64, b);
                    }
                }
                None => {
                    for i in 0..w.len {
                        vram.insert(w.addr + i as u64, 0);
                    }
                }
            }
        }
        if !overrides.grammar_masks.is_empty() {
            let b = plan
                .buffers
                .iter()
                .find(|b| b.name == "sampling_grammar_mask")
                .unwrap();
            let a = plan
                .allocations
                .iter()
                .find(|a| Some(a.name.as_str()) == b.device.as_deref())
                .unwrap();
            let base = a.va + b.offset.unwrap();
            let row_bytes = (overrides.grammar_words * 4) as u64;
            for &(slot, mask) in overrides.grammar_masks {
                let va = base + (slot as u64) * row_bytes;
                for (idx, &word) in mask.iter().enumerate() {
                    for (j, byte) in word.to_le_bytes().into_iter().enumerate() {
                        vram.insert(va + (idx * 4 + j) as u64, byte);
                    }
                }
            }
        }
        if !overrides.pending_seeds.is_empty() {
            let b = plan
                .buffers
                .iter()
                .find(|b| b.name == "request_pending_token")
                .unwrap();
            let a = plan
                .allocations
                .iter()
                .find(|a| Some(a.name.as_str()) == b.device.as_deref())
                .unwrap();
            let base = a.va + b.offset.unwrap();
            for &(slot, tok) in overrides.pending_seeds {
                let va = base + (slot as u64) * 8;
                for (j, byte) in i64::from(tok).to_le_bytes().into_iter().enumerate() {
                    vram.insert(va + j as u64, byte);
                }
            }
        }
        vram
    }

    #[test]
    fn direct_spec_overrides_match_reference_for_contract_and_external_masks_and_pending_seeds() {
        let mask_words = 16usize;
        let mask_a: Vec<u32> = (0..mask_words).map(|i| 0xA500_0000 ^ (i as u32)).collect();
        let mask_b: Vec<u32> = vec![u32::MAX; mask_words];
        let mask_c: Vec<u32> = (0..mask_words).map(|i| 1u32 << (i % 32)).collect();

        for bind_grammar in [true, false] {
            for pending_before_grammar in [true, false] {
                let (contract, plan, cache) = make_spec_contract_and_plan(
                    bind_grammar,
                    pending_before_grammar,
                    false,
                    16,
                    mask_words as u64,
                );
                let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
                let pages0 = [10i32, 11, 12];
                let pages1 = [20i32, 21];
                let pages2 = [30i32, 31, 32, 33];
                let pages3 = [40i32];
                let toks = [1u32, 2, 3, 4];
                // Permuted physical slots (7, 1, 9, 3) with holes.
                let lanes = [
                    Lane {
                        slot: 7,
                        generation: 11,
                        consumed: 100,
                        pending: 55,
                        tokens: &toks[..4],
                        pages: &pages0,
                        state_slot: 8,
                        seed: 1,
                        top_k: 20,
                        sample: true,
                        eos_count: 1,
                    },
                    Lane {
                        slot: 1,
                        generation: 12,
                        consumed: 200,
                        pending: 66,
                        tokens: &toks[..2],
                        pages: &pages1,
                        state_slot: 2,
                        seed: 2,
                        top_k: 20,
                        sample: true,
                        eos_count: 1,
                    },
                    Lane {
                        slot: 9,
                        generation: 13,
                        consumed: 300,
                        pending: 77,
                        tokens: &toks[..3],
                        pages: &pages2,
                        state_slot: 10,
                        seed: 3,
                        top_k: 20,
                        sample: true,
                        eos_count: 1,
                    },
                    Lane {
                        slot: 3,
                        generation: 14,
                        consumed: 400,
                        pending: 88,
                        tokens: &toks[..1],
                        pages: &pages3,
                        state_slot: 4,
                        seed: 4,
                        top_k: 20,
                        sample: true,
                        eos_count: 1,
                    },
                ];
                let sampling = Sampling::default();
                let ctx = StageCtx {
                    slot: lanes[0].slot,
                    generation: lanes[0].generation,
                    seq: 42,
                    tokens: &[],
                    prompt: &[],
                    positions_start: 0,
                    consumed: lanes[0].consumed,
                    snapshot_consumed: lanes[0].consumed,
                    pending: lanes[0].pending,
                    pages: lanes[0].pages,
                    state_slot: lanes[0].state_slot,
                    execution_rows: 1,
                    snapshot_slot: lanes[0].state_slot,
                    prefix_slot: -1,
                    concurrency: 8,
                    lanes: &lanes,
                    compact_request_rows: false,
                    padded_submission_rows: true,
                    cache: Some(&cache),
                    image: None,
                    images: &[],
                    feature_slot: -1,
                    feature_offset: 0,
                    image_token: crate::stage::IMAGE_TOKEN,
                    audio: None,
                    audio_feature_slot: -1,
                    audio_feature_offset: 0,
                    audio_token: 0,
                    sampling: &sampling,
                    max_new_tokens: 64,
                    eos_ids: &[2],
                    eos_count: 1,
                    sample: true,
                    grammar: None,
                };
                // Unsorted override slots (including out-of-lane slot 12 on contract-bound path).
                let grammar_masks: &[(usize, &[u32])] =
                    &[(9, &mask_a), (1, &mask_b), (12, &mask_c)];
                let pending_seeds: &[(usize, u32)] = &[(7, 9001), (1, 4242)];
                let overrides = DirectSpecOverrides {
                    grammar_words: mask_words,
                    grammar_masks,
                    pending_seeds,
                };

                let (got, total_bytes) = collect_direct_vram(&compiled, &contract, &ctx, overrides)
                    .expect("overrides must stay on direct path");
                let want = collect_reference_vram(&contract, &plan, &ctx, overrides);
                assert_eq!(
                    got, want,
                    "VRAM mismatch bind_grammar={bind_grammar} pending_before={pending_before_grammar}"
                );
                let (_, base_bytes) =
                    collect_direct_vram(&compiled, &contract, &ctx, DirectSpecOverrides::default())
                        .unwrap();
                assert_eq!(
                    total_bytes, base_bytes,
                    "contract byte accounting must match un-overridden contract bytes"
                );
            }
        }
    }

    #[test]
    fn direct_spec_overrides_handle_wide_c512_heap_sort_and_fail_closed_on_invalid_cases() {
        let mask_words = 8usize;
        let conc = 128u64;
        let (contract, plan, cache) =
            make_spec_contract_and_plan(false, false, false, conc, mask_words as u64);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let pages = [1i32, 2];
        let toks = [7u32];
        // 80 lanes (> INLINE_OVERRIDES = 64) in reverse slot order to exercise heap sort.
        let lanes: Vec<Lane<'_>> = (0..80)
            .rev()
            .map(|s| Lane {
                slot: s as i64,
                generation: 1,
                consumed: 10,
                pending: 5,
                tokens: &toks,
                pages: &pages,
                state_slot: (s + 1) as i64,
                seed: s as u64,
                top_k: 20,
                sample: true,
                eos_count: 1,
            })
            .collect();
        let sampling = Sampling::default();
        let ctx = StageCtx {
            slot: lanes[0].slot,
            generation: 1,
            seq: 9,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 10,
            snapshot_consumed: 10,
            pending: 5,
            pages: &pages,
            state_slot: lanes[0].state_slot,
            execution_rows: 1,
            snapshot_slot: lanes[0].state_slot,
            prefix_slot: -1,
            concurrency: conc,
            lanes: &lanes,
            compact_request_rows: false,
            padded_submission_rows: true,
            cache: Some(&cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: crate::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 64,
            eos_ids: &[2],
            eos_count: 1,
            sample: true,
            grammar: None,
        };
        let mask_vecs: Vec<Vec<u32>> = (0..80)
            .map(|i| vec![0xF000_0000 ^ (i as u32); mask_words])
            .collect();
        let grammar_masks: Vec<(usize, &[u32])> = (0..80)
            .rev()
            .map(|i| (i, mask_vecs[i].as_slice()))
            .collect();
        let pending_seeds: Vec<(usize, u32)> =
            (0..80).rev().map(|i| (i, 1000 + i as u32)).collect();
        let overrides = DirectSpecOverrides {
            grammar_words: mask_words,
            grammar_masks: &grammar_masks,
            pending_seeds: &pending_seeds,
        };
        let (got, _) = collect_direct_vram(&compiled, &contract, &ctx, overrides)
            .expect("80-slot C512 overrides must succeed via heap sort");
        let want = collect_reference_vram(&contract, &plan, &ctx, overrides);
        assert_eq!(got, want);

        // Duplicate grammar slot -> Fallback.
        let dup_grammar = DirectSpecOverrides {
            grammar_words: mask_words,
            grammar_masks: &[(3, mask_vecs[0].as_slice()), (3, mask_vecs[1].as_slice())],
            pending_seeds: &[],
        };
        assert_eq!(
            collect_direct_vram(&compiled, &contract, &ctx, dup_grammar).unwrap_err(),
            DirectStageOutcome::Fallback
        );

        // Duplicate pending slot -> Fallback.
        let dup_pending = DirectSpecOverrides {
            grammar_words: 0,
            grammar_masks: &[],
            pending_seeds: &[(5, 1), (5, 2)],
        };
        assert_eq!(
            collect_direct_vram(&compiled, &contract, &ctx, dup_pending).unwrap_err(),
            DirectStageOutcome::Fallback
        );

        // Wrong mask width -> Fallback.
        let bad_width = DirectSpecOverrides {
            grammar_words: mask_words + 1,
            grammar_masks: &[(0, mask_vecs[0].as_slice())],
            pending_seeds: &[],
        };
        assert_eq!(
            collect_direct_vram(&compiled, &contract, &ctx, bad_width).unwrap_err(),
            DirectStageOutcome::Fallback
        );

        // Out-of-capacity slot -> Fallback.
        let oob_slot = DirectSpecOverrides {
            grammar_words: mask_words,
            grammar_masks: &[(conc as usize, mask_vecs[0].as_slice())],
            pending_seeds: &[],
        };
        assert_eq!(
            collect_direct_vram(&compiled, &contract, &ctx, oob_slot).unwrap_err(),
            DirectStageOutcome::Fallback
        );

        // Overlapping external grammar & pending buffers: either alone succeeds,
        // both together fall back cleanly.
        let (ov_contract, ov_plan, ov_cache) =
            make_spec_contract_and_plan(false, true, true, 16, mask_words as u64);
        let ov_compiled = CompiledGraphStage::compile(&ov_contract, &ov_plan, Some(&ov_cache));
        let ov_lanes = [lanes[lanes.len() - 1]];
        let mut ov_ctx = ctx.clone();
        ov_ctx.lanes = &ov_lanes;
        ov_ctx.concurrency = 16;
        ov_ctx.cache = Some(&ov_cache);
        let both_ov = DirectSpecOverrides {
            grammar_words: mask_words,
            grammar_masks: &[(0, mask_vecs[0].as_slice())],
            pending_seeds: &[(0, 99)],
        };
        assert_eq!(
            collect_direct_vram(&ov_compiled, &ov_contract, &ov_ctx, both_ov).unwrap_err(),
            DirectStageOutcome::Fallback
        );
    }

    #[test]
    fn direct_spec_c512_unsorted_inline_and_sorted_slot_map_tiers_match_reference() {
        // 1) SortedSlotMap unit parity across Empty, PackedSmall (<=128),
        //    HeapPacked (129..=65536), HeapPairs (slot > PACKED_KEY_MAX_SLOT),
        //    and duplicate rejection.
        let empty = super::SortedSlotMap::from_slots(0, |_| unreachable!()).unwrap();
        assert!(empty.as_ref().is_empty());
        assert_eq!(empty.max_slot(), None);

        let small_slots: Vec<usize> = (0..128).rev().map(|i| i * 3 + 1).collect();
        let small =
            super::SortedSlotMap::from_slots(small_slots.len(), |i| small_slots[i]).unwrap();
        assert!(matches!(small, super::SortedSlotMap::PackedSmall { .. }));
        assert_eq!(small.max_slot(), Some(127 * 3 + 1));
        assert_eq!(small.as_ref().get(0), Some((1, 127)));
        assert_eq!(small.as_ref().get(127), Some((127 * 3 + 1, 0)));

        let heap_slots: Vec<usize> = (0..200).rev().map(|i| i * 2).collect();
        let heap = super::SortedSlotMap::from_slots(heap_slots.len(), |i| heap_slots[i]).unwrap();
        assert!(matches!(heap, super::SortedSlotMap::HeapPacked(_)));
        assert_eq!(heap.max_slot(), Some(398));
        assert_eq!(heap.as_ref().get(0), Some((0, 199)));

        // Duplicate in HeapPacked tier (>128) must return None.
        let mut dup_heap = heap_slots.clone();
        dup_heap[150] = dup_heap[10];
        assert!(super::SortedSlotMap::from_slots(dup_heap.len(), |i| dup_heap[i]).is_none());

        // Slot wider than 48 bits falls back cleanly to HeapPairs.
        #[cfg(target_pointer_width = "64")]
        {
            let huge = (super::PACKED_KEY_MAX_SLOT as usize) + 7;
            let pairs_slots = [huge, 5, 19];
            let pairs =
                super::SortedSlotMap::from_slots(pairs_slots.len(), |i| pairs_slots[i]).unwrap();
            assert!(matches!(pairs, super::SortedSlotMap::HeapPairs(_)));
            assert_eq!(pairs.as_ref().get(0), Some((5, 1)));
            assert_eq!(pairs.as_ref().get(1), Some((19, 2)));
            assert_eq!(pairs.as_ref().get(2), Some((huge, 0)));
            assert_eq!(pairs.max_slot(), Some(huge));

            let dup_huge = [huge, 5, huge];
            assert!(super::SortedSlotMap::from_slots(dup_huge.len(), |i| dup_huge[i]).is_none());
        }

        // 2) End-to-end C=512 unsorted lanes + 200 reversed overrides match reference byte-exact.
        let mask_words = 8usize;
        let conc = 512u64;
        let (contract, plan, cache) =
            make_spec_contract_and_plan(true, false, false, conc, mask_words as u64);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let pages = [3i32, 4, 5];
        let toks = [11u32, 12];
        // Permute all 512 slots deterministically (`(i * 197 + 13) % 512`, gcd(197, 512) = 1).
        let lanes: Vec<Lane<'_>> = (0..512usize)
            .map(|i| {
                let s = (i * 197 + 13) % 512;
                Lane {
                    slot: s as i64,
                    generation: (i + 1) as i64,
                    consumed: 40 + (s as i64),
                    pending: 100 + (s as i64),
                    tokens: &toks,
                    pages: &pages,
                    state_slot: (s + 1) as i64,
                    seed: (s as u64) * 17 + 1,
                    top_k: 32,
                    sample: s % 3 != 0,
                    eos_count: 2,
                }
            })
            .collect();
        let sampling = Sampling::default();
        let ctx = StageCtx {
            slot: lanes[0].slot,
            generation: 1,
            seq: 17,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 40,
            snapshot_consumed: 40,
            pending: 100,
            pages: &pages,
            state_slot: lanes[0].state_slot,
            execution_rows: 1,
            snapshot_slot: lanes[0].state_slot,
            prefix_slot: -1,
            concurrency: conc,
            lanes: &lanes,
            compact_request_rows: false,
            padded_submission_rows: true,
            cache: Some(&cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: crate::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 64,
            eos_ids: &[2],
            eos_count: 1,
            sample: true,
            grammar: None,
        };
        let mask_vecs: Vec<Vec<u32>> = (0..200)
            .map(|i| vec![0xA5A5_0000 ^ (i as u32); mask_words])
            .collect();
        let grammar_masks: Vec<(usize, &[u32])> = (0..200)
            .rev()
            .map(|i| ((i * 2 + 1) % 512, mask_vecs[i].as_slice()))
            .collect();
        let pending_seeds: Vec<(usize, u32)> = (0..128)
            .rev()
            .map(|i| ((i * 3 + 2) % 512, 5000 + i as u32))
            .collect();
        let overrides = DirectSpecOverrides {
            grammar_words: mask_words,
            grammar_masks: &grammar_masks,
            pending_seeds: &pending_seeds,
        };
        let (got, _) = collect_direct_vram(&compiled, &contract, &ctx, overrides)
            .expect("C=512 unsorted direct spec with 200 masks & 128 seeds must succeed");
        let want = collect_reference_vram(&contract, &plan, &ctx, overrides);
        assert_eq!(got, want);

        // Duplicate lane slot at C=512 must fall back cleanly.
        let mut dup_lanes = lanes.clone();
        dup_lanes[400].slot = dup_lanes[10].slot;
        let mut dup_ctx = ctx.clone();
        dup_ctx.lanes = &dup_lanes;
        assert_eq!(
            collect_direct_vram(
                &compiled,
                &contract,
                &dup_ctx,
                DirectSpecOverrides::default(),
            )
            .unwrap_err(),
            DirectStageOutcome::Fallback
        );
    }

    #[test]
    fn write_submission_scalars_matches_reference_across_widths_and_paddings() {
        let pages = [1i32];
        let toks = [7u32];
        let lanes: Vec<Lane<'_>> = (0..17)
            .map(|i| Lane {
                slot: i * 5 - 3,
                generation: 100 + i,
                consumed: i * 11,
                pending: i,
                tokens: &toks,
                pages: &pages,
                state_slot: i,
                seed: i as u64,
                top_k: 20,
                sample: i % 2 == 0,
                eos_count: 1,
            })
            .collect();
        let mut scratch = vec![0xAAu8; 256];
        for width in [1u64, 4, 8] {
            for out_rows in [17usize, 32] {
                for padding in [0i64, -1, 42, -999] {
                    super::write_submission_scalars(
                        &mut scratch,
                        width,
                        &lanes,
                        out_rows,
                        padding,
                        |l| l.slot,
                    );
                    let mut want = Vec::with_capacity(out_rows * width as usize);
                    for l in &lanes {
                        match width {
                            8 => want.extend_from_slice(&l.slot.to_le_bytes()),
                            4 => want.extend_from_slice(&(l.slot as i32).to_le_bytes()),
                            1 => want.push(l.slot as u8),
                            _ => unreachable!(),
                        }
                    }
                    for _ in lanes.len()..out_rows {
                        match width {
                            8 => want.extend_from_slice(&padding.to_le_bytes()),
                            4 => want.extend_from_slice(&(padding as i32).to_le_bytes()),
                            1 => want.push(padding as u8),
                            _ => unreachable!(),
                        }
                    }
                    assert_eq!(
                        scratch, want,
                        "mismatch width={width} out_rows={out_rows} padding={padding}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for C=64/C=512 unsorted direct spec staging & submission scalars"]
    fn bench_direct_spec_c512_unsorted_and_scalars() {
        let mask_words = 16usize;
        let conc = 512u64;
        let (contract, plan, cache) =
            make_spec_contract_and_plan(true, false, false, conc, mask_words as u64);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let pages = [1i32, 2, 3, 4];
        let toks = [7u32];
        let lanes: Vec<Lane<'_>> = (0..512usize)
            .map(|i| {
                let s = (i * 197 + 13) % 512;
                Lane {
                    slot: s as i64,
                    generation: (i + 1) as i64,
                    consumed: 40 + (s as i64),
                    pending: 100 + (s as i64),
                    tokens: &toks,
                    pages: &pages,
                    state_slot: (s + 1) as i64,
                    seed: (s as u64) * 17 + 1,
                    top_k: 32,
                    sample: true,
                    eos_count: 1,
                }
            })
            .collect();
        let mask_vecs: Vec<Vec<u32>> = (0..128)
            .map(|i| vec![0xF0F0_0000 ^ (i as u32); mask_words])
            .collect();
        let grammar_masks: Vec<(usize, &[u32])> = (0..128)
            .rev()
            .map(|i| ((i * 3 + 1) % 512, mask_vecs[i].as_slice()))
            .collect();
        let sampling = Sampling::default();
        let ctx512 = StageCtx {
            slot: lanes[0].slot,
            generation: 1,
            seq: 1,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 40,
            snapshot_consumed: 40,
            pending: 100,
            pages: &pages,
            state_slot: lanes[0].state_slot,
            execution_rows: 1,
            snapshot_slot: lanes[0].state_slot,
            prefix_slot: -1,
            concurrency: conc,
            lanes: &lanes,
            compact_request_rows: false,
            padded_submission_rows: true,
            cache: Some(&cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: crate::stage::IMAGE_TOKEN,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 64,
            eos_ids: &[2],
            eos_count: 1,
            sample: true,
            grammar: None,
        };
        let overrides = DirectSpecOverrides {
            grammar_words: mask_words,
            grammar_masks: &grammar_masks,
            pending_seeds: &[],
        };

        let mut scratch = Vec::with_capacity(4096);
        let iters = 2_000u32;
        for _ in 0..100 {
            let _ = compiled.stage_direct_speculative_va_ordered_with_overrides(
                &contract,
                std::hint::black_box(&ctx512),
                std::hint::black_box(overrides),
                &mut scratch,
                |w| -> Result<(), ()> {
                    std::hint::black_box(w.addr);
                    Ok(())
                },
            );
        }
        let t0 = std::time::Instant::now();
        let mut chk = 0u64;
        for _ in 0..iters {
            let out = compiled
                .stage_direct_speculative_va_ordered_with_overrides(
                    &contract,
                    std::hint::black_box(&ctx512),
                    std::hint::black_box(overrides),
                    &mut scratch,
                    |w| -> Result<(), ()> {
                        chk = chk.wrapping_add(w.addr);
                        Ok(())
                    },
                )
                .unwrap();
            std::hint::black_box(out);
        }
        let stage_ns = t0.elapsed().as_secs_f64() * 1e9 / f64::from(iters);

        // Paired A/B for `write_submission_scalars` (8-byte width, C=512) vs old extend loop.
        let sc_iters = 50_000u32;
        let mut s_new = Vec::with_capacity(4096);
        let mut s_old = Vec::with_capacity(4096);
        for _ in 0..500 {
            super::write_submission_scalars(
                &mut s_new,
                8,
                std::hint::black_box(&lanes),
                512,
                -1,
                |l| l.slot,
            );
        }
        let tn0 = std::time::Instant::now();
        for _ in 0..sc_iters {
            super::write_submission_scalars(
                &mut s_new,
                8,
                std::hint::black_box(&lanes),
                512,
                -1,
                |l| l.slot,
            );
            std::hint::black_box(&s_new);
        }
        let sc_new_ns = tn0.elapsed().as_secs_f64() * 1e9 / f64::from(sc_iters);

        let to0 = std::time::Instant::now();
        for _ in 0..sc_iters {
            s_old.clear();
            s_old.reserve(512 * 8);
            for l in std::hint::black_box(&lanes) {
                s_old.extend_from_slice(&l.slot.to_le_bytes());
            }
            std::hint::black_box(&s_old);
        }
        let sc_old_ns = to0.elapsed().as_secs_f64() * 1e9 / f64::from(sc_iters);
        assert_eq!(s_new, s_old);

        eprintln!(
            "BENCH_SPEC_DIRECT c512_unsorted_128masks_ns={stage_ns:.1} scalars_old_ns={sc_old_ns:.1} scalars_new_ns={sc_new_ns:.1} scalars_speedup={:.2}x chk={chk:016x}",
            sc_old_ns / sc_new_ns
        );
    }
}
