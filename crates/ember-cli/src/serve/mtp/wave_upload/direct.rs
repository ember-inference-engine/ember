//! Zero-allocation direct speculative wave packing into [`WaveUpload`].
//!
//! Streams a [`ember_core::stage_contract::CompiledGraphStage`]'s ascending
//! device-VA writes directly against [`WaveResident`] and into the pinned
//! `RoundUploadArena`, bypassing intermediate `Frame` / `FrameWrite` /
//! `String` / `Vec<u8>` allocations, `StagingIndex` map lookups, per-round VA
//! sorting, uniform mask allocation/scanning (`sampling_grammar_mask`,
//! `copy_grammar_mask`, `copy_*`), and page-table prefix serialization.

use anyhow::Result;
use ember_core::stage_contract::{
    CompiledGraphStage, DirectGrammarOverride, DirectGrammarRow, DirectSpecOverrides,
    DirectSpecSink, DirectStageOutcome, SlotMask, StagedPayload, StagedWrite,
};

#[cfg(target_endian = "little")]
use super::le_i32_bytes;
#[cfg(test)]
use super::resident_cache::EffectiveSpanCursor;
use super::resident_cache::ResidentCursor;
use super::{
    is_all_byte, is_resident_eligible, push_coalesced_copy, DeltaBytes, EffectiveRef, LookupView,
    PageableUploadOwner, PendingResidentOp, ResidentValue, WaveResident, WaveUpload,
};
use crate::contract_spec::SpecWaveInputs;
use crate::contract_stage::{
    kind, shared_sampling_inputs, with_validated_spec_stage_ctx, CompiledContractCache,
    PackageContracts, PrefillBatchLaneRef, Report, ResumeBatchLaneRef,
};
use crate::serve::Serving;
use crate::session::{RoundUploadArena, StagingIndex};

/// One packed piece staged by [`WaveUpload::pack_speculative_wave_compiled`].
#[derive(Clone, Copy)]
pub(super) enum DirectPiece {
    Bytes { va: u64, off: usize, len: usize },
    Uniform { va: u64, byte: u8, len: usize },
}

/// Little-endian `i32` slice equality against a byte shadow. On little-endian
/// targets compares directly via `memcmp`/`bcmp` with zero serialization; on
/// big-endian targets falls back to a 32-byte unrolled LE decode loop.
#[inline]
pub(super) fn eq_le_i32s(bytes: &[u8], vals: &[i32]) -> bool {
    #[cfg(target_endian = "little")]
    {
        bytes == le_i32_bytes(vals)
    }
    #[cfg(not(target_endian = "little"))]
    {
        if bytes.len() != vals.len().saturating_mul(4) {
            return false;
        }
        let (b_wide, b_tail) = bytes.as_chunks::<32>();
        let (v_wide, v_tail) = vals.as_chunks::<8>();
        for (bb, vv) in b_wide.iter().zip(v_wide) {
            let mut diff = 0u32;
            for (k, &v) in vv.iter().enumerate() {
                let o = k * 4;
                let w = i32::from_le_bytes([bb[o], bb[o + 1], bb[o + 2], bb[o + 3]]);
                diff |= (w ^ v) as u32;
            }
            if diff != 0 {
                return false;
            }
        }
        let (b_chunks, rem) = b_tail.as_chunks::<4>();
        debug_assert!(rem.is_empty());
        b_chunks
            .iter()
            .zip(v_tail)
            .all(|(&b, &v)| i32::from_le_bytes(b) == v)
    }
}

#[inline]
pub(super) fn append_le_i32s(dst: &mut Vec<u8>, vals: &[i32]) {
    #[cfg(target_endian = "little")]
    {
        dst.extend_from_slice(le_i32_bytes(vals));
    }
    #[cfg(not(target_endian = "little"))]
    {
        let start = dst.len();
        let add = vals.len() * 4;
        dst.resize(start + add, 0);
        for (slot, &v) in dst[start..].chunks_exact_mut(4).zip(vals) {
            slot.copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Borrow the device representation of a page-table row when the host already
/// stores it in ABI byte order. Only a big-endian host needs serialization.
#[inline]
fn page_table_bytes<'a>(vals: &'a [i32], _scratch: &'a mut Vec<u8>) -> &'a [u8] {
    #[cfg(target_endian = "little")]
    {
        le_i32_bytes(vals)
    }
    #[cfg(not(target_endian = "little"))]
    {
        _scratch.clear();
        append_le_i32s(_scratch, vals);
        _scratch
    }
}

/// Serialize `u32` token IDs as little-endian `i64` values into `scratch`.
#[inline]
fn u32s_as_i64_le_bytes<'a>(vals: &[u32], scratch: &'a mut Vec<u8>) -> &'a [u8] {
    scratch.clear();
    scratch.reserve(vals.len().saturating_mul(8));
    for &tok in vals {
        scratch.extend_from_slice(&u64::from(tok).to_le_bytes());
    }
    scratch.as_slice()
}

/// Borrow the device representation of a `u32` mask row (`sampling_grammar_mask`)
/// when the host already stores it in little-endian ABI byte order (zero copy,
/// enabling direct glibc AVX2 `memcmp` and `ALL_FF_PAGE` elision). Only a
/// big-endian host serializes into `_scratch`.
#[inline]
pub(super) fn mask_le_bytes<'a>(vals: &'a [u32], _scratch: &'a mut Vec<u8>) -> &'a [u8] {
    #[cfg(target_endian = "little")]
    {
        super::le_u32_bytes(vals)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let byte_len = vals.len().saturating_mul(4);
        _scratch.clear();
        _scratch.resize(byte_len, 0);
        for (dst, &v) in _scratch.chunks_exact_mut(4).zip(vals) {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        _scratch
    }
}

/// Single-pass staging sink writing directly into the pinned `RoundUploadArena`
/// on steady-state rounds (`spilled == false`), and transparently spilling to
/// `direct_bytes` / `direct_pieces` only on initial arena creation or capacity
/// growth.
struct DirectPackSink<'a> {
    arena: Option<&'a mut RoundUploadArena>,
    copies: &'a mut Vec<(u64, usize, usize)>,
    direct_bytes: &'a mut Vec<u8>,
    direct_pieces: &'a mut Vec<DirectPiece>,
    spilled: bool,
    total: usize,
}

impl<'a> DirectPackSink<'a> {
    #[inline]
    fn new(
        arena: Option<&'a mut RoundUploadArena>,
        copies: &'a mut Vec<(u64, usize, usize)>,
        direct_bytes: &'a mut Vec<u8>,
        direct_pieces: &'a mut Vec<DirectPiece>,
    ) -> Self {
        let spilled = arena.is_none();
        Self {
            arena,
            copies,
            direct_bytes,
            direct_pieces,
            spilled,
            total: 0,
        }
    }

    #[cold]
    fn spill_from_arena(&mut self) {
        if self.spilled {
            return;
        }
        if let Some(ref arena) = self.arena {
            for &(va, off, len) in self.copies.iter() {
                let dst_off = self.direct_bytes.len();
                self.direct_bytes.extend_from_slice(arena.get(off, len));
                self.direct_pieces.push(DirectPiece::Bytes {
                    va,
                    off: dst_off,
                    len,
                });
            }
        }
        self.copies.clear();
        self.spilled = true;
    }

    #[inline]
    fn emit_bytes(&mut self, va: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.total = self.total.saturating_add(data.len());
        if !self.spilled {
            if let Some(ref mut arena) = self.arena {
                if let Ok(offset) = arena.put(data) {
                    push_coalesced_copy(self.copies, va, offset, data.len());
                    return;
                }
            }
            self.spill_from_arena();
        }
        let off = self.direct_bytes.len();
        self.direct_bytes.extend_from_slice(data);
        self.direct_pieces.push(DirectPiece::Bytes {
            va,
            off,
            len: data.len(),
        });
    }

    #[inline]
    fn emit_uniform(&mut self, va: u64, byte: u8, len: usize) {
        if len == 0 {
            return;
        }
        self.total = self.total.saturating_add(len);
        if !self.spilled {
            if let Some(ref mut arena) = self.arena {
                if let Ok(offset) = arena.put_filled(len, byte) {
                    push_coalesced_copy(self.copies, va, offset, len);
                    return;
                }
            }
            self.spill_from_arena();
        }
        self.direct_pieces
            .push(DirectPiece::Uniform { va, byte, len });
    }

    #[inline]
    fn emit_le_i32s(&mut self, va: u64, vals: &[i32]) {
        #[cfg(target_endian = "little")]
        {
            self.emit_bytes(va, le_i32_bytes(vals));
        }
        #[cfg(not(target_endian = "little"))]
        {
            let len = vals.len() * 4;
            if len == 0 {
                return;
            }
            self.total = self.total.saturating_add(len);
            if !self.spilled {
                if let Some(ref mut arena) = self.arena {
                    let mut cur_va = va;
                    let mut chunk_buf = [0u8; 256];
                    let mut offset_words = 0usize;
                    while offset_words < vals.len() {
                        let take = (vals.len() - offset_words).min(64);
                        let byte_len = take * 4;
                        for (dst, &v) in chunk_buf[..byte_len]
                            .chunks_exact_mut(4)
                            .zip(&vals[offset_words..offset_words + take])
                        {
                            dst.copy_from_slice(&v.to_le_bytes());
                        }
                        if let Ok(off) = arena.put(&chunk_buf[..byte_len]) {
                            push_coalesced_copy(self.copies, cur_va, off, byte_len);
                            cur_va = cur_va.saturating_add(byte_len as u64);
                            offset_words += take;
                        } else {
                            self.spill_from_arena();
                            let rem = &vals[offset_words..];
                            let rem_len = rem.len() * 4;
                            let off = self.direct_bytes.len();
                            append_le_i32s(self.direct_bytes, rem);
                            self.direct_pieces.push(DirectPiece::Bytes {
                                va: cur_va,
                                off,
                                len: rem_len,
                            });
                            return;
                        }
                    }
                    return;
                }
                self.spill_from_arena();
            }
            let off = self.direct_bytes.len();
            append_le_i32s(self.direct_bytes, vals);
            self.direct_pieces.push(DirectPiece::Bytes { va, off, len });
        }
    }

    #[inline]
    fn emit_le_u32s(&mut self, va: u64, vals: &[u32]) {
        let len = vals.len().saturating_mul(4);
        if len == 0 {
            return;
        }
        self.total = self.total.saturating_add(len);
        if !self.spilled {
            if let Some(ref mut arena) = self.arena {
                if let Ok(offset) = arena.put_u32_le(vals) {
                    push_coalesced_copy(self.copies, va, offset, len);
                    return;
                }
            }
            self.spill_from_arena();
        }
        let off = self.direct_bytes.len();
        self.direct_bytes.reserve(len);
        for &v in vals {
            self.direct_bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.direct_pieces.push(DirectPiece::Bytes { va, off, len });
    }

    #[inline]
    fn emit_le_u32s_as_i64(&mut self, va: u64, vals: &[u32]) {
        let len = vals.len().saturating_mul(8);
        if len == 0 {
            return;
        }
        self.total = self.total.saturating_add(len);
        if !self.spilled {
            if let Some(ref mut arena) = self.arena {
                if let Ok(offset) = arena.put_with(len, |dst| {
                    for (slot, &tok) in dst.chunks_exact_mut(8).zip(vals) {
                        slot.copy_from_slice(&u64::from(tok).to_le_bytes());
                    }
                }) {
                    push_coalesced_copy(self.copies, va, offset, len);
                    return;
                }
            }
            self.spill_from_arena();
        }
        let off = self.direct_bytes.len();
        self.direct_bytes.reserve(len);
        for &tok in vals {
            self.direct_bytes
                .extend_from_slice(&u64::from(tok).to_le_bytes());
        }
        self.direct_pieces.push(DirectPiece::Bytes { va, off, len });
    }

    #[inline]
    fn emit_full_payload(&mut self, va: u64, payload: StagedPayload<'_>) {
        match payload {
            StagedPayload::Uniform { byte, len } => self.emit_uniform(va, byte, len),
            StagedPayload::Bytes(data) => self.emit_bytes(va, data),
            StagedPayload::LeI32s(vals) => self.emit_le_i32s(va, vals),
            StagedPayload::LeU32s(vals) => self.emit_le_u32s(va, vals),
            StagedPayload::LeU32sAsI64(vals) => self.emit_le_u32s_as_i64(va, vals),
        }
    }
}

/// Single-pass resident-diffing [`DirectSpecSink`] for
/// [`WaveUpload::pack_speculative_wave_compiled_with_overrides`].
struct DirectWavePacker<'a> {
    resident: &'a WaveResident,
    include_in_flight: bool,
    cursor: ResidentCursor<'a>,
    pack: DirectPackSink<'a>,
    pending_resident: &'a mut Vec<PendingResidentOp>,
    diff_scratch: &'a mut Vec<u8>,
    skipped: usize,
    last_buf: (*const u8, usize, bool),
    live_state_guard:
        Option<std::cell::Ref<'a, Option<super::resident_cache::LiveStateTableCache>>>,
    live_state_dirty: Option<SlotMask>,
}

impl<'a> DirectWavePacker<'a> {
    #[inline]
    fn is_eligible(&mut self, buffer: &str) -> bool {
        let buf_ptr = buffer.as_ptr();
        let buf_len = buffer.len();
        if buf_ptr == self.last_buf.0 && buf_len == self.last_buf.1 {
            self.last_buf.2
        } else {
            let e = is_resident_eligible(buffer);
            self.last_buf = (buf_ptr, buf_len, e);
            e
        }
    }
}

impl DirectSpecSink<anyhow::Error> for DirectWavePacker<'_> {
    #[inline]
    fn uniform_table_mask(
        &mut self,
        buffer: &str,
        base_va: u64,
        row_bytes: usize,
        slots: u64,
        byte: u8,
    ) -> SlotMask {
        if !self.is_eligible(buffer) {
            return SlotMask::EMPTY;
        }
        self.resident
            .uniform_table_mask(base_va, row_bytes, slots, byte, self.include_in_flight)
    }

    #[inline]
    fn prepare_live_state_table(
        &mut self,
        buffer: &str,
        base_va: u64,
        row_bytes: usize,
        slots: u64,
    ) -> bool {
        if buffer != "request_state_rows" {
            return false;
        }
        // Release any earlier shared borrow before `prepare_live_state_table`
        // may lazily rebuild `live_state_cache` via `borrow_mut`.
        self.live_state_guard = None;
        if let Some((guard, dirty)) = self.resident.prepare_live_state_table(
            base_va,
            row_bytes,
            slots,
            self.include_in_flight,
        ) {
            self.live_state_guard = Some(guard);
            self.live_state_dirty = dirty;
            true
        } else {
            false
        }
    }

    #[inline]
    fn live_state_row_resident(&mut self, slot: usize, state_slot: i64, live_cols: usize) -> bool {
        if let Some(ref dirty) = self.live_state_dirty {
            if dirty.contains(slot) {
                return false;
            }
        }
        self.live_state_guard
            .as_ref()
            .and_then(|g| g.as_ref())
            .is_some_and(|c| c.matches_slot(slot, state_slot, live_cols))
    }

    #[inline]
    fn note_skipped(&mut self, count: usize) {
        self.skipped = self.skipped.saturating_add(count);
        self.cursor.note_skipped(count);
    }

    #[inline]
    fn emit(&mut self, w: StagedWrite<'_>) -> Result<()> {
        let len = w.payload.byte_len();
        if len == 0 {
            return Ok(());
        }
        if w.alloc_size != 0 {
            let end = w
                .offset
                .checked_add(len as u64)
                .ok_or_else(|| anyhow::anyhow!("{} staging offset overflows", w.alloc))?;
            if end > w.alloc_size {
                anyhow::bail!(
                    "allocation {} staging write [{}, {end}) exceeds its {} B size",
                    w.alloc,
                    w.offset,
                    w.alloc_size,
                );
            }
        }
        let va = w.alloc_va + w.offset;
        let view = self.cursor.lookup(va, len);
        let eligible = self.is_eligible(w.buffer);

        if !eligible {
            if !matches!(view, LookupView::Absent) {
                self.pending_resident
                    .push(PendingResidentOp::ClearOverlap(va, len));
            }
            self.pack.emit_full_payload(va, w.payload);
            return Ok(());
        }

        match view {
            LookupView::OtherOverlap => {
                if let StagedPayload::Uniform { byte, len } = w.payload {
                    if self.resident.contained_span_is_uniform(
                        va,
                        len,
                        byte,
                        self.include_in_flight,
                    ) {
                        self.skipped += 1;
                        return Ok(());
                    }
                }
                self.pending_resident
                    .push(PendingResidentOp::ClearOverlap(va, len));
                self.pack.emit_full_payload(va, w.payload);
            }
            LookupView::Absent => match w.payload {
                StagedPayload::Uniform { byte, len } => {
                    self.pack.emit_uniform(va, byte, len);
                    let rv = if byte == 0xFF {
                        ResidentValue::AllOnes(len)
                    } else if byte == 0x00 {
                        ResidentValue::AllZeros(len)
                    } else {
                        ResidentValue::Bytes(vec![byte; len])
                    };
                    self.pending_resident.push(PendingResidentOp::Set(va, rv));
                }
                StagedPayload::Bytes(data) => {
                    self.pack.emit_bytes(va, data);
                    let rv = if w.buffer == "request_state_rows" {
                        ResidentValue::from_live_state_slice(data)
                    } else {
                        ResidentValue::from_slice(data)
                    };
                    self.pending_resident.push(PendingResidentOp::Set(va, rv));
                }
                StagedPayload::LeI32s(vals) => {
                    let data = page_table_bytes(vals, self.diff_scratch);
                    self.pack.emit_bytes(va, data);
                    // Store page-table rows directly as `Bytes` so a 1-page
                    // prompt starting at page 0 (`[0]`) stays on the `Append`
                    // fast path instead of collapsing to `AllZeros(4)`.
                    self.pending_resident.push(PendingResidentOp::Set(
                        va,
                        ResidentValue::Bytes(data.to_vec()),
                    ));
                }
                StagedPayload::LeU32s(vals) => {
                    let data = mask_le_bytes(vals, self.diff_scratch);
                    if is_all_byte(data, 0xFF) {
                        self.pack.emit_uniform(va, 0xFF, len);
                        self.pending_resident
                            .push(PendingResidentOp::Set(va, ResidentValue::AllOnes(len)));
                    } else {
                        self.pack.emit_bytes(va, data);
                        self.pending_resident
                            .push(PendingResidentOp::Set(va, ResidentValue::from_slice(data)));
                    }
                }
                StagedPayload::LeU32sAsI64(vals) => {
                    let data = u32s_as_i64_le_bytes(vals, self.diff_scratch);
                    self.pack.emit_bytes(va, data);
                    self.pending_resident
                        .push(PendingResidentOp::Set(va, ResidentValue::from_slice(data)));
                }
            },
            LookupView::Present(prev) => match w.payload {
                StagedPayload::Uniform { byte, len } => {
                    let same_uniform = match (byte, &prev) {
                        (0xFF, EffectiveRef::Value(ResidentValue::AllOnes(prev_len)))
                        | (0x00, EffectiveRef::Value(ResidentValue::AllZeros(prev_len))) => {
                            Some(*prev_len)
                        }
                        _ => None,
                    };
                    if let Some(prev_len) = same_uniform {
                        if len <= prev_len {
                            self.skipped += 1;
                            return Ok(());
                        }
                        let delta = len - prev_len;
                        self.pack.emit_uniform(va + prev_len as u64, byte, delta);
                        let rv = if byte == 0xFF {
                            ResidentValue::AllOnes(len)
                        } else {
                            ResidentValue::AllZeros(len)
                        };
                        self.pending_resident.push(PendingResidentOp::Set(va, rv));
                    } else {
                        self.diff_scratch.clear();
                        self.diff_scratch.resize(len, byte);
                        diff_bytes_against_prev(
                            va,
                            prev,
                            self.diff_scratch,
                            false,
                            &mut self.pack,
                            self.pending_resident,
                            &mut self.skipped,
                        );
                    }
                }
                StagedPayload::LeI32s(vals) => {
                    match prev {
                        EffectiveRef::Value(ResidentValue::PaddedOnes { prefix, total_len })
                            if prefix.len() % 4 == 0 =>
                        {
                            let pref_len = prefix.len();
                            let pref_words = pref_len / 4;
                            if len <= pref_len && eq_le_i32s(&prefix[..len], vals) {
                                self.skipped += 1;
                                return Ok(());
                            }
                            if len > pref_len
                                && len <= *total_len
                                && eq_le_i32s(prefix, &vals[..pref_words])
                            {
                                let tail_vals = &vals[pref_words..];
                                if tail_vals.iter().all(|&p| p == -1) {
                                    self.skipped += 1;
                                    return Ok(());
                                }
                                let delta = DeltaBytes::from_le_i32s(tail_vals);
                                self.pack.emit_bytes(va + pref_len as u64, delta.as_slice());
                                self.pending_resident.push(PendingResidentOp::Patch {
                                    va,
                                    full_len: *total_len,
                                    offset: pref_len,
                                    bytes: delta,
                                });
                                return Ok(());
                            }
                        }
                        EffectiveRef::Value(ResidentValue::Bytes(base)) if base.len() % 4 == 0 => {
                            let prev_len = base.len();
                            let prev_words = prev_len / 4;
                            if len <= prev_len && eq_le_i32s(&base[..len], vals) {
                                self.skipped += 1;
                                return Ok(());
                            }
                            if len > prev_len && eq_le_i32s(base, &vals[..prev_words]) {
                                let tail = DeltaBytes::from_le_i32s(&vals[prev_words..]);
                                self.pack.emit_bytes(va + prev_len as u64, tail.as_slice());
                                self.pending_resident.push(PendingResidentOp::Append {
                                    va,
                                    prev_len,
                                    tail,
                                });
                                return Ok(());
                            }
                        }
                        EffectiveRef::Appended { base, tail }
                            if base.len() % 4 == 0 && tail.len() % 4 == 0 =>
                        {
                            let split = base.len() / 4;
                            let prev_len = base.len() + tail.len();
                            let prev_words = prev_len / 4;
                            if len <= base.len() && eq_le_i32s(&base[..len], vals) {
                                self.skipped += 1;
                                return Ok(());
                            }
                            if len > base.len()
                                && len <= prev_len
                                && eq_le_i32s(base, &vals[..split])
                                && eq_le_i32s(&tail[..(len - base.len())], &vals[split..])
                            {
                                self.skipped += 1;
                                return Ok(());
                            }
                            if len > prev_len
                                && eq_le_i32s(base, &vals[..split])
                                && eq_le_i32s(tail, &vals[split..prev_words])
                            {
                                let new_tail = DeltaBytes::from_le_i32s(&vals[prev_words..]);
                                self.pack
                                    .emit_bytes(va + prev_len as u64, new_tail.as_slice());
                                self.pending_resident.push(PendingResidentOp::Append {
                                    va,
                                    prev_len,
                                    tail: new_tail,
                                });
                                return Ok(());
                            }
                        }
                        _ => {}
                    }
                    let data = page_table_bytes(vals, self.diff_scratch);
                    diff_bytes_against_prev(
                        va,
                        prev,
                        data,
                        false,
                        &mut self.pack,
                        self.pending_resident,
                        &mut self.skipped,
                    );
                }
                StagedPayload::Bytes(data) => {
                    let is_live_state_row = w.buffer == "request_state_rows";
                    diff_bytes_against_prev(
                        va,
                        prev,
                        data,
                        is_live_state_row,
                        &mut self.pack,
                        self.pending_resident,
                        &mut self.skipped,
                    );
                }
                StagedPayload::LeU32s(vals) => {
                    let data = mask_le_bytes(vals, self.diff_scratch);
                    diff_bytes_against_prev(
                        va,
                        prev,
                        data,
                        false,
                        &mut self.pack,
                        self.pending_resident,
                        &mut self.skipped,
                    );
                }
                StagedPayload::LeU32sAsI64(vals) => {
                    let data = u32s_as_i64_le_bytes(vals, self.diff_scratch);
                    diff_bytes_against_prev(
                        va,
                        prev,
                        data,
                        false,
                        &mut self.pack,
                        self.pending_resident,
                        &mut self.skipped,
                    );
                }
            },
        }
        Ok(())
    }
}

enum DirectPrefillSinkInner<'a> {
    Raw(DirectPackSink<'a>),
    Resident(DirectWavePacker<'a>),
}

/// Direct prefill/resume/zero-live sink that either streams straight into
/// [`DirectPackSink`] (when `--deterministic`, `resident` is `None`, or
/// depth-2 resident tracking is already full) or diffs every ascending-VA
/// write against [`WaveResident`] through [`DirectWavePacker`].
pub(super) struct DirectPrefillSink<'a>(DirectPrefillSinkInner<'a>);

impl DirectSpecSink<anyhow::Error> for DirectPrefillSink<'_> {
    #[inline]
    fn uniform_table_mask(
        &mut self,
        buffer: &str,
        base_va: u64,
        row_bytes: usize,
        slots: u64,
        byte: u8,
    ) -> SlotMask {
        match &mut self.0 {
            DirectPrefillSinkInner::Raw(_) => SlotMask::EMPTY,
            DirectPrefillSinkInner::Resident(packer) => {
                packer.uniform_table_mask(buffer, base_va, row_bytes, slots, byte)
            }
        }
    }

    #[inline]
    fn prepare_live_state_table(
        &mut self,
        buffer: &str,
        base_va: u64,
        row_bytes: usize,
        slots: u64,
    ) -> bool {
        match &mut self.0 {
            DirectPrefillSinkInner::Raw(_) => false,
            DirectPrefillSinkInner::Resident(packer) => {
                packer.prepare_live_state_table(buffer, base_va, row_bytes, slots)
            }
        }
    }

    #[inline]
    fn live_state_row_resident(&mut self, slot: usize, state_slot: i64, live_cols: usize) -> bool {
        match &mut self.0 {
            DirectPrefillSinkInner::Raw(_) => false,
            DirectPrefillSinkInner::Resident(packer) => {
                packer.live_state_row_resident(slot, state_slot, live_cols)
            }
        }
    }

    #[inline]
    fn note_skipped(&mut self, count: usize) {
        if let DirectPrefillSinkInner::Resident(packer) = &mut self.0 {
            packer.note_skipped(count);
        }
    }

    #[inline]
    fn emit(&mut self, w: StagedWrite<'_>) -> Result<()> {
        match &mut self.0 {
            DirectPrefillSinkInner::Raw(pack) => {
                let len = w.payload.byte_len();
                if len == 0 {
                    return Ok(());
                }
                check_direct_write_bounds(&w, len)?;
                pack.emit_full_payload(w.alloc_va + w.offset, w.payload);
                Ok(())
            }
            DirectPrefillSinkInner::Resident(packer) => packer.emit(w),
        }
    }
}

impl DirectPrefillSink<'_> {
    #[inline]
    pub(super) fn emit(&mut self, w: StagedWrite<'_>) -> Result<()> {
        <Self as DirectSpecSink<anyhow::Error>>::emit(self, w)
    }

    #[inline]
    fn finish(self) -> (bool, usize, usize) {
        match self.0 {
            DirectPrefillSinkInner::Raw(pack) => (pack.spilled, pack.total, 0),
            DirectPrefillSinkInner::Resident(packer) => {
                (packer.pack.spilled, packer.pack.total, packer.skipped)
            }
        }
    }
}

/// Convert `lanes` into `ember_core::stage_contract::Lane` using a 3-tier
/// stack buffer (`8 / 64 / 256` lanes) so small C1..C8 launches avoid a 2.8 KiB
/// stack clear and C64..C256 Wide launches stay heap-allocation-free.
fn with_staged_core_lanes<'a, T, R>(
    lanes: &'a [T],
    empty_tokens: &'a [u32],
    empty_pages: &'a [i32],
    mut build: impl FnMut(&'a T) -> ember_core::stage_contract::Lane<'a>,
    f: impl FnOnce(&[ember_core::stage_contract::Lane<'a>]) -> R,
) -> R {
    let default_lane = ember_core::stage_contract::Lane {
        slot: 0,
        generation: 0,
        consumed: 0,
        pending: -1,
        tokens: empty_tokens,
        pages: empty_pages,
        state_slot: 0,
        seed: 0,
        top_k: 0,
        sample: false,
        eos_count: 0,
    };
    if lanes.len() <= 8 {
        let mut stack = [default_lane; 8];
        for (dst, lane) in stack.iter_mut().zip(lanes) {
            *dst = build(lane);
        }
        f(&stack[..lanes.len()])
    } else if lanes.len() <= 64 {
        let mut stack = [default_lane; 64];
        for (dst, lane) in stack.iter_mut().zip(lanes) {
            *dst = build(lane);
        }
        f(&stack[..lanes.len()])
    } else if lanes.len() <= 256 {
        let mut stack = [default_lane; 256];
        for (dst, lane) in stack.iter_mut().zip(lanes) {
            *dst = build(lane);
        }
        f(&stack[..lanes.len()])
    } else {
        let heap: Vec<ember_core::stage_contract::Lane<'a>> = lanes.iter().map(build).collect();
        f(&heap)
    }
}

impl WaveUpload {
    pub(crate) fn is_lock_failed(&self) -> bool {
        self.lock_failed
    }

    /// Stage and resident-diff-pack a speculative wave directly from a
    /// [`CompiledGraphStage`] into this `WaveUpload`'s pinned arena with zero
    /// intermediate `Frame` / `FrameWrite` / `String` / per-write `Vec<u8>`
    /// allocations, and in a single pass directly into the locked arena once
    /// allocated.
    ///
    /// Returns:
    /// - `Ok(Some(report))` when the wave was validated, diffed against
    ///   `resident`, and packed into this `WaveUpload`'s pinned arena;
    /// - `Ok(None)` when the wave should fall back to building a `Frame`
    ///   (unsynced arena, arena lock/growth refusal, resident disabled,
    ///   unresolved/non-direct/overlapping graph layout);
    /// - `Err(err)` when wave validation or allocation bounds failed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_speculative_wave_compiled(
        &mut self,
        compiled: &CompiledGraphStage,
        contract: &ember_core::GraphContract,
        spec: ember_core::mtp::SpecGraph,
        pkg: &PackageContracts,
        plan: &ember_core::LoadPlan,
        wave: &SpecWaveInputs<'_>,
        eos: &[u32],
        resident: &WaveResident,
        include_in_flight: bool,
    ) -> Result<Option<Report>> {
        self.pack_speculative_wave_compiled_with_overrides(
            compiled,
            contract,
            spec,
            pkg,
            plan,
            wave,
            eos,
            resident,
            include_in_flight,
            DirectSpecOverrides::default(),
        )
    }

    /// Stage and resident-diff-pack a speculative wave—plus optional per-slot
    /// `sampling_grammar_mask` and one-shot `request_pending_token` seed
    /// overrides—directly from a [`CompiledGraphStage`] into this `WaveUpload`'s
    /// pinned arena with zero intermediate `Frame`, `FrameWrite`, `String`, or
    /// 16 KiB mask `Vec<u8>` allocations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_speculative_wave_compiled_with_overrides(
        &mut self,
        compiled: &CompiledGraphStage,
        contract: &ember_core::GraphContract,
        spec: ember_core::mtp::SpecGraph,
        pkg: &PackageContracts,
        plan: &ember_core::LoadPlan,
        wave: &SpecWaveInputs<'_>,
        eos: &[u32],
        resident: &WaveResident,
        include_in_flight: bool,
        overrides: DirectSpecOverrides<'_>,
    ) -> Result<Option<Report>> {
        self.pending_resident.clear();
        if self.unsynced || (self.arena.is_none() && self.lock_failed) || !resident.is_enabled() {
            return Ok(None);
        }
        if compiled.graph_kind() != kind::SPECULATIVE {
            anyhow::bail!(
                "{} has operation {}, not a complete speculative operation",
                wave.graph,
                compiled.graph_kind()
            );
        }

        self.direct_bytes.clear();
        self.direct_pieces.clear();
        if let Some(ref mut arena) = self.arena {
            arena.begin_round(0)?;
            self.copies.clear();
            self.skipped = 0;
        }

        let stage_scratch = &mut self.stage_scratch;
        let mut packer = DirectWavePacker {
            resident,
            include_in_flight,
            cursor: ResidentCursor::new(resident, include_in_flight),
            pack: DirectPackSink::new(
                self.arena.as_mut(),
                &mut self.copies,
                &mut self.direct_bytes,
                &mut self.direct_pieces,
            ),
            pending_resident: &mut self.pending_resident,
            diff_scratch: &mut self.diff_scratch,
            skipped: 0,
            last_buf: (std::ptr::null(), 0, false),
            live_state_guard: None,
            live_state_dirty: None,
        };

        let result = with_validated_spec_stage_ctx(
            pkg,
            plan,
            wave.graph,
            spec,
            compiled.device_prefix(),
            wave.lanes,
            wave.seq,
            wave.budget,
            wave.sampling,
            eos,
            wave.execution_rows,
            |ctx| {
                compiled.stage_direct_speculative_va_ordered_with_sink(
                    contract,
                    ctx,
                    overrides,
                    stage_scratch,
                    &mut packer,
                )
            },
        );
        let skipped = packer.skipped;
        let spilled = packer.pack.spilled;
        let total = packer.pack.total;
        drop(packer);

        let outcome = match result {
            Ok(outcome) => outcome,
            Err(err) => {
                self.pending_resident.clear();
                self.copies.clear();
                self.skipped = 0;
                return Err(err);
            }
        };

        let summary = match outcome {
            DirectStageOutcome::Staged(summary) => summary,
            DirectStageOutcome::Fallback => {
                self.pending_resident.clear();
                self.copies.clear();
                self.skipped = 0;
                return Ok(None);
            }
        };

        if spilled {
            if !self.begin_round(total)? {
                self.pending_resident.clear();
                return Ok(None);
            }
            self.skipped = skipped;
            let arena = self
                .arena
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("wave upload arena missing"))?;
            for piece in &self.direct_pieces {
                match *piece {
                    DirectPiece::Bytes { va, off, len } => {
                        let bytes = &self.direct_bytes[off..off + len];
                        if !bytes.is_empty() {
                            let offset = arena.put(bytes)?;
                            push_coalesced_copy(&mut self.copies, va, offset, bytes.len());
                        }
                    }
                    DirectPiece::Uniform { va, byte, len } => {
                        if len > 0 {
                            let offset = arena.put_filled(len, byte)?;
                            push_coalesced_copy(&mut self.copies, va, offset, len);
                        }
                    }
                }
            }
        } else {
            self.skipped = skipped;
        }

        Ok(Some(Report {
            graph: wave.graph.to_string(),
            bytes: summary.total_bytes,
            skipped: Vec::new(),
            sample: true,
            pending_input: compiled.consumes_pending(),
            prompt_start: 0,
            prompt_end: 0,
            frame: summary.completion_frame,
            sequence: wave.seq,
            boundary: None,
        }))
    }

    /// Stage and resident-diff-pack a single-lane pipelined speculative round
    /// directly from a [`CompiledGraphStage`] into this `WaveUpload`'s pinned
    /// arena, producing byte-identical device writes to
    /// [`crate::contract_stage::speculative_round`].
    ///
    /// Returns `Ok(None)` (triggering the caller's exact `speculative_round`
    /// fallback) whenever the graph contract is not proven single-round exact
    /// (`!compiled.direct_single_round_exact()`), the lane fails any fast-path
    /// bound, or the arena/resident tracker is unavailable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_speculative_round_compiled(
        &mut self,
        compiled: &CompiledGraphStage,
        contract: &ember_core::GraphContract,
        spec: ember_core::mtp::SpecGraph,
        pkg: &PackageContracts,
        plan: &ember_core::LoadPlan,
        graph: &str,
        lane: crate::contract_stage::SpecStageLane<'_>,
        seq: i64,
        budget: u32,
        sampling: &ember_core::stage::Sampling,
        eos: &[u32],
        execution_rows: u64,
        resident: &WaveResident,
        include_in_flight: bool,
    ) -> Result<Option<Report>> {
        let is_split_verify = ember_core::mtp::SplitSpecGraph::from_name(
            ember_core::strip_logical_decode_graph_prefix(graph),
        )
        .is_some_and(|s| s.phase == ember_core::mtp::SplitPhase::Verify);
        let lane_limit = if is_split_verify && spec.width > spec.drafts.saturating_add(1) {
            spec.width
        } else {
            spec.lane_limit()
        };
        if !compiled.direct_single_round_exact()
            || lane.row != 0
            || lane.slot < 0
            || lane.length == 0
            || spec.batch == 0
            || lane.length > lane_limit
            || (!compiled.device_prefix() && lane.length > spec.packed)
        {
            self.pending_resident.clear();
            return Ok(None);
        }
        let lanes = [lane];
        let wave = SpecWaveInputs {
            graph,
            lanes: &lanes,
            seq,
            budget,
            sampling,
            execution_rows,
        };
        self.pack_speculative_wave_compiled(
            compiled,
            contract,
            spec,
            pkg,
            plan,
            &wave,
            eos,
            resident,
            include_in_flight,
        )
    }

    fn replay_direct_pieces(&mut self, total: usize) -> Result<bool> {
        if !self.begin_round(total)? {
            return Ok(false);
        }
        let arena = self
            .arena
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("wave upload arena missing"))?;
        for piece in &self.direct_pieces {
            match *piece {
                DirectPiece::Bytes { va, off, len } => {
                    let bytes = &self.direct_bytes[off..off + len];
                    if !bytes.is_empty() {
                        let offset = arena.put(bytes)?;
                        push_coalesced_copy(&mut self.copies, va, offset, bytes.len());
                    }
                }
                DirectPiece::Uniform { va, byte, len } => {
                    if len > 0 {
                        let offset = arena.put_filled(len, byte)?;
                        push_coalesced_copy(&mut self.copies, va, offset, len);
                    }
                }
            }
        }
        Ok(true)
    }

    pub(super) fn run_direct_prefill_stage(
        &mut self,
        resident: Option<&WaveResident>,
        stage: impl FnOnce(&mut Vec<u8>, &mut DirectPrefillSink<'_>) -> Result<DirectStageOutcome>,
    ) -> Result<Option<ember_core::stage_contract::DirectStageSummary>> {
        self.clear_resident_tracking();
        self.direct_bytes.clear();
        self.direct_pieces.clear();
        if let Some(ref mut arena) = self.arena {
            arena.begin_round(0)?;
            self.copies.clear();
            self.skipped = 0;
        }

        let tracked_resident = resident.filter(|r| r.can_diff_prefill_in_flight());
        let stage_scratch = &mut self.stage_scratch;
        let pack = DirectPackSink::new(
            self.arena.as_mut(),
            &mut self.copies,
            &mut self.direct_bytes,
            &mut self.direct_pieces,
        );
        let mut sink = DirectPrefillSink(if let Some(res) = tracked_resident {
            let include_in_flight = res.has_in_flight();
            DirectPrefillSinkInner::Resident(DirectWavePacker {
                resident: res,
                include_in_flight,
                cursor: ResidentCursor::new(res, include_in_flight),
                pack,
                pending_resident: &mut self.pending_resident,
                diff_scratch: &mut self.diff_scratch,
                skipped: 0,
                last_buf: (std::ptr::null(), 0, false),
                live_state_guard: None,
                live_state_dirty: None,
            })
        } else {
            DirectPrefillSinkInner::Raw(pack)
        });

        let result = stage(stage_scratch, &mut sink);
        let (spilled, total, skipped) = sink.finish();

        let summary = match result {
            Ok(DirectStageOutcome::Staged(summary)) => summary,
            Ok(DirectStageOutcome::Fallback) => {
                self.clear_resident_tracking();
                self.copies.clear();
                self.skipped = 0;
                return Ok(None);
            }
            Err(err) => {
                self.clear_resident_tracking();
                self.copies.clear();
                self.skipped = 0;
                return Err(err);
            }
        };

        if spilled && !self.replay_direct_pieces(total)? {
            self.clear_resident_tracking();
            return Ok(None);
        }

        self.skipped = skipped;
        if let Some(res) = tracked_resident {
            self.resident_tracked = true;
            self.resident_epoch = res.epoch();
        }
        Ok(Some(summary))
    }

    /// Stage and pack a multi-lane packed prefill launch (`packed_prefill*`,
    /// `terminal_packed_prefill*`, `narrow-packed_prefill*`) directly into this
    /// `WaveUpload`'s pinned arena in one ascending-VA pass, bypassing
    /// intermediate `Frame` / `FrameWrite` / `String` / `Vec<u8>` heap
    /// allocations (`sampling_grammar_mask`, `page_tables`, `token_ids`,
    /// `vision_token_indices`), `StagingIndex` lookups, and per-launch VA sorts.
    ///
    /// Returns:
    /// - `Ok(Some(report))` when validated and packed directly into `self.arena`
    ///   (ready for [`Serving::enqueue_packed_prefill_upload`]);
    /// - `Ok(None)` when the caller should fall back to
    ///   `prefill_batch_compiled` + `enqueue_prefill_writes` (unsynced/locked
    ///   arena unavailable, non-direct or overlapping layout, capacity refusal);
    /// - `Err(err)` for contract/sampling/bounds validation failures matching
    ///   `prefill_batch_compiled`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_packed_prefill_compiled(
        &mut self,
        cache: &mut CompiledContractCache,
        pkg: &PackageContracts,
        plan: &ember_core::LoadPlan,
        staging: &StagingIndex,
        graph: &str,
        lanes: &[PrefillBatchLaneRef<'_>],
        eos: &[u32],
        seq: i64,
        execution_rows: u64,
    ) -> Result<Option<Report>> {
        self.pack_packed_prefill_compiled_with_grammar(
            cache,
            pkg,
            plan,
            staging,
            graph,
            lanes,
            eos,
            seq,
            execution_rows,
            None,
            None,
        )
    }

    /// Grammar-aware counterpart to [`Self::pack_packed_prefill_compiled`] that
    /// streams caller-supplied per-lane `sampling_grammar_mask` rows inline in
    /// ascending VA order (covering both contract-bound and external
    /// `sampling_grammar_mask` buffers on DSV4.1 `narrow-terminal_packed_prefill*`),
    /// optionally diffing eligible control buffers against `resident`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_packed_prefill_compiled_with_grammar(
        &mut self,
        cache: &mut CompiledContractCache,
        pkg: &PackageContracts,
        plan: &ember_core::LoadPlan,
        staging: &StagingIndex,
        graph: &str,
        lanes: &[PrefillBatchLaneRef<'_>],
        eos: &[u32],
        seq: i64,
        execution_rows: u64,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        resident: Option<&WaveResident>,
    ) -> Result<Option<Report>> {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(None);
        }
        let model = &pkg.model;
        let (image_token, pending_token_capacity, entry) =
            cache.get_or_compile_named_with_meta(pkg, plan, graph)?;
        let contract = &model.graphs[entry.contract_idx];
        let has_shared_sampling = entry.has_shared_sampling;
        let consumes_pending = entry.consumes_pending;
        anyhow::ensure!(
            kind::is_prefill(contract.kind),
            "{graph}: expected a prefill graph contract, got kind {}",
            contract.kind
        );
        if lanes.is_empty() {
            anyhow::bail!("a packed prefill launch needs at least one lane");
        }
        if let Some(bad) = lanes.iter().find(|l| l.tokens.is_empty()) {
            anyhow::bail!(
                "{graph}: packed prefill lane at slot {} carries zero tokens",
                bad.slot
            );
        }
        let any_sampling = lanes.iter().any(|l| l.sample);
        if any_sampling && has_shared_sampling {
            let first = lanes.iter().find(|l| l.sample).unwrap_or(&lanes[0]);
            if lanes
                .iter()
                .filter(|l| l.sample)
                .any(|l| !l.sampling.same_distribution(first.sampling) || l.budget != first.budget)
            {
                let shared = shared_sampling_inputs(contract);
                anyhow::bail!(
                    "{graph}: lanes disagree on sampling or budget while the graph shares \
                     {shared:?}"
                );
            }
        }
        let emit_pending_sentinel = any_sampling && !consumes_pending;
        if emit_pending_sentinel {
            match (
                pending_token_capacity,
                entry.compiled.pending_token_sentinel_va(),
            ) {
                (Some(_), Some(va)) if staging.pending_page.is_some_and(|(s_va, _)| s_va == va) => {
                }
                (None, None) => {}
                _ => return Ok(None),
            }
        }

        let empty: [u32; 0] = [];
        let empty_pages: [i32; 0] = [];
        fn prefill_core_lane<'a>(
            l: &PrefillBatchLaneRef<'a>,
        ) -> ember_core::stage_contract::Lane<'a> {
            ember_core::stage_contract::Lane {
                slot: l.slot,
                generation: l.generation,
                consumed: l.consumed,
                pending: -1,
                tokens: l.tokens,
                pages: l.pages,
                state_slot: l.state_slot,
                seed: l.sampling.seed,
                top_k: l.sampling.top_k,
                sample: l.sample,
                eos_count: l.eos_count,
            }
        }
        let first_sampling = lanes.iter().find(|l| l.sample).unwrap_or(&lanes[0]);
        let Some(summary) = self.run_direct_prefill_stage(resident, |stage_scratch, sink| {
            with_staged_core_lanes(
                lanes,
                &empty,
                &empty_pages,
                prefill_core_lane,
                |core_lanes| {
                    let ctx = ember_core::stage_contract::StageCtx {
                        lanes: core_lanes,
                        compact_request_rows: false,
                        padded_submission_rows: true,
                        slot: 0,
                        generation: 1,
                        seq,
                        tokens: &empty,
                        prompt: &empty,
                        positions_start: 0,
                        consumed: 0,
                        snapshot_consumed: 0,
                        pending: -1,
                        pages: &empty_pages,
                        state_slot: 1,
                        execution_rows: execution_rows.max(1),
                        snapshot_slot: 2,
                        prefix_slot: 1,
                        concurrency: plan.concurrency.max(1),
                        cache: Some(&model.cache),
                        image: None,
                        images: &[],
                        feature_slot: -1,
                        feature_offset: 0,
                        image_token,
                        audio: None,
                        audio_feature_slot: -1,
                        audio_feature_offset: 0,
                        audio_token: 0,
                        sampling: first_sampling.sampling,
                        max_new_tokens: first_sampling.budget,
                        eos_ids: eos,
                        eos_count: first_sampling.eos_count,
                        sample: any_sampling,
                        grammar: None,
                    };
                    entry
                        .compiled
                        .stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
                            contract,
                            &ctx,
                            emit_pending_sentinel,
                            SlotMask::EMPTY,
                            grammar_override,
                            stage_scratch,
                            sink,
                        )
                },
            )
        })?
        else {
            return Ok(None);
        };

        let total_tokens: usize = lanes.iter().map(|l| l.tokens.len()).sum();
        Ok(Some(Report {
            graph: graph.to_string(),
            bytes: summary.total_bytes,
            skipped: Vec::new(),
            sample: any_sampling,
            pending_input: consumes_pending,
            prompt_start: 0,
            prompt_end: total_tokens,
            frame: summary.completion_frame,
            sequence: seq,
            boundary: None,
        }))
    }

    /// Stage and pack a multi-lane batched resume launch (`narrow-resume*`,
    /// `resume*`) directly into this `WaveUpload`'s pinned arena in one
    /// ascending-VA pass, streaming optional per-lane `sampling_grammar_mask`
    /// rows inline and bypassing intermediate `Frame` / `FrameWrite` / `Vec<u8>`
    /// allocations, `StagingIndex` map lookups, and per-launch VA sorts.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_resume_batch_compiled(
        &mut self,
        cache: &mut CompiledContractCache,
        pkg: &PackageContracts,
        plan: &ember_core::LoadPlan,
        staging: &StagingIndex,
        graph: &str,
        lanes: &[ResumeBatchLaneRef<'_>],
        eos: &[u32],
        seq: i64,
        execution_rows: u64,
        skip_grammar_slots: SlotMask,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        resident: Option<&WaveResident>,
    ) -> Result<Option<Report>> {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(None);
        }
        let model = &pkg.model;
        let (image_token, pending_token_capacity, entry) =
            cache.get_or_compile_named_with_meta(pkg, plan, graph)?;
        let contract = &model.graphs[entry.contract_idx];
        let has_shared_sampling = entry.has_shared_sampling;
        let consumes_pending = entry.consumes_pending;
        anyhow::ensure!(
            contract.kind == kind::RESUME,
            "{graph}: expected a resume graph contract (kind {}), got kind {}",
            kind::RESUME,
            contract.kind
        );
        if lanes.is_empty() {
            anyhow::bail!("a batched resume launch needs at least one lane");
        }
        if has_shared_sampling && lanes.len() > 1 {
            let first = &lanes[0];
            if lanes[1..]
                .iter()
                .any(|l| !l.sampling.same_distribution(first.sampling) || l.budget != first.budget)
            {
                let shared = shared_sampling_inputs(contract);
                anyhow::bail!(
                    "{graph}: lanes disagree on sampling or budget while the graph shares \
                     {shared:?}"
                );
            }
        }
        let emit_pending_sentinel = !consumes_pending;
        if emit_pending_sentinel {
            match (
                pending_token_capacity,
                entry.compiled.pending_token_sentinel_va(),
            ) {
                (Some(_), Some(va)) if staging.pending_page.is_some_and(|(s_va, _)| s_va == va) => {
                }
                (None, None) => {}
                _ => return Ok(None),
            }
        }

        let empty: [u32; 0] = [];
        let empty_pages: [i32; 0] = [];
        fn resume_core_lane<'a>(
            l: &ResumeBatchLaneRef<'a>,
            empty: &'a [u32],
        ) -> ember_core::stage_contract::Lane<'a> {
            ember_core::stage_contract::Lane {
                slot: l.slot,
                generation: l.generation,
                consumed: l.consumed,
                pending: -1,
                tokens: empty,
                pages: l.pages,
                state_slot: l.state_slot,
                seed: l.sampling.seed,
                top_k: l.sampling.top_k,
                sample: true,
                eos_count: l.eos_count,
            }
        }
        let first = &lanes[0];
        let Some(summary) = self.run_direct_prefill_stage(resident, |stage_scratch, sink| {
            with_staged_core_lanes(
                lanes,
                &empty,
                &empty_pages,
                |lane| resume_core_lane(lane, &empty),
                |core_lanes| {
                    let ctx = ember_core::stage_contract::StageCtx {
                        lanes: core_lanes,
                        compact_request_rows: false,
                        padded_submission_rows: true,
                        slot: first.slot,
                        generation: first.generation,
                        seq,
                        tokens: &empty,
                        prompt: &empty,
                        positions_start: usize::try_from(first.consumed).unwrap_or(0),
                        consumed: first.consumed,
                        snapshot_consumed: first.consumed,
                        pending: -1,
                        pages: first.pages,
                        state_slot: first.state_slot,
                        execution_rows: execution_rows.max(1),
                        snapshot_slot: first.state_slot,
                        prefix_slot: -1,
                        concurrency: plan.concurrency.max(1),
                        cache: Some(&model.cache),
                        image: None,
                        images: &[],
                        feature_slot: -1,
                        feature_offset: 0,
                        image_token,
                        audio: None,
                        audio_feature_slot: -1,
                        audio_feature_offset: 0,
                        audio_token: 0,
                        sampling: first.sampling,
                        max_new_tokens: first.budget,
                        eos_ids: eos,
                        eos_count: first.eos_count,
                        sample: true,
                        grammar: None,
                    };
                    entry
                        .compiled
                        .stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
                            contract,
                            &ctx,
                            emit_pending_sentinel,
                            skip_grammar_slots,
                            grammar_override,
                            stage_scratch,
                            sink,
                        )
                },
            )
        })?
        else {
            return Ok(None);
        };

        Ok(Some(Report {
            graph: graph.to_string(),
            bytes: summary.total_bytes,
            skipped: Vec::new(),
            sample: true,
            pending_input: consumes_pending,
            prompt_start: 0,
            prompt_end: 0,
            frame: summary.completion_frame,
            sequence: seq,
            boundary: None,
        }))
    }

    /// Stage and pack a single-lane prefill rung (e.g. DP-EP heterogeneous
    /// upcast prefill or owner narrow prefill) directly into this
    /// `WaveUpload`'s pinned arena, optionally streaming a caller-supplied
    /// `sampling_grammar_mask` override inline in ascending VA order without
    /// allocating intermediate `Frame` / `FrameWrite` / `Vec<u8>` buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_single_prefill_rung_compiled_with_grammar(
        &mut self,
        cache: &mut CompiledContractCache,
        pkg: &PackageContracts,
        plan: &ember_core::LoadPlan,
        staging: &StagingIndex,
        graph: &str,
        lane: &PrefillBatchLaneRef<'_>,
        prompt: &[u32],
        eos: &[u32],
        seq: i64,
        execution_rows: u64,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        resident: Option<&WaveResident>,
    ) -> Result<Option<Report>> {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(None);
        }
        let model = &pkg.model;
        let (image_token, pending_token_capacity, entry) =
            cache.get_or_compile_named_with_meta(pkg, plan, graph)?;
        let contract = &model.graphs[entry.contract_idx];
        let consumes_pending = entry.consumes_pending;
        anyhow::ensure!(
            kind::is_prefill(contract.kind),
            "{graph}: expected a prefill graph contract, got kind {}",
            contract.kind
        );
        if lane.tokens.is_empty() {
            anyhow::bail!(
                "{graph}: single-lane prefill rung at slot {} carries zero tokens",
                lane.slot
            );
        }
        let emit_pending_sentinel = lane.sample && !consumes_pending;
        if emit_pending_sentinel {
            match (
                pending_token_capacity,
                entry.compiled.pending_token_sentinel_va(),
            ) {
                (Some(_), Some(va)) if staging.pending_page.is_some_and(|(s_va, _)| s_va == va) => {
                }
                (None, None) => {}
                _ => return Ok(None),
            }
        }

        let positions_start = usize::try_from(lane.consumed).unwrap_or(0);
        let ctx = ember_core::stage_contract::StageCtx {
            lanes: &[],
            compact_request_rows: false,
            padded_submission_rows: false,
            slot: lane.slot,
            generation: lane.generation,
            seq,
            tokens: lane.tokens,
            prompt,
            positions_start,
            consumed: lane.consumed,
            snapshot_consumed: lane.consumed,
            pending: -1,
            pages: lane.pages,
            state_slot: lane.state_slot,
            execution_rows: execution_rows.max(1),
            snapshot_slot: 2,
            prefix_slot: 1,
            concurrency: plan.concurrency.max(1),
            cache: Some(&model.cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: lane.sampling,
            max_new_tokens: lane.budget,
            eos_ids: eos,
            eos_count: lane.eos_count,
            sample: lane.sample,
            grammar: None,
        };

        let Some(summary) = self.pack_single_prefill_ctx_compiled_with_grammar(
            &entry.compiled,
            contract,
            &ctx,
            emit_pending_sentinel,
            grammar_override,
            resident,
        )?
        else {
            return Ok(None);
        };

        Ok(Some(Report {
            graph: graph.to_string(),
            bytes: summary.total_bytes,
            skipped: Vec::new(),
            sample: lane.sample,
            pending_input: consumes_pending,
            prompt_start: positions_start,
            prompt_end: positions_start.saturating_add(lane.tokens.len()),
            frame: summary.completion_frame,
            sequence: seq,
            boundary: None,
        }))
    }

    /// Stream an already-constructed single-lane prefill [`StageCtx`] directly
    /// from a [`CompiledGraphStage`] into this `WaveUpload`'s pinned arena in
    /// ascending VA order, optionally streaming a `sampling_grammar_mask`
    /// override and/or active `ctx.grammar` mask + `GrammarEnabled` state
    /// inline without allocating intermediate `FrameWrite` / `Vec<u8>` buffers.
    pub(crate) fn pack_single_prefill_ctx_compiled_with_grammar(
        &mut self,
        compiled: &CompiledGraphStage,
        contract: &ember_core::GraphContract,
        ctx: &ember_core::stage_contract::StageCtx<'_>,
        emit_pending_sentinel: bool,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        resident: Option<&WaveResident>,
    ) -> Result<Option<ember_core::stage_contract::DirectStageSummary>> {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(None);
        }
        self.run_direct_prefill_stage(resident, |stage_scratch, sink| {
            compiled.stage_direct_single_prefill_va_ordered_with_grammar_and_sink(
                contract,
                ctx,
                emit_pending_sentinel,
                grammar_override,
                stage_scratch,
                sink,
            )
        })
    }

    /// Stream every write of a zero-live DP-EP participant launch directly from
    /// a [`CompiledGraphStage`] into this `WaveUpload`'s pinned arena in
    /// ascending VA order, optionally diffing eligible control buffers against
    /// `resident`, returning `Ok(None)` when the caller should fall back to
    /// `plan_dp_ep_zero_live_stage` + `enqueue_prefill_writes`.
    pub(crate) fn pack_zero_live_compiled(
        &mut self,
        compiled: &CompiledGraphStage,
        contract: &ember_core::GraphContract,
        concurrency: u64,
        seq: i64,
        resident: Option<&WaveResident>,
    ) -> Result<Option<ember_core::stage_contract::DirectStageSummary>> {
        if self.unsynced || (self.arena.is_none() && self.lock_failed) {
            return Ok(None);
        }
        self.run_direct_prefill_stage(resident, |stage_scratch, sink| {
            compiled.stage_direct_zero_live_va_ordered(
                contract,
                concurrency,
                seq,
                stage_scratch,
                |w: StagedWrite<'_>| sink.emit(w),
            )
        })
    }

    #[cfg(test)]
    pub(crate) fn set_unsynced_for_test(&mut self, unsynced: bool) {
        self.unsynced = unsynced;
    }

    #[cfg(test)]
    pub(crate) fn pack_writes_indexed_for_test(
        &mut self,
        writes: &[&ember_core::frame::FrameWrite],
        staging: &StagingIndex,
    ) -> Result<bool> {
        self.pack_writes_indexed(writes, None, staging)
    }

    #[cfg(test)]
    pub(crate) fn snapshot_packed_spans_and_image(
        &self,
    ) -> (Vec<(u64, usize)>, std::collections::BTreeMap<u64, u8>) {
        let spans = self.copies.iter().map(|&(va, _, len)| (va, len)).collect();
        let mut img = std::collections::BTreeMap::new();
        if let Some(arena) = self.arena.as_ref() {
            for &(va, off, len) in &self.copies {
                for (i, &b) in arena.get(off, len).iter().enumerate() {
                    img.insert(va + i as u64, b);
                }
            }
        }
        (spans, img)
    }
}

#[inline]
fn check_direct_write_bounds(w: &StagedWrite<'_>, len: usize) -> Result<()> {
    if w.alloc_size != 0 {
        let end = w
            .offset
            .checked_add(len as u64)
            .ok_or_else(|| anyhow::anyhow!("{} staging offset overflows", w.alloc))?;
        if end > w.alloc_size {
            anyhow::bail!(
                "allocation {} staging write [{}, {end}) exceeds its {} B size",
                w.alloc,
                w.offset,
                w.alloc_size,
            );
        }
    }
    Ok(())
}

fn append_grammar_override_writes(
    frame: &mut ember_core::Frame,
    override_spec: DirectGrammarOverride<'_>,
) {
    for &(row, entry) in override_spec.rows {
        match entry {
            DirectGrammarRow::Disabled => {
                frame.writes.push(crate::grammar_serve::disabled_mask_write(
                    0,
                    row,
                    override_spec.words,
                ));
            }
            DirectGrammarRow::Mask(mask) => {
                frame.writes.push(crate::grammar_serve::mask_write(
                    0,
                    row,
                    override_spec.words,
                    mask,
                ));
            }
        }
    }
}

impl Serving {
    /// Stage a multi-lane packed prefill cohort directly into
    /// `self.prefill_upload`'s pinned arena when eligible (`allow_direct`),
    /// returning `(None, report)` with zero intermediate `Frame` allocation,
    /// or falling back transparently to `prefill_batch_compiled` returning
    /// `(Some(frame), report)`.
    pub(crate) fn stage_packed_prefill_into_upload(
        &mut self,
        graph: &str,
        lanes: &[PrefillBatchLaneRef<'_>],
        seq: i64,
        execution_rows: u64,
        allow_direct: bool,
    ) -> Result<(Option<ember_core::Frame>, Report)> {
        self.stage_packed_prefill_into_upload_with_grammar(
            graph,
            lanes,
            seq,
            execution_rows,
            None,
            allow_direct,
        )
    }

    /// Grammar-aware counterpart to [`Self::stage_packed_prefill_into_upload`]:
    /// streams optional per-lane `sampling_grammar_mask` overrides inline into
    /// `self.prefill_upload` on the direct path, or appends the matching
    /// `grammar_serve` writes onto the fallback `Frame`.
    pub(crate) fn stage_packed_prefill_into_upload_with_grammar(
        &mut self,
        graph: &str,
        lanes: &[PrefillBatchLaneRef<'_>],
        seq: i64,
        execution_rows: u64,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        allow_direct: bool,
    ) -> Result<(Option<ember_core::Frame>, Report)> {
        #[cfg(test)]
        let plan_overridden = self.plan_override.is_some();
        #[cfg(not(test))]
        let plan_overridden = false;

        if allow_direct && !plan_overridden {
            if let Some(report) = self
                .prefill_upload
                .pack_packed_prefill_compiled_with_grammar(
                    self.dense_resident.contract_cache_mut(),
                    &self.contracts,
                    &self.s.plan,
                    &self.s.staging,
                    graph,
                    lanes,
                    &self.eos,
                    seq,
                    execution_rows,
                    grammar_override,
                    Some(&self.wave_resident),
                )?
            {
                return Ok((None, report));
            }
        }
        let (contracts, plan, eos, cache) = self.contract_stage_parts();
        let (mut frame, report) = crate::contract_stage::prefill_batch_compiled(
            cache,
            contracts,
            plan,
            graph,
            lanes,
            eos,
            seq,
            execution_rows,
            SlotMask::EMPTY,
        )?;
        if let Some(ov) = grammar_override {
            append_grammar_override_writes(&mut frame, ov);
        }
        Ok((Some(frame), report))
    }

    /// Stage a multi-lane batched resume cohort directly into
    /// `self.prefill_upload`'s pinned arena when eligible (`allow_direct`),
    /// returning `(None, report)` with zero intermediate `Frame` or per-lane
    /// grammar `Vec<u8>` allocations, or falling back transparently to
    /// `resume_batch_compiled` + `grammar_serve` writes returning
    /// `(Some(frame), report)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_resume_batch_into_upload(
        &mut self,
        graph: &str,
        lanes: &[ResumeBatchLaneRef<'_>],
        seq: i64,
        execution_rows: u64,
        skip_grammar_slots: SlotMask,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        allow_direct: bool,
    ) -> Result<(Option<ember_core::Frame>, Report)> {
        #[cfg(test)]
        let plan_overridden = self.plan_override.is_some();
        #[cfg(not(test))]
        let plan_overridden = false;

        if allow_direct && !plan_overridden {
            if let Some(report) = self.prefill_upload.pack_resume_batch_compiled(
                self.dense_resident.contract_cache_mut(),
                &self.contracts,
                &self.s.plan,
                &self.s.staging,
                graph,
                lanes,
                &self.eos,
                seq,
                execution_rows,
                skip_grammar_slots,
                grammar_override,
                Some(&self.wave_resident),
            )? {
                return Ok((None, report));
            }
        }
        let (contracts, plan, eos, cache) = self.contract_stage_parts();
        let (mut frame, report) = crate::contract_stage::resume_batch_compiled(
            cache,
            contracts,
            plan,
            graph,
            lanes,
            eos,
            seq,
            execution_rows,
            skip_grammar_slots,
        )?;
        if let Some(ov) = grammar_override {
            append_grammar_override_writes(&mut frame, ov);
        }
        Ok((Some(frame), report))
    }

    /// Stage a single-lane prefill rung directly into `self.prefill_upload`'s
    /// pinned arena when eligible (`allow_direct`), returning `(None, report)`
    /// with zero intermediate `Frame` allocation, or falling back transparently
    /// to `prefill_single_rung_compiled` returning `(Some(frame), report)`.
    pub(crate) fn stage_single_prefill_into_upload(
        &mut self,
        graph: &str,
        lane: &PrefillBatchLaneRef<'_>,
        prompt: &[u32],
        seq: i64,
        execution_rows: u64,
        allow_direct: bool,
    ) -> Result<(Option<ember_core::Frame>, Report)> {
        self.stage_single_prefill_into_upload_with_grammar(
            graph,
            lane,
            prompt,
            seq,
            execution_rows,
            None,
            allow_direct,
        )
    }

    /// Grammar-aware counterpart to [`Self::stage_single_prefill_into_upload`]:
    /// streams an optional single-lane `sampling_grammar_mask` override inline
    /// into `self.prefill_upload` on the direct path, or appends the matching
    /// `grammar_serve` write onto the fallback `Frame`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_single_prefill_into_upload_with_grammar(
        &mut self,
        graph: &str,
        lane: &PrefillBatchLaneRef<'_>,
        prompt: &[u32],
        seq: i64,
        execution_rows: u64,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        allow_direct: bool,
    ) -> Result<(Option<ember_core::Frame>, Report)> {
        #[cfg(test)]
        let plan_overridden = self.plan_override.is_some();
        #[cfg(not(test))]
        let plan_overridden = false;

        if allow_direct && !plan_overridden {
            if let Some(report) = self
                .prefill_upload
                .pack_single_prefill_rung_compiled_with_grammar(
                    self.dense_resident.contract_cache_mut(),
                    &self.contracts,
                    &self.s.plan,
                    &self.s.staging,
                    graph,
                    lane,
                    prompt,
                    &self.eos,
                    seq,
                    execution_rows,
                    grammar_override,
                    Some(&self.wave_resident),
                )?
            {
                return Ok((None, report));
            }
        }
        let (contracts, plan, eos, cache) = self.contract_stage_parts();
        let (mut frame, report) = crate::contract_stage::prefill_single_rung_compiled(
            cache,
            contracts,
            plan,
            graph,
            lane,
            prompt,
            eos,
            seq,
            execution_rows,
        )?;
        if let Some(ov) = grammar_override {
            append_grammar_override_writes(&mut frame, ov);
        }
        Ok((Some(frame), report))
    }

    /// Enqueue copies already packed into `self.prefill_upload` by a direct
    /// prefill/resume/zero-live packer. When packed against [`WaveResident`] at
    /// the current epoch, records the pending resident ops as in-flight (with
    /// depth-2 pipelining support); otherwise falls back to surgical
    /// [`WaveResident::invalidate_spans`].
    pub(crate) fn enqueue_packed_prefill_upload(
        &mut self,
        label: &'static str,
    ) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)> {
        let s = &self.s;
        let stream = self.stream;
        Self::enqueue_packed_prefill_upload_inner(
            &mut self.prefill_upload,
            &mut self.wave_resident,
            label,
            |upload| upload.enqueue_copies_on(&s.cuda, stream, label),
        )
    }

    pub(super) fn enqueue_packed_prefill_upload_inner(
        upload: &mut WaveUpload,
        wave_resident: &mut WaveResident,
        label: &'static str,
        enqueue_copies: impl FnOnce(&mut WaveUpload) -> Result<()>,
    ) -> std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)> {
        let tracked = upload.resident_tracked;
        let current_epoch = wave_resident.epoch();
        let packed_epoch = upload.resident_epoch;
        if tracked && packed_epoch != current_epoch {
            upload.clear_resident_tracking();
            wave_resident.invalidate();
            return Err((
                PageableUploadOwner::empty(),
                anyhow::anyhow!(
                    "{label}: wave_resident epoch drifted between direct prefill pack \
                     ({packed_epoch}) and enqueue ({current_epoch})"
                ),
            ));
        }
        if let Err(error) = enqueue_copies(upload) {
            upload.clear_resident_tracking();
            wave_resident.invalidate();
            return Err((PageableUploadOwner::empty(), error));
        }
        if tracked {
            let inv_before = wave_resident.invalidation_epoch();
            wave_resident.record_prefill_in_flight(&mut upload.pending_resident, &upload.copies);
            upload.resident_tracked = false;
            upload.resident_epoch = 0;
            upload.resident_in_flight_epoch = (wave_resident.invalidation_epoch() == inv_before
                && wave_resident.in_flight_depth > 0)
                .then_some(inv_before);
        } else {
            upload.clear_resident_tracking();
            wave_resident.invalidate_spans(&upload.copies);
        }
        Ok(PageableUploadOwner::empty())
    }

    /// The serving stream finished cleanly after a direct prefill/resume/zero-live
    /// launch: release `self.prefill_upload` and promote every in-flight
    /// [`WaveResident`] overlay into `committed`.
    #[inline]
    pub(in crate::serve) fn prefill_upload_synced(&mut self) {
        self.prefill_upload.synced();
        self.prefill_upload_alt.resident_in_flight_epoch = None;
        self.wave_resident.commit_synced();
    }

    /// One depth-2 pipelined prefill rung retired cleanly on its CUDA event:
    /// release `self.prefill_upload_alt` and commit the oldest in-flight
    /// [`WaveResident`] overlay only when the retiring bank actually pushed a
    /// matching-epoch resident entry into the FIFO.
    #[inline]
    pub(in crate::serve) fn prefill_upload_alt_synced_one(&mut self) {
        let tracked_inv = self.prefill_upload_alt.resident_in_flight_epoch.take();
        self.prefill_upload_alt.synced();
        if tracked_inv == Some(self.wave_resident.invalidation_epoch()) {
            self.wave_resident.commit_one_in_flight();
        }
    }

    /// Enqueue either the pre-packed direct upload (`frame.is_none()`) or the
    /// fallback `Frame` writes, returning `(enqueued_any, upload_result)`.
    pub(crate) fn enqueue_staged_prefill_or_direct(
        &mut self,
        frame: Option<&ember_core::Frame>,
        label: &'static str,
    ) -> (
        bool,
        std::result::Result<PageableUploadOwner, (PageableUploadOwner, anyhow::Error)>,
    ) {
        if let Some(frame) = frame {
            let copy_writes: Vec<&ember_core::frame::FrameWrite> = frame.writes.iter().collect();
            let enqueued_any = !copy_writes.is_empty();
            let res = self.enqueue_prefill_writes(&copy_writes, None, label);
            (enqueued_any, res)
        } else {
            let enqueued_any = !self.prefill_upload.copies.is_empty();
            let res = self.enqueue_packed_prefill_upload(label);
            (enqueued_any, res)
        }
    }
}

fn diff_bytes_against_prev(
    va: u64,
    prev: EffectiveRef<'_>,
    data: &[u8],
    is_live_state_row: bool,
    pack: &mut DirectPackSink<'_>,
    pending_resident: &mut Vec<PendingResidentOp>,
    skipped: &mut usize,
) {
    let Some((lo, hi)) = prev.diff_subrange(data) else {
        *skipped += 1;
        return;
    };
    let delta = hi - lo;
    pack.emit_bytes(va + lo as u64, &data[lo..hi]);
    if is_live_state_row {
        pending_resident.push(PendingResidentOp::Set(
            va,
            ResidentValue::from_live_state_slice(data),
        ));
        return;
    }
    let (prev_bytes_len, can_append) = match prev {
        EffectiveRef::Value(ResidentValue::Bytes(b)) => (Some(b.len()), true),
        EffectiveRef::Value(ResidentValue::PaddedOnes { total_len, .. }) => {
            (Some(*total_len), false)
        }
        EffectiveRef::Patched { base, .. } => (Some(base.len()), true),
        EffectiveRef::PatchedPaddedOnes { total_len, .. } => (Some(total_len), false),
        EffectiveRef::Appended { base, tail } => (Some(base.len() + tail.len()), true),
        _ => (None, false),
    };
    if let Some(prev_len) = prev_bytes_len {
        if can_append && lo == prev_len && hi == data.len() && data.len() > prev_len {
            pending_resident.push(PendingResidentOp::Append {
                va,
                prev_len,
                tail: DeltaBytes::from_slice(&data[lo..hi]),
            });
            return;
        }
        if data.len() <= prev_len && hi <= prev_len && delta * 2 < prev_len {
            let patch_slice = &data[lo..hi];
            let maybe_becomes_uniform = data.len() == prev_len
                && ((data[0] == 0xFF && patch_slice[0] == 0xFF && is_all_byte(patch_slice, 0xFF))
                    || (data[0] == 0x00
                        && patch_slice[0] == 0x00
                        && is_all_byte(patch_slice, 0x00)));
            if !maybe_becomes_uniform {
                pending_resident.push(PendingResidentOp::Patch {
                    va,
                    full_len: prev_len,
                    offset: lo,
                    bytes: DeltaBytes::from_slice(patch_slice),
                });
                return;
            }
        }
    }
    pending_resident.push(PendingResidentOp::Set(va, ResidentValue::from_slice(data)));
}

#[cfg(test)]
#[path = "direct_tests.rs"]
mod tests;
