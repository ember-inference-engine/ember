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
    CompiledGraphStage, DirectStageOutcome, StagedPayload, StagedWrite,
};

#[cfg(target_endian = "little")]
use super::le_i32_bytes;
use super::{
    is_all_byte, is_resident_eligible, push_coalesced_copy, CommittedCursor, DeltaBytes,
    EffectiveRef, LookupView, PendingResidentOp, ResidentValue, WaveResident, WaveUpload,
};
use crate::contract_spec::SpecWaveInputs;
use crate::contract_stage::{kind, with_validated_spec_stage_ctx, PackageContracts, Report};
use crate::session::RoundUploadArena;

/// One packed piece staged by [`WaveUpload::pack_speculative_wave_compiled`].
#[derive(Clone, Copy)]
pub(super) enum DirectPiece {
    Bytes { va: u64, off: usize, len: usize },
    Uniform { va: u64, byte: u8, len: usize },
}

/// Lockstep linear-merge cursor over `WaveResident::effective_spans` and
/// `WaveResident::committed` for ascending, non-wrapping, pairwise-disjoint
/// `(va, len)` queries while `in_flight` is non-empty (window pre-packs),
/// avoiding `O(W log R)` per-write BTree root-to-leaf descents on both maps.
struct EffectiveSpanCursor<'a> {
    resident: &'a WaveResident,
    iter: std::iter::Peekable<std::collections::btree_map::Iter<'a, u64, u64>>,
    committed_iter: std::iter::Peekable<std::collections::btree_map::Iter<'a, u64, ResidentValue>>,
    prev_end: u64,
}

impl<'a> EffectiveSpanCursor<'a> {
    fn new(resident: &'a WaveResident) -> Self {
        Self {
            resident,
            iter: resident.effective_spans.iter().peekable(),
            committed_iter: resident.committed.iter().peekable(),
            prev_end: 0,
        }
    }

    #[inline]
    fn committed_at(&mut self, va: u64) -> Option<&'a ResidentValue> {
        while let Some(&(&ck, val)) = self.committed_iter.peek() {
            if ck < va {
                self.committed_iter.next();
            } else if ck == va {
                self.committed_iter.next();
                return Some(val);
            } else {
                break;
            }
        }
        None
    }

    #[inline]
    fn lookup(&mut self, va: u64, len: usize) -> LookupView<'a> {
        let end = va.saturating_add(len as u64);
        while let Some(&(&k, &e)) = self.iter.peek() {
            if k < va {
                self.iter.next();
                self.prev_end = self.prev_end.max(e);
            } else {
                break;
            }
        }
        let prev_overlap = self.prev_end > va;
        if let Some(&(&k, &e)) = self.iter.peek() {
            if k == va {
                self.iter.next();
                let next_overlap = self.iter.peek().is_some_and(|(&nk, _)| nk < end);
                self.prev_end = self.prev_end.max(e);
                return if prev_overlap || next_overlap {
                    LookupView::OtherOverlap
                } else {
                    let committed_val = self.committed_at(va);
                    match self
                        .resident
                        .effective_view_with_committed(va, committed_val)
                    {
                        Some(view) => LookupView::Present(view),
                        None => LookupView::Absent,
                    }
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

enum ResidentCursor<'a> {
    Committed(CommittedCursor<'a>),
    Effective(EffectiveSpanCursor<'a>),
}

impl<'a> ResidentCursor<'a> {
    #[inline]
    fn new(resident: &'a WaveResident, include_in_flight: bool) -> Self {
        if !include_in_flight || resident.in_flight.is_empty() {
            Self::Committed(CommittedCursor::new(&resident.committed))
        } else {
            Self::Effective(EffectiveSpanCursor::new(resident))
        }
    }

    #[inline]
    fn lookup(&mut self, va: u64, len: usize) -> LookupView<'a> {
        match self {
            Self::Committed(c) => c.lookup(va, len),
            Self::Effective(c) => c.lookup(va, len),
        }
    }
}

/// Little-endian `i32` slice equality against a byte shadow. On little-endian
/// targets compares directly via `memcmp`/`bcmp` with zero serialization; on
/// big-endian targets falls back to a 32-byte unrolled LE decode loop.
#[inline]
fn eq_le_i32s(bytes: &[u8], vals: &[i32]) -> bool {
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
fn append_le_i32s(dst: &mut Vec<u8>, vals: &[i32]) {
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
    fn emit_full_payload(&mut self, va: u64, payload: StagedPayload<'_>) {
        match payload {
            StagedPayload::Uniform { byte, len } => self.emit_uniform(va, byte, len),
            StagedPayload::Bytes(data) => self.emit_bytes(va, data),
            StagedPayload::LeI32s(vals) => self.emit_le_i32s(va, vals),
        }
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

        let mut skipped = 0usize;
        let pending_resident = &mut self.pending_resident;
        let stage_scratch = &mut self.stage_scratch;
        let diff_scratch = &mut self.diff_scratch;
        let mut pack = DirectPackSink::new(
            self.arena.as_mut(),
            &mut self.copies,
            &mut self.direct_bytes,
            &mut self.direct_pieces,
        );

        let mut cursor = ResidentCursor::new(resident, include_in_flight);
        let mut last_buf: (*const u8, usize, bool) = (std::ptr::null(), 0, false);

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
                compiled.stage_direct_speculative_va_ordered(
                    contract,
                    ctx,
                    stage_scratch,
                    |w: StagedWrite<'_>| -> Result<()> {
                        let len = w.payload.byte_len();
                        if len == 0 {
                            return Ok(());
                        }
                        if w.alloc_size != 0 {
                            let end = w.offset.checked_add(len as u64).ok_or_else(|| {
                                anyhow::anyhow!("{} staging offset overflows", w.alloc)
                            })?;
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
                        let view = cursor.lookup(va, len);
                        let buf_ptr = w.buffer.as_ptr();
                        let buf_len = w.buffer.len();
                        let eligible = if buf_ptr == last_buf.0 && buf_len == last_buf.1 {
                            last_buf.2
                        } else {
                            let e = is_resident_eligible(w.buffer);
                            last_buf = (buf_ptr, buf_len, e);
                            e
                        };

                        if !eligible {
                            if !matches!(view, LookupView::Absent) {
                                pending_resident.push(PendingResidentOp::ClearOverlap(va, len));
                            }
                            pack.emit_full_payload(va, w.payload);
                            return Ok(());
                        }

                        match view {
                            LookupView::OtherOverlap => {
                                pending_resident.push(PendingResidentOp::ClearOverlap(va, len));
                                pack.emit_full_payload(va, w.payload);
                            }
                            LookupView::Absent => match w.payload {
                                StagedPayload::Uniform { byte, len } => {
                                    pack.emit_uniform(va, byte, len);
                                    let rv = if byte == 0xFF {
                                        ResidentValue::AllOnes(len)
                                    } else {
                                        ResidentValue::AllZeros(len)
                                    };
                                    pending_resident.push(PendingResidentOp::Set(va, rv));
                                }
                                StagedPayload::Bytes(data) => {
                                    pack.emit_bytes(va, data);
                                    pending_resident.push(PendingResidentOp::Set(
                                        va,
                                        ResidentValue::from_slice(data),
                                    ));
                                }
                                StagedPayload::LeI32s(vals) => {
                                    diff_scratch.clear();
                                    append_le_i32s(diff_scratch, vals);
                                    pack.emit_bytes(va, diff_scratch);
                                    pending_resident.push(PendingResidentOp::Set(
                                        va,
                                        ResidentValue::from_slice(diff_scratch),
                                    ));
                                }
                            },
                            LookupView::Present(prev) => match w.payload {
                                StagedPayload::Uniform { byte, len } => {
                                    let same_uniform = match (byte, &prev) {
                                        (
                                            0xFF,
                                            EffectiveRef::Value(ResidentValue::AllOnes(prev_len)),
                                        )
                                        | (
                                            0x00,
                                            EffectiveRef::Value(ResidentValue::AllZeros(prev_len)),
                                        ) => Some(*prev_len),
                                        _ => None,
                                    };
                                    if let Some(prev_len) = same_uniform {
                                        if len <= prev_len {
                                            skipped += 1;
                                            return Ok(());
                                        }
                                        let delta = len - prev_len;
                                        pack.emit_uniform(va + prev_len as u64, byte, delta);
                                        let rv = if byte == 0xFF {
                                            ResidentValue::AllOnes(len)
                                        } else {
                                            ResidentValue::AllZeros(len)
                                        };
                                        pending_resident.push(PendingResidentOp::Set(va, rv));
                                    } else {
                                        diff_scratch.clear();
                                        diff_scratch.resize(len, byte);
                                        diff_bytes_against_prev(
                                            va,
                                            prev,
                                            diff_scratch,
                                            &mut pack,
                                            pending_resident,
                                            &mut skipped,
                                        );
                                    }
                                }
                                StagedPayload::LeI32s(vals) => {
                                    // Fast path 1: zero-copy equality or pure tail append
                                    // against an existing `Bytes` or `Appended` shadow.
                                    match prev {
                                        EffectiveRef::Value(ResidentValue::Bytes(base))
                                            if base.len() % 4 == 0 =>
                                        {
                                            let prev_len = base.len();
                                            let prev_words = prev_len / 4;
                                            if len == prev_len && eq_le_i32s(base, vals) {
                                                skipped += 1;
                                                return Ok(());
                                            }
                                            if len > prev_len
                                                && eq_le_i32s(base, &vals[..prev_words])
                                            {
                                                let tail =
                                                    DeltaBytes::from_le_i32s(&vals[prev_words..]);
                                                pack.emit_bytes(
                                                    va + prev_len as u64,
                                                    tail.as_slice(),
                                                );
                                                pending_resident.push(PendingResidentOp::Append {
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
                                            if len == prev_len
                                                && eq_le_i32s(base, &vals[..split])
                                                && eq_le_i32s(tail, &vals[split..])
                                            {
                                                skipped += 1;
                                                return Ok(());
                                            }
                                            if len > prev_len
                                                && eq_le_i32s(base, &vals[..split])
                                                && eq_le_i32s(tail, &vals[split..prev_words])
                                            {
                                                let new_tail =
                                                    DeltaBytes::from_le_i32s(&vals[prev_words..]);
                                                pack.emit_bytes(
                                                    va + prev_len as u64,
                                                    new_tail.as_slice(),
                                                );
                                                pending_resident.push(PendingResidentOp::Append {
                                                    va,
                                                    prev_len,
                                                    tail: new_tail,
                                                });
                                                return Ok(());
                                            }
                                        }
                                        _ => {}
                                    }
                                    // General fallback: materialize once into `diff_scratch`.
                                    diff_scratch.clear();
                                    append_le_i32s(diff_scratch, vals);
                                    diff_bytes_against_prev(
                                        va,
                                        prev,
                                        diff_scratch,
                                        &mut pack,
                                        pending_resident,
                                        &mut skipped,
                                    );
                                }
                                StagedPayload::Bytes(data) => {
                                    diff_bytes_against_prev(
                                        va,
                                        prev,
                                        data,
                                        &mut pack,
                                        pending_resident,
                                        &mut skipped,
                                    );
                                }
                            },
                        }
                        Ok(())
                    },
                )
            },
        );
        let spilled = pack.spilled;
        let total = pack.total;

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
            #[cfg(test)]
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
        if !compiled.direct_single_round_exact()
            || lane.row != 0
            || lane.slot < 0
            || lane.length == 0
            || spec.batch == 0
            || lane.length > spec.lane_limit()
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
}

fn diff_bytes_against_prev(
    va: u64,
    prev: EffectiveRef<'_>,
    data: &[u8],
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
    let prev_bytes_len = match prev {
        EffectiveRef::Value(ResidentValue::Bytes(b)) => Some(b.len()),
        EffectiveRef::Patched { base, .. } => Some(base.len()),
        EffectiveRef::Appended { base, tail } => Some(base.len() + tail.len()),
        _ => None,
    };
    if let Some(prev_len) = prev_bytes_len {
        if lo == prev_len && hi == data.len() && data.len() > prev_len {
            pending_resident.push(PendingResidentOp::Append {
                va,
                prev_len,
                tail: DeltaBytes::from_slice(&data[lo..hi]),
            });
            return;
        }
        if prev_len == data.len() && delta * 2 < data.len() {
            let patch_slice = &data[lo..hi];
            let maybe_becomes_uniform = (data[0] == 0xFF
                && patch_slice[0] == 0xFF
                && is_all_byte(patch_slice, 0xFF))
                || (data[0] == 0x00 && patch_slice[0] == 0x00 && is_all_byte(patch_slice, 0x00));
            if !maybe_becomes_uniform {
                pending_resident.push(PendingResidentOp::Patch {
                    va,
                    full_len: data.len(),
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
mod tests {
    use super::*;

    #[test]
    fn eq_le_i32s_matches_scalar_across_all_lengths_and_positions() {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 33] {
            let vals: Vec<i32> = (0..len).map(|i| (i as i32) * 17 - 12345).collect();
            let mut bytes = Vec::with_capacity(len * 4);
            append_le_i32s(&mut bytes, &vals);
            assert!(eq_le_i32s(&bytes, &vals), "len={len}");
            assert!(!eq_le_i32s(&bytes, &vals[..len.saturating_sub(1)]) || len == 0);
            for idx in [0usize, len / 2, 7, 8, len.saturating_sub(1)] {
                if idx >= len {
                    continue;
                }
                let mut mutated = bytes.clone();
                mutated[idx * 4] ^= 0x01;
                assert!(!eq_le_i32s(&mutated, &vals), "len={len} idx={idx}");
            }
        }
    }

    #[test]
    fn committed_mask_cache_tracks_commits_invalidations_and_in_flight_overlays() {
        let base_va = 0x7f00_0000_0000u64;
        let row_bytes = 16_160usize; // One mask bit per vocabulary entry.
        let slots = 64u64;
        let rb = row_bytes as u64;

        let brute_force = |res: &WaveResident, include_in_flight: bool| -> u64 {
            let mut m = 0u64;
            for s in 0..slots {
                if matches!(
                    res.effective_view(base_va + s * rb, include_in_flight),
                    Some(EffectiveRef::Value(ResidentValue::AllOnes(len))) if *len >= row_bytes
                ) {
                    m |= 1u64 << s;
                }
            }
            m
        };
        let check = |res: &WaveResident, label: &str| {
            for inc in [false, true] {
                assert_eq!(
                    res.all_ones_mask_for_table(base_va, row_bytes, slots, inc),
                    brute_force(res, inc),
                    "{label} include_in_flight={inc}"
                );
            }
        };

        let mut res = WaveResident::new(true);
        check(&res, "empty");

        // Commit even slots as AllOnes(row_bytes) and odd slots as Bytes or short AllOnes.
        let mut ops = Vec::new();
        for s in 0..slots {
            let va = base_va + s * rb;
            if s % 2 == 0 {
                ops.push(PendingResidentOp::Set(
                    va,
                    ResidentValue::AllOnes(row_bytes),
                ));
            } else if s % 4 == 1 {
                ops.push(PendingResidentOp::Set(
                    va,
                    ResidentValue::Bytes(vec![0xff; row_bytes]),
                ));
            } else {
                ops.push(PendingResidentOp::Set(
                    va,
                    ResidentValue::AllOnes(row_bytes - 1),
                ));
            }
        }
        res.set_in_flight_drain(&mut ops);
        check(&res, "first_in_flight");
        res.commit_synced();
        check(&res, "after_first_commit");
        // Second call hits the populated `committed_mask_cache`.
        check(&res, "after_first_commit_cached");

        // In-flight overlay: promote slot 1 -> AllOnes, clear slot 0, overwrite slot 2 -> Bytes,
        // add unrelated VA outside the table.
        ops.push(PendingResidentOp::Set(
            base_va + rb,
            ResidentValue::AllOnes(row_bytes),
        ));
        ops.push(PendingResidentOp::ClearOverlap(base_va, row_bytes));
        ops.push(PendingResidentOp::Set(
            base_va + 2 * rb,
            ResidentValue::Bytes(vec![1u8; row_bytes]),
        ));
        ops.push(PendingResidentOp::Set(
            base_va + 100 * rb,
            ResidentValue::AllOnes(row_bytes),
        ));
        res.set_in_flight_drain(&mut ops);
        check(&res, "second_in_flight");
        res.commit_synced();
        check(&res, "after_second_commit");

        // Surgical `invalidate_spans` removes slots 4..8 while preserving the rest.
        res.invalidate_spans(&[(base_va + 4 * rb, 0, row_bytes * 4)]);
        check(&res, "after_invalidate_spans");

        // Full invalidation clears cache and entries.
        res.invalidate_for_dense();
        check(&res, "after_invalidate_for_dense");
    }

    #[test]
    fn effective_span_cursor_matches_lookup_disjoint_view_across_in_flight_overlays() {
        let mut res = WaveResident::new(true);
        let mut ops = vec![
            PendingResidentOp::Set(0x1000, ResidentValue::AllOnes(64)),
            PendingResidentOp::Set(0x2000, ResidentValue::Bytes(vec![1, 2, 3, 4, 5, 6, 7, 8])),
            PendingResidentOp::Set(0x3000, ResidentValue::Bytes(vec![10, 20, 30, 40])),
            PendingResidentOp::Set(0x4000, ResidentValue::Bytes(vec![7; 32])),
        ];
        res.set_in_flight_drain(&mut ops);
        res.commit_synced();

        // Overlay Patch (0x2000), Append (0x3000), Clear (0x4000), and new Full (0x5000).
        let mut ops2 = vec![
            PendingResidentOp::Patch {
                va: 0x2000,
                full_len: 8,
                offset: 2,
                bytes: DeltaBytes::from_slice(&[99, 100]),
            },
            PendingResidentOp::Append {
                va: 0x3000,
                prev_len: 4,
                tail: DeltaBytes::from_slice(&[50, 60, 70, 80]),
            },
            PendingResidentOp::ClearOverlap(0x4000, 32),
            PendingResidentOp::Set(0x5000, ResidentValue::AllOnes(128)),
        ];
        res.set_in_flight_drain(&mut ops2);

        let queries = [
            (0x0800u64, 16usize),
            (0x1000, 64),
            (0x1020, 16),
            (0x2000, 8),
            (0x3000, 8),
            (0x4000, 32),
            (0x5000, 128),
            (0x6000, 32),
        ];
        let summarize = |view: LookupView<'_>| -> String {
            match view {
                LookupView::Absent => "Absent".to_string(),
                LookupView::OtherOverlap => "OtherOverlap".to_string(),
                LookupView::Present(EffectiveRef::Value(v)) => format!("Val({v:?})"),
                LookupView::Present(EffectiveRef::Patched {
                    base,
                    offset,
                    patch,
                }) => format!("Patched({base:?},{offset},{patch:?})"),
                LookupView::Present(EffectiveRef::Appended { base, tail }) => {
                    format!("Appended({base:?},{tail:?})")
                }
            }
        };
        let mut cursor = EffectiveSpanCursor::new(&res);
        for &(va, len) in &queries {
            let got = summarize(cursor.lookup(va, len));
            let want = summarize(res.lookup_disjoint_view(va, len, true));
            assert_eq!(got, want, "va={va:#x} len={len}");
        }
    }

    #[test]
    fn le_i32_fast_paths_match_scalar_bytes_across_sizes() {
        for len in [0usize, 1, 3, 7, 8, 9, 31, 32, 64, 65, 257, 1024] {
            let vals: Vec<i32> = (0..len)
                .map(|i| (i as i32).wrapping_mul(1_103_515_245) ^ -0x1234_5678)
                .collect();
            let expected: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
            assert!(eq_le_i32s(&expected, &vals));
            let delta = DeltaBytes::from_le_i32s(&vals);
            assert_eq!(delta.as_slice(), expected.as_slice());

            let mut appended = vec![0xabu8; 5];
            append_le_i32s(&mut appended, &vals);
            assert_eq!(&appended[..5], &[0xabu8; 5]);
            assert_eq!(&appended[5..], expected.as_slice());

            let mut copies = Vec::new();
            let mut direct_bytes = Vec::new();
            let mut direct_pieces = Vec::new();
            let mut arena = RoundUploadArena::new(4096).expect("arena");
            let mut sink = DirectPackSink::new(
                Some(&mut arena),
                &mut copies,
                &mut direct_bytes,
                &mut direct_pieces,
            );
            sink.emit_le_i32s(0x8000_0000, &vals);
            if len == 0 {
                assert!(copies.is_empty() && direct_pieces.is_empty());
            } else if expected.len() <= 4096 {
                assert!(!sink.spilled);
                assert_eq!(copies.len(), 1);
                let (va, off, n) = copies[0];
                assert_eq!(va, 0x8000_0000);
                assert_eq!(n, expected.len());
                assert_eq!(arena.get(off, n), expected.as_slice());
            } else {
                assert!(sink.spilled);
                assert_eq!(direct_bytes, expected);
            }
        }
    }
}
