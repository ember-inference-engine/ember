//! Stream-pipelined rank-local state-transfer bursts (`init*`, `restore*`,
//! `snapshot*`, `resume*`) for DP4-EP4 waves.
//!
//! Under `--dp-ep`, every joining or checkpointing lane starts (or closes) with
//! a strictly rank-local state-transfer rung that enters no world `LaunchGate`
//! and uses no Engram rows. Running `advance_dp_ep_local_rungs` through serial
//! `prefill_step` previously paid one full `cuStreamSynchronize` stall per lane
//! (16–64 serial GPU-CPU drains on C32–C128 bursts while peer GPUs wait at
//! `dp_ep_agree_step`).
//!
//! Because all launches on `self.stream` execute in strict FIFO order and every
//! live lane owns a disjoint `(frame, slot)` row in `completion_records`, a
//! burst of `M >= 2` eligible lanes can pack all `M` lanes' staging writes into
//! one contiguous pinned [`RoundUploadArena`], enqueue all `M` batches of
//! `copy_htod_batch_async` + `graph_launch_local` + `readback::enqueue_ahead`
//! onto `self.stream` back-to-back, wait on **one** `cuStreamSynchronize`, and
//! then validate every lane's `CompletionHeader` in exact lane order. At most
//! one rung per lane enters each burst so intra-lane refusal ordering stays
//! bit-identical (no lane ever launches rung `k + 1` before rung `k` validates).

use super::*;
use crate::session::readback::{Ahead, Site};
use crate::session::RoundUploadArena;

/// Minimum write size eligible for cross-lane read-only pinned-slab
/// deduplication. Smaller writes stay inline so VA-adjacent staging fields
/// coalesce into minimal `cuMemcpyHtoDAsync` descriptors.
const DEDUP_MIN_BYTES: usize = 256;

/// Write size at or above which cross-lane deduplication always runs even when
/// a write is VA-adjacent to the previous write (e.g. DSV4.1's `517,120 B`
/// `admission_histogram` or `16,160 B` `admission_grammar_mask`). Sharing one
/// pinned slab across all `M` lanes saves `(M - 1) * len` pinned bytes and
/// host memory traffic at the cost of at most one extra H2D copy descriptor.
pub(crate) const UNIFORM_ALWAYS_DEDUP_BYTES: usize = 4096;

/// Whether a lane in `run_one_local_state_burst` should rescue a CPU-only
/// Deferred Engram host gather during the `restore*`/`snapshot*`/`init*` GPU
/// burst.
///
/// Always returns `true` for chunks that cannot join a wide `PackedPrefill`
/// cohort (`next_tokens > max_packed_query_tokens`, e.g. `512..=4096`-token
/// cold/post-snapshot rungs when packed shapes cap at `256` tokens/lane), when
/// no packed prefill graphs are declared (`max_packed_query_tokens == 0`), or
/// when fewer than 2 packed-eligible lanes exist on this rank. Returns `false`
/// when `>= 2` lanes have packed-sized next rungs so `PREFETCH_POOL_SLOTS`
/// stays free for single-slot packed cohort prearming.
#[inline]
fn should_rescue_local_burst_engram(
    next_tokens: usize,
    max_packed_query_tokens: usize,
    packed_eligible_lanes: usize,
) -> bool {
    next_tokens > 0
        && (max_packed_query_tokens == 0
            || next_tokens > max_packed_query_tokens
            || packed_eligible_lanes < 2)
}

/// Borrowed payload handed to [`LocalStateBurstArena::pack_lane_payloads`].
#[derive(Clone, Copy)]
pub(crate) enum BurstPayload<'a> {
    /// Non-uniform staged byte slice.
    Bytes(&'a [u8]),
    /// Repeated single-byte fill (`0x00`, `0xFF`, or arbitrary fill byte),
    /// bypassing host `Vec<u8>` materialization and cross-lane `memcmp` scans.
    Uniform(u8),
    /// Short concrete prefix (`<= 8` bytes, e.g. element 0 of a
    /// `SUBMISSION_ROW` scalar array) followed by a repeated single-byte fill
    /// (`0x00` or `0xFF`) for the remainder of the write.
    PrefixUniform { head: &'a [u8], pad_byte: u8 },
}

impl<'a> BurstPayload<'a> {
    /// Borrow a [`LocalWritePayload`] directly as a [`BurstPayload`] without
    /// allocating or materializing symbolic/inline payloads.
    #[inline]
    pub(crate) fn from_local_payload(
        payload: &'a ember_core::stage_contract::LocalWritePayload,
    ) -> Self {
        match payload {
            ember_core::stage_contract::LocalWritePayload::Bytes(bytes) => {
                Self::Bytes(bytes.as_slice())
            }
            ember_core::stage_contract::LocalWritePayload::Inline { bytes, len } => {
                let n = usize::from(*len).min(bytes.len());
                Self::Bytes(&bytes[..n])
            }
            ember_core::stage_contract::LocalWritePayload::Uniform { byte, .. } => {
                Self::Uniform(*byte)
            }
            ember_core::stage_contract::LocalWritePayload::PrefixUniform {
                head,
                head_len,
                pad_byte,
                ..
            } => {
                let n = usize::from(*head_len).min(head.len());
                Self::PrefixUniform {
                    head: &head[..n],
                    pad_byte: *pad_byte,
                }
            }
        }
    }
}

#[inline]
pub(crate) fn prefix_uniform_dedup_sig(
    head: &[u8],
    pad_byte: u8,
    len: usize,
) -> (usize, u64, u64, u64) {
    debug_assert!(len >= 24);
    let mut head_bytes = [pad_byte; 8];
    let n = head.len().min(8);
    head_bytes[..n].copy_from_slice(&head[..n]);
    let pad_word = u64::from_le_bytes([pad_byte; 8]);
    (len, u64::from_le_bytes(head_bytes), pad_word, pad_word)
}

#[inline]
fn dedup_sig(bytes: &[u8]) -> (usize, u64, u64, u64) {
    let len = bytes.len();
    debug_assert!(len >= 16);
    let mid = len / 2 - 4;
    let head = u64::from_le_bytes(bytes[..8].try_into().expect("len >= 16"));
    let center = u64::from_le_bytes(bytes[mid..mid + 8].try_into().expect("len >= 16"));
    let tail = u64::from_le_bytes(bytes[len - 8..].try_into().expect("len >= 16"));
    (len, head, center, tail)
}

/// Reusable pinned staging and read-ahead buffers for DP-EP rank-local
/// state-transfer bursts, lazily allocated on the first multi-lane (`M >= 2`)
/// burst so single-lane boots allocate zero extra pinned memory.
///
/// Honors `#563`: once any async copy is enqueued on `self.stream`, `unsynced`
/// stays armed until `cuStreamSynchronize` returns `Ok(())`. If the arena drops
/// while `unsynced` is still set, every pinned backing buffer is leaked rather
/// than freed under unproven DMA.
#[derive(Default)]
pub(in crate::serve) struct LocalStateBurstArena {
    upload: Option<RoundUploadArena>,
    upload_lock_failed: bool,
    pub(in crate::serve::dp_ep_wave) header_slots: Vec<Option<ember_cuda::Pinned>>,
    copies: Vec<(u64, usize, usize)>,
    lane_copy_ranges: Vec<(usize, usize)>,
    pack_order: Vec<(u64, usize, usize)>,
    dedup_by_sig: std::collections::HashMap<(usize, u64, u64, u64), usize>,
    shared_zero: Option<(usize, usize)>,
    shared_ones: Option<(usize, usize)>,
    unsynced: bool,
    #[cfg(test)]
    pub(in crate::serve) leak_witness: Option<std::rc::Rc<()>>,
}

impl Drop for LocalStateBurstArena {
    fn drop(&mut self) {
        if self.unsynced {
            if let Some(upload) = self.upload.take() {
                std::mem::forget(upload);
            }
            for slot in &mut self.header_slots {
                if let Some(pinned) = slot.take() {
                    std::mem::forget(pinned);
                }
            }
        }
    }
}

impl LocalStateBurstArena {
    #[inline]
    pub(crate) fn is_unsynced(&self) -> bool {
        self.unsynced
    }

    #[inline]
    pub(crate) fn mark_unsynced(&mut self) {
        self.unsynced = true;
    }

    #[inline]
    pub(crate) fn mark_synced(&mut self) {
        self.unsynced = false;
    }

    #[cfg(test)]
    pub(crate) fn begin_upload(&mut self, total_bytes: usize, lane_count: usize) -> Result<bool> {
        self.begin_upload_with_uniform(total_bytes, 0, 0, lane_count)
    }

    /// Begin a burst upload where large (`>= UNIFORM_ALWAYS_DEDUP_BYTES`)
    /// `0x00` and `0xFF` uniform writes across all `lane_count` lanes share one
    /// pre-seeded pinned slab each (`max_uniform_zero` and `max_uniform_ones`
    /// bytes) instead of budgeting `lane_count * len` pinned bytes.
    pub(crate) fn begin_upload_with_uniform(
        &mut self,
        non_uniform_bytes: usize,
        max_uniform_zero: usize,
        max_uniform_ones: usize,
        lane_count: usize,
    ) -> Result<bool> {
        if self.unsynced || (self.upload.is_none() && self.upload_lock_failed) {
            return Ok(false);
        }
        self.copies.clear();
        self.lane_copy_ranges.clear();
        self.lane_copy_ranges.reserve(lane_count);
        self.dedup_by_sig.clear();
        self.shared_zero = None;
        self.shared_ones = None;
        if self.header_slots.len() < lane_count {
            self.header_slots.resize_with(lane_count, || None);
        }
        let total_bytes = non_uniform_bytes
            .saturating_add(max_uniform_zero)
            .saturating_add(max_uniform_ones);
        if total_bytes == 0 {
            return Ok(true);
        }
        let ready = match self.upload.as_mut() {
            Some(arena) => arena.begin_round(total_bytes).is_ok(),
            None => {
                let cap = total_bytes
                    .checked_next_power_of_two()
                    .unwrap_or(total_bytes)
                    .max(1 << 16);
                match RoundUploadArena::new(cap) {
                    Ok(arena) => {
                        self.upload = Some(arena);
                        true
                    }
                    Err(_) => {
                        self.upload_lock_failed = true;
                        false
                    }
                }
            }
        };
        if !ready {
            return Ok(false);
        }
        if max_uniform_zero > 0 || max_uniform_ones > 0 {
            let arena = self
                .upload
                .as_mut()
                .expect("non-empty uniform pre-seed requires RoundUploadArena");
            if max_uniform_zero > 0 {
                let off = arena.put_filled(max_uniform_zero, 0x00)?;
                self.shared_zero = Some((off, max_uniform_zero));
            }
            if max_uniform_ones > 0 {
                let off = arena.put_filled(max_uniform_ones, 0xFF)?;
                self.shared_ones = Some((off, max_uniform_ones));
            }
        }
        Ok(true)
    }

    /// Sort `self.pack_order` into ascending device-VA order whenever all
    /// staged intervals for this lane are non-wrapping and strictly pairwise
    /// disjoint so contiguous buffers merge into minimal `cuMemcpyHtoDAsync`
    /// descriptors; otherwise preserve exact original write order.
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

    fn append_copy_span(&mut self, va: u64, offset: usize, len: usize, lane_copy_start: usize) {
        if len == 0 {
            return;
        }
        if self.copies.len() > lane_copy_start {
            if let Some(last) = self.copies.last_mut() {
                let contiguous_va = last.0.checked_add(last.2 as u64) == Some(va);
                let contiguous_off = last.1.checked_add(last.2) == Some(offset);
                if contiguous_va && contiguous_off {
                    last.2 += len;
                    return;
                }
            }
        }
        self.copies.push((va, offset, len));
    }

    /// Pack one lane's pre-resolved writes (`(device_va, key, len)`, optional
    /// page-table row, and optional state override word) into `self.upload` and
    /// record its coalesced copy slice in `self.lane_copy_ranges`.
    #[cfg(test)]
    pub(crate) fn pack_lane_with<'a>(
        &mut self,
        page_table: Option<(u64, &[i32], usize)>,
        entries: &[(u64, usize, usize)],
        get_data: impl Fn(usize) -> Option<&'a [u8]>,
        extra: Option<(u64, [u8; 4])>,
    ) -> Result<()> {
        let pt_slice = page_table.map(|(va, pages, pt_entries)| {
            crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::full(
                va, pages, pt_entries,
            )
        });
        self.pack_lane_with_pt_slice(pt_slice, entries, get_data, extra)
    }

    /// Subrange-aware counterpart to [`Self::pack_lane_with`].
    pub(crate) fn pack_lane_with_pt_slice<'a>(
        &mut self,
        page_table: Option<
            crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice<'_>,
        >,
        entries: &[(u64, usize, usize)],
        get_data: impl Fn(usize) -> Option<&'a [u8]>,
        extra: Option<(u64, [u8; 4])>,
    ) -> Result<()> {
        self.pack_lane_payloads_with_pt_slice(
            page_table,
            entries,
            |key| match get_data(key) {
                Some(bytes) => BurstPayload::Bytes(bytes),
                None => BurstPayload::Uniform(0x00),
            },
            extra,
        )
    }

    /// Pack one lane's pre-resolved writes carrying either concrete byte slices
    /// or symbolic [`BurstPayload::Uniform`] fills into `self.upload`.
    ///
    /// Large (`>= UNIFORM_ALWAYS_DEDUP_BYTES`) `0x00` and `0xFF` uniform fills
    /// reuse `self.shared_zero` / `self.shared_ones` in O(1) without host
    /// allocation, `memcpy`, or cross-lane `memcmp`.
    pub(crate) fn pack_lane_payloads<'a>(
        &mut self,
        page_table: Option<(u64, &[i32], usize)>,
        entries: &[(u64, usize, usize)],
        get_payload: impl Fn(usize) -> BurstPayload<'a>,
        extra: Option<(u64, [u8; 4])>,
    ) -> Result<()> {
        let pt_slice = page_table.map(|(va, pages, pt_entries)| {
            crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::full(
                va, pages, pt_entries,
            )
        });
        self.pack_lane_payloads_with_pt_slice(pt_slice, entries, get_payload, extra)
    }

    /// Subrange-aware counterpart to [`Self::pack_lane_payloads`].
    pub(crate) fn pack_lane_payloads_with_pt_slice<'a>(
        &mut self,
        page_table: Option<
            crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice<'_>,
        >,
        entries: &[(u64, usize, usize)],
        get_payload: impl Fn(usize) -> BurstPayload<'a>,
        extra: Option<(u64, [u8; 4])>,
    ) -> Result<()> {
        let lane_copy_start = self.copies.len();
        self.pack_order.clear();
        if let Some(slice) = page_table {
            let len = slice.len();
            if len > 0 {
                self.pack_order.push((slice.device_va(), len, 0));
            }
        }
        for (idx, &(va, _, len)) in entries.iter().enumerate() {
            if len > 0 {
                self.pack_order.push((va, len, idx + 1));
            }
        }
        if let Some((va, _)) = extra {
            self.pack_order.push((va, 4, usize::MAX));
        }
        self.coalesce_pack_order();

        for i in 0..self.pack_order.len() {
            let (va, len, tag) = self.pack_order[i];
            let contiguous_with_prev = self.copies.len() > lane_copy_start
                && self
                    .copies
                    .last()
                    .is_some_and(|last| last.0.checked_add(last.2 as u64) == Some(va));
            let allow_dedup = len >= UNIFORM_ALWAYS_DEDUP_BYTES
                || (len >= DEDUP_MIN_BYTES && !contiguous_with_prev);
            let offset = {
                let arena = self
                    .upload
                    .as_mut()
                    .expect("non-empty lane pack requires allocated RoundUploadArena");
                if tag == 0 {
                    let slice = page_table.expect("tag 0 requires page_table");
                    arena.put_with(len, |dst| {
                        slice.fill_into(dst);
                    })?
                } else if tag == usize::MAX {
                    let (_, bytes) = extra.expect("extra tag requires extra bytes");
                    arena.put(&bytes)?
                } else {
                    let (_, key, _) = entries[tag - 1];
                    match get_payload(key) {
                        BurstPayload::Bytes(bytes) => {
                            if allow_dedup {
                                let sig = dedup_sig(bytes);
                                if let Some(&existing_off) = self.dedup_by_sig.get(&sig) {
                                    if &arena.staged_bytes()[existing_off..existing_off + len]
                                        == bytes
                                    {
                                        existing_off
                                    } else {
                                        arena.put(bytes)?
                                    }
                                } else {
                                    let off = arena.put(bytes)?;
                                    self.dedup_by_sig.insert(sig, off);
                                    off
                                }
                            } else {
                                arena.put(bytes)?
                            }
                        }
                        BurstPayload::Uniform(0x00) => {
                            if allow_dedup {
                                if let Some((z_off, z_len)) = self.shared_zero {
                                    if z_len >= len {
                                        z_off
                                    } else {
                                        let off = arena.put_filled(len, 0x00)?;
                                        self.shared_zero = Some((off, len));
                                        off
                                    }
                                } else {
                                    let off = arena.put_filled(len, 0x00)?;
                                    self.shared_zero = Some((off, len));
                                    off
                                }
                            } else {
                                arena.put_filled(len, 0x00)?
                            }
                        }
                        BurstPayload::Uniform(0xFF) => {
                            if allow_dedup {
                                if let Some((o_off, o_len)) = self.shared_ones {
                                    if o_len >= len {
                                        o_off
                                    } else {
                                        let off = arena.put_filled(len, 0xFF)?;
                                        self.shared_ones = Some((off, len));
                                        off
                                    }
                                } else {
                                    let off = arena.put_filled(len, 0xFF)?;
                                    self.shared_ones = Some((off, len));
                                    off
                                }
                            } else {
                                arena.put_filled(len, 0xFF)?
                            }
                        }
                        BurstPayload::Uniform(byte) => arena.put_filled(len, byte)?,
                        BurstPayload::PrefixUniform { head, pad_byte } => {
                            let n = head.len().min(len);
                            if allow_dedup && len >= 24 {
                                let sig = prefix_uniform_dedup_sig(head, pad_byte, len);
                                if let Some(&existing_off) = self.dedup_by_sig.get(&sig) {
                                    let existing =
                                        &arena.staged_bytes()[existing_off..existing_off + len];
                                    if existing[..n] == head[..n]
                                        && super::mtp::wave_upload::simd_diff::is_all_byte(
                                            &existing[n..],
                                            pad_byte,
                                        )
                                    {
                                        existing_off
                                    } else {
                                        arena.put_with(len, |dst| {
                                            dst[..n].copy_from_slice(&head[..n]);
                                            dst[n..].fill(pad_byte);
                                        })?
                                    }
                                } else {
                                    let off = arena.put_with(len, |dst| {
                                        dst[..n].copy_from_slice(&head[..n]);
                                        dst[n..].fill(pad_byte);
                                    })?;
                                    self.dedup_by_sig.insert(sig, off);
                                    off
                                }
                            } else {
                                arena.put_with(len, |dst| {
                                    dst[..n].copy_from_slice(&head[..n]);
                                    dst[n..].fill(pad_byte);
                                })?
                            }
                        }
                    }
                }
            };
            self.append_copy_span(va, offset, len, lane_copy_start);
        }
        let lane_copy_end = self.copies.len();
        self.lane_copy_ranges.push((lane_copy_start, lane_copy_end));
        Ok(())
    }

    #[cfg(test)]
    fn pack_lane(
        &mut self,
        page_table: Option<(u64, &[i32], usize)>,
        writes: &[(u64, Option<&[u8]>, usize)],
        extra: Option<(u64, [u8; 4])>,
    ) -> Result<()> {
        let entries: Vec<(u64, usize, usize)> = writes
            .iter()
            .enumerate()
            .map(|(idx, &(va, _, len))| (va, idx, len))
            .collect();
        self.pack_lane_with(page_table, &entries, |idx| writes[idx].1, extra)
    }

    #[inline]
    pub(crate) fn lane_copies(&self, lane: usize) -> &[(u64, usize, usize)] {
        let (start, end) = self.lane_copy_ranges[lane];
        &self.copies[start..end]
    }

    #[inline]
    pub(crate) fn upload_bytes(&self) -> &[u8] {
        self.upload
            .as_ref()
            .map_or(&[], crate::session::RoundUploadArena::staged_bytes)
    }
}

/// Abstract stream operations for the DP-EP local state-transfer burst engine,
/// used by unit tests to verify 1-sync vs `M`-sync driver accounting,
/// multi-sweep chaining, and refusal isolation.
#[cfg(test)]
pub(crate) trait LocalStateBurstOps {
    fn stage_and_launch(&mut self, lane_idx: usize, rung_idx: usize) -> Result<()>;
    fn sync_stream(&mut self) -> Result<()>;
    /// Validate one lane's completion header after `sync_stream`. Returns
    /// `Ok(true)` if the lane succeeded and may continue to further rungs, or
    /// `Ok(false)` if the lane was refused/ended and must stop advancing.
    fn validate_and_advance(&mut self, lane_idx: usize, rung_idx: usize) -> Result<bool>;
}

/// Pure multi-sweep burst scheduler for DP-EP local state-transfer rungs:
/// advances at most one eligible rung per lane per sweep behind a single
/// `sync_stream()`, stopping a refused lane immediately while letting healthy
/// siblings proceed to any subsequent leading local rung (e.g., `init1` ->
/// `snapshot1`).
#[cfg(test)]
pub(crate) fn run_local_state_burst_sweeps<O: LocalStateBurstOps>(
    ops: &mut O,
    mut collect_eligible: impl FnMut(&O) -> Vec<(usize, usize)>,
) -> Result<(usize, usize)> {
    let mut bursts = 0usize;
    let mut rungs_advanced = 0usize;
    loop {
        let batch = collect_eligible(ops);
        if batch.is_empty() {
            break;
        }
        for &(lane_idx, rung_idx) in &batch {
            ops.stage_and_launch(lane_idx, rung_idx)?;
        }
        ops.sync_stream()?;
        bursts += 1;
        for &(lane_idx, rung_idx) in &batch {
            let _ = ops.validate_and_advance(lane_idx, rung_idx)?;
            rungs_advanced += 1;
        }
    }
    Ok((bursts, rungs_advanced))
}

/// Horizontal sweep selection for [`Serving::advance_dp_ep_local_rungs_pipelined`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalRungSweepChoice {
    /// Run only non-resume state-transfer candidates (`init*`/`restore*`/`snapshot*`)
    /// in this sweep so restored exact-hit lanes coalesce into a wider batched
    /// `resume{B}` (`B >= 2`) launch on the next sweep (or so an already-ready
    /// `resume{B}` cohort keeps its batched LM-head launch separate).
    StateTransfersOnly,
    /// Run a ready wide batched `resume{B}` (`B >= 2`) cohort immediately.
    WideBatchedResume,
    /// Pipeline all eligible candidates (state transfers + ready `resume*`)
    /// together behind one single `cuStreamSynchronize`.
    CombinedBurst,
}

/// Decide whether a horizontal sweep of `candidates` (`>= 2`) should split
/// `state_transfers` (`>= 2`) ahead of ready `resume*` lanes or coalesce all
/// candidates behind one single `cuStreamSynchronize`.
///
/// Splitting `state_transfers` ahead of `resume*` only pays off when either:
/// - at least one state-transfer lane feeds a wide batched `resume{B}` (`B >= 2`)
///   cohort on the next sweep (`can_batch_wide_resume && transfers_feeding_batched_resume > 0
///   && resume_count + transfers_feeding_batched_resume >= 2`), or
/// - an already-ready wide batched `resume{B}` cohort exists (`has_ready_wide_batched_resume`).
///
/// Otherwise (e.g. `[init1, init1, resume1]`, `[snapshot1, snapshot1, resume1]`,
/// or batch-ineligible masked `resume1` lanes), splitting adds a pure wasted
/// inter-step `cuStreamSynchronize`; returning `CombinedBurst` executes every
/// candidate in one stream sync.
#[inline]
fn select_local_rung_sweep_choice(
    state_transfer_count: usize,
    resume_count: usize,
    transfers_feeding_batched_resume: usize,
    can_batch_wide_resume: bool,
    has_ready_wide_batched_resume: bool,
) -> LocalRungSweepChoice {
    if state_transfer_count >= 2 {
        let unlocks_wider_resume = can_batch_wide_resume
            && transfers_feeding_batched_resume > 0
            && resume_count.saturating_add(transfers_feeding_batched_resume) >= 2;
        if resume_count == 0 || unlocks_wider_resume || has_ready_wide_batched_resume {
            return LocalRungSweepChoice::StateTransfersOnly;
        }
        return LocalRungSweepChoice::CombinedBurst;
    }
    if has_ready_wide_batched_resume {
        LocalRungSweepChoice::WideBatchedResume
    } else {
        LocalRungSweepChoice::CombinedBurst
    }
}

/// Only the first user of the carved transfer row can move ahead of packing.
/// A snapshot writes it, and even a device restore must consume it before a
/// later host copy can overwrite it. Consume only the burst-local descriptor;
/// the ladder remains intact if preparation has to be retried.
fn take_leading_host_restore<'a>(
    transfers: impl Iterator<Item = (&'a mut Option<(i64, i64)>, bool)>,
    is_host: impl Fn(i64) -> bool,
) -> Option<(i64, i64)> {
    for (restore, snapshot) in transfers {
        if snapshot {
            return None;
        }
        if let Some((src, _)) = *restore {
            return if is_host(src) { restore.take() } else { None };
        }
    }
    None
}

struct PreparedBurstLane {
    lane_idx: usize,
    is_mtp: bool,
    is_resume: bool,
    use_local_writes: bool,
    k: usize,
    graph: String,
    exec: u64,
    frame: usize,
    slot: i64,
    tokens: usize,
    boundary: Option<usize>,
    header_span: Option<(u64, usize)>,
    writes_range: (usize, usize),
    began: std::time::Instant,
    reports_len: usize,
    virtual_restore: Option<(i64, i64)>,
    virtual_snapshot: Option<(i64, i64)>,
}

impl Serving {
    /// Whether `live`'s next prefill rung is eligible to join a multi-lane
    /// DP-EP local state-transfer burst (`init*`, `restore*`, `snapshot*`, or
    /// wide MTP exact-hit `resume*`; strictly non-collective, zero Engram).
    /// Returns `(is_mtp, rung_idx, is_resume)`.
    fn eligible_local_state_burst_rung(&self, live: &Live) -> Option<(bool, usize, bool)> {
        if live.done || live.restore_refused() || live.host_return_pending() {
            return None;
        }
        if let Some(state) = live.mtp_prefill.as_ref() {
            let k = state.next;
            let report = state.reports.get(k)?;
            let graph_index = self.dp_ep_graph_index();
            if graph_index.is_collective(&report.graph) {
                return None;
            }
            let is_transfer = graph_index.is_state_transfer(&report.graph);
            let is_resume = !is_transfer && graph_index.is_local_resume(&report.graph);
            if !is_transfer && !is_resume {
                return None;
            }
            if is_resume {
                if k != state.last_prefill
                    || state.media
                    || self.grammar.is_some()
                    || live.grammar.is_some()
                    || live.logprobs.is_some()
                {
                    return None;
                }
            } else if k == state.last_prefill
                || report.sample
                || graph_index.is_sampling_launch(&report.graph)
            {
                return None;
            }
            drop(graph_index);
            if state.engram_rows.get(k).copied().unwrap_or(0) > 0
                || self.engram_consumes(&report.graph)
            {
                return None;
            }
            return Some((true, k, is_resume));
        }
        let state = live.prefill.as_ref()?;
        let k = state.next;
        let report = state.reports.get(k)?;
        let graph_index = self.dp_ep_graph_index();
        if graph_index.is_collective(&report.graph) {
            return None;
        }
        if !graph_index.is_state_transfer(&report.graph) {
            return None;
        }
        if report.sample
            || graph_index.is_sampling_launch(&report.graph)
            || self.grammar.is_some()
            || (k == 0 && state.first_rung.is_some())
        {
            return None;
        }
        drop(graph_index);
        if self.engram_consumes(&report.graph) {
            return None;
        }
        Some((false, k, false))
    }

    /// Whether a lane already accepted by [`Self::eligible_local_state_burst_rung`]
    /// with `is_resume == true` may join a multi-lane wide `resume{B}` (`B >= 2`)
    /// launch instead of individual `resume1` launches.
    fn eligible_wide_batched_resume_lane(live: &Live) -> bool {
        if live.packed_mask().is_some() {
            return false;
        }
        live.mtp_prefill
            .as_ref()
            .is_some_and(|state| state.page_table_window_len == 0)
    }

    /// Select the next compatible wide batched `resume{B}` (`B >= 2`) cohort
    /// from ready `resume*` lane indices. Returns `Some((graph_name, cohort))`
    /// when a declared `resume{B}` covers at least two compatible lanes (respecting
    /// shared-sampling compatibility and clamping to the graph's batch capacity),
    /// or `None` when callers should fall back to `run_one_local_state_burst`.
    fn select_wide_batched_resume_cohort(
        &self,
        lives: &[Live],
        resume_indices: &[usize],
    ) -> Option<(String, Vec<usize>)> {
        let eligible: Vec<usize> = resume_indices
            .iter()
            .copied()
            .filter(|&idx| Self::eligible_wide_batched_resume_lane(&lives[idx]))
            .collect();
        if eligible.len() < 2 {
            return None;
        }
        let graph_index = self.dp_ep_graph_index();
        let shared_sampling = graph_index.wide_batched_resume_shared_sampling();
        let mut group: Vec<usize> = Vec::with_capacity(eligible.len());
        if shared_sampling {
            let mut visited = vec![false; eligible.len()];
            for i in 0..eligible.len() {
                if visited[i] {
                    continue;
                }
                visited[i] = true;
                group.clear();
                let first_idx = eligible[i];
                let first_lane = &lives[first_idx];
                let first_budget = super::dual_mode_step::lane_remaining_budget(first_lane);
                group.push(first_idx);
                for j in (i + 1)..eligible.len() {
                    if visited[j] {
                        continue;
                    }
                    let cand_idx = eligible[j];
                    let cand_lane = &lives[cand_idx];
                    if super::dual_mode_step::lane_remaining_budget(cand_lane) == first_budget
                        && cand_lane.sampling.same_distribution(&first_lane.sampling)
                    {
                        visited[j] = true;
                        group.push(cand_idx);
                    }
                }
                if group.len() >= 2 {
                    break;
                }
            }
            if group.len() < 2 {
                return None;
            }
        } else {
            group.extend_from_slice(&eligible);
        }
        let (cap, graph) = graph_index.select_wide_batched_resume(group.len())?;
        let graph = graph.to_owned();
        drop(graph_index);
        if self.engram_consumes(&graph) {
            return None;
        }
        group.truncate(cap);
        if group.len() < 2 {
            return None;
        }
        Some((graph, group))
    }

    /// Execute one rank-local wide batched `resume{B}` (`B >= 2`) launch for
    /// `cohort_indices` (`cohort_indices.len() >= 2`), replacing `B` serial
    /// `resume1` LM-head launches with a single batched launch and committing
    /// each lane through `finish_packed_lane_post_launch`.
    fn run_wide_batched_resume_cohort(
        &mut self,
        lives: &mut [Live],
        graph: &str,
        cohort_indices: &[usize],
    ) -> Result<()> {
        let mut execution_rows = self
            .dp_ep_graph_index()
            .state_rows_per_request(graph, &self.contracts.model.graphs)
            .unwrap_or(1)
            .max(u64::try_from(self.state_block_rows.max(1)).unwrap_or(1));
        let now = std::time::Instant::now();
        #[cfg(test)]
        let now = sample_clock::stamp(now);
        let mut max_lane_seq = 0i64;
        for &idx in cohort_indices {
            let lane = &mut lives[idx];
            if lane.per_request.prefill_started.is_none() {
                lane.per_request.prefill_started = Some(now);
            }
            if let Some(st) = lane.mtp_prefill.as_mut() {
                st.whole_ladder = false;
                execution_rows = execution_rows.max(st.execution_rows);
                if let Some(report) = st.reports.get(st.next) {
                    max_lane_seq = max_lane_seq.max(report.sequence);
                }
            }
        }

        // Build executable BEFORE enqueueing any DMA writes (`#563` upload-safety).
        let exec = self.ensure_built(graph, false, None, None)?;
        let cohort_seq = self.submission.saturating_add(1).max(max_lane_seq).max(1);
        let (frame, cohort_report) = {
            let mut batch_lanes: Vec<crate::contract_stage::ResumeBatchLaneRef<'_>> =
                Vec::with_capacity(cohort_indices.len());
            for &idx in cohort_indices {
                let lane = &lives[idx];
                batch_lanes.push(crate::contract_stage::ResumeBatchLaneRef {
                    slot: lane.slot,
                    state_slot: lane.state_slot,
                    generation: lane.resume.generation,
                    consumed: lane.ids.len() as i64,
                    pages: &lane.pages,
                    sampling: &lane.sampling,
                    budget: super::dual_mode_step::lane_remaining_budget(lane),
                    eos_count: super::dual_mode_step::lane_device_eos_count(lane, self.eos.len()),
                });
            }
            self.stage_resume_batch_into_upload(
                graph,
                &batch_lanes,
                cohort_seq,
                execution_rows,
                ember_core::stage_contract::SlotMask::EMPTY,
                None,
                true,
            )?
        };

        self.spec_ready_at = None;
        self.retired_timeline_end = None;
        self.submission = cohort_seq;
        self.prefill_launches = self.prefill_launches.saturating_add(1);
        let (enqueued, upload_res) =
            self.enqueue_staged_prefill_or_direct(frame.as_ref(), "dp-ep wide resume");
        let mut staged = match upload_res {
            Ok(owner) => owner,
            Err((mut owner, err)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued);
                return Err(err);
            }
        };

        let first_record = cohort_indices
            .first()
            .map(|&idx| (cohort_report.frame, lives[idx].slot));
        let launched_at = std::time::Instant::now();
        let launch_res = (|| -> Result<()> {
            self.launch(exec, graph)?;
            self.sync_stream_watched(
                "dp-ep wide batched resume",
                super::stall::RoundShape::prefill(first_record),
            )
        })();
        if let Err(err) = launch_res {
            self.settle_abandoned_prefill_upload(&mut staged, enqueued);
            return Err(err);
        }
        staged.mark_drained();
        self.prefill_upload_synced();

        let wall_us = u64::try_from(launched_at.elapsed().as_micros()).unwrap_or(u64::MAX);
        let per_lane_us = wall_us / (cohort_indices.len() as u64).max(1);
        self.note_plan_progress();

        let completion_frames = self.completion_frame_count();
        for &idx in cohort_indices {
            self.note_gap_prefill(lives[idx].slot, per_lane_us);
            self.prefill_rung_costs.observe(0, per_lane_us);
            self.finish_packed_lane_post_launch(
                &mut lives[idx],
                graph,
                true,
                true,
                cohort_seq,
                cohort_report.frame,
                completion_frames,
            )?;
        }
        Ok(())
    }

    /// Whether executing state-transfer rung `k` (`init*`/`restore*`/`snapshot*`)
    /// on `live` immediately exposes a wide batched `resume{B}`-eligible rung at
    /// `k + 1` on the very next sweep.
    fn state_transfer_feeds_wide_batched_resume(
        &self,
        live: &Live,
        is_mtp: bool,
        k: usize,
    ) -> bool {
        if !is_mtp
            || live.done
            || live.restore_refused()
            || live.host_return_pending()
            || self.grammar.is_some()
            || live.grammar.is_some()
            || live.logprobs.is_some()
            || live.packed_mask().is_some()
        {
            return false;
        }
        let Some(state) = live.mtp_prefill.as_ref() else {
            return false;
        };
        let next_k = k.saturating_add(1);
        if state.media || next_k != state.last_prefill {
            return false;
        }
        let Some(next_report) = state.reports.get(next_k) else {
            return false;
        };
        let graph_index = self.dp_ep_graph_index();
        let is_local_resume = !graph_index.is_collective(&next_report.graph)
            && !graph_index.is_state_transfer(&next_report.graph)
            && graph_index.is_local_resume(&next_report.graph);
        drop(graph_index);
        is_local_resume
            && state.engram_rows.get(next_k).copied().unwrap_or(0) == 0
            && !self.engram_consumes(&next_report.graph)
    }

    /// Advance leading purely rank-local state-transfer and exact-resume rungs
    /// (`init*`, `restore*`, `snapshot*`, wide MTP `resume*`) across all active
    /// local lanes, stream-pipelining `M >= 2` state-transfer lanes behind one
    /// `cuStreamSynchronize` per horizontal sweep and collapsing `M >= 2` ready
    /// wide MTP exact-resume lanes into the smallest covering `resume{B}` launch
    /// before falling back to serial `prefill_step` for single-lane or
    /// ineligible rungs.
    pub(super) fn advance_dp_ep_local_rungs_pipelined(&mut self, lives: &mut [Live]) -> Result<()> {
        loop {
            #[cfg(test)]
            if self.scripted.is_some() {
                break;
            }
            if self.deterministic
                || self.s.session.is_none()
                || super::state_write_enabled()
                || super::profile_prefill_enabled()
                || super::shutdown::requested()
                || self.local_state_burst.is_unsynced()
            {
                break;
            }
            let candidates: Vec<(usize, bool, usize, bool)> = lives
                .iter()
                .enumerate()
                .filter_map(|(lane_idx, lane)| {
                    let (is_mtp, k, is_resume) = self.eligible_local_state_burst_rung(lane)?;
                    Some((lane_idx, is_mtp, k, is_resume))
                })
                .collect();
            if candidates.len() < 2 {
                break;
            }
            let state_transfers: Vec<(usize, bool, usize, bool)> = candidates
                .iter()
                .copied()
                .filter(|&(_, _, _, is_resume)| !is_resume)
                .collect();
            let resume_indices: Vec<usize> = candidates
                .iter()
                .filter_map(|&(lane_idx, _, _, is_resume)| is_resume.then_some(lane_idx))
                .collect();
            let can_batch_wide_resume = !self.prefill_upload.is_unsynced()
                && self
                    .dp_ep_graph_index()
                    .select_wide_batched_resume(2)
                    .is_some();
            let wide_resume_cohort = (resume_indices.len() >= 2 && can_batch_wide_resume)
                .then(|| self.select_wide_batched_resume_cohort(lives, &resume_indices))
                .flatten();
            let transfers_feeding_batched_resume = if state_transfers.len() >= 2
                && !resume_indices.is_empty()
                && can_batch_wide_resume
                && wide_resume_cohort.is_none()
            {
                state_transfers
                    .iter()
                    .filter(|&&(lane_idx, is_mtp, k, _)| {
                        self.state_transfer_feeds_wide_batched_resume(&lives[lane_idx], is_mtp, k)
                    })
                    .count()
            } else {
                0
            };
            match select_local_rung_sweep_choice(
                state_transfers.len(),
                resume_indices.len(),
                transfers_feeding_batched_resume,
                can_batch_wide_resume,
                wide_resume_cohort.is_some(),
            ) {
                LocalRungSweepChoice::StateTransfersOnly => {
                    if !self.run_one_local_state_burst(lives, &state_transfers)? {
                        break;
                    }
                    continue;
                }
                LocalRungSweepChoice::WideBatchedResume => {
                    let (graph, cohort) =
                        wide_resume_cohort.expect("WideBatchedResume requires selected cohort");
                    self.run_wide_batched_resume_cohort(lives, &graph, &cohort)?;
                    continue;
                }
                LocalRungSweepChoice::CombinedBurst => {
                    if !self.run_one_local_state_burst(lives, &candidates)? {
                        break;
                    }
                }
            }
        }
        // Drain any remaining single-lane (`M == 1`), deterministic, replay, or
        // ineligible rank-local rungs (including rank-local `vision*` encoders)
        // through the existing serial path. Yield after running at most one heavy
        // `vision*` launch per wave boundary whenever this rank already has >= 1
        // lane ready for a collective step (decode/spec/prefill) so multi-image
        // bursts do not convoy-stall sibling GPUs while staying guaranteed to
        // report live collective work to `dp_ep_agree_step` (never exiting `Done`
        // prematurely).
        let mut vision_ran = false;
        let mut any_collective_ready = lives.iter().any(|l| {
            !l.done
                && !l.host_return_pending()
                && (lane_is_decode_ready(l)
                    || next_prefill_report(l)
                        .is_some_and(|(r, _)| self.is_dp_ep_collective_graph(&r.graph)))
        });
        for lane in lives.iter_mut() {
            if lane.done || lane.host_return_pending() {
                continue;
            }
            while let Some((report, _)) = next_prefill_report(lane) {
                let graph = report.graph.as_str();
                if self.is_dp_ep_collective_graph(graph) {
                    any_collective_ready = true;
                    break;
                }
                let is_vision = self.dp_ep_graph_index().is_vision(graph);
                if is_vision && vision_ran && any_collective_ready {
                    break;
                }
                self.prefill_step(lane)?;
                if is_vision {
                    vision_ran = true;
                }
                if lane.done {
                    break;
                }
                if !any_collective_ready
                    && (lane_is_decode_ready(lane)
                        || next_prefill_report(lane)
                            .is_some_and(|(r, _)| self.is_dp_ep_collective_graph(&r.graph)))
                {
                    any_collective_ready = true;
                }
            }
        }
        Ok(())
    }

    /// Stage any packed-mask prefill overlay for `state` and surgically evict
    /// ONLY `sampling_grammar_mask[state.slot]` from `WaveResident` when an
    /// overlay or width-1 admission arm was applied.
    ///
    /// `stage_prefill` only mutates host-side writes (`admission_grammar_mask`,
    /// `admission_grammar_enabled`, and/or `sampling_grammar_mask[state.slot]`),
    /// which flow through `AdmissionResident` and `invalidate_spans(copies)`,
    /// plus the device-side `_admission_copy` into `sampling_grammar_mask[slot]`.
    /// Evicting only `state.slot` preserves `AdmissionResident` (517 KiB
    /// `admission_histogram` + 16 KiB `admission_grammar_mask`),
    /// `LocalStateResident`, and all sibling active lanes' `WaveResident`.
    pub(in crate::serve) fn stage_prefill_packed_mask_surgical(
        &mut self,
        state: &mut MtpPrefillState,
        mask: &crate::serve::mtp::packed_mask::MaskLane,
    ) -> Result<bool> {
        let grammar_mask = self
            .s
            .session
            .as_ref()
            .map(|session| session.staging.grammar_mask);
        self.stage_prefill_packed_mask_with_grammar_mask(state, mask, grammar_mask)
    }

    fn stage_prefill_packed_mask_with_grammar_mask(
        &mut self,
        state: &mut MtpPrefillState,
        mask: &crate::serve::mtp::packed_mask::MaskLane,
        session_grammar_mask: Option<Option<(u64, usize, u64)>>,
    ) -> Result<bool> {
        let Some(boot) = self.packed_masks.as_mut() else {
            return Ok(false);
        };
        let slot = state.slot;
        let staged = boot.stage_prefill(state, mask, &self.contracts)?;
        if staged {
            match session_grammar_mask {
                Some(grammar_mask) => {
                    self.wave_resident
                        .invalidate_sampling_grammar_mask_span(grammar_mask, slot);
                }
                // Sessionless CPU replay has no StagingIndex VA geometry: fail closed.
                None => self.wave_resident.invalidate(),
            }
        }
        Ok(staged)
    }

    /// Prepare, enqueue, sync once, and validate one horizontal sweep of
    /// `candidates` (`candidates.len() >= 2`). Returns `Ok(false)` only when
    /// pinned arena locking is unavailable and the caller should fall back to
    /// serial `prefill_step` (with zero GPU work submitted).
    fn run_one_local_state_burst(
        &mut self,
        lives: &mut [Live],
        candidates: &[(usize, bool, usize, bool)],
    ) -> Result<bool> {
        let m = candidates.len();

        // Phase 1: Pure CPU preparation — stage packed-mask overlays, resolve
        // executables, resolve device VAs once per write, and compute total
        // pinned byte size before enqueuing any GPU work.
        let mut prepared: Vec<PreparedBurstLane> = Vec::with_capacity(m);
        let mut prepared_writes: Vec<(u64, usize, usize)> = Vec::with_capacity(m * 16);
        let mut per_lane_pt: Vec<
            Option<(
                u64,
                usize,
                crate::serve::mtp::wave_upload::local_resident::PageTableDiff,
            )>,
        > = Vec::with_capacity(m);
        let mut per_lane_extra: Vec<Option<(u64, [u8; 4])>> = Vec::with_capacity(m);
        let mut non_uniform_bytes = 0usize;
        let mut max_uniform_zero = 0usize;
        let mut max_uniform_ones = 0usize;
        // Stage any packed-mask prefill overlays BEFORE snapshotting the
        // `WaveResident` admission/local shadows, surgically evicting only each
        // staged lane's `sampling_grammar_mask[slot]` row so `AdmissionResident`
        // (517 KiB `admission_histogram` + 16 KiB `admission_grammar_mask`),
        // `LocalStateResident`, and all sibling active lanes' `WaveResident`
        // survive intact.
        if self.packed_masks.is_some() {
            for &(lane_idx, is_mtp, _, _) in candidates {
                if !is_mtp {
                    continue;
                }
                let live = &mut lives[lane_idx];
                if let (Some(state), Some(mask)) = (
                    live.mtp_prefill.as_mut(),
                    live.packed_mask.as_deref().or_else(|| {
                        live.native
                            .as_ref()
                            .and_then(|native| native.mask.as_deref())
                    }),
                ) {
                    self.stage_prefill_packed_mask_surgical(state, mask)?;
                }
            }
        }

        let mut adm_shadow = self.wave_resident.begin_admission_burst();
        let mut local_shadow = self.wave_resident.begin_local_state_burst();

        for &(lane_idx, is_mtp, k, is_resume) in candidates {
            let live = &mut lives[lane_idx];
            let began = match live.per_request.prefill_started {
                Some(began) => began,
                None => {
                    let now = std::time::Instant::now();
                    #[cfg(test)]
                    let now = sample_clock::stamp(now);
                    live.per_request.prefill_started = Some(now);
                    now
                }
            };
            if is_mtp {
                let state = live
                    .mtp_prefill
                    .as_mut()
                    .expect("eligible MTP candidate requires mtp_prefill");
                let report = &state.reports[k];
                let graph = report.graph.clone();
                let frame = report.frame;
                let slot = state.slot;
                let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                let boundary = report.boundary;
                let reports_len = state.reports.len();
                let (virtual_restore, virtual_snapshot) = state
                    .virtual_transfers
                    .resolve_for_graph(&self.contracts.model.graphs, &graph, boundary);
                let text_only = !state.media;
                let lane_attn = lane_prefill_selected(self.lane_attn_available, text_only, &graph);
                let exec = self.ensure_built(&graph, lane_attn, None, None)?;
                let pt = match state.pending_page_table(&live.pages)? {
                    Some((row, pages)) => {
                        match crate::session::page_table_row_target(&self.s, row, pages)? {
                            Some((pt_va, entries)) => {
                                let diff = local_shadow.diff_page_table_row(
                                    &self.wave_resident,
                                    pt_va,
                                    pages,
                                    entries,
                                );
                                if let Some(slice) = crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                                    pt_va, pages, entries, diff,
                                ) {
                                    adm_shadow.invalidate_range(slice.device_va(), slice.len());
                                    non_uniform_bytes = non_uniform_bytes.saturating_add(slice.len());
                                    Some((pt_va, entries, diff))
                                } else {
                                    None
                                }
                            }
                            None => None,
                        }
                    }
                    None => None,
                };
                let writes_start = prepared_writes.len();
                let use_local_writes = if let Some(local_writes) = state.local_launches.get(k) {
                    for (write_idx, w) in local_writes.iter().enumerate() {
                        let len = w.len();
                        if len == 0 {
                            continue;
                        }
                        let va = self.s.staging.staging_va_parts(
                            w.alloc.as_deref(),
                            &w.buffer,
                            w.offset,
                            len,
                            w.addr,
                        )?;
                        if !adm_shadow.filter_local_write(&w.buffer, va, &w.payload) {
                            continue;
                        }
                        if !local_shadow.filter_local_write(
                            &self.wave_resident,
                            &w.buffer,
                            va,
                            &w.payload,
                        ) {
                            continue;
                        }
                        match &w.payload {
                            ember_core::stage_contract::LocalWritePayload::Uniform {
                                byte: 0x00,
                                len: ulen,
                            } if *ulen >= UNIFORM_ALWAYS_DEDUP_BYTES => {
                                max_uniform_zero = max_uniform_zero.max(*ulen);
                            }
                            ember_core::stage_contract::LocalWritePayload::Uniform {
                                byte: 0xFF,
                                len: ulen,
                            } if *ulen >= UNIFORM_ALWAYS_DEDUP_BYTES => {
                                max_uniform_ones = max_uniform_ones.max(*ulen);
                            }
                            _ => {
                                non_uniform_bytes = non_uniform_bytes.saturating_add(len);
                            }
                        }
                        prepared_writes.push((va, write_idx, len));
                    }
                    true
                } else {
                    for (write_idx, w) in state.frame.writes.iter().enumerate() {
                        if w.launch != k {
                            continue;
                        }
                        let va = self.s.staging.staging_va(w)?;
                        let len = w.data.as_ref().map_or(w.len, Vec::len);
                        if len > 0 {
                            if !adm_shadow.filter_frame_write(&w.buffer, va, w.data.as_deref(), len)
                            {
                                continue;
                            }
                            if !local_shadow.filter_frame_write(
                                &self.wave_resident,
                                &w.buffer,
                                va,
                                w.data.as_deref(),
                                len,
                            ) {
                                continue;
                            }
                            if w.data.is_none() && len >= UNIFORM_ALWAYS_DEDUP_BYTES {
                                max_uniform_zero = max_uniform_zero.max(len);
                            } else {
                                non_uniform_bytes = non_uniform_bytes.saturating_add(len);
                            }
                            prepared_writes.push((va, write_idx, len));
                        }
                    }
                    false
                };
                let writes_end = prepared_writes.len();
                let extra = matches!(
                    graph.as_str(),
                    g if g.starts_with("init")
                        || g.starts_with("restore")
                        || g.starts_with("snapshot")
                )
                .then(|| state_word_override(&self.s, &graph))
                .flatten();
                if let Some((extra_va, _)) = extra {
                    adm_shadow.invalidate_range(extra_va, 4);
                    local_shadow.invalidate_range(extra_va, 4);
                    non_uniform_bytes = non_uniform_bytes.saturating_add(4);
                }
                let header_span = if is_resume {
                    match crate::session::admission_row_span_and_mapped(&self.s, frame, slot) {
                        Ok((src, len, false)) if len > 0 => Some((src, len)),
                        _ => None,
                    }
                } else {
                    match crate::session::record_header_span_and_mapped(&self.s, frame, slot) {
                        Ok((src, len, false)) if len > 0 => Some((src, len)),
                        _ => None,
                    }
                };
                per_lane_pt.push(pt);
                per_lane_extra.push(extra);
                prepared.push(PreparedBurstLane {
                    lane_idx,
                    is_mtp: true,
                    is_resume,
                    use_local_writes,
                    k,
                    graph,
                    exec,
                    frame,
                    slot,
                    tokens,
                    boundary,
                    header_span,
                    writes_range: (writes_start, writes_end),
                    began,
                    reports_len,
                    virtual_restore,
                    virtual_snapshot,
                });
            } else {
                let state = live
                    .prefill
                    .as_mut()
                    .expect("eligible dense candidate requires prefill");
                let report = &state.reports[k];
                let graph = report.graph.clone();
                let frame = report.frame;
                let slot = live.slot;
                let tokens = report.prompt_end.saturating_sub(report.prompt_start);
                let boundary = report.boundary;
                let reports_len = state.reports.len();
                let (virtual_restore, virtual_snapshot) = state
                    .virtual_transfers
                    .resolve_for_graph(&self.contracts.model.graphs, &graph, boundary);
                let lane_attn = lane_prefill_selected(self.lane_attn_available, true, &graph);
                let exec = self.ensure_built(&graph, lane_attn, None, None)?;
                let writes_have_page_tables =
                    if let Some(local_writes) = state.local_launches.get(k) {
                        local_writes
                            .iter()
                            .any(|w| w.buffer.as_ref() == "page_tables")
                    } else {
                        if state.staging.launch_index.is_none() {
                            state.staging.launch_index = Some(state.frame.launch_index());
                        }
                        let launch_index = state
                            .staging
                            .launch_index
                            .as_ref()
                            .expect("launch_index initialized above");
                        launch_index
                            .indices(k)
                            .iter()
                            .any(|&write_idx| state.frame.writes[write_idx].buffer == "page_tables")
                    };
                let pt = if writes_have_page_tables {
                    None
                } else {
                    match state.pending_page_table(live.slot, &live.pages)? {
                        Some((row, pages)) => {
                            match crate::session::page_table_row_target(&self.s, row, pages)? {
                                Some((pt_va, entries)) => {
                                    let diff = local_shadow.diff_page_table_row(
                                        &self.wave_resident,
                                        pt_va,
                                        pages,
                                        entries,
                                    );
                                    if let Some(slice) = crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                                        pt_va, pages, entries, diff,
                                    ) {
                                        adm_shadow.invalidate_range(slice.device_va(), slice.len());
                                        non_uniform_bytes =
                                            non_uniform_bytes.saturating_add(slice.len());
                                        Some((pt_va, entries, diff))
                                    } else {
                                        None
                                    }
                                }
                                None => None,
                            }
                        }
                        None => None,
                    }
                };
                let writes_start = prepared_writes.len();
                let use_local_writes = if let Some(local_writes) = state.local_launches.get(k) {
                    for (write_idx, w) in local_writes.iter().enumerate() {
                        let len = w.len();
                        if len == 0 {
                            continue;
                        }
                        let va = self.s.staging.staging_va_parts(
                            w.alloc.as_deref(),
                            &w.buffer,
                            w.offset,
                            len,
                            w.addr,
                        )?;
                        if !adm_shadow.filter_local_write(&w.buffer, va, &w.payload) {
                            continue;
                        }
                        if !local_shadow.filter_local_write(
                            &self.wave_resident,
                            &w.buffer,
                            va,
                            &w.payload,
                        ) {
                            continue;
                        }
                        match &w.payload {
                            ember_core::stage_contract::LocalWritePayload::Uniform {
                                byte: 0x00,
                                len: ulen,
                            } if *ulen >= UNIFORM_ALWAYS_DEDUP_BYTES => {
                                max_uniform_zero = max_uniform_zero.max(*ulen);
                            }
                            ember_core::stage_contract::LocalWritePayload::Uniform {
                                byte: 0xFF,
                                len: ulen,
                            } if *ulen >= UNIFORM_ALWAYS_DEDUP_BYTES => {
                                max_uniform_ones = max_uniform_ones.max(*ulen);
                            }
                            _ => {
                                non_uniform_bytes = non_uniform_bytes.saturating_add(len);
                            }
                        }
                        prepared_writes.push((va, write_idx, len));
                    }
                    true
                } else {
                    let launch_index = state
                        .staging
                        .launch_index
                        .as_ref()
                        .expect("launch_index initialized above");
                    for &write_idx in launch_index.indices(k) {
                        let w = &state.frame.writes[write_idx];
                        let va = self.s.staging.staging_va(w)?;
                        let len = w.data.as_ref().map_or(w.len, Vec::len);
                        if len > 0 {
                            if !adm_shadow.filter_frame_write(&w.buffer, va, w.data.as_deref(), len)
                            {
                                continue;
                            }
                            if !local_shadow.filter_frame_write(
                                &self.wave_resident,
                                &w.buffer,
                                va,
                                w.data.as_deref(),
                                len,
                            ) {
                                continue;
                            }
                            if w.data.is_none() && len >= UNIFORM_ALWAYS_DEDUP_BYTES {
                                max_uniform_zero = max_uniform_zero.max(len);
                            } else {
                                non_uniform_bytes = non_uniform_bytes.saturating_add(len);
                            }
                            prepared_writes.push((va, write_idx, len));
                        }
                    }
                    false
                };
                let writes_end = prepared_writes.len();
                let extra = matches!(
                    graph.as_str(),
                    g if g.starts_with("init")
                        || g.starts_with("restore")
                        || g.starts_with("snapshot")
                )
                .then(|| state_word_override(&self.s, &graph))
                .flatten();
                if let Some((extra_va, _)) = extra {
                    adm_shadow.invalidate_range(extra_va, 4);
                    local_shadow.invalidate_range(extra_va, 4);
                    non_uniform_bytes = non_uniform_bytes.saturating_add(4);
                }
                let header_span =
                    match crate::session::record_header_span_and_mapped(&self.s, frame, slot) {
                        Ok((src, len, false)) if len > 0 => Some((src, len)),
                        _ => None,
                    };
                per_lane_pt.push(pt);
                per_lane_extra.push(extra);
                prepared.push(PreparedBurstLane {
                    lane_idx,
                    is_mtp: false,
                    is_resume: false,
                    use_local_writes,
                    k,
                    graph,
                    exec,
                    frame,
                    slot,
                    tokens,
                    boundary,
                    header_span,
                    writes_range: (writes_start, writes_end),
                    began,
                    reports_len,
                    virtual_restore,
                    virtual_snapshot,
                });
            }
        }

        let Some(frame_overwritten) = burst_frame_overwrites(
            prepared
                .iter()
                .map(|item| (item.frame, true, item.header_span.is_some())),
        ) else {
            return Ok(false);
        };
        if !self.local_state_burst.begin_upload_with_uniform(
            non_uniform_bytes,
            max_uniform_zero,
            max_uniform_ones,
            m,
        )? {
            return Ok(false);
        }
        // Pre-allocate every lane's pinned read-ahead slot before submitting
        // GPU work so no `cuMemHostAlloc` global sync fires mid-burst.
        for (i, item) in prepared.iter().enumerate() {
            if let Some((_, len)) = item.header_span {
                let want = crate::session::readback::ahead_arena_bytes(len, 0);
                if self.local_state_burst.header_slots[i]
                    .as_ref()
                    .is_none_or(|buf| buf.len() < want)
                {
                    match ember_cuda::Pinned::new(want) {
                        Ok(pinned) => self.local_state_burst.header_slots[i] = Some(pinned),
                        Err(_) => return Ok(false),
                    }
                }
            }
        }

        // All serial fallback decisions are behind us. Only the independent
        // overflow allocation is read by DMA while the CPU fills the arena.
        let early_restore = self
            .overflow
            .as_ref()
            .filter(|tier| tier.host_rows() > 0 && tier.scratch_available())
            .and_then(|tier| {
                take_leading_host_restore(
                    prepared
                        .iter_mut()
                        .map(|lane| (&mut lane.virtual_restore, lane.virtual_snapshot.is_some())),
                    |src| tier.is_host(src),
                )
            });
        let first_record = prepared.first().map(|item| (item.frame, item.slot));
        let mut aheads: Vec<Option<Ahead>> = (0..m).map(|_| None).collect();
        let mut enqueued_any = false;
        self.local_state_burst.mark_unsynced();
        let enqueue_res = (|| -> Result<std::time::Instant> {
            if let Some((src, transfer)) = early_restore {
                enqueued_any = true;
                self.enqueue_virtual_overflow_restore(src, transfer)?;
            }

            // Pack all `M` lanes into the contiguous pinned upload slab in one pass
            // using the device VAs already resolved in Phase 1.
            for (i, item) in prepared.iter().enumerate() {
                let live = &lives[item.lane_idx];
                let entries = &prepared_writes[item.writes_range.0..item.writes_range.1];
                if item.is_mtp {
                    let state = live
                        .mtp_prefill
                        .as_ref()
                        .expect("prepared MTP lane requires mtp_prefill");
                    // Preparation validated this prefix; the lease is unchanged until enqueue.
                    let pt_slice = per_lane_pt[i].and_then(|(va, entries, diff)| {
                    crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                        va,
                        &live.pages[..state.page_table_window_len],
                        entries,
                        diff,
                    )
                });
                    if item.use_local_writes {
                        let local_writes = state
                            .local_launches
                            .get(item.k)
                            .expect("prepared local MTP lane requires local_launches entry");
                        self.local_state_burst.pack_lane_payloads_with_pt_slice(
                            pt_slice,
                            entries,
                            |write_idx| {
                                BurstPayload::from_local_payload(&local_writes[write_idx].payload)
                            },
                            per_lane_extra[i],
                        )?;
                    } else {
                        self.local_state_burst.pack_lane_with_pt_slice(
                            pt_slice,
                            entries,
                            |write_idx| state.frame.writes[write_idx].data.as_deref(),
                            per_lane_extra[i],
                        )?;
                    }
                } else {
                    let state = live
                        .prefill
                        .as_ref()
                        .expect("prepared dense lane requires prefill");
                    let pt_slice = per_lane_pt[i].and_then(|(va, entries, diff)| {
                    crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                        va,
                        &live.pages[..state.page_table_window_len],
                        entries,
                        diff,
                    )
                });
                    if item.use_local_writes {
                        let local_writes = state
                            .local_launches
                            .get(item.k)
                            .expect("prepared local dense lane requires local_launches entry");
                        self.local_state_burst.pack_lane_payloads_with_pt_slice(
                            pt_slice,
                            entries,
                            |write_idx| {
                                BurstPayload::from_local_payload(&local_writes[write_idx].payload)
                            },
                            per_lane_extra[i],
                        )?;
                    } else {
                        self.local_state_burst.pack_lane_with_pt_slice(
                            pt_slice,
                            entries,
                            |write_idx| state.frame.writes[write_idx].data.as_deref(),
                            per_lane_extra[i],
                        )?;
                    }
                }
            }

            // Phase 2: Enqueue all `M` H2D batches, rank-local graph launches, and
            // stream-ordered `CompletionHeader` read-aheads onto `self.stream`
            // back-to-back with zero intermediate stream syncs.
            // Keep the admission sample post-pack in both cohorts: any
            // unfinished restore contributes only its remaining wait.
            let burst_started = std::time::Instant::now();
            self.spec_ready_at = None;
            self.retired_timeline_end = None;
            for (i, item) in prepared.iter().enumerate() {
                let copies = self.local_state_burst.lane_copies(i);
                if !copies.is_empty() {
                    enqueued_any = true;
                    let src = self.local_state_burst.upload_bytes();
                    self.s
                        .cuda
                        .copy_htod_batch_async(self.stream, src, copies)
                        .with_context(|| {
                            format!("DP-EP local state burst staging for {}", item.graph)
                        })?;
                    self.wave_resident.invalidate_spans(copies);
                }
                if item.graph.starts_with("init") || item.graph.starts_with("restore") {
                    self.wave_resident
                        .invalidate_sampling_grammar_mask_slot(&self.s.staging, item.slot);
                }
                if item.is_mtp {
                    if let Some(state) = lives[item.lane_idx].mtp_prefill.as_mut() {
                        state.page_table_window_len = 0;
                    }
                } else if let Some(state) = lives[item.lane_idx].prefill.as_mut() {
                    state.page_table_window_len = 0;
                }
                if !item.is_mtp {
                    self.submission += 1;
                    self.prefill_launches = self.prefill_launches.saturating_add(1);
                    if self.trace_batch {
                        serve_out!(
                            "[ batch ] prefill {}/{} {}",
                            item.k,
                            item.reports_len,
                            item.graph
                        );
                    }
                }
                if let Some((vsrc, xfer)) = item.virtual_restore {
                    enqueued_any = true;
                    self.enqueue_virtual_overflow_restore(vsrc, xfer)?;
                }
                enqueued_any = true;
                self.launch(item.exec, &item.graph)?;
                if let Some((vdst, xfer)) = item.virtual_snapshot {
                    self.enqueue_virtual_overflow_snapshot(vdst, xfer)?;
                }
                if let Some((src, len)) = item.header_span {
                    aheads[i] = self.s.readback().enqueue_ahead(
                        Site::CompletionHeader,
                        self.stream,
                        &mut self.local_state_burst.header_slots[i],
                        src,
                        len,
                    )?;
                }
            }
            Ok(burst_started)
        })();

        let burst_started = match enqueue_res {
            Ok(start) => start,
            Err(error) => {
                self.wave_resident.invalidate();
                if enqueued_any && !super::shutdown::requested() {
                    if self
                        .sync_stream_watched(
                            "dp-ep local state burst error drain",
                            super::stall::RoundShape::prefill(first_record),
                        )
                        .is_ok()
                    {
                        self.local_state_burst.mark_synced();
                    }
                } else if !enqueued_any {
                    self.local_state_burst.mark_synced();
                }
                return Err(error);
            }
        };

        // Phase 2b: While the GPU executes the enqueued `init*`/`restore*`/
        // `snapshot*` burst (and any `--snapshot-overflow` DtoD copies), rescue
        // CPU-only Deferred Engram host gathers for unarmed lanes whose next
        // Engram-consuming prefill rung will execute single-lane (e.g. cold
        // `4096`-token chunks after `C > 8` admission overflow or post-`snapshot1`
        // dual-checkpoint boundaries). Leaves `PREFETCH_POOL_SLOTS` untouched
        // when `>= 2` lanes have packed-sized next rungs.
        let mut rescued_engrams: Vec<(usize, bool)> = Vec::new();
        let mut rescue_err: Option<anyhow::Error> = None;
        if self.engram_delivery.is_some() {
            let max_packed_query_tokens = self
                .prefill_batches
                .iter()
                .map(|g| usize::try_from(g.max_query_tokens).unwrap_or(0))
                .max()
                .unwrap_or(0);
            let packed_eligible_lanes = if max_packed_query_tokens == 0 {
                0
            } else {
                lives
                    .iter()
                    .filter(|l| {
                        !l.done && !l.host_return_pending() && !l.restore_refused() && {
                            let (reports, cur_next) = if let Some(st) = l.mtp_prefill.as_ref() {
                                (st.reports.as_slice(), st.next)
                            } else if let Some(st) = l.prefill.as_ref() {
                                (st.reports.as_slice(), st.next)
                            } else {
                                return false;
                            };
                            upcast_engram::next_deferred_engram_after_transfers(
                                reports,
                                cur_next,
                                None,
                                |g| self.engram_consumes(g),
                            )
                            .is_some_and(|next| {
                                next.end.saturating_sub(next.start) <= max_packed_query_tokens
                            })
                        }
                    })
                    .count()
            };
            for item in &prepared {
                if item.is_resume {
                    continue;
                }
                let live = &mut lives[item.lane_idx];
                if live.restore_refused() {
                    continue;
                }
                let target = if item.is_mtp {
                    live.mtp_prefill.as_ref().and_then(|st| {
                        if st.prearmed.is_some() {
                            return None;
                        }
                        upcast_engram::next_deferred_engram_after_transfers(
                            &st.reports,
                            item.k.saturating_add(1),
                            None,
                            |g| self.engram_consumes(g),
                        )
                    })
                } else {
                    live.prefill.as_ref().and_then(|st| {
                        if st.prearmed.is_some() {
                            return None;
                        }
                        upcast_engram::next_deferred_engram_after_transfers(
                            &st.reports,
                            item.k.saturating_add(1),
                            None,
                            |g| self.engram_consumes(g),
                        )
                    })
                };
                let Some(next) = target else {
                    continue;
                };
                if !should_rescue_local_burst_engram(
                    next.end.saturating_sub(next.start),
                    max_packed_query_tokens,
                    packed_eligible_lanes,
                ) {
                    continue;
                }
                let Live {
                    ids,
                    prefill,
                    mtp_prefill,
                    ..
                } = live;
                let dest = if item.is_mtp {
                    mtp_prefill.as_mut().map(|st| &mut st.prearmed)
                } else {
                    prefill.as_mut().map(|st| &mut st.prearmed)
                };
                let Some(prearmed) = dest else {
                    continue;
                };
                if let Err(error) = self.prefetch_prefill_lookahead(
                    ids,
                    &next.graph,
                    next.sequence,
                    next.start,
                    next.end,
                    false,
                    prearmed,
                ) {
                    rescue_err = Some(error);
                    break;
                }
                if prearmed.is_some() {
                    rescued_engrams.push((item.lane_idx, item.is_mtp));
                }
            }
        }

        // Phase 3: One single `cuStreamSynchronize` drains all `M` lanes.
        let sync_res = self.sync_stream_watched(
            "dp-ep local state burst",
            super::stall::RoundShape::prefill(first_record),
        );
        if sync_res.is_ok() {
            self.local_state_burst.mark_synced();
            self.wave_resident.commit_admission_burst(adm_shadow);
            self.wave_resident.commit_local_state_burst(local_shadow);
        } else {
            self.wave_resident.invalidate();
        }
        if sync_res.is_err() || rescue_err.is_some() {
            for (lane_idx, is_mtp) in rescued_engrams {
                upcast_engram::clear_lane_prearmed(&mut lives[lane_idx], is_mtp);
            }
            sync_res?;
            if let Some(error) = rescue_err {
                return Err(error);
            }
        }

        // Phase 4: Validate every lane's `CompletionHeader`, apply refusal
        // decisions, and advance state in exact lane order.
        let finished = std::time::Instant::now();
        let burst_us =
            u64::try_from(finished.duration_since(burst_started).as_micros()).unwrap_or(u64::MAX);
        let per_lane_us = burst_us / (m as u64).max(1);
        self.note_plan_progress();

        for (i, item) in prepared.into_iter().enumerate() {
            let live = &mut lives[item.lane_idx];
            self.note_gap_prefill(live.slot, per_lane_us);
            let mut slot_buf = self.local_state_burst.header_slots[i].take();
            let had_ahead = aheads[i].is_some();
            let allow_device_recopy = !(frame_overwritten[i] && had_ahead);
            let ahead_opt = aheads[i].take().map(|ahead| (ahead, &mut slot_buf));

            if item.is_mtp {
                let mut state = live
                    .mtp_prefill
                    .take()
                    .expect("burst MTP lane must still hold mtp_prefill");
                if let Some(boundary) = item.boundary {
                    state.cache_boundary = state.cache_boundary.max(boundary);
                }
                state.next += 1;
                if item.is_resume {
                    let report = &state.reports[item.k];
                    let record_res = crate::session::read_admission_record_on_stream_or_ahead(
                        &self.s,
                        report.frame,
                        state.slot,
                        state.resume.generation,
                        state.prompt_len,
                        self.rank,
                        self.stream,
                        ahead_opt,
                    );
                    self.local_state_burst.header_slots[i] = slot_buf;
                    let record = record_res?;
                    state.first_token = record.sampled;
                    if state.first_token < 0 {
                        state.first_token = crate::session::read_pending(&self.s, state.slot);
                    }
                    state.admission = Some(record);
                    crate::serve_log::trace_mtp_prefill(
                        state.slot,
                        state.next,
                        state.reports.len(),
                        state.admission.as_ref(),
                    );
                    self.prefill_rung_costs.observe(item.tokens, per_lane_us);
                } else {
                    let refusal_res = self.mtp_state_transfer_refusal_with_ahead(
                        &state,
                        item.k,
                        ReadFaultPolicy::Vote,
                        allow_device_recopy,
                        ahead_opt,
                    );
                    self.local_state_burst.header_slots[i] = slot_buf;
                    let refusal = refusal_res?;
                    if let Some((kind, reason)) = refusal {
                        let report = &state.reports[item.k];
                        if kind == crate::contract_stage::kind::SNAPSHOT {
                            state.cache_boundary = 0;
                        }
                        let world_unvalidated =
                            matches!(reason, StateTransferRefusal::WorldUnvalidated);
                        let decision = self.apply_state_transfer_decision(
                            live,
                            state.cohort,
                            report,
                            kind,
                            Some(reason),
                        )?;
                        crate::serve_log::trace_mtp_prefill(
                            state.slot,
                            state.next,
                            state.reports.len(),
                            None,
                        );
                        if !live.restore_refused() {
                            self.prefill_rung_costs.observe(item.tokens, per_lane_us);
                        }
                        if world_unvalidated || decision == TransferDecision::Stop {
                            if live.mtp_prefill.is_none() {
                                live.per_request.prefill_measured = true;
                                live.per_request.prefill_us =
                                    u64::try_from(finished.duration_since(item.began).as_micros())
                                        .unwrap_or(u64::MAX);
                            }
                            continue;
                        }
                    } else {
                        crate::serve_log::trace_mtp_prefill(
                            state.slot,
                            state.next,
                            state.reports.len(),
                            None,
                        );
                        if !live.restore_refused() {
                            self.prefill_rung_costs.observe(item.tokens, per_lane_us);
                        }
                    }
                }
                if state.next < state.reports.len() {
                    if state.next == state.last_prefill + 1
                        && !live.restore_refused()
                        && self.allows_early_mtp_admission_publish()
                    {
                        self.publish_mtp_admission(live, &mut state)?;
                    }
                    if live.restore_refused() {
                        state.prearmed = None;
                    }
                    live.mtp_prefill = Some(state);
                } else if !live.restore_refused() {
                    self.install_mtp_prefill(live, &mut state)?;
                    live.per_request.prefill_measured = true;
                    live.per_request.prefill_us =
                        u64::try_from(finished.duration_since(item.began).as_micros())
                            .unwrap_or(u64::MAX);
                }
            } else {
                let mut state = live
                    .prefill
                    .take()
                    .expect("burst dense lane must still hold prefill");
                if let Some(boundary) = item.boundary {
                    live.cache_boundary = live.cache_boundary.max(boundary);
                }
                state.next += 1;
                let mut stop = false;
                let allow_recovery = std::cell::Cell::new(self.stream != 0);
                let transfer = state.reports.get(item.k).and_then(|report| {
                    let (kind, facts) = state_transfer_facts(
                        &self.contracts.model.graphs,
                        report,
                        &live.resume,
                        live.generated,
                    )?;
                    let first = crate::session::readback::read_record_header_on_stream_or_ahead(
                        &self.s,
                        report.frame,
                        live.slot,
                        self.rank,
                        self.stream,
                        &allow_recovery,
                        ahead_opt,
                    );
                    Some((report, kind, facts, first))
                });
                self.local_state_burst.header_slots[i] = slot_buf;
                if let Some((report, kind, facts, first)) = transfer {
                    let header = if allow_device_recopy {
                        let reread = || {
                            crate::session::readback::read_record_header_on_stream_or_ahead(
                                &self.s,
                                report.frame,
                                live.slot,
                                self.rank,
                                self.stream,
                                &allow_recovery,
                                None,
                            )
                        };
                        settle_state_transfer_row_no_retry(
                            kind,
                            &live.resume,
                            facts,
                            first,
                            reread,
                        )?
                    } else {
                        first?
                    };
                    let refusal =
                        state_transfer_refusal_no_retry(kind, &live.resume, &header, facts);
                    if refusal.is_some() && kind == crate::contract_stage::kind::SNAPSHOT {
                        live.cache_boundary = 0;
                    }
                    if self.apply_state_transfer_decision(
                        live,
                        state.cohort,
                        report,
                        kind,
                        refusal,
                    )? == TransferDecision::Stop
                    {
                        stop = true;
                    }
                }
                self.prefill_rung_costs.observe(item.tokens, per_lane_us);
                if !stop && state.next < state.reports.len() {
                    if live.restore_refused() {
                        state.prearmed = None;
                    }
                    live.prefill = Some(state);
                } else if live.prefill.is_none() {
                    live.per_request.prefill_measured = true;
                    live.per_request.prefill_us =
                        u64::try_from(finished.duration_since(item.began).as_micros())
                            .unwrap_or(u64::MAX);
                }
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn host_restore_prefetch_preserves_shared_transfer_row_order() {
        for width in [2, 64, 128] {
            for first in [None, Some(1), Some(100), Some(101)] {
                let mut transfers = vec![(None, false); width];
                transfers[width - 2] = (first.map(|src| (src, 8)), first.is_none());
                transfers[width - 1] = (Some((102, 8)), false);
                let original = transfers.clone();
                let early = take_leading_host_restore(
                    transfers
                        .iter_mut()
                        .map(|(copy, snapshot)| (copy, *snapshot)),
                    |src| src >= 100,
                );
                assert_eq!(early, first.filter(|&src| src >= 100).map(|src| (src, 8)));
                let mut scratch = early.map(|(src, _)| src);
                let mut copies = usize::from(early.is_some());
                let mut reads = 0;
                for ((copy, snapshot), (planned, _)) in transfers.into_iter().zip(original) {
                    if snapshot {
                        scratch = Some(9);
                    }
                    if let Some((src, _)) = copy {
                        copies += 1;
                        scratch = Some(src);
                    }
                    if let Some((expected, _)) = planned {
                        assert_eq!(scratch, Some(expected));
                        reads += 1;
                    }
                }
                assert_eq!(copies, reads);
                assert_eq!(scratch, Some(102));
            }
        }
    }

    #[derive(Clone)]
    struct SimLane {
        rungs: Vec<&'static str>,
        next: usize,
        done: bool,
        refuse_at: Option<usize>,
        launched: Vec<usize>,
    }

    struct SimBurstDevice {
        lanes: Vec<SimLane>,
        sync_calls: usize,
        launches: Vec<(usize, usize)>,
        in_flight: Vec<(usize, usize)>,
    }

    impl LocalStateBurstOps for SimBurstDevice {
        fn stage_and_launch(&mut self, lane_idx: usize, rung_idx: usize) -> Result<()> {
            self.launches.push((lane_idx, rung_idx));
            self.in_flight.push((lane_idx, rung_idx));
            Ok(())
        }

        fn sync_stream(&mut self) -> Result<()> {
            self.sync_calls += 1;
            for (lane_idx, rung_idx) in self.in_flight.drain(..) {
                self.lanes[lane_idx].launched.push(rung_idx);
            }
            Ok(())
        }

        fn validate_and_advance(&mut self, lane_idx: usize, rung_idx: usize) -> Result<bool> {
            let lane = &mut self.lanes[lane_idx];
            assert_eq!(lane.next, rung_idx);
            assert!(
                lane.launched.contains(&rung_idx),
                "header validation must run strictly after sync_stream"
            );
            lane.next += 1;
            if lane.refuse_at == Some(rung_idx) {
                lane.done = true;
                return Ok(false);
            }
            Ok(true)
        }
    }

    #[test]
    fn burst_sweeps_collapse_n_local_state_syncs_and_preserve_intra_lane_refusal_isolation() {
        // 16 lanes: 12 single-local (`init1` -> collective `prefill128`),
        // 4 two-local (`restore1` -> `snapshot1` -> collective `prefill128`),
        // with lane 2 refused at rung 0 (`restore1`) so its rung 1 (`snapshot1`)
        // must never launch while the other 3 two-local lanes finish rung 1 in sweep 2.
        let mut lanes = Vec::new();
        for i in 0..16 {
            let two_local = i < 4;
            lanes.push(SimLane {
                rungs: if two_local {
                    vec!["restore1", "snapshot1", "prefill128"]
                } else {
                    vec!["init1", "prefill128"]
                },
                next: 0,
                done: false,
                refuse_at: (i == 2).then_some(0),
                launched: Vec::new(),
            });
        }
        let mut dev = SimBurstDevice {
            lanes,
            sync_calls: 0,
            launches: Vec::new(),
            in_flight: Vec::new(),
        };

        let (bursts, advanced) = run_local_state_burst_sweeps(&mut dev, |d| {
            d.lanes
                .iter()
                .enumerate()
                .filter_map(|(idx, lane)| {
                    if lane.done {
                        return None;
                    }
                    let name = *lane.rungs.get(lane.next)?;
                    (name != "prefill128").then_some((idx, lane.next))
                })
                .collect()
        })
        .unwrap();

        // 16 + 3 = 19 local state-transfer rungs collapsed into 2 stream syncs
        // instead of 19 serial `cuStreamSynchronize` drains.
        assert_eq!(bursts, 2);
        assert_eq!(dev.sync_calls, 2);
        assert_eq!(advanced, 19);
        // Refused lane 2 stopped at rung 0 and never launched rung 1 (`snapshot1`).
        assert!(dev.lanes[2].done);
        assert_eq!(dev.lanes[2].launched, vec![0]);
        for idx in [0, 1, 3] {
            assert!(!dev.lanes[idx].done);
            assert_eq!(dev.lanes[idx].launched, vec![0, 1]);
            assert_eq!(dev.lanes[idx].rungs[dev.lanes[idx].next], "prefill128");
        }
        for idx in 4..16 {
            assert!(!dev.lanes[idx].done);
            assert_eq!(dev.lanes[idx].launched, vec![0]);
            assert_eq!(dev.lanes[idx].rungs[dev.lanes[idx].next], "prefill128");
        }
    }

    #[test]
    fn local_state_burst_arena_packs_coalesces_disjoint_lanes_and_guards_unsynced_reuse() {
        let mut arena = LocalStateBurstArena::default();
        assert!(!arena.is_unsynced());
        assert!(arena.begin_upload(256, 3).unwrap());

        // Lane 0: out-of-order contiguous writes (0x1008 then 0x1000) coalesce to one 16 B copy.
        let b0_hi = [0xAAu8; 8];
        let b0_lo = [0xBBu8; 8];
        arena
            .pack_lane(
                None,
                &[(0x1008, Some(&b0_hi), 8), (0x1000, Some(&b0_lo), 8)],
                Some((0x2000, 7u32.to_le_bytes())),
            )
            .unwrap();

        // Lane 1: overlapping writes preserve last-write-wins order (not reordered).
        let b1_first = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let b1_override = [0x99u8; 4];
        arena
            .pack_lane(
                None,
                &[
                    (0x1000, Some(&b1_first), 8),
                    (0x1004, Some(&b1_override), 4),
                ],
                None,
            )
            .unwrap();

        // Lane 2: page-table row (2 pages + 2 sentinel -1 entries) + zero write.
        let pages = [10i32, 11i32];
        arena
            .pack_lane(Some((0x3000, &pages, 4)), &[(0x4000, None, 8)], None)
            .unwrap();

        // Replay each lane's copies independently against a device image and verify exact bytes.
        let src = arena.upload_bytes();
        let replay = |copies: &[(u64, usize, usize)]| -> BTreeMap<u64, u8> {
            let mut img = BTreeMap::new();
            for &(va, off, len) in copies {
                for (j, &b) in src[off..off + len].iter().enumerate() {
                    img.insert(va + j as u64, b);
                }
            }
            img
        };

        // Lane 0 coalesced 0x1000..0x1010 into 1 copy + 0x2000 = 2 total descriptors.
        assert_eq!(arena.lane_copies(0).len(), 2);
        let img0 = replay(arena.lane_copies(0));
        for a in 0x1000..0x1008 {
            assert_eq!(img0[&a], 0xBB);
        }
        for a in 0x1008..0x1010 {
            assert_eq!(img0[&a], 0xAA);
        }
        assert_eq!(
            [img0[&0x2000], img0[&0x2001], img0[&0x2002], img0[&0x2003]],
            7u32.to_le_bytes()
        );

        // Lane 1 preserved overlap order: 0x1000..0x1004 = [1,2,3,4], 0x1004..0x1008 = [0x99; 4].
        let img1 = replay(arena.lane_copies(1));
        assert_eq!(
            [img1[&0x1000], img1[&0x1001], img1[&0x1002], img1[&0x1003]],
            [1, 2, 3, 4]
        );
        for a in 0x1004..0x1008 {
            assert_eq!(img1[&a], 0x99);
        }

        // Lane 2 wrote [10, 11, -1, -1] to 0x3000 and 8 zero bytes to 0x4000.
        let img2 = replay(arena.lane_copies(2));
        let got_pt: Vec<i32> = (0..4)
            .map(|idx| {
                let base = 0x3000 + (idx * 4) as u64;
                i32::from_le_bytes([
                    img2[&base],
                    img2[&(base + 1)],
                    img2[&(base + 2)],
                    img2[&(base + 3)],
                ])
            })
            .collect();
        assert_eq!(got_pt, vec![10, 11, -1, -1]);
        for a in 0x4000..0x4008 {
            assert_eq!(img2[&a], 0);
        }

        // `#563` guard: while `unsynced`, `begin_upload` refuses reuse cleanly.
        arena.mark_unsynced();
        assert!(!arena.begin_upload(64, 2).unwrap());
        arena.mark_synced();
        assert!(arena.begin_upload(64, 2).unwrap());
    }

    #[test]
    fn local_state_burst_arena_deduplicates_identical_large_writes_and_avoids_sig_collisions() {
        let mut arena = LocalStateBurstArena::default();
        assert!(arena.begin_upload(16 * 1024, 3).unwrap());

        let shared_buf = vec![0x5Au8; 1024];
        let mut colliding_sig_buf = vec![0x5Au8; 1024];
        // Same len, head [0..8], center [508..516], tail [1016..1024], but differs at byte 64!
        colliding_sig_buf[64] = 0xA5;

        // Lane 0: 1024 B shared + 512 B zero-fill.
        arena
            .pack_lane(
                None,
                &[(0x10000, Some(&shared_buf), 1024), (0x20000, None, 512)],
                None,
            )
            .unwrap();
        let after_lane0 = arena.upload_bytes().len();
        assert_eq!(after_lane0, 1536);

        // Lane 1: identical 1024 B shared + smaller 256 B zero-fill -> 0 extra pinned bytes!
        arena
            .pack_lane(
                None,
                &[(0x30000, Some(&shared_buf), 1024), (0x40000, None, 256)],
                None,
            )
            .unwrap();
        assert_eq!(
            arena.upload_bytes().len(),
            after_lane0,
            "identical large writes and zero fills must reuse read-only pinned bytes"
        );
        assert_eq!(arena.lane_copies(0)[0].1, arena.lane_copies(1)[0].1);
        assert_eq!(arena.lane_copies(0)[1].1, arena.lane_copies(1)[1].1);

        // Lane 2: colliding signature buffer (differs at byte 64) must allocate fresh bytes!
        arena
            .pack_lane(None, &[(0x50000, Some(&colliding_sig_buf), 1024)], None)
            .unwrap();
        assert_eq!(arena.upload_bytes().len(), after_lane0 + 1024);
        let (_, off2, len2) = arena.lane_copies(2)[0];
        assert_eq!(&arena.upload_bytes()[off2..off2 + len2], &colliding_sig_buf);
    }

    #[test]
    fn burst_sweeps_collapse_c512_restore_and_resume_rungs_into_two_syncs() {
        // 128 lanes/rank (C512 DP4-EP4) exact full-prompt hits (`restore1` -> `resume1`),
        // with lane 7 refused at `restore1`: 128 + 127 = 255 rungs collapse into
        // 2 horizontal stream syncs (instead of 1 + 127 = 128 when `resume1` is serial),
        // and refused lane 7 never launches `resume1`.
        let lanes: Vec<SimLane> = (0..128)
            .map(|i| SimLane {
                rungs: vec!["restore1", "resume1"],
                next: 0,
                done: false,
                refuse_at: (i == 7).then_some(0),
                launched: Vec::new(),
            })
            .collect();
        let mut dev = SimBurstDevice {
            lanes,
            sync_calls: 0,
            launches: Vec::new(),
            in_flight: Vec::new(),
        };
        let (bursts, advanced) = run_local_state_burst_sweeps(&mut dev, |d| {
            d.lanes
                .iter()
                .enumerate()
                .filter_map(|(idx, lane)| {
                    if lane.done || lane.next >= lane.rungs.len() {
                        return None;
                    }
                    Some((idx, lane.next))
                })
                .collect()
        })
        .unwrap();
        assert_eq!(bursts, 2);
        assert_eq!(dev.sync_calls, 2);
        assert_eq!(advanced, 255);
        assert!(dev.lanes[7].done);
        assert_eq!(dev.lanes[7].launched, vec![0]);
        for (idx, lane) in dev.lanes.iter().enumerate() {
            if idx != 7 {
                assert!(!lane.done);
                assert_eq!(lane.launched, vec![0, 1]);
            }
        }
    }

    #[test]
    fn eligible_local_state_burst_rung_accepts_wide_mtp_resume_and_rejects_narrow_or_constrained() {
        let mut serving = crate::serve::tests::continuation_hit_serving(128, 16);
        let mk_contract = |name: &str, kind: u64| ember_core::GraphContract {
            pending_token: Some("request_pending_token".to_string()),
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        };
        serving.contracts.model.graphs = vec![
            mk_contract("restore1", crate::contract_stage::kind::RESTORE),
            mk_contract("resume1", crate::contract_stage::kind::RESUME),
            mk_contract("narrow-resume1", crate::contract_stage::kind::RESUME),
            mk_contract("prefill128", crate::contract_stage::kind::PREFILL),
        ];
        let mk_report = |graph: &str, sample: bool| crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        };
        let mk_lane = |graphs: &[(&str, bool)], next: usize, last_prefill: usize| {
            let (conn, _client) = crate::serve::tests::pair();
            let mut lane = crate::serve::tests::test_live(conn);
            let resume = lane.resume;
            lane.mtp_prefill = Some(Box::new(MtpPrefillState {
                frame: ember_core::Frame::default(),
                local_launches: Default::default(),
                reports: graphs.iter().map(|&(g, s)| mk_report(g, s)).collect(),
                next,
                last_prefill,
                resume,
                slot: 0,
                state_slot: 0,
                execution_rows: 1,
                prompt_len: 128,
                budget: 16,
                eos: EosPolicy::default(),
                host_stop: false,
                cache_boundary: 0,
                admission: None,
                first_token: -1,
                engram_rows: vec![0; graphs.len()],
                prearmed: None,
                whole_ladder: false,
                cohort: 1,
                hit_refused: false,
                refusal: None,
                media: false,
                published: None,
                page_table_window_len: 0,
                virtual_transfers: Default::default(),
            }));
            lane
        };

        // Sweep 1 (`restore1`) -> non-resume transfer burst; Sweep 2 (`resume1`) -> resume burst.
        let mut lane = mk_lane(&[("restore1", false), ("resume1", true)], 0, 1);
        assert_eq!(
            serving.eligible_local_state_burst_rung(&lane),
            Some((true, 0, false))
        );
        lane.mtp_prefill.as_mut().unwrap().next = 1;
        assert_eq!(
            serving.eligible_local_state_burst_rung(&lane),
            Some((true, 1, true))
        );

        // `k != last_prefill`, media, engram, restore_refused, and logprobs stay serial.
        lane.mtp_prefill.as_mut().unwrap().last_prefill = 0;
        assert_eq!(serving.eligible_local_state_burst_rung(&lane), None);
        lane.mtp_prefill.as_mut().unwrap().last_prefill = 1;
        lane.mtp_prefill.as_mut().unwrap().media = true;
        assert_eq!(serving.eligible_local_state_burst_rung(&lane), None);
        lane.mtp_prefill.as_mut().unwrap().media = false;
        lane.mtp_prefill.as_mut().unwrap().engram_rows[1] = 1;
        assert_eq!(serving.eligible_local_state_burst_rung(&lane), None);
        lane.mtp_prefill.as_mut().unwrap().engram_rows[1] = 0;
        lane.logprobs = Some(ChatLogprobRequest {
            plan: ember_core::LogprobPlan {
                top: 1,
                selection: false,
            },
            tokens_as_token_ids: false,
            logprob_token_ids: Vec::new(),
        });
        assert_eq!(serving.eligible_local_state_burst_rung(&lane), None);
        lane.logprobs = None;
        lane.sink.hold(LaneFact::RestoreRefused);
        assert_eq!(serving.eligible_local_state_burst_rung(&lane), None);
        lane.sink.release_all();

        // Collective prefill and `narrow-resume1` are never burst-launched.
        let narrow = mk_lane(&[("narrow-resume1", true)], 0, 0);
        assert_eq!(serving.eligible_local_state_burst_rung(&narrow), None);
        let prefill = mk_lane(&[("prefill128", true)], 0, 0);
        assert_eq!(serving.eligible_local_state_burst_rung(&prefill), None);
    }

    #[test]
    fn local_state_burst_arena_uniform_preseed_matches_materialized_and_shrinks_pinned_slab() {
        let lanes = 16usize;
        let hist_len = 129_280usize * 4;
        let mask_len = 4_040usize * 4;
        let hist_zeros = vec![0u8; hist_len];
        let mask_ones = vec![0xFFu8; mask_len];
        let custom_fill = vec![0x5Au8; 64];
        let small_zero = vec![0u8; 512];

        let mut materialized = LocalStateBurstArena::default();
        let per_lane_total = 16 + hist_len + 8 + mask_len + 512 + 64;
        assert!(materialized
            .begin_upload(per_lane_total * lanes, lanes)
            .unwrap());

        let mut symbolic = LocalStateBurstArena::default();
        let non_uniform_per_lane = 16 + 8 + 512 + 64;
        assert!(symbolic
            .begin_upload_with_uniform(non_uniform_per_lane * lanes, hist_len, mask_len, lanes)
            .unwrap());

        for lane in 0..lanes {
            let base = 0x1000_0000u64 + (lane as u64) * 0x0020_0000;
            let hdr_a = [(lane as u8).wrapping_mul(3); 16];
            let hdr_b = [(lane as u8).wrapping_mul(7); 8];
            // Place `hist` VA-adjacent to `hdr_a` and `mask` VA-adjacent to `hdr_b`
            // so `contiguous_with_prev == true` exercises `UNIFORM_ALWAYS_DEDUP_BYTES`.
            let va_hdr_a = base;
            let va_hist = base + 16;
            let va_hdr_b = base + 0x10_0000;
            let va_mask = va_hdr_b + 8;
            let va_small_zero = base + 0x18_0000;
            let va_custom = base + 0x19_0000;

            let entries = [
                (va_hdr_a, 0usize, 16usize),
                (va_hist, 1, hist_len),
                (va_hdr_b, 2, 8),
                (va_mask, 3, mask_len),
                (va_small_zero, 4, 512),
                (va_custom, 5, 64),
            ];
            materialized
                .pack_lane_with(
                    None,
                    &entries,
                    |k| match k {
                        0 => Some(hdr_a.as_slice()),
                        1 => Some(hist_zeros.as_slice()),
                        2 => Some(hdr_b.as_slice()),
                        3 => Some(mask_ones.as_slice()),
                        4 => Some(small_zero.as_slice()),
                        5 => Some(custom_fill.as_slice()),
                        _ => unreachable!(),
                    },
                    None,
                )
                .unwrap();
            symbolic
                .pack_lane_payloads(
                    None,
                    &entries,
                    |k| match k {
                        0 => BurstPayload::Bytes(hdr_a.as_slice()),
                        1 => BurstPayload::Uniform(0x00),
                        2 => BurstPayload::Bytes(hdr_b.as_slice()),
                        3 => BurstPayload::Uniform(0xFF),
                        4 => BurstPayload::Uniform(0x00),
                        5 => BurstPayload::Uniform(0x5A),
                        _ => unreachable!(),
                    },
                    None,
                )
                .unwrap();
        }

        // Symbolic pre-seeded packing shares ONE 517 KiB zero slab and ONE 16 KiB
        // 0xFF slab across all 16 lanes -> >15x smaller pinned footprint than
        // budgeting 16 * 533 KiB = 8.5 MiB.
        assert!(
            symbolic.upload_bytes().len() < 600_000,
            "expected <600 KiB staged pinned bytes, got {}",
            symbolic.upload_bytes().len()
        );
        // Every lane's histogram and grammar mask must point at identical pinned offsets.
        let lane0_hist_off = symbolic
            .lane_copies(0)
            .iter()
            .find(|c| c.2 == hist_len)
            .expect("lane 0 hist")
            .1;
        let lane0_mask_off = symbolic
            .lane_copies(0)
            .iter()
            .find(|c| c.2 == mask_len)
            .expect("lane 0 mask")
            .1;
        let mat_src = materialized.upload_bytes();
        let sym_src = symbolic.upload_bytes();
        for lane in 0..lanes {
            let hist_off = symbolic
                .lane_copies(lane)
                .iter()
                .find(|c| c.2 == hist_len)
                .expect("hist copy")
                .1;
            let mask_off = symbolic
                .lane_copies(lane)
                .iter()
                .find(|c| c.2 == mask_len)
                .expect("mask copy")
                .1;
            assert_eq!(hist_off, lane0_hist_off);
            assert_eq!(mask_off, lane0_mask_off);

            let replay = |src: &[u8], copies: &[(u64, usize, usize)]| -> BTreeMap<u64, Vec<u8>> {
                let mut map = BTreeMap::new();
                for &(va, off, len) in copies {
                    map.insert(va, src[off..off + len].to_vec());
                }
                map
            };
            let mat_spans = replay(mat_src, materialized.lane_copies(lane));
            let sym_spans = replay(sym_src, symbolic.lane_copies(lane));
            let flatten = |spans: &BTreeMap<u64, Vec<u8>>| -> Vec<(u64, u8)> {
                let mut out = Vec::new();
                for (&va, bytes) in spans {
                    for (j, &b) in bytes.iter().enumerate() {
                        out.push((va + j as u64, b));
                    }
                }
                out
            };
            assert_eq!(
                flatten(&sym_spans),
                flatten(&mat_spans),
                "lane {lane} VRAM image must be 100% byte-identical"
            );
        }
    }

    fn make_wide_resume_test_serving(resume_widths: &[usize], shared_sampling: bool) -> Serving {
        let world = super::super::dp_ep_audit_tests::dp4_world();
        let cfg = crate::serve::sim4::sim::SimConfig {
            max_batch: 128,
            mtp: true,
            ..Default::default()
        };
        let mut serving = crate::serve::sim4::sim::sim_serving(&cfg, 0, &world);
        serving.exact_resume = true;
        serving.exact_continue = true;
        let shared_inputs = if shared_sampling {
            vec![ember_core::ContractInput {
                name: "sampling_temperature".to_string(),
                source: 23,
                indexing: 0,
                value_offset: 0,
                padding: 0,
                tensor: None,
            }]
        } else {
            Vec::new()
        };
        for &w in resume_widths {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: format!("resume{w}"),
                    kind: crate::contract_stage::kind::RESUME,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: Some("request_pending_token".to_string()),
                    inputs: if w >= 2 {
                        shared_inputs.clone()
                    } else {
                        Vec::new()
                    },
                });
        }
        // Narrow resume graphs must NEVER be picked by wide batched resume.
        for &w in &[2usize, 4, 8, 16, 32] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: format!("narrow-resume{w}"),
                    kind: crate::contract_stage::kind::RESUME,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: Some("request_pending_token".to_string()),
                    inputs: Vec::new(),
                });
        }
        serving
    }

    fn make_ready_resume_lane(
        slot: i64,
        budget: u32,
        temperature: f32,
        page_table_window_len: usize,
    ) -> Live {
        let (conn, _client) = crate::serve::tests::pair();
        let mut lane = crate::serve::tests::test_live(conn);
        lane.slot = slot;
        lane.state_slot = slot + 1;
        lane.ids = vec![42u32; 91].into();
        lane.budget = budget;
        lane.sampling.temperature = temperature;
        lane.pages = vec![slot as i32];
        lane.resume.prefix_len = 91;
        lane.resume.generation = 1;
        lane.mtp_prefill = Some(Box::new(crate::serve::MtpPrefillState {
            frame: ember_core::Frame::default(),
            local_launches: Default::default(),
            reports: vec![crate::contract_stage::Report {
                graph: "resume1".to_string(),
                bytes: 0,
                skipped: Vec::new(),
                sample: true,
                pending_input: false,
                prompt_start: 0,
                prompt_end: 0,
                boundary: None,
                sequence: slot + 1,
                frame: 0,
            }],
            next: 0,
            last_prefill: 0,
            resume: lane.resume,
            prompt_len: 91,
            slot,
            state_slot: slot + 1,
            execution_rows: 1,
            budget,
            eos: lane.eos,
            host_stop: false,
            cache_boundary: 0,
            admission: None,
            first_token: -1,
            engram_rows: vec![0],
            prearmed: None,
            whole_ladder: true,
            cohort: 1,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len,
            virtual_transfers: Default::default(),
        }));
        lane
    }

    #[test]
    fn wide_batched_resume_selects_smallest_covering_bucket_and_chunks_above_max() {
        // Export 1f wide resume ladder: 1, 2, 4, 6, 8, 16, 32, 64, 128.
        let serving = make_wide_resume_test_serving(&[1, 2, 4, 6, 8, 16, 32, 64, 128], false);
        let idx = serving.dp_ep_graph_index();
        assert!(!idx.wide_batched_resume_shared_sampling());
        assert_eq!(idx.select_wide_batched_resume(0), None);
        assert_eq!(idx.select_wide_batched_resume(1), None);
        assert_eq!(idx.select_wide_batched_resume(2), Some((2, "resume2")));
        assert_eq!(idx.select_wide_batched_resume(3), Some((4, "resume4")));
        assert_eq!(idx.select_wide_batched_resume(5), Some((6, "resume6")));
        assert_eq!(idx.select_wide_batched_resume(7), Some((8, "resume8")));
        assert_eq!(idx.select_wide_batched_resume(16), Some((16, "resume16")));
        assert_eq!(idx.select_wide_batched_resume(32), Some((32, "resume32")));
        assert_eq!(idx.select_wide_batched_resume(64), Some((64, "resume64")));
        assert_eq!(
            idx.select_wide_batched_resume(128),
            Some((128, "resume128"))
        );
        assert_eq!(
            idx.select_wide_batched_resume(200),
            Some((128, "resume128"))
        );

        // Package with only `resume1` + `narrow-resume*` falls back cleanly (`None`).
        let legacy = make_wide_resume_test_serving(&[1], false);
        assert_eq!(
            legacy.dp_ep_graph_index().select_wide_batched_resume(8),
            None
        );

        // Chunking above max width clamps the cohort to `cap` (`resume8` for 10 lanes).
        let capped = make_wide_resume_test_serving(&[1, 2, 4, 8], false);
        let lives: Vec<Live> = (0..10)
            .map(|i| make_ready_resume_lane(i, 64, 0.0, 0))
            .collect();
        let all: Vec<usize> = (0..10).collect();
        let (graph, cohort) = capped
            .select_wide_batched_resume_cohort(&lives, &all)
            .expect("cohort selects resume8");
        assert_eq!(graph, "resume8");
        assert_eq!(cohort, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    }

    #[test]
    fn wide_batched_resume_cohort_partitions_shared_sampling_and_skips_singletons() {
        let shared = make_wide_resume_test_serving(&[1, 2, 4, 8, 16], true);
        assert!(shared
            .dp_ep_graph_index()
            .wide_batched_resume_shared_sampling());

        // Lane 0 is a singleton (`temp=0.0, budget=16`); lanes 1, 3, 4 share
        // (`temp=0.6, budget=64`); lane 2 has a different budget (`temp=0.6, budget=32`).
        let lives = vec![
            make_ready_resume_lane(0, 16, 0.0, 0),
            make_ready_resume_lane(1, 64, 0.6, 0),
            make_ready_resume_lane(2, 32, 0.6, 0),
            make_ready_resume_lane(3, 64, 0.6, 0),
            make_ready_resume_lane(4, 64, 0.6, 0),
        ];
        let all: Vec<usize> = (0..lives.len()).collect();
        let (graph, cohort) = shared
            .select_wide_batched_resume_cohort(&lives, &all)
            .expect("shared sampling skips singleton and groups matching lanes");
        assert_eq!(graph, "resume4");
        assert_eq!(cohort, vec![1, 3, 4]);

        // All distinct sampling/budget lanes under shared sampling -> `None` (fallback).
        let distinct = vec![
            make_ready_resume_lane(0, 16, 0.0, 0),
            make_ready_resume_lane(1, 32, 0.0, 0),
            make_ready_resume_lane(2, 64, 0.6, 0),
        ];
        assert!(shared
            .select_wide_batched_resume_cohort(&distinct, &[0, 1, 2])
            .is_none());

        // Without shared sampling, heterogeneous lanes all batch together in `resume4`.
        let per_lane = make_wide_resume_test_serving(&[1, 2, 4, 8, 16], false);
        let (graph2, cohort2) = per_lane
            .select_wide_batched_resume_cohort(&distinct, &[0, 1, 2])
            .expect("per-lane sampling batches heterogeneous lanes");
        assert_eq!(graph2, "resume4");
        assert_eq!(cohort2, vec![0, 1, 2]);
    }

    #[test]
    fn wide_batched_resume_cohort_skips_pending_page_table_lanes() {
        let serving = make_wide_resume_test_serving(&[1, 2, 4, 8], false);
        let lives = vec![
            make_ready_resume_lane(0, 64, 0.0, 1), // page table not yet written
            make_ready_resume_lane(1, 64, 0.0, 0),
            make_ready_resume_lane(2, 64, 0.0, 0),
        ];
        let (graph, cohort) = serving
            .select_wide_batched_resume_cohort(&lives, &[0, 1, 2])
            .expect("eligible lanes 1 and 2 still batch into resume2");
        assert_eq!(graph, "resume2");
        assert_eq!(cohort, vec![1, 2]);

        // Only one eligible lane after excluding pending page-table lane -> `None`.
        assert!(serving
            .select_wide_batched_resume_cohort(&lives, &[0, 1])
            .is_none());
    }

    #[test]
    fn should_rescue_local_burst_engram_protects_packed_cohorts_and_rescues_single_lane_chunks() {
        // Non-packed chunks (`> max_packed_query_tokens = 256`, e.g. 512..=4096)
        // ALWAYS rescue during local state-transfer bursts, even when 16 packed
        // lanes are also present on the rank.
        assert!(should_rescue_local_burst_engram(4096, 256, 16));
        assert!(should_rescue_local_burst_engram(512, 256, 16));

        // Packed-sized suffixes (`<= 256`) with >= 2 packed-eligible lanes stay
        // unarmed so `PREFETCH_POOL_SLOTS` remains free for single-slot packed
        // cohort prearming (`#2567`).
        assert!(!should_rescue_local_burst_engram(256, 256, 2));
        assert!(!should_rescue_local_burst_engram(128, 256, 16));

        // Singleton packed-sized lane (`packed_eligible_lanes < 2`) or packages
        // without packed prefill graphs (`max_packed_query_tokens == 0`) always
        // run single-lane and rescue cleanly.
        assert!(should_rescue_local_burst_engram(128, 256, 1));
        assert!(should_rescue_local_burst_engram(128, 0, 16));

        // Zero-token rung fails closed.
        assert!(!should_rescue_local_burst_engram(0, 0, 0));
    }

    #[test]
    fn local_state_burst_arena_prefix_uniform_coalesces_dedups_and_guards_sig_collisions() {
        use std::collections::BTreeMap;

        if crate::session::RoundUploadArena::new(64).is_err() {
            return;
        }
        let sub_len = 512usize; // >= DEDUP_MIN_BYTES (256)
        let op_head = 1i32.to_le_bytes();
        let mut op_mat = vec![0x00u8; sub_len];
        op_mat[..4].copy_from_slice(&op_head);

        let mut colliding = vec![0x00u8; sub_len];
        let col_head = 2i32.to_le_bytes();
        colliding[..4].copy_from_slice(&col_head);
        colliding[16] = 0xEE;
        let mut col_expected = vec![0x00u8; sub_len];
        col_expected[..4].copy_from_slice(&col_head);

        let mut sym = LocalStateBurstArena::default();
        let mut mat = LocalStateBurstArena::default();
        let budget = 4 * (8 + sub_len + sub_len + sub_len);
        assert!(sym.begin_upload(budget, 4).unwrap());
        assert!(mat.begin_upload(budget, 4).unwrap());

        let slot_heads: Vec<[u8; 8]> = (0..4i64).map(|l| (l + 10).to_le_bytes()).collect();
        let slot_mats: Vec<Vec<u8>> = slot_heads
            .iter()
            .map(|h| {
                let mut v = vec![0xFFu8; sub_len];
                v[..8].copy_from_slice(h);
                v
            })
            .collect();

        for lane in 0..4usize {
            let base = 0x2000_0000u64 + (lane as u64) * 0x10_0000;
            // VA layout:
            //  - `va_hdr` (8 B) + `va_contig_sub` (sub_len B) are VA-adjacent (coalesces!).
            //  - `va_op` (sub_len B) is non-contiguous: lanes 0..2 write identical
            //    `PrefixUniform(op_head, 0x00)` (lanes 1 & 2 MUST dedup onto lane 0!).
            //  - `va_col` (sub_len B) is non-contiguous: lane 0 writes `colliding`
            //    (`head = 2`, byte 16 = 0xEE), lane 1 writes `PrefixUniform(col_head, 0x00)`
            //    with the identical `(len, head, center, tail)` signature (MUST NOT alias!).
            let hdr = (lane as u64 + 1).to_le_bytes();
            let va_hdr = base;
            let va_contig = base + 8;
            let va_op = base + 0x1_0000;
            let va_col = base + 0x2_0000;
            let entries = [
                (va_hdr, 0usize, 8usize),
                (va_contig, 1, sub_len),
                (va_op, 2, sub_len),
                (va_col, 3, sub_len),
            ];
            let p_contig = ember_core::stage_contract::LocalWritePayload::PrefixUniform {
                head: slot_heads[lane],
                head_len: 8,
                pad_byte: 0xFF,
                total_len: sub_len,
            };
            let mut op_head8 = [0u8; 8];
            op_head8[..4].copy_from_slice(&op_head);
            let p_op = ember_core::stage_contract::LocalWritePayload::PrefixUniform {
                head: op_head8,
                head_len: 4,
                pad_byte: 0x00,
                total_len: sub_len,
            };
            let mut col_head8 = [0u8; 8];
            col_head8[..4].copy_from_slice(&col_head);
            let p_col = ember_core::stage_contract::LocalWritePayload::PrefixUniform {
                head: col_head8,
                head_len: 4,
                pad_byte: 0x00,
                total_len: sub_len,
            };

            sym.pack_lane_payloads(
                None,
                &entries,
                |k| match k {
                    0 => BurstPayload::Bytes(&hdr),
                    1 => BurstPayload::from_local_payload(&p_contig),
                    2 => BurstPayload::from_local_payload(&p_op),
                    3 if lane == 0 => BurstPayload::Bytes(&colliding),
                    3 => BurstPayload::from_local_payload(&p_col),
                    _ => unreachable!(),
                },
                None,
            )
            .unwrap();
            mat.pack_lane_with(
                None,
                &entries,
                |k| match k {
                    0 => Some(hdr.as_slice()),
                    1 => Some(slot_mats[lane].as_slice()),
                    2 => Some(op_mat.as_slice()),
                    3 if lane == 0 => Some(colliding.as_slice()),
                    3 => Some(col_expected.as_slice()),
                    _ => unreachable!(),
                },
                None,
            )
            .unwrap();
        }

        // Contiguous `va_hdr + va_contig` coalesced into one copy span on every lane.
        for lane in 0..4usize {
            assert_eq!(sym.lane_copies(lane).len(), 3);
            assert_eq!(sym.lane_copies(lane)[0].2, 8 + sub_len);
        }
        // Lanes 1..3 deduplicated `va_op` onto lane 0's pinned offset.
        assert_eq!(sym.lane_copies(0)[1].1, sym.lane_copies(1)[1].1);
        assert_eq!(sym.lane_copies(0)[1].1, sym.lane_copies(2)[1].1);
        assert_eq!(sym.lane_copies(0)[1].1, sym.lane_copies(3)[1].1);
        // Lane 1 did NOT falsely alias lane 0's signature-colliding `va_col` slab.
        assert_ne!(sym.lane_copies(0)[2].1, sym.lane_copies(1)[2].1);

        // Full VRAM byte-image parity against materialized `Bytes`.
        let replay = |arena: &LocalStateBurstArena| -> BTreeMap<u64, u8> {
            let mut mem = BTreeMap::new();
            let buf = arena.upload_bytes();
            for lane in 0..4usize {
                for &(va, off, len) in arena.lane_copies(lane) {
                    for (i, &b) in buf[off..off + len].iter().enumerate() {
                        mem.insert(va + i as u64, b);
                    }
                }
            }
            mem
        };
        assert_eq!(replay(&sym), replay(&mat));
    }

    #[test]
    fn deferred_local_launches_burst_packing_matches_materialized_with_admission_elision() {
        use std::collections::BTreeMap;

        if crate::session::RoundUploadArena::new(64).is_err() {
            return;
        }
        // Build 4 lanes of synthetic `init1`-shaped `LocalStageWrite`s exercising
        // `Uniform(0x00)` (517 KiB histogram), `Uniform(0xFF)` (16 KiB grammar mask),
        // `PrefixUniform` (`state_operation`), and `Inline` scalars, then verify
        // `AdmissionBurstShadow::filter_local_write` + `pack_lane_payloads` matches
        // materialized `FrameWrite` + `filter_frame_write` + `pack_lane_with` byte-for-byte.
        let va_hist = 0x2000_0000u64;
        let va_mask = 0x2010_0000u64;
        let va_op = 0x2020_0000u64;
        let va_seq = 0x2030_0000u64;
        let hist_len = 16_384usize;
        let mask_len = 4_096usize;
        let op_len = 256usize;
        let mk_writes = |seq: i64| -> Vec<ember_core::stage_contract::LocalStageWrite> {
            let mut head = [0u8; 8];
            head[..4].copy_from_slice(&1i32.to_le_bytes());
            vec![
                ember_core::stage_contract::LocalStageWrite {
                    buffer: std::sync::Arc::from("admission_histogram"),
                    offset: 0,
                    alloc: None,
                    payload: ember_core::stage_contract::LocalWritePayload::Uniform {
                        byte: 0x00,
                        len: hist_len,
                    },
                    addr: va_hist,
                },
                ember_core::stage_contract::LocalStageWrite {
                    buffer: std::sync::Arc::from("admission_grammar_mask"),
                    offset: 0,
                    alloc: None,
                    payload: ember_core::stage_contract::LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: mask_len,
                    },
                    addr: va_mask,
                },
                ember_core::stage_contract::LocalStageWrite {
                    buffer: std::sync::Arc::from("state_operation"),
                    offset: 0,
                    alloc: None,
                    payload: ember_core::stage_contract::LocalWritePayload::PrefixUniform {
                        head,
                        head_len: 4,
                        pad_byte: 0x00,
                        total_len: op_len,
                    },
                    addr: va_op,
                },
                ember_core::stage_contract::LocalStageWrite {
                    buffer: std::sync::Arc::from("submission_sequence"),
                    offset: 0,
                    alloc: None,
                    payload: ember_core::stage_contract::LocalWritePayload::inline(
                        &seq.to_le_bytes(),
                    ),
                    addr: va_seq,
                },
            ]
        };
        let lanes_local: Vec<_> = (0..4i64).map(|i| mk_writes(10 + i)).collect();
        let lanes_mat: Vec<Vec<ember_core::frame::FrameWrite>> = lanes_local
            .iter()
            .map(|ws| {
                ws.iter()
                    .map(|w| crate::contract_stage::deferred_local::materialize_local_write(0, w))
                    .collect()
            })
            .collect();

        let wr_sym = super::mtp::wave_upload::WaveResident::new(true);
        let wr_mat = super::mtp::wave_upload::WaveResident::new(true);
        let mut sh_sym = wr_sym.begin_admission_burst();
        let mut sh_mat = wr_mat.begin_admission_burst();

        let mut entries_sym = Vec::new();
        let mut ranges_sym = Vec::new();
        let mut non_unif_sym = 0usize;
        let mut max_z_sym = 0usize;
        let mut max_ff_sym = 0usize;
        for ws in &lanes_local {
            let start = entries_sym.len();
            for (idx, w) in ws.iter().enumerate() {
                let len = w.len();
                if !sh_sym.filter_local_write(&w.buffer, w.addr, &w.payload) {
                    continue;
                }
                match &w.payload {
                    ember_core::stage_contract::LocalWritePayload::Uniform {
                        byte: 0x00,
                        len: ulen,
                    } if *ulen >= UNIFORM_ALWAYS_DEDUP_BYTES => max_z_sym = max_z_sym.max(*ulen),
                    ember_core::stage_contract::LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: ulen,
                    } if *ulen >= UNIFORM_ALWAYS_DEDUP_BYTES => max_ff_sym = max_ff_sym.max(*ulen),
                    _ => non_unif_sym += len,
                }
                entries_sym.push((w.addr, idx, len));
            }
            ranges_sym.push((start, entries_sym.len()));
        }
        // Cold lane 0 uploaded hist + mask (counted in max_z/max_ff); lanes 1..3 elided both in O(1)!
        assert_eq!(max_z_sym, hist_len);
        assert_eq!(max_ff_sym, mask_len);
        assert_eq!(ranges_sym[0].1 - ranges_sym[0].0, 4);
        for &(s, e) in &ranges_sym[1..4] {
            assert_eq!(e - s, 2);
        }

        let mut entries_mat = Vec::new();
        let mut ranges_mat = Vec::new();
        let mut non_unif_mat = 0usize;
        let mut max_z_mat = 0usize;
        for ws in &lanes_mat {
            let start = entries_mat.len();
            for (idx, w) in ws.iter().enumerate() {
                let len = w.data.as_ref().map_or(w.len, Vec::len);
                if !sh_mat.filter_frame_write(&w.buffer, w.addr, w.data.as_deref(), len) {
                    continue;
                }
                if w.data.is_none() && len >= UNIFORM_ALWAYS_DEDUP_BYTES {
                    max_z_mat = max_z_mat.max(len);
                } else {
                    non_unif_mat += len;
                }
                entries_mat.push((w.addr, idx, len));
            }
            ranges_mat.push((start, entries_mat.len()));
        }
        assert_eq!(entries_sym, entries_mat);
        assert_eq!(ranges_sym, ranges_mat);

        let mut arena_sym = LocalStateBurstArena::default();
        assert!(arena_sym
            .begin_upload_with_uniform(non_unif_sym, max_z_sym, max_ff_sym, 4)
            .unwrap());
        for lane in 0..4usize {
            let (s, e) = ranges_sym[lane];
            arena_sym
                .pack_lane_payloads(
                    None,
                    &entries_sym[s..e],
                    |idx| BurstPayload::from_local_payload(&lanes_local[lane][idx].payload),
                    None,
                )
                .unwrap();
        }

        let mut arena_mat = LocalStateBurstArena::default();
        assert!(arena_mat
            .begin_upload_with_uniform(non_unif_mat, max_z_mat, 0, 4)
            .unwrap());
        for lane in 0..4usize {
            let (s, e) = ranges_mat[lane];
            arena_mat
                .pack_lane_with(
                    None,
                    &entries_mat[s..e],
                    |idx| lanes_mat[lane][idx].data.as_deref(),
                    None,
                )
                .unwrap();
        }

        let replay = |arena: &LocalStateBurstArena| -> Vec<BTreeMap<u64, u8>> {
            let buf = arena.upload_bytes();
            (0..4usize)
                .map(|lane| {
                    let mut mem = BTreeMap::new();
                    for &(va, off, len) in arena.lane_copies(lane) {
                        for (i, &b) in buf[off..off + len].iter().enumerate() {
                            mem.insert(va + i as u64, b);
                        }
                    }
                    mem
                })
                .collect()
        };
        assert_eq!(replay(&arena_sym), replay(&arena_mat));
    }

    #[test]
    fn local_rung_sweep_choice_coalesces_mixed_transfers_and_unbatchable_resumes_into_one_sync() {
        // Mixed `[init1, init1, resume1]` or `[snapshot1, snapshot1, resume1]`
        // where zero transfers feed a batched `resume{B}`: must coalesce into
        // ONE `CombinedBurst` (1 `cuStreamSynchronize` instead of 2).
        assert_eq!(
            select_local_rung_sweep_choice(2, 1, 0, true, false),
            LocalRungSweepChoice::CombinedBurst
        );
        // Mixed `[init1, init1, resume1_A, resume1_B]` where ready resumes are
        // ineligible for wide `resume{B}` (e.g. masked or incompatible sampling):
        // must coalesce into ONE `CombinedBurst`.
        assert_eq!(
            select_local_rung_sweep_choice(2, 2, 0, true, false),
            LocalRungSweepChoice::CombinedBurst
        );
        // Same when the package has no `resume{B}` (`B >= 2`) or upload unsynced.
        assert_eq!(
            select_local_rung_sweep_choice(2, 2, 2, false, false),
            LocalRungSweepChoice::CombinedBurst
        );

        // When a `restore1` lane feeds a wide batched `resume{B}` on the next
        // sweep (e.g. `[init1, restore1->resume1, resume1]`), keep `StateTransfersOnly`
        // so both exact-hit lanes coalesce into `resume2` next sweep.
        assert_eq!(
            select_local_rung_sweep_choice(2, 1, 1, true, false),
            LocalRungSweepChoice::StateTransfersOnly
        );
        // When `>= 2` ready compatible `resume` lanes already form a `resume{B}`
        // cohort, keep `StateTransfersOnly` first so `resume{B}` batches its LM head.
        assert_eq!(
            select_local_rung_sweep_choice(2, 2, 0, true, true),
            LocalRungSweepChoice::StateTransfersOnly
        );
        // Pure state transfers (`resume_count == 0`): unchanged single sweep.
        assert_eq!(
            select_local_rung_sweep_choice(3, 0, 0, true, false),
            LocalRungSweepChoice::StateTransfersOnly
        );
        // Single transfer + ready `resume{B}` cohort: preserves `WideBatchedResume`.
        assert_eq!(
            select_local_rung_sweep_choice(1, 2, 0, true, true),
            LocalRungSweepChoice::WideBatchedResume
        );
        // Single transfer + single resume: combined single-sync burst.
        assert_eq!(
            select_local_rung_sweep_choice(1, 1, 1, true, false),
            LocalRungSweepChoice::CombinedBurst
        );
    }

    #[test]
    fn state_transfer_feeds_wide_batched_resume_distinguishes_restore_resume_from_cold_init() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        let mk_contract = |name: &str, kind: u64| ember_core::GraphContract {
            pending_token: None,
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        };
        serving.contracts.model.graphs = vec![
            mk_contract("init1", crate::contract_stage::kind::INIT),
            mk_contract("restore1", crate::contract_stage::kind::RESTORE),
            mk_contract("snapshot1", crate::contract_stage::kind::SNAPSHOT),
            mk_contract("resume1", crate::contract_stage::kind::RESUME),
            mk_contract("prefill128", crate::contract_stage::kind::PREFILL),
        ];
        let mk_report = |graph: &str, sample: bool| crate::contract_stage::Report {
            graph: graph.to_string(),
            bytes: 0,
            skipped: Vec::new(),
            sample,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        };
        let mk_lane = |graphs: &[(&str, bool)], last_prefill: usize| {
            let (conn, _client) = crate::serve::tests::pair();
            let mut lane = crate::serve::tests::test_live(conn);
            let resume = lane.resume;
            lane.mtp_prefill = Some(Box::new(MtpPrefillState {
                frame: ember_core::Frame::default(),
                local_launches: Default::default(),
                reports: graphs.iter().map(|&(g, s)| mk_report(g, s)).collect(),
                next: 0,
                last_prefill,
                resume,
                slot: 0,
                state_slot: 0,
                execution_rows: 1,
                prompt_len: 128,
                budget: 16,
                eos: EosPolicy::default(),
                host_stop: false,
                cache_boundary: 0,
                admission: None,
                first_token: -1,
                engram_rows: vec![0; graphs.len()],
                prearmed: None,
                whole_ladder: false,
                cohort: 1,
                hit_refused: false,
                refusal: None,
                media: false,
                published: None,
                page_table_window_len: 4,
                virtual_transfers: Default::default(),
            }));
            lane
        };

        // Cold `init1 -> prefill128` does NOT feed a batched `resume{B}`.
        let cold = mk_lane(&[("init1", false), ("prefill128", true)], 1);
        assert!(!serving.state_transfer_feeds_wide_batched_resume(&cold, true, 0));

        // Post-prefill `snapshot1` (no `k + 1`) does NOT feed a batched `resume{B}`.
        let snap = mk_lane(&[("snapshot1", false)], 0);
        assert!(!serving.state_transfer_feeds_wide_batched_resume(&snap, true, 0));

        // Exact-hit `restore1 -> resume1` DOES feed a batched `resume{B}` even
        // while `page_table_window_len > 0` (cleared when `restore1` executes).
        let mut hit = mk_lane(&[("restore1", false), ("resume1", true)], 1);
        assert!(serving.state_transfer_feeds_wide_batched_resume(&hit, true, 0));

        // Dense lane, logprobs, and media lanes cannot join wide batched `resume{B}`.
        assert!(!serving.state_transfer_feeds_wide_batched_resume(&hit, false, 0));
        hit.logprobs = Some(ChatLogprobRequest {
            plan: ember_core::LogprobPlan {
                top: 1,
                selection: false,
            },
            tokens_as_token_ids: false,
            logprob_token_ids: Vec::new(),
        });
        assert!(!serving.state_transfer_feeds_wide_batched_resume(&hit, true, 0));
        hit.logprobs = None;
        hit.mtp_prefill.as_mut().unwrap().media = true;
        assert!(!serving.state_transfer_feeds_wide_batched_resume(&hit, true, 0));
    }

    #[test]
    fn stage_prefill_packed_mask_surgical_evicts_only_admitted_slot_and_preserves_admission_resident(
    ) {
        use crate::packed_mask_contract::Layout;
        use crate::serve::mtp::packed_mask::{MaskLane, PackedMasks};
        use crate::serve::mtp::wave_upload::WaveResident;
        use ember_core::stage_contract::{LocalStageWrite, LocalWritePayload};
        use ember_core::tool_parser::{NativeToolFormat, ParserConfig};

        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        let mask_len = 16_384usize;
        let hist_len = 517_120usize;
        let pt_len = 16_384usize;
        let mask_base_va = 0x5000_0000u64;
        let mask_va_slot0 = mask_base_va;
        let mask_va_slot2 = mask_base_va + 2 * mask_len as u64;
        let pt_va_slot0 = 0x5100_0000u64;
        let hist_va = 0x6000_0000u64;
        let adm_mask_va = 0x6010_0000u64;
        let grammar_mask = Some((mask_base_va, mask_len, 32));
        serving.wave_resident = WaveResident::new(true);

        // Pre-seed `AdmissionResident` with neutral `admission_histogram` (517 KiB)
        // + unconstrained `admission_grammar_mask` (16 KiB) AND `LocalStateResident`
        // with sibling slot 0's `page_tables` + `sampling_grammar_mask[0]` and
        // admitted slot 2's `sampling_grammar_mask[2]`.
        {
            let mut adm = serving.wave_resident.begin_admission_burst();
            assert!(adm.filter_local_write(
                "admission_histogram",
                hist_va,
                &LocalWritePayload::Uniform {
                    byte: 0x00,
                    len: hist_len,
                },
            ));
            assert!(adm.filter_local_write(
                "admission_grammar_mask",
                adm_mask_va,
                &LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: mask_len,
                },
            ));
            serving.wave_resident.commit_admission_burst(adm);
        }
        {
            let mut local = serving.wave_resident.begin_local_state_burst();
            assert!(local.filter_local_write(
                &serving.wave_resident,
                "page_tables",
                pt_va_slot0,
                &LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: pt_len,
                },
            ));
            serving.wave_resident.commit_local_state_burst(local);
        }
        serving
            .wave_resident
            .seed_committed_all_ones_for_test(mask_va_slot0, mask_len);
        serving
            .wave_resident
            .seed_committed_all_ones_for_test(mask_va_slot2, mask_len);
        assert_eq!(serving.wave_resident.admission_committed_len(), 2);
        let epoch_before = serving.wave_resident.epoch();

        let tokenizer = Arc::new(
            ember_core::Tokenizer::from_json(
                r#"{"model":{"type":"BPE","vocab":{"<":0,"ĠinvokeĠname='run'>":1,"</":2,"Ġinvoke>":3,"Ġcalls>":4,"x":5}},"added_tokens":[{"id":6,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
            )
            .unwrap(),
        );
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        config.starts_in_tool_calls = false;
        config.declared_tools = Some(vec!["run".into()]);
        let layout = Layout {
            batch: 4,
            depth: 3,
            width: 4,
            words: mask_len / 4,
            drafts_va: 1024,
            mask_va: 2048,
        };
        serving.packed_masks =
            PackedMasks::for_boot_with_width_one(Some(layout), true, true, &tokenizer).unwrap();
        serving.contracts.model.graphs = vec![ember_core::GraphContract {
            name: "init1".into(),
            kind: crate::contract_stage::kind::INIT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        }];

        let mut prefill_state = MtpPrefillState {
            frame: ember_core::Frame::default(),
            local_launches: Default::default(),
            reports: vec![crate::contract_stage::Report {
                graph: "init1".into(),
                bytes: 0,
                skipped: Vec::new(),
                sample: false,
                pending_input: false,
                prompt_start: 0,
                prompt_end: 0,
                frame: 0,
                sequence: 1,
                boundary: None,
            }],
            next: 0,
            last_prefill: 0,
            resume: crate::contract_stage::Resume {
                prefix_len: 0,
                prefix_slot: 0,
                snapshot_slot: 0,
                generation: 3,
                page_base: 0,
            },
            slot: 2,
            state_slot: 2,
            execution_rows: 1,
            prompt_len: 1,
            budget: 8,
            eos: EosPolicy::default(),
            host_stop: false,
            cache_boundary: 0,
            admission: None,
            first_token: -1,
            engram_rows: Vec::new(),
            prearmed: None,
            whole_ladder: false,
            cohort: 1,
            hit_refused: false,
            refusal: None,
            media: false,
            published: None,
            page_table_window_len: 0,
            virtual_transfers: Default::default(),
        };
        prefill_state.local_launches.push(
            0,
            vec![
                LocalStageWrite {
                    buffer: Arc::from("admission_histogram"),
                    offset: 0,
                    alloc: None,
                    payload: LocalWritePayload::Uniform {
                        byte: 0x00,
                        len: hist_len,
                    },
                    addr: 0,
                },
                LocalStageWrite {
                    buffer: Arc::from("admission_grammar_mask"),
                    offset: 0,
                    alloc: None,
                    payload: LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: mask_len,
                    },
                    addr: 0,
                },
            ],
        );

        // 1. Plain-prose `init1` on width-1 attested package: `stage_prefill` returns
        //    `true`, bumps epoch via surgical slot-2 eviction (dropping slot 2's
        //    `sampling_grammar_mask[2]` while keeping slot 0's mask, slot 0's
        //    `page_tables`, and BOTH `AdmissionResident` spans intact).
        let plain_lane = MaskLane::new(&config, false, &[5], &[]).unwrap();
        assert!(!plain_lane.needs_prefill_overlay());
        assert!(serving
            .stage_prefill_packed_mask_with_grammar_mask(
                &mut prefill_state,
                &plain_lane,
                Some(grammar_mask),
            )
            .unwrap());
        assert_eq!(serving.wave_resident.epoch(), epoch_before.wrapping_add(1));
        assert_eq!(
            serving.wave_resident.admission_committed_len(),
            2,
            "AdmissionResident must survive stage_prefill"
        );
        let mut local_after = serving.wave_resident.begin_local_state_burst();
        assert!(
            !local_after.filter_local_write(
                &serving.wave_resident,
                "page_tables",
                pt_va_slot0,
                &LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: pt_len,
                },
            ),
            "sibling slot 0 page_tables must stay resident after slot-2 stage_prefill"
        );
        assert!(
            serving.wave_resident.has_committed_for_test(mask_va_slot0),
            "sibling slot 0 sampling_grammar_mask must stay resident after slot-2 stage_prefill"
        );
        assert!(
            !serving.wave_resident.has_committed_for_test(mask_va_slot2),
            "admitted slot 2 sampling_grammar_mask must be evicted after stage_prefill"
        );
        let mut adm_plain = serving.wave_resident.begin_admission_burst();
        assert!(
            !adm_plain.filter_local_write(
                "admission_histogram",
                hist_va,
                &LocalWritePayload::Uniform {
                    byte: 0x00,
                    len: hist_len,
                },
            ),
            "517 KiB admission_histogram must stay elided after stage_prefill"
        );
        assert!(
            !adm_plain.filter_local_write(
                "admission_grammar_mask",
                adm_mask_va,
                &LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: mask_len,
                },
            ),
            "16 KiB uniform admission_grammar_mask must stay elided on plain-prose init"
        );

        // 2. Forced-opener constrained `init1`: overlays non-uniform `Bytes` on
        //    `admission_grammar_mask`; `adm_shadow` must still elide the 517 KiB
        //    histogram, upload the constrained mask, and evict `admission_grammar_mask`
        //    so a subsequent unconstrained lane re-uploads `0xFF`.
        let mut constrained_cfg = config;
        constrained_cfg.starts_in_tool_calls = true;
        let constrained_lane = MaskLane::new(&constrained_cfg, false, &[5], &[]).unwrap();
        assert!(constrained_lane.needs_prefill_overlay());
        assert!(serving
            .stage_prefill_packed_mask_with_grammar_mask(
                &mut prefill_state,
                &constrained_lane,
                Some(grammar_mask),
            )
            .unwrap());
        let writes = prefill_state.local_launches.get(0).unwrap();
        let mask_write = writes
            .iter()
            .find(|w| w.buffer.as_ref() == "admission_grammar_mask")
            .expect("overlaid admission_grammar_mask");
        let mut adm_constrained = serving.wave_resident.begin_admission_burst();
        assert!(
            !adm_constrained.filter_local_write(
                "admission_histogram",
                hist_va,
                &LocalWritePayload::Uniform {
                    byte: 0x00,
                    len: hist_len,
                },
            ),
            "517 KiB admission_histogram must stay elided even on constrained forced-opener init"
        );
        assert!(
            adm_constrained.filter_local_write(
                "admission_grammar_mask",
                adm_mask_va,
                &mask_write.payload,
            ),
            "non-uniform constrained mask must upload and evict AdmissionResident mask span"
        );
        assert!(
            adm_constrained.filter_local_write(
                "admission_grammar_mask",
                adm_mask_va,
                &LocalWritePayload::Uniform {
                    byte: 0xFF,
                    len: mask_len,
                },
            ),
            "next unconstrained lane must re-seed 0xFF after constrained mask upload"
        );

        // 3. Sessionless CPU replay fails closed without panicking.
        assert!(serving
            .stage_prefill_packed_mask_surgical(&mut prefill_state, &plain_lane)
            .unwrap());
        assert_eq!(serving.wave_resident.admission_committed_len(), 0);
    }
}
