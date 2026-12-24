//! The speculative wave's completion readback, bound to the frame its launch
//! staged.
use crate::session::readback::{Ahead, Site};
use anyhow::Result;
use ember_core::completion::RecordLayout;
use ember_cuda::Pinned;

/// One copy of the completion table: the layout, the frame the rows are read
/// from, the table bytes and the submitted lanes' pending words.
#[cfg(test)]
pub(crate) type WaveRead = (RecordLayout, usize, Vec<u8>, Vec<i64>);

/// The completion rows (and pending words) one speculative wave commits, read
/// from the frame its launch **staged**.
///
/// `staged` is `Report::frame`: `plan_graph` writes `completion_frame(plan, seq)`
/// into the executor-reserved `frame_index` input with every launch, so the
/// value names the frame this launch wrote. The device's own `frame_index` word
/// must not be read for this decision. It is mutable — a later launch advances
/// it — and its 4-byte pageable D2H copy is unwitnessed: on a host with relaxed
/// PCIe ordering the copy's completion can be observed while the destination
/// still holds the previous copy's value (`session/settle.rs`), i.e. the other
/// frame. A wave that bound the word read a row the round never wrote.
///
/// With `--exact-resume` the other frame holds the prompt-end **snapshot** the
/// prefill ladder left there: a width-1 state row carrying this request's
/// generation and a sequence above the admission record's, so the row witness
/// accepted it as a later publication and `commit_round` refused its width
/// (`RoundFault::Width { record: 1, graph: 8 }`, the #1014 card). Reading the
/// staged frame removes that input; the witness below rejects any state row
/// left in it instead of treating it as the round's own.
///
/// `copy` returns one table copy, the frame it claims and the pending words
/// (the pinned page, [`crate::session::read_pending_words`]). The frame is a
/// property of the launch, never of the copy, so the returned frame is
/// `staged` whatever the copy claims. A copy in which a submitted lane's row is
/// not this launch's later publication, or its pending word is still
/// [`crate::session::PENDING_UNLANDED`], is copied again, up to
/// [`crate::session::RECOPY_LIMIT`]; the last copy is handed on unchanged, so
/// the commit's own refusal decides it exactly as it decided the first.
#[cfg(test)]
pub(crate) fn read_spec_wave(
    staged: usize,
    plan: &crate::mtp_serve::RoundPlan,
    lanes: &[crate::mtp_serve::ServingLane],
    slots: &[usize],
    mut copy: impl FnMut() -> Result<WaveRead>,
) -> Result<WaveRead> {
    let mut table = Vec::new();
    let mut pending = Vec::new();
    let (layout, frame) = read_spec_wave_into(
        staged,
        plan,
        lanes,
        slots,
        &mut table,
        &mut pending,
        |table, pending| {
            let (layout, frame, bytes, words) = copy()?;
            *table = bytes;
            *pending = words;
            Ok((layout, frame))
        },
    )?;
    Ok((layout, frame, table, pending))
}

/// In-place variant of [`read_spec_wave`] reusing caller-owned `table` and
/// `pending` buffers across rounds and across any recopy retries.
fn read_spec_wave_into(
    staged: usize,
    plan: &crate::mtp_serve::RoundPlan,
    lanes: &[crate::mtp_serve::ServingLane],
    slots: &[usize],
    table: &mut Vec<u8>,
    pending: &mut Vec<i64>,
    mut copy: impl FnMut(&mut Vec<u8>, &mut Vec<i64>) -> Result<(RecordLayout, usize)>,
) -> Result<(RecordLayout, usize)> {
    struct State<'a> {
        layout: Option<RecordLayout>,
        table: &'a mut Vec<u8>,
        pending: &'a mut Vec<i64>,
    }
    let mut state = State {
        layout: None,
        table,
        pending,
    };
    crate::session::settle_read_in_place(
        "spec-wave",
        &mut state,
        |state| {
            let (layout, _copied) = copy(state.table, state.pending)?;
            state.layout = Some(layout);
            Ok(())
        },
        |state| {
            let Some(layout) = state.layout.as_ref() else {
                return lanes.len();
            };
            plan.lengths
                .iter()
                .zip(lanes.iter().zip(slots).zip(state.pending.iter()))
                .filter(|(length, ((lane, slot), word))| {
                    length.is_some()
                        && (**word == crate::session::PENDING_UNLANDED
                            || !crate::session::round_row_follows(
                                state.table,
                                layout,
                                staged,
                                **slot,
                                lane.lane.generation,
                                lane.lane.last_sequence,
                            ))
                })
                .count()
        },
    )?;
    let layout = state
        .layout
        .ok_or_else(|| anyhow::anyhow!("spec-wave copy produced no record layout"))?;
    Ok((layout, staged))
}

/// A speculative wave's readbacks, enqueued behind its launch and before the
/// host waits on it, as the reference's transport queues its completion,
/// confidence and survival copies behind the graph
/// (`helios/src/execution/transport.rs:875-940`). The copies go either on the
/// stream the launch is on ([`AheadRoute::On`]) or on the readback stream
/// behind an event recorded after the launch ([`AheadRoute::Behind`]). The
/// wait then covers the copies too, and the reads after it only judge them
/// ([`crate::session::readback::Device::read_or_ahead`]); a copy that did not
/// land or agree is taken again synchronously, as before.
///
/// Only device memory is copied ahead. A frame inside a mapped-host
/// allocation (the package's `host_allocate`, e.g. `proposal_confidence`) has
/// a device alias equal to its host VA, so a `cuMemcpyDtoHAsync` from it is a
/// host-to-host copy the driver runs on the calling thread once the stream
/// drains: the enqueue itself blocked until the graph ended. Such a frame is
/// read on the host after the wait instead
/// (`crate::session::read_feedback_frame_with`).
pub(crate) type WaveAhead = AheadSet<Ahead>;

/// Minimum write size eligible for cross-lane read-only pinned-slab
/// deduplication inside a multi-lane reply-snapshot burst. Smaller writes stay
/// inline so VA-adjacent staging fields coalesce into minimal `cuMemcpyHtoDAsync`
/// descriptors.
const REPLY_BURST_DEDUP_MIN_BYTES: usize = 256;

#[inline]
fn reply_burst_dedup_sig(bytes: &[u8]) -> (usize, u64, u64, u64) {
    let len = bytes.len();
    debug_assert!(len >= 16);
    let mid = len / 2 - 4;
    let head = u64::from_le_bytes(bytes[..8].try_into().expect("len >= 16"));
    let center = u64::from_le_bytes(bytes[mid..mid + 8].try_into().expect("len >= 16"));
    let tail = u64::from_le_bytes(bytes[len - 8..].try_into().expect("len >= 16"));
    (len, head, center, tail)
}

/// Reusable pinned upload slab and per-lane `CompletionHeader` read-ahead
/// buffers for multi-lane reply-snapshot bursts (`publish_lane_replies_batch`).
///
/// Lazily allocated on the first `M >= 2` burst so single-lane finishes allocate
/// zero extra pinned memory. Honors `#563`: once `mark_unsynced()` arms,
/// `Drop` leaks every pinned allocation rather than freeing unproven DMA memory.
#[derive(Default)]
pub(crate) struct ReplySnapshotBurstArena {
    upload: Option<crate::session::RoundUploadArena>,
    upload_lock_failed: bool,
    pub(crate) header_slots: Vec<Option<Pinned>>,
    copies: Vec<(u64, usize, usize)>,
    lane_copy_ranges: Vec<(usize, usize)>,
    pack_order: Vec<(u64, usize, usize)>,
    dedup_by_sig: std::collections::HashMap<(usize, u64, u64, u64), usize>,
    shared_zero: Option<(usize, usize)>,
    shared_ones: Option<(usize, usize)>,
    unsynced: bool,
    /// Persistent completion event recorded on `Serving::stream` after an
    /// asynchronous DP-EP decode-end reply snapshot burst; lazily created and
    /// destroyed on clean `Serving::drop`.
    reply_snapshot_event: Option<u64>,
    /// In-flight asynchronous DP-EP decode-end reply snapshot burst executing
    /// on `Serving::stream` across wave boundaries.
    pending_async_reply: Option<Box<crate::serve::reply_continue::PendingAsyncReplyBurst>>,
    #[cfg(test)]
    async_reply_test: Option<std::sync::Arc<crate::serve::reply_continue::AsyncReplyTestControl>>,
}

impl Drop for ReplySnapshotBurstArena {
    fn drop(&mut self) {
        if self.unsynced {
            if let Some(mut pending) = self.pending_async_reply.take() {
                pending.leak_unproven_leases_for_stop();
            }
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

impl ReplySnapshotBurstArena {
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

    #[inline]
    pub(crate) fn event(&self) -> Option<u64> {
        self.reply_snapshot_event
    }

    #[inline]
    pub(crate) fn set_event(&mut self, event: u64) {
        self.reply_snapshot_event = Some(event);
    }

    #[inline]
    pub(crate) fn take_event(&mut self) -> Option<u64> {
        self.reply_snapshot_event.take()
    }

    #[inline]
    pub(crate) fn has_pending_async(&self) -> bool {
        self.pending_async_reply.is_some()
    }

    #[inline]
    pub(crate) fn pending_async(
        &self,
    ) -> Option<&crate::serve::reply_continue::PendingAsyncReplyBurst> {
        self.pending_async_reply.as_deref()
    }

    #[inline]
    pub(crate) fn install_pending_async(
        &mut self,
        pending: Box<crate::serve::reply_continue::PendingAsyncReplyBurst>,
    ) {
        self.pending_async_reply = Some(pending);
    }

    #[inline]
    pub(crate) fn take_pending_async(
        &mut self,
    ) -> Option<Box<crate::serve::reply_continue::PendingAsyncReplyBurst>> {
        self.pending_async_reply.take()
    }

    #[cfg(test)]
    pub(crate) fn set_async_reply_test(
        &mut self,
        ctrl: std::sync::Arc<crate::serve::reply_continue::AsyncReplyTestControl>,
    ) {
        self.async_reply_test = Some(ctrl);
    }

    #[cfg(test)]
    pub(crate) fn async_reply_test(
        &self,
    ) -> Option<std::sync::Arc<crate::serve::reply_continue::AsyncReplyTestControl>> {
        self.async_reply_test.clone()
    }

    #[cfg(test)]
    pub(crate) fn begin_upload(&mut self, total_bytes: usize, lane_count: usize) -> Result<bool> {
        self.begin_upload_with_uniform(total_bytes, 0, 0, lane_count)
    }

    /// Begin a reply-snapshot burst upload where large
    /// (`>= UNIFORM_ALWAYS_DEDUP_BYTES`) `0x00` and `0xFF` uniform fills share
    /// one pre-seeded pinned slab each (`max_uniform_zero` and
    /// `max_uniform_ones` bytes) instead of budgeting `lane_count * len`
    /// pinned bytes.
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
                match crate::session::RoundUploadArena::new(cap) {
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
        let arena = self
            .upload
            .as_mut()
            .expect("ready reply burst upload requires allocated RoundUploadArena");
        if max_uniform_zero > 0 {
            let off = arena.put_filled(max_uniform_zero, 0x00)?;
            self.shared_zero = Some((off, max_uniform_zero));
        }
        if max_uniform_ones > 0 {
            let off = arena.put_filled(max_uniform_ones, 0xFF)?;
            self.shared_ones = Some((off, max_uniform_ones));
        }
        Ok(true)
    }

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

    /// Pack one reply-snapshot lane's pre-resolved writes (`(va, key, len)`,
    /// optional page-table row, and optional state override word) into the
    /// contiguous pinned upload slab with cross-lane read-only dedup for
    /// non-adjacent writes `>= 256 B`.
    #[cfg(test)]
    pub(crate) fn pack_lane_with<'a>(
        &mut self,
        page_table: Option<(u64, &[i32], usize)>,
        entries: &[(u64, usize, usize)],
        get_data: impl Fn(usize) -> Option<&'a [u8]>,
        extra: Option<(u64, [u8; 4])>,
    ) -> Result<()> {
        use crate::serve::dp_ep_wave::local_rungs::BurstPayload;
        self.pack_lane_payloads(
            page_table,
            entries,
            |key| match get_data(key) {
                Some(bytes) => BurstPayload::Bytes(bytes),
                None => BurstPayload::Uniform(0x00),
            },
            extra,
        )
    }

    /// Pack one reply-snapshot lane's pre-resolved writes carrying either
    /// concrete byte slices or symbolic [`BurstPayload::Uniform`] fills into
    /// `self.upload`, reusing `shared_zero` / `shared_ones` in O(1) without
    /// host materialization or `memcmp` scans for large uniform writes.
    #[cfg(test)]
    pub(crate) fn pack_lane_payloads<'a>(
        &mut self,
        page_table: Option<(u64, &[i32], usize)>,
        entries: &[(u64, usize, usize)],
        get_payload: impl Fn(usize) -> crate::serve::dp_ep_wave::local_rungs::BurstPayload<'a>,
        extra: Option<(u64, [u8; 4])>,
    ) -> Result<()> {
        let pt_slice = page_table.map(|(va, pages, pt_entries)| {
            super::wave_upload::local_resident::PageTableUploadSlice::full(va, pages, pt_entries)
        });
        self.pack_lane_payloads_with_pt_slice(pt_slice, entries, get_payload, extra)
    }

    /// Subrange-aware counterpart to [`Self::pack_lane_payloads`].
    pub(crate) fn pack_lane_payloads_with_pt_slice<'a>(
        &mut self,
        page_table: Option<super::wave_upload::local_resident::PageTableUploadSlice<'_>>,
        entries: &[(u64, usize, usize)],
        get_payload: impl Fn(usize) -> crate::serve::dp_ep_wave::local_rungs::BurstPayload<'a>,
        extra: Option<(u64, [u8; 4])>,
    ) -> Result<()> {
        use crate::serve::dp_ep_wave::local_rungs::{BurstPayload, UNIFORM_ALWAYS_DEDUP_BYTES};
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
                || (len >= REPLY_BURST_DEDUP_MIN_BYTES && !contiguous_with_prev);
            let offset = {
                let arena = self
                    .upload
                    .as_mut()
                    .expect("non-empty reply burst pack requires allocated RoundUploadArena");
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
                                let sig = reply_burst_dedup_sig(bytes);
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
                                let sig =
                                    crate::serve::dp_ep_wave::local_rungs::prefix_uniform_dedup_sig(
                                        head, pad_byte, len,
                                    );
                                if let Some(&existing_off) = self.dedup_by_sig.get(&sig) {
                                    let existing =
                                        &arena.staged_bytes()[existing_off..existing_off + len];
                                    if existing[..n] == head[..n]
                                        && super::wave_upload::simd_diff::is_all_byte(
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

/// [`WaveAhead`] over the token its copies hand back, so the enqueue order
/// can be driven by a recording [`AheadOps`] off the device.
pub(crate) struct AheadSet<A> {
    /// Shared pinned read-ahead slab holding all four wave spans (`table`,
    /// `pending`, `confidence`, `survival`) at disjoint 64-byte aligned
    /// offsets so [`Self::enqueue_spans`] coalesces up to 7 DtoH copies into
    /// at most two `cuMemcpyBatchAsync_v2` submissions (Pass 0 first halves,
    /// Pass 1 `Witness::Agree` second halves).
    slab: Option<Pinned>,
    table: Option<A>,
    pending: Option<A>,
    confidence: Option<A>,
    survival: Option<A>,
    /// Dedicated stream-ordered 64-byte `CompletionHeader` read-ahead slot for
    /// state-transfer rungs (`init`, `restore`, `snapshot`, `resume`, and
    /// `reply_snapshot`), isolated from speculative wave slots so neither path
    /// can observe or clobber the other's DMA lifetime.
    transfer_header: AheadSlot<A>,
    transfer_header_in_flight: bool,
    /// Lazily allocated pinned upload + per-lane header-readback arena for
    /// multi-lane reply-snapshot bursts (`publish_lane_replies_batch`).
    reply_burst: ReplySnapshotBurstArena,
    /// Reusable flat feedback buffers avoiding per-round nested `Vec<Vec<f32>>`
    /// allocation storms across 16–64 slots in `decode_spec_group`.
    confidence_buf: crate::session::FeedbackMatrix,
    survival_buf: crate::session::FeedbackMatrix,
    /// Reusable completion-table and pending-word readback buffers for
    /// `decode_spec_group` (`stage_spec_wave`).
    table_buf: Vec<u8>,
    pending_buf: Vec<i64>,
    /// Copies are on the stream and no completed wait has passed them. Until
    /// one does, their arenas may still be DMA targets: nothing is enqueued
    /// into them again and nothing is read from them.
    in_flight: bool,
    /// The most recent [`Self::enqueue_spans`] call completed
    /// `AheadRoute::Behind` (`event_record` on serving + `stream_wait_event` on
    /// readback + at least one copy queued on readback). Cleared on every
    /// `enqueue_spans` entry, `passed`, and `leak_if_inflight`, so a stale
    /// `in_flight` from an earlier failed round can never fool `wait_behind`
    /// into skipping the serving-stream sync for a new launch.
    ordered_behind: bool,
    /// The launch's completion as the readback stream sees it: recorded on
    /// the serving stream after the launch, waited by the readback stream
    /// before [`AheadRoute::Behind`]'s copies. Created once, reused; the
    /// context frees it.
    launched: Option<u64>,
    #[cfg(test)]
    pub(in crate::serve) leak_witness: Option<std::rc::Rc<()>>,
}

impl<A> Default for AheadSet<A> {
    fn default() -> Self {
        AheadSet {
            slab: None,
            table: None,
            pending: None,
            confidence: None,
            survival: None,
            transfer_header: AheadSlot::default(),
            transfer_header_in_flight: false,
            reply_burst: ReplySnapshotBurstArena::default(),
            confidence_buf: Default::default(),
            survival_buf: Default::default(),
            table_buf: Vec::new(),
            pending_buf: Vec::new(),
            in_flight: false,
            ordered_behind: false,
            launched: None,
            #[cfg(test)]
            leak_witness: None,
        }
    }
}

impl<A> AheadSet<A> {
    #[inline]
    pub(crate) fn reply_burst_unsynced(&self) -> bool {
        self.reply_burst.is_unsynced()
    }

    #[inline]
    pub(crate) fn reply_burst(&self) -> &ReplySnapshotBurstArena {
        &self.reply_burst
    }

    #[inline]
    pub(crate) fn reply_burst_mut(&mut self) -> &mut ReplySnapshotBurstArena {
        &mut self.reply_burst
    }
}

struct AheadSlot<A> {
    arena: Option<Pinned>,
    ahead: Option<A>,
}

impl<A> Default for AheadSlot<A> {
    fn default() -> Self {
        AheadSlot {
            arena: None,
            ahead: None,
        }
    }
}

impl<A> AheadSlot<A> {
    fn take(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        let ahead = self.ahead.take()?;
        self.arena.as_ref()?;
        Some((ahead, &mut self.arena))
    }
}

impl<A> Drop for AheadSet<A> {
    fn drop(&mut self) {
        self.leak_if_inflight();
        self.leak_transfer_header_if_inflight();
    }
}

/// Which of the wave's reads [`WaveAhead::enqueue`] copies.
pub(crate) struct AheadReads {
    /// The launch's completion frame (`Report::frame`).
    pub(crate) frame: usize,
    pub(crate) rows: crate::session::CompletionRows,
    /// The round reads `proposal_confidence`.
    pub(crate) confidence: bool,
    /// The round reads `completion_speculative_survival`.
    pub(crate) survival: bool,
    /// Request-row prefix of `proposal_confidence` this round reads.
    pub(crate) confidence_rows: usize,
    /// Request-row prefix of `completion_speculative_survival` this round reads.
    pub(crate) survival_rows: usize,
}

/// One read-ahead copy's site, device source and length.
pub(crate) type AheadSpan = (Site, u64, usize);

/// The spans one enqueue copies, one per [`AheadSet`] slot; `None` is read
/// after the wait, where its reader reports why. A span inside a mapped-host
/// allocation is always `None` ([`AheadSpans::device_only`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AheadSpans {
    pub(crate) table: Option<AheadSpan>,
    /// Full single-frame table byte capacity (`RecordLayout::frame_bytes()`),
    /// used to size `table.arena` once on first enqueue so C1 -> C64/C512 ramps
    /// avoid mid-serve `cuMemHostAlloc` global CUDA sync stalls.
    pub(crate) table_min_bytes: usize,
    pub(crate) pending: Option<AheadSpan>,
    /// Full package page capacity, independent of the live slot window.
    pub(crate) pending_min_bytes: usize,
    pub(crate) confidence: Option<AheadSpan>,
    pub(crate) survival: Option<AheadSpan>,
}

impl AheadSpans {
    /// The wave's spans in `s`: the staged frame of the completion table at
    /// `table`, the pending page when `pending`, and the feedback frames
    /// `reads` names, less any in mapped host memory (all cached in
    /// `s.staging` at boot so steady-state rounds perform zero hash lookups
    /// and zero allocation-table scans).
    fn of(s: &crate::Session, reads: &AheadReads, table: Site, pending: bool) -> Self {
        let mut spans = AheadSpans::default();
        if let Ok((layout, src, mapped)) = crate::session::completion_table_span_and_mapped(s) {
            if !mapped {
                if let Some(range) = reads.rows.range(layout, reads.frame) {
                    spans.table = Some((table, src + range.start as u64, range.len()));
                    spans.table_min_bytes = layout.frame_bytes();
                }
            }
        }
        if pending {
            if let Some((src, len, mapped)) = crate::session::pending_page_span_and_mapped(s) {
                if !mapped {
                    let range = reads.rows.pending_range(len);
                    spans.pending =
                        Some((Site::PendingWords, src + range.start as u64, range.len()));
                    spans.pending_min_bytes = len;
                }
            }
        }
        if reads.confidence {
            if let Ok(Some((_, src, len, mapped))) =
                crate::session::feedback_frame_span_and_mapped_rows(
                    s,
                    "proposal_confidence",
                    reads.frame,
                    reads.confidence_rows,
                )
            {
                if !mapped {
                    spans.confidence = Some((Site::FeedbackFrame, src, len));
                }
            }
        }
        if reads.survival {
            if let Ok(Some((_, src, len, mapped))) =
                crate::session::feedback_frame_span_and_mapped_rows(
                    s,
                    "completion_speculative_survival",
                    reads.frame,
                    reads.survival_rows,
                )
            {
                if !mapped {
                    spans.survival = Some((Site::FeedbackFrame, src, len));
                }
            }
        }
        spans
    }

    /// These spans less every one `mapped` reports inside a mapped-host
    /// allocation: a `cuMemcpyDtoHAsync` from registered host memory is a
    /// host-to-host copy the driver runs on the enqueuing thread once the
    /// stream drains, so it would block the enqueue until the graph ends. Its
    /// reader reads the host VA after the wait instead.
    #[cfg(test)]
    pub(crate) fn device_only(self, mapped: impl Fn(u64, usize) -> bool) -> Self {
        let device = |span: Option<AheadSpan>| span.filter(|&(_, src, len)| !mapped(src, len));
        let table = device(self.table);
        let pending = device(self.pending);
        AheadSpans {
            table,
            table_min_bytes: if table.is_some() {
                self.table_min_bytes
            } else {
                0
            },
            pending,
            pending_min_bytes: if pending.is_some() {
                self.pending_min_bytes
            } else {
                0
            },
            confidence: device(self.confidence),
            survival: device(self.survival),
        }
    }
}

/// The stream a wave's read-ahead copies are enqueued on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AheadRoute {
    /// On this stream, in order behind the work already on it: the launch's
    /// own stream, or a side stream the caller has ordered behind it.
    On(u64),
    /// On `readback`, behind [`AheadSet`]'s event recorded on `serving` after
    /// the launch, so the copies' submission does not queue behind the graph
    /// on the serving stream.
    Behind { serving: u64, readback: u64 },
}

/// The device operations a read-ahead enqueue takes, in the order it takes
/// them; [`LiveAheadOps`] on a session, a recording fake in the tests.
pub(crate) trait AheadOps {
    /// What one enqueued read hands back for its reader to judge.
    type Token;
    fn event_create(&mut self) -> Result<u64>;
    fn event_record(&mut self, event: u64, stream: u64) -> Result<()>;
    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()>;
    /// [`crate::session::readback::Device::enqueue_ahead`]: `site`'s witness
    /// copies of `len` bytes from `src` into `arena`, on `stream`.
    fn enqueue_ahead(
        &mut self,
        site: Site,
        stream: u64,
        arena: &mut Option<Pinned>,
        src: u64,
        len: usize,
    ) -> Result<Option<Self::Token>>;

    /// [`crate::session::readback::Device::enqueue_ahead_batch`]: coalesce up
    /// to `N` wave read-ahead spans into one shared pinned `slab` in at most
    /// two batched D2H submissions (Pass 0 first halves, Pass 1
    /// `Witness::Agree` second halves).
    fn enqueue_ahead_batch<const N: usize>(
        &mut self,
        stream: u64,
        slab: &mut Option<Pinned>,
        specs: &[Option<crate::session::readback::AheadBatchSpec>; N],
    ) -> Result<[Option<Self::Token>; N]>;
}

/// [`AheadOps`] on a session's device.
struct LiveAheadOps<'a>(&'a crate::Session);

impl AheadOps for LiveAheadOps<'_> {
    type Token = Ahead;

    fn event_create(&mut self) -> Result<u64> {
        self.0.cuda.event_create_disable_timing()
    }

    fn event_record(&mut self, event: u64, stream: u64) -> Result<()> {
        self.0.cuda.event_record(event, stream)
    }

    fn stream_wait_event(&mut self, stream: u64, event: u64) -> Result<()> {
        self.0.cuda.stream_wait_event(stream, event)
    }

    fn enqueue_ahead(
        &mut self,
        site: Site,
        stream: u64,
        arena: &mut Option<Pinned>,
        src: u64,
        len: usize,
    ) -> Result<Option<Ahead>> {
        self.0
            .readback()
            .enqueue_ahead(site, stream, arena, src, len)
    }

    fn enqueue_ahead_batch<const N: usize>(
        &mut self,
        stream: u64,
        slab: &mut Option<Pinned>,
        specs: &[Option<crate::session::readback::AheadBatchSpec>; N],
    ) -> Result<[Option<Ahead>; N]> {
        self.0.readback().enqueue_ahead_batch(stream, slab, specs)
    }
}

impl WaveAhead {
    /// Enqueue the wave's reads on `stream`, behind the launch just made on
    /// it. Every earlier read-ahead is dropped first, so a read only ever
    /// judges this launch's copies.
    pub(crate) fn enqueue(
        &mut self,
        s: &crate::Session,
        stream: u64,
        reads: AheadReads,
    ) -> Result<()> {
        let spans = AheadSpans::of(s, &reads, Site::CompletionTable, true);
        self.enqueue_spans(&mut LiveAheadOps(s), AheadRoute::On(stream), spans)
    }

    /// [`Self::enqueue`]'s reads on `readback`, ordered behind the launch on
    /// `serving` by this set's event rather than by the serving stream itself.
    /// The host waits `serving` and then `readback`
    /// ([`Self::readback_wait`]) before [`Self::passed`]. A feedback frame in
    /// mapped host memory is not copied ahead ([`AheadSpans::device_only`]):
    /// its copy would run on this thread after the graph, not on `readback`.
    pub(crate) fn enqueue_behind(
        &mut self,
        s: &crate::Session,
        serving: u64,
        readback: u64,
        reads: AheadReads,
    ) -> Result<()> {
        let spans = AheadSpans::of(s, &reads, Site::CompletionTable, true);
        let route = AheadRoute::Behind { serving, readback };
        self.enqueue_spans(&mut LiveAheadOps(s), route, spans)
    }

    /// Enqueue a pipelined C1 round's completion frame and feedback sidecars on
    /// the readback stream, ordered behind `copied_event` (the 8-byte pending
    /// word copy) so the successor on the serving stream incurs zero added wait
    /// while all readbacks land in one single `stream_sync(readback_stream)`.
    pub(crate) fn enqueue_side(
        &mut self,
        s: &crate::Session,
        stream: u64,
        reads: AheadReads,
    ) -> Result<()> {
        let spans = AheadSpans::of(s, &reads, Site::CompletionTableAsync, false);
        self.enqueue_spans(&mut LiveAheadOps(s), AheadRoute::On(stream), spans)
    }

    /// Enqueue only the `proposal_confidence` DMA on `readback`, ordered behind
    /// phase 1 (`packed-proposal`) on `serving` via an event so the submission
    /// does not serialize behind the running graph on `serving` (#1080).
    ///
    /// A mapped-host `proposal_confidence` frame (`mmap` + `cuMemHostRegister`)
    /// is skipped (leaving `in_flight = false`), so `wait_behind` falls straight
    /// through to syncing `serving` with zero extra event overhead and the
    /// post-sync reader reads directly from the host VA.
    #[allow(dead_code)]
    pub(crate) fn enqueue_confidence_only_behind(
        &mut self,
        s: &crate::Session,
        serving: u64,
        readback: u64,
        frame: usize,
    ) -> Result<()> {
        self.enqueue_confidence_only_behind_rows(s, serving, readback, frame, usize::MAX)
    }

    pub(crate) fn enqueue_confidence_only_behind_rows(
        &mut self,
        s: &crate::Session,
        serving: u64,
        readback: u64,
        frame: usize,
        rows: usize,
    ) -> Result<()> {
        let mut spans = AheadSpans::default();
        if let Ok(Some((_, src, len, mapped))) = crate::session::feedback_frame_span_and_mapped_rows(
            s,
            "proposal_confidence",
            frame,
            rows,
        ) {
            if !mapped {
                spans.confidence = Some((Site::FeedbackFrame, src, len));
            }
        }
        let route = AheadRoute::Behind { serving, readback };
        self.enqueue_spans(&mut LiveAheadOps(s), route, spans)
    }

    /// Enqueue only `completion_speculative_survival` behind a verify launch
    /// (used by Rank 0 in Narrow dual-mode when sibling ranks own every active
    /// cohort lane so Rank 0 skips completion/pending DMAs without falling back
    /// to an un-overlapped synchronous survival copy).
    #[allow(dead_code)]
    pub(crate) fn enqueue_survival_only_behind(
        &mut self,
        s: &crate::Session,
        serving: u64,
        readback: u64,
        frame: usize,
    ) -> Result<()> {
        self.enqueue_survival_only_behind_rows(s, serving, readback, frame, usize::MAX)
    }

    pub(crate) fn enqueue_survival_only_behind_rows(
        &mut self,
        s: &crate::Session,
        serving: u64,
        readback: u64,
        frame: usize,
        rows: usize,
    ) -> Result<()> {
        let span = match crate::session::feedback_frame_span_and_mapped_rows(
            s,
            "completion_speculative_survival",
            frame,
            rows,
        ) {
            Ok(Some((_, src, len, false))) => Some((Site::FeedbackFrame, src, len)),
            _ => None,
        };
        self.enqueue_survival_only_behind_with(&mut LiveAheadOps(s), serving, readback, span)
    }

    /// Enqueue a stream-ordered `CompletionHeader` read-ahead for one
    /// state-transfer rung (`init`, `restore`, `snapshot`, `resume`, or
    /// `reply_snapshot`) on `stream` before the rung's single stream sync.
    ///
    /// Skips mapped-host completion tables (avoiding a blocking host-to-host
    /// async copy) and never overwrites an unproven in-flight arena.
    pub(crate) fn enqueue_transfer_header(
        &mut self,
        s: &crate::Session,
        stream: u64,
        frame: usize,
        slot: i64,
    ) -> Result<()> {
        let span = match crate::session::record_header_span_and_mapped(s, frame, slot) {
            Ok((src, len, false)) if len > 0 => Some((Site::CompletionHeader, src, len)),
            _ => None,
        };
        self.enqueue_transfer_header_with(&mut LiveAheadOps(s), stream, span)
    }

    /// Read `proposal_confidence` into `WaveAhead`'s reusable flat matrix
    /// (zero steady-state per-slot allocations). Returns `Ok(true)` when a
    /// buffer is declared and populated, `Ok(false)` when absent.
    #[allow(dead_code)]
    pub(crate) fn read_confidence_into_buf(
        &mut self,
        s: &crate::Session,
        frame: usize,
        drafts: usize,
    ) -> Result<bool> {
        self.read_confidence_into_buf_rows(s, frame, drafts, usize::MAX)
    }

    /// [`Self::read_confidence_into_buf`] reading only the first `rows` request
    /// rows of the frame (at most the graph's proposal batch).
    pub(crate) fn read_confidence_into_buf_rows(
        &mut self,
        s: &crate::Session,
        frame: usize,
        drafts: usize,
        rows: usize,
    ) -> Result<bool> {
        self.read_confidence_on_into_buf_rows(s, None, frame, drafts, rows)
    }

    /// [`Self::read_confidence_into_buf`] whose fallback/recopy path uses
    /// `side` (`Some(readback_stream)` for a pipelined C1 round).
    #[allow(dead_code)]
    pub(crate) fn read_confidence_on_into_buf(
        &mut self,
        s: &crate::Session,
        side: Option<u64>,
        frame: usize,
        drafts: usize,
    ) -> Result<bool> {
        self.read_confidence_on_into_buf_rows(s, side, frame, drafts, usize::MAX)
    }

    pub(crate) fn read_confidence_on_into_buf_rows(
        &mut self,
        s: &crate::Session,
        side: Option<u64>,
        frame: usize,
        drafts: usize,
        rows: usize,
    ) -> Result<bool> {
        let source = crate::session::FeedbackSource::SideAhead {
            side,
            ahead: take_wave_slot(self.in_flight, &mut self.confidence, &mut self.slab),
        };
        crate::session::read_proposal_confidence_into_rows(
            s,
            frame,
            drafts,
            source,
            rows,
            &mut self.confidence_buf,
        )
    }

    /// Read `completion_speculative_survival` into `WaveAhead`'s reusable flat
    /// matrix. Returns `Ok(true)` when declared and populated.
    #[allow(dead_code)]
    pub(crate) fn read_survival_into_buf(
        &mut self,
        s: &crate::Session,
        frame: usize,
    ) -> Result<bool> {
        self.read_survival_into_buf_rows(s, frame, usize::MAX)
    }

    pub(crate) fn read_survival_into_buf_rows(
        &mut self,
        s: &crate::Session,
        frame: usize,
        rows: usize,
    ) -> Result<bool> {
        self.read_survival_on_into_buf_rows(s, None, frame, rows)
    }

    /// [`Self::read_survival_into_buf`] whose fallback/recopy path uses `side`.
    #[allow(dead_code)]
    pub(crate) fn read_survival_on_into_buf(
        &mut self,
        s: &crate::Session,
        side: Option<u64>,
        frame: usize,
    ) -> Result<bool> {
        self.read_survival_on_into_buf_rows(s, side, frame, usize::MAX)
    }

    pub(crate) fn read_survival_on_into_buf_rows(
        &mut self,
        s: &crate::Session,
        side: Option<u64>,
        frame: usize,
        rows: usize,
    ) -> Result<bool> {
        let source = crate::session::FeedbackSource::SideAhead {
            side,
            ahead: take_wave_slot(self.in_flight, &mut self.survival, &mut self.slab),
        };
        crate::session::read_speculative_survival_into_rows(
            s,
            frame,
            source,
            rows,
            &mut self.survival_buf,
        )
    }
}

fn take_wave_slot<'a, A>(
    in_flight: bool,
    slot: &mut Option<A>,
    slab: &'a mut Option<Pinned>,
) -> Option<(A, &'a mut Option<Pinned>)> {
    if in_flight {
        return None;
    }
    let ahead = slot.take()?;
    slab.as_ref()?;
    Some((ahead, slab))
}

impl<A> AheadSet<A> {
    /// Enqueue `spans` by `route`. Every earlier read-ahead is dropped first,
    /// so a read only ever judges this launch's copies; nothing is enqueued
    /// while an earlier copy is unproven.
    pub(crate) fn enqueue_spans<O: AheadOps<Token = A>>(
        &mut self,
        ops: &mut O,
        route: AheadRoute,
        spans: AheadSpans,
    ) -> Result<()> {
        let AheadSet {
            slab,
            table,
            pending,
            confidence,
            survival,
            in_flight,
            ordered_behind,
            launched,
            ..
        } = self;
        *ordered_behind = false;
        *table = None;
        *pending = None;
        *confidence = None;
        *survival = None;
        let specs = [
            spans
                .table
                .map(|(site, src, len)| (site, src, len, spans.table_min_bytes)),
            spans
                .pending
                .map(|(site, src, len)| (site, src, len, spans.pending_min_bytes)),
            spans.confidence.map(|(site, src, len)| (site, src, len, 0)),
            spans.survival.map(|(site, src, len)| (site, src, len, 0)),
        ];
        if *in_flight || specs.iter().all(Option::is_none) {
            return Ok(());
        }
        let (stream, is_behind) = match route {
            AheadRoute::On(stream) => (stream, false),
            AheadRoute::Behind { serving, readback } => {
                let event = match *launched {
                    Some(event) => event,
                    None => *launched.insert(ops.event_create()?),
                };
                ops.event_record(event, serving)?;
                ops.stream_wait_event(readback, event)?;
                (readback, true)
            }
        };
        // Mark in_flight before batch submission so any mid-call error leaks
        // the unproven slab under `#563` instead of freeing or reusing it.
        *in_flight = true;
        let [t, p, c, s] = ops.enqueue_ahead_batch(stream, slab, &specs)?;
        *table = t;
        *pending = p;
        *confidence = c;
        *survival = s;
        *in_flight =
            table.is_some() || pending.is_some() || confidence.is_some() || survival.is_some();
        *ordered_behind = is_behind && *in_flight;
        Ok(())
    }

    /// Whether any read-ahead DMA copies are currently queued on a stream
    /// without a completed wait proving them landed.
    pub(crate) fn is_in_flight(&self) -> bool {
        self.in_flight
    }

    /// The wait an [`AheadRoute::Behind`] wave takes after its serving-stream
    /// wait returned `serving`: `readback` (the readback stream's wait) when
    /// that passed and copies are in flight, else `serving` itself. Its result
    /// is what [`Self::passed`] is given.
    pub(crate) fn readback_wait(
        &self,
        serving: Result<()>,
        readback: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        match serving {
            Ok(()) if self.in_flight => readback(),
            serving => serving,
        }
    }

    /// Wait for an [`AheadRoute::Behind`] wave's completion and readbacks.
    ///
    /// When `single_stream` is true and this launch's copies are `in_flight`
    /// and `ordered_behind` on the readback stream — which just executed
    /// `cuStreamWaitEvent(readback, launched)` after the graph and its
    /// post-launch events on the serving stream — synchronizing only `readback`
    /// proves both the serving-stream work and all read-ahead D2H copies in one
    /// `cuStreamSynchronize` and one watchdog arm/disarm instead of two.
    /// Otherwise falls back to synchronizing the serving stream first and then
    /// `readback` via [`Self::readback_wait`].
    pub(crate) fn wait_behind(
        &self,
        single_stream: bool,
        wait_serving: impl FnOnce() -> Result<()>,
        wait_readback: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if single_stream && self.in_flight && self.ordered_behind {
            return wait_readback();
        }
        let serving = wait_serving();
        self.readback_wait(serving, wait_readback)
    }

    /// The wait on the stream returned; `ok` when it succeeded, so every
    /// enqueued copy has landed or never will. A failed wait leaves them in
    /// flight, and the read-ahead stays off.
    pub(crate) fn passed(&mut self, ok: bool) {
        self.in_flight &= !ok;
        self.ordered_behind = false;
    }

    /// Leak any pinned read-ahead arenas when a stop or failed stream wait
    /// leaves DMA copies unproven, so `cuMemFreeHost` never frees active DMA
    /// targets (#563).
    pub(crate) fn leak_if_inflight(&mut self) {
        self.ordered_behind = false;
        if !self.in_flight {
            return;
        }
        self.table = None;
        self.pending = None;
        self.confidence = None;
        self.survival = None;
        if let Some(slab) = self.slab.take() {
            std::mem::forget(slab);
        }
        self.in_flight = false;
    }

    /// The completion table's enqueued copy, taken once; `None` while a copy
    /// may still be in flight.
    pub(crate) fn table(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        take_wave_slot(self.in_flight, &mut self.table, &mut self.slab)
    }

    /// The pending page's enqueued copies, taken once.
    pub(crate) fn pending(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        take_wave_slot(self.in_flight, &mut self.pending, &mut self.slab)
    }

    /// The `proposal_confidence` frame's enqueued copies, taken once.
    pub(crate) fn confidence_ahead(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        take_wave_slot(self.in_flight, &mut self.confidence, &mut self.slab)
    }

    /// Enqueue only the speculative-survival feedback span on `readback`
    /// ordered behind `serving` (no table, pending, or confidence DMAs).
    pub(crate) fn enqueue_survival_only_behind_with<O: AheadOps<Token = A>>(
        &mut self,
        ops: &mut O,
        serving: u64,
        readback: u64,
        survival: Option<AheadSpan>,
    ) -> Result<()> {
        let spans = AheadSpans {
            survival,
            ..AheadSpans::default()
        };
        let route = AheadRoute::Behind { serving, readback };
        self.enqueue_spans(ops, route, spans)
    }

    /// Enqueue a single state-transfer header span on `stream`. Drops any stale
    /// already-synced token first; refuses to touch the arena while a prior
    /// transfer-header copy is still unproven.
    pub(crate) fn enqueue_transfer_header_with<O: AheadOps<Token = A>>(
        &mut self,
        ops: &mut O,
        stream: u64,
        span: Option<AheadSpan>,
    ) -> Result<()> {
        if self.transfer_header_in_flight {
            return Ok(());
        }
        self.transfer_header.ahead = None;
        let Some((site, src, len)) = span else {
            return Ok(());
        };
        self.transfer_header.ahead =
            ops.enqueue_ahead(site, stream, &mut self.transfer_header.arena, src, len)?;
        self.transfer_header_in_flight = self.transfer_header.ahead.is_some();
        Ok(())
    }

    /// Record whether the stream sync that covers `transfer_header` succeeded.
    /// On failure, immediately leak the pinned arena so DMA never targets freed
    /// memory (#563).
    pub(crate) fn transfer_header_passed(&mut self, ok: bool) {
        if ok {
            self.transfer_header_in_flight = false;
        } else {
            self.leak_transfer_header_if_inflight();
        }
    }

    /// Leak an unproven in-flight state-transfer header arena (#563).
    pub(crate) fn leak_transfer_header_if_inflight(&mut self) {
        if !self.transfer_header_in_flight {
            return;
        }
        self.transfer_header.ahead = None;
        if let Some(arena) = self.transfer_header.arena.take() {
            std::mem::forget(arena);
        }
        self.transfer_header_in_flight = false;
    }

    /// Take the synced state-transfer header read-ahead token once; returns
    /// `None` while the copy is still in flight or absent.
    pub(crate) fn take_transfer_header(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        (!self.transfer_header_in_flight)
            .then(|| self.transfer_header.take())
            .flatten()
    }

    /// The `completion_speculative_survival` frame's enqueued copies, taken once.
    pub(crate) fn survival_ahead(&mut self) -> Option<(A, &mut Option<Pinned>)> {
        take_wave_slot(self.in_flight, &mut self.survival, &mut self.slab)
    }

    pub(crate) fn take_confidence_matrix(&mut self) -> crate::session::FeedbackMatrix {
        std::mem::take(&mut self.confidence_buf)
    }

    pub(crate) fn confidence_buf_ref(&self) -> &crate::session::FeedbackMatrix {
        &self.confidence_buf
    }

    #[cfg(test)]
    pub(crate) fn set_test_confidence_row(&mut self, row: &[f32]) {
        self.confidence_buf.set_single_row(row);
    }

    pub(crate) fn take_survival_matrix(&mut self) -> crate::session::FeedbackMatrix {
        std::mem::take(&mut self.survival_buf)
    }

    pub(crate) fn restore_matrices(
        &mut self,
        confidence: Option<crate::session::FeedbackMatrix>,
        survival: Option<crate::session::FeedbackMatrix>,
    ) {
        if let Some(buf) = confidence {
            self.confidence_buf = buf;
        }
        if let Some(buf) = survival {
            self.survival_buf = buf;
        }
    }

    pub(crate) fn take_read_bufs(&mut self) -> (Vec<u8>, Vec<i64>) {
        (
            std::mem::take(&mut self.table_buf),
            std::mem::take(&mut self.pending_buf),
        )
    }

    pub(crate) fn restore_read_bufs(&mut self, table: Vec<u8>, pending: Vec<i64>) {
        self.table_buf = table;
        self.pending_buf = pending;
    }
}

impl crate::serve::Serving {
    /// Read the pending words in the same physical-slot order the round uses
    /// to witness and commit its records. The caller validated these slots
    /// before launching; no readback (including a recopy) needs to gather
    /// them again from the live lanes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_staged_spec_wave(
        &mut self,
        frame: usize,
        rows: crate::session::CompletionRows,
        plan: &crate::mtp_serve::RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        slots: &[usize],
        table: &mut Vec<u8>,
        pending: &mut Vec<i64>,
    ) -> Result<(RecordLayout, usize)> {
        let copy = |table: &mut Vec<u8>, pending: &mut Vec<i64>| {
            let ahead = self.wave_ahead.table();
            let (layout, _) =
                crate::session::read_completion_frame_into(&self.s, frame, rows, ahead, table)?;
            let ahead = self.wave_ahead.pending();
            crate::session::read_pending_words_into(
                &self.s,
                &mut self.pending_page,
                rows,
                slots,
                ahead,
                pending,
            )?;
            Ok((layout, frame))
        };
        let read = read_spec_wave_into(frame, plan, lanes, slots, table, pending, copy)?;
        // Landed words are already commit-ready. Avoid rewriting the pending
        // page's gathered words unless a sentinel survived the last copy.
        if pending.contains(&crate::session::PENDING_UNLANDED) {
            for word in pending {
                *word = crate::session::landed_or_unsampled(*word);
            }
        }
        Ok(read)
    }

    /// Whether this rank consumes speculative feedback (`proposal_confidence`
    /// and `completion_speculative_survival`) for planning or diagnostics.
    ///
    /// - In a multi-rank TP masked-decode world (`current_plan.masked_decode`),
    ///   only rank 0 (the leader) plans `wide_round`, `legacy_round`, and
    ///   `spec_round`; followers execute the carried world plan verbatim and
    ///   fail closed if no exact plan was broadcast (`serve/launch.rs`).
    /// - In a DP-EP world (`is_dp_ep_world()`), every owner constructs an
    ///   explicit rank-local `RoundPlan` (`build_dp_ep_spec_plan`) and passes
    ///   `exact = Some(plan)` into `decode_spec_group`; neither the DP-EP
    ///   demand vote nor the rank-local plan reads `proposal_confidence` or
    ///   `completion_speculative_survival`.
    ///
    /// Skipping the two `Witness::Agree` feedback D2H transfers (2 copies each)
    /// and their per-lane EWMA updates on quiet masked TP followers (12 D2H
    /// DMAs/round) and quiet DP-EP ranks (16 D2H DMAs/round across DP4-EP4)
    /// eliminates unused D2H traffic and PCIe relaxed-ordering recopy tail risk
    /// with zero effect on any planned decision, staged byte, response token,
    /// or trace output.
    pub(crate) fn needs_spec_feedback(&self) -> bool {
        if self.trace_batch
            || self.trace_tokens
            || self.round_trace.is_some()
            || crate::planner_ledger::enabled()
        {
            return true;
        }
        if self.is_dp_ep_world() {
            return false;
        }
        if self.is_leader() || !self.world {
            return true;
        }
        !self
            .current_plan
            .as_ref()
            .is_some_and(|plan| plan.masked_decode)
    }

    /// The reads `decode_spec_group` takes for this plan: the completion
    /// table, the pending page, and the sidecars (confidence for a
    /// device-prefix round with confidence on, survival for a width above
    /// one). `want_feedback` false omits both sidecars, so quiet masked TP
    /// followers skip the `proposal_confidence` and
    /// `completion_speculative_survival` D2H copies they never consume.
    #[allow(dead_code)]
    fn wave_reads(
        &self,
        plan: &crate::mtp_serve::RoundPlan,
        frame: usize,
        rows: crate::session::CompletionRows,
        want_feedback: bool,
    ) -> AheadReads {
        self.wave_reads_bounded(plan, frame, rows, want_feedback, usize::MAX, usize::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    fn wave_reads_bounded(
        &self,
        plan: &crate::mtp_serve::RoundPlan,
        frame: usize,
        rows: crate::session::CompletionRows,
        want_feedback: bool,
        confidence_rows: usize,
        survival_rows: usize,
    ) -> AheadReads {
        AheadReads {
            frame,
            rows,
            confidence: want_feedback && plan.named.device_prefix && self.mtp_confidence,
            survival: want_feedback && plan.named.graph.width > 1,
            confidence_rows,
            survival_rows,
        }
    }

    /// Put this wave's readbacks, sidecars included, on the serving stream
    /// behind the launch just made.
    pub(crate) fn enqueue_wave_reads(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        frame: usize,
    ) -> Result<()> {
        // The non-continuous runner commits the record at physical slot zero
        // and reads row zero of both feedback sidecars.
        let reads = self.wave_reads_bounded(
            plan,
            frame,
            crate::session::CompletionRows::one(0),
            true,
            1,
            1,
        );
        self.wave_ahead.enqueue(&self.s, self.stream, reads)
    }

    /// Put this wave's readbacks on the readback stream, behind an event
    /// recorded on the serving stream after the launch just made. The caller
    /// waits the serving stream, then the readback stream
    /// ([`WaveAhead::readback_wait`]).
    #[allow(dead_code)]
    pub(crate) fn enqueue_wave_reads_behind(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        frame: usize,
        rows: crate::session::CompletionRows,
        want_feedback: bool,
    ) -> Result<()> {
        self.enqueue_wave_reads_behind_bounded(
            plan,
            frame,
            rows,
            want_feedback,
            usize::MAX,
            usize::MAX,
        )
    }

    /// [`Self::enqueue_wave_reads_behind`] with explicit feedback row prefixes
    /// so the sidecar D2H spans match the compact rows the reader decodes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_wave_reads_behind_bounded(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        frame: usize,
        rows: crate::session::CompletionRows,
        want_feedback: bool,
        confidence_rows: usize,
        survival_rows: usize,
    ) -> Result<()> {
        let reads = self.wave_reads_bounded(
            plan,
            frame,
            rows,
            want_feedback,
            confidence_rows,
            survival_rows,
        );
        let (serving, readback) = (self.stream, self.readback_stream);
        self.wave_ahead
            .enqueue_behind(&self.s, serving, readback, reads)
    }

    /// Queue phase-1 `proposal_confidence` readback on the readback stream,
    /// ordered behind `packed-proposal` on the serving stream.
    #[allow(dead_code)]
    pub(crate) fn enqueue_split_confidence_reads(&mut self, frame: usize) -> Result<()> {
        self.enqueue_split_confidence_reads_rows(frame, usize::MAX)
    }

    /// [`Self::enqueue_split_confidence_reads`] with an explicit row prefix.
    pub(crate) fn enqueue_split_confidence_reads_rows(
        &mut self,
        frame: usize,
        rows: usize,
    ) -> Result<()> {
        let (serving, readback) = (self.stream, self.readback_stream);
        self.wave_ahead
            .enqueue_confidence_only_behind_rows(&self.s, serving, readback, frame, rows)
    }

    /// Queue only `completion_speculative_survival` on the readback stream
    /// behind a narrow `packed-verify` launch when Rank 0 owns no cohort lanes.
    #[allow(dead_code)]
    pub(crate) fn enqueue_split_survival_reads(&mut self, frame: usize) -> Result<()> {
        self.enqueue_split_survival_reads_rows(frame, usize::MAX)
    }

    /// [`Self::enqueue_split_survival_reads`] with an explicit row prefix.
    pub(crate) fn enqueue_split_survival_reads_rows(
        &mut self,
        frame: usize,
        rows: usize,
    ) -> Result<()> {
        let (serving, readback) = (self.stream, self.readback_stream);
        self.wave_ahead
            .enqueue_survival_only_behind_rows(&self.s, serving, readback, frame, rows)
    }

    /// Queue phase-2 readbacks (`completion_records`, `pending_words`, and
    /// optional `survival`) on the readback stream behind a split
    /// `packed-verify` launch without touching `proposal_confidence` (which
    /// phase 1 already read).
    pub(crate) fn enqueue_split_verify_reads(
        &mut self,
        frame: usize,
        rows: crate::session::CompletionRows,
        survival: bool,
    ) -> Result<()> {
        self.enqueue_split_verify_reads_with_confidence_bounded(
            frame,
            rows,
            false,
            survival,
            usize::MAX,
            usize::MAX,
        )
    }

    pub(crate) fn enqueue_split_verify_reads_bounded(
        &mut self,
        frame: usize,
        rows: crate::session::CompletionRows,
        survival: bool,
        survival_rows: usize,
    ) -> Result<()> {
        self.enqueue_split_verify_reads_with_confidence_bounded(
            frame,
            rows,
            false,
            survival,
            usize::MAX,
            survival_rows,
        )
    }

    /// Queue phase-2 readbacks (`completion_records`, `pending_words`, and
    /// optional `proposal_confidence` / `survival`) on the readback stream
    /// behind a split `packed-verify` launch.
    ///
    /// Used with `confidence: true` when `packed-proposal` and `packed-verify`
    /// chain back-to-back on `self.stream` without a midpoint sync (`packed-verify`
    /// never overwrites `proposal_confidence`), folding every feedback D2H copy
    /// into one post-verify readback batch.
    #[allow(dead_code)]
    pub(crate) fn enqueue_split_verify_reads_with_confidence(
        &mut self,
        frame: usize,
        rows: crate::session::CompletionRows,
        confidence: bool,
        survival: bool,
    ) -> Result<()> {
        self.enqueue_split_verify_reads_with_confidence_bounded(
            frame,
            rows,
            confidence,
            survival,
            usize::MAX,
            usize::MAX,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_split_verify_reads_with_confidence_bounded(
        &mut self,
        frame: usize,
        rows: crate::session::CompletionRows,
        confidence: bool,
        survival: bool,
        confidence_rows: usize,
        survival_rows: usize,
    ) -> Result<()> {
        let reads = AheadReads {
            frame,
            rows,
            confidence,
            survival,
            confidence_rows,
            survival_rows,
        };
        let (serving, readback) = (self.stream, self.readback_stream);
        self.wave_ahead
            .enqueue_behind(&self.s, serving, readback, reads)
    }
}

#[cfg(test)]
mod feedback_skip_tests {
    use std::sync::Arc;

    #[test]
    fn needs_spec_feedback_skips_only_quiet_masked_followers() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);

        // Single-rank boot always needs feedback.
        serving.world = false;
        serving.rank = 1;
        serving.current_plan = Some(Arc::new(crate::launch_plan::StepPlan {
            masked_decode: true,
            ..crate::launch_plan::StepPlan::default()
        }));
        assert!(serving.needs_spec_feedback());

        // Multi-rank leader (rank 0) always needs feedback.
        serving.world = true;
        serving.rank = 0;
        assert!(serving.needs_spec_feedback());

        // Multi-rank quiet follower under masked_decode skips feedback.
        serving.rank = 2;
        assert!(!serving.needs_spec_feedback());

        // Without masked_decode (or with no installed plan), follower keeps feedback.
        serving.current_plan = Some(Arc::new(crate::launch_plan::StepPlan {
            masked_decode: false,
            ..crate::launch_plan::StepPlan::default()
        }));
        assert!(serving.needs_spec_feedback());
        serving.current_plan = None;
        assert!(serving.needs_spec_feedback());

        // Any diagnostic trace flag re-enables follower feedback.
        serving.current_plan = Some(Arc::new(crate::launch_plan::StepPlan {
            masked_decode: true,
            ..crate::launch_plan::StepPlan::default()
        }));
        assert!(!serving.needs_spec_feedback());
        serving.trace_batch = true;
        assert!(serving.needs_spec_feedback());
        serving.trace_batch = false;
        serving.trace_tokens = true;
        assert!(serving.needs_spec_feedback());
        serving.trace_tokens = false;
        assert!(!serving.needs_spec_feedback());
    }

    #[test]
    fn needs_spec_feedback_skips_quiet_dp_ep_ranks_and_keeps_diagnostics() {
        let mut serving = crate::serve::tests::replay_serving(false, &[], false);
        let dp_ep_world = crate::rank_group::RankWorld::with_gate_timeout(
            vec![0, 1, 2, 3],
            std::time::Duration::from_secs(5),
        )
        .expect("four-rank world");
        dp_ep_world
            .install_parallelism(
                ember_core::ParallelismContract::dp_ep(
                    4,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpCodec::Mxfp8,
                    ember_core::EpExpertLayout::Interleaved,
                    false,
                )
                .expect("DP4-EP4 contract"),
            )
            .expect("install DP4-EP4");
        serving.world = true;
        serving.test_world = Some(dp_ep_world);
        serving.current_plan = None;

        // Every quiet DP-EP rank (including rank 0) skips unused feedback D2H.
        for rank in 0..4 {
            serving.rank = rank;
            assert!(
                !serving.needs_spec_feedback(),
                "quiet DP-EP rank {rank} should skip unused speculative feedback"
            );
        }

        // Diagnostic trace flags still re-enable feedback on DP-EP.
        serving.rank = 0;
        serving.trace_batch = true;
        assert!(serving.needs_spec_feedback());
        serving.trace_batch = false;
        serving.trace_tokens = true;
        assert!(serving.needs_spec_feedback());
        serving.trace_tokens = false;
        assert!(!serving.needs_spec_feedback());
    }

    #[test]
    fn simd_feedback_decoders_preserve_values_and_exact_error_coordinates() {
        // drafts == capacity (full-width fast path)
        let vals: Vec<f32> = (0..(4 * 7)).map(|i| ((i % 10) as f32) / 10.0).collect();
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in &vals {
            raw.extend_from_slice(&v.to_ne_bytes());
        }
        let mut mat = crate::session::FeedbackMatrix::default();
        crate::session::decode_proposal_confidence_into(7, 7, &raw, &mut mat).unwrap();
        for slot in 0..4 {
            assert_eq!(mat.row(slot), Some(&vals[slot * 7..(slot + 1) * 7]));
        }

        // drafts < capacity (prefix slice path)
        crate::session::decode_proposal_confidence_into(7, 3, &raw, &mut mat).unwrap();
        for slot in 0..4 {
            assert_eq!(mat.row(slot), Some(&vals[slot * 7..slot * 7 + 3]));
        }

        // Invalid NaN / >1.0 value reports exact (slot, depth) and clears `mat`.
        for bad in [f32::NAN, f32::INFINITY, -0.01f32, 1.01f32] {
            let mut bad_raw = raw.clone();
            let off = (2 * 7 + 5) * 4;
            bad_raw[off..off + 4].copy_from_slice(&bad.to_ne_bytes());
            let err = crate::session::decode_proposal_confidence_into(7, 7, &bad_raw, &mut mat)
                .unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("slot 2 depth 5"),
                "expected exact coordinates for {bad}, got: {msg}"
            );
            assert!(mat.row(0).is_none());
        }

        // Survival decoder preserves every word including negative sentinels.
        let surv_vals: Vec<f32> = (0..(4 * 7))
            .map(|i| if i % 7 >= 4 { -1.0 } else { 0.75 })
            .collect();
        let mut surv_raw = Vec::with_capacity(surv_vals.len() * 4);
        for &v in &surv_vals {
            surv_raw.extend_from_slice(&v.to_ne_bytes());
        }
        crate::session::decode_speculative_survival_into(7, &surv_raw, &mut mat);
        for slot in 0..4 {
            assert_eq!(mat.row(slot), Some(&surv_vals[slot * 7..(slot + 1) * 7]));
        }
    }

    #[test]
    fn transfer_header_ahead_lifecycle_isolation_and_abandon_safety() {
        use super::{AheadOps, AheadRoute, AheadSet, AheadSpans, Pinned, Result, Site};

        #[derive(Default)]
        struct FakeOps {
            enqueued: Vec<(Site, u64, u64, usize)>,
        }
        impl AheadOps for FakeOps {
            type Token = (Site, u64, usize);
            fn event_create(&mut self) -> Result<u64> {
                Ok(1)
            }
            fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
                Ok(())
            }
            fn stream_wait_event(&mut self, _stream: u64, _event: u64) -> Result<()> {
                Ok(())
            }
            fn enqueue_ahead(
                &mut self,
                site: Site,
                stream: u64,
                arena: &mut Option<Pinned>,
                src: u64,
                len: usize,
            ) -> Result<Option<Self::Token>> {
                if arena.is_none() {
                    *arena = Some(Pinned::new(4096)?);
                }
                self.enqueued.push((site, stream, src, len));
                Ok(Some((site, src, len)))
            }
            fn enqueue_ahead_batch<const N: usize>(
                &mut self,
                stream: u64,
                slab: &mut Option<Pinned>,
                specs: &[Option<crate::session::readback::AheadBatchSpec>; N],
            ) -> Result<[Option<Self::Token>; N]> {
                let mut out = std::array::from_fn(|_| None);
                if specs.iter().any(Option::is_some) && slab.is_none() {
                    *slab = Some(Pinned::new(4096)?);
                }
                for (slot, spec) in out.iter_mut().zip(specs.iter()) {
                    if let Some((site, src, len, _)) = *spec {
                        self.enqueued.push((site, stream, src, len));
                        *slot = Some((site, src, len));
                    }
                }
                Ok(out)
            }
        }

        let mut set: AheadSet<(Site, u64, usize)> = AheadSet::default();
        let mut ops = FakeOps::default();

        // Enqueue a state-transfer header copy on stream 7; stays blocked while
        // in flight and refuses duplicate enqueue over unproven DMA.
        set.enqueue_transfer_header_with(&mut ops, 7, Some((Site::CompletionHeader, 0x8000, 64)))
            .unwrap();
        assert_eq!(ops.enqueued, vec![(Site::CompletionHeader, 7, 0x8000, 64)]);
        assert!(set.take_transfer_header().is_none());
        set.enqueue_transfer_header_with(&mut ops, 7, Some((Site::CompletionHeader, 0x9000, 64)))
            .unwrap();
        assert_eq!(ops.enqueued.len(), 1);

        // Speculative wave slots stay completely isolated from transfer_header.
        let spans = AheadSpans {
            table: Some((Site::CompletionTable, 0x1000, 128)),
            ..AheadSpans::default()
        };
        set.enqueue_spans(&mut ops, AheadRoute::On(9), spans)
            .unwrap();
        assert!(set.is_in_flight());
        set.transfer_header_passed(true);
        assert!(set.is_in_flight());
        let (tok, arena) = set
            .take_transfer_header()
            .expect("synced transfer header is handed out once");
        assert_eq!(tok, (Site::CompletionHeader, 0x8000, 64));
        assert!(arena.is_some());
        assert!(set.take_transfer_header().is_none());

        // Passing wave slots does not disturb transfer_header, and abandoning
        // transfer_header (`passed(false)`) clears the token and leaks/detaches
        // the unproven arena so the next enqueue allocates fresh storage.
        set.passed(true);
        assert!(set.table().is_some());
        set.enqueue_transfer_header_with(&mut ops, 7, Some((Site::CompletionHeader, 0x8040, 64)))
            .unwrap();
        assert!(set.transfer_header_in_flight);
        set.transfer_header_passed(false);
        assert!(!set.transfer_header_in_flight);
        assert!(set.transfer_header.arena.is_none());
        assert!(set.take_transfer_header().is_none());
    }

    #[test]
    fn enqueue_spans_forwards_table_min_bytes_to_prevent_c1_to_c64_reallocs() {
        use super::{AheadOps, AheadRoute, AheadSet, AheadSpans, Pinned, Result, Site};

        #[derive(Default)]
        struct MinBytesRecorder {
            seen: Vec<(Site, usize, usize)>,
        }
        impl AheadOps for MinBytesRecorder {
            type Token = (Site, usize);
            fn event_create(&mut self) -> Result<u64> {
                Ok(1)
            }
            fn event_record(&mut self, _event: u64, _stream: u64) -> Result<()> {
                Ok(())
            }
            fn stream_wait_event(&mut self, _stream: u64, _event: u64) -> Result<()> {
                Ok(())
            }
            fn enqueue_ahead(
                &mut self,
                _site: Site,
                _stream: u64,
                _arena: &mut Option<Pinned>,
                _src: u64,
                _len: usize,
            ) -> Result<Option<Self::Token>> {
                unreachable!("enqueue_ahead_batch should be invoked")
            }
            fn enqueue_ahead_batch<const N: usize>(
                &mut self,
                _stream: u64,
                slab: &mut Option<Pinned>,
                specs: &[Option<crate::session::readback::AheadBatchSpec>; N],
            ) -> Result<[Option<Self::Token>; N]> {
                let (offsets, want) = crate::session::readback::ahead_batch_layout(specs);
                if want > 0 && slab.as_ref().is_none_or(|a| a.len() < want) {
                    *slab = Some(Pinned::new(want)?);
                }
                let mut out = std::array::from_fn(|_| None);
                for i in 0..N {
                    if let (Some((site, _, len, min_bytes)), Some(_)) = (specs[i], offsets[i]) {
                        self.seen.push((site, len, min_bytes));
                        out[i] = Some((site, len));
                    }
                }
                Ok(out)
            }
        }

        let mut set: AheadSet<(Site, usize)> = AheadSet::default();
        let mut ops = MinBytesRecorder::default();
        let full_frame = 512 * 192;
        let spans = AheadSpans {
            table: Some((Site::CompletionTable, 0x1000, 192)),
            table_min_bytes: full_frame,
            pending: Some((Site::PendingWords, 0x2000, 128)),
            pending_min_bytes: 512 * 8,
            confidence: None,
            survival: None,
        };
        set.enqueue_spans(&mut ops, AheadRoute::On(5), spans)
            .unwrap();
        assert_eq!(
            ops.seen,
            vec![
                (Site::CompletionTable, 192, full_frame),
                (Site::PendingWords, 128, 512 * 8),
            ]
        );
        let initial_cap = set.slab.as_ref().unwrap().len();
        assert_eq!(initial_cap, 256 << 10);
        set.passed(true);

        // Ramp to full 512-lane frame: shared slab capacity stays unchanged.
        let wide = AheadSpans {
            table: Some((Site::CompletionTable, 0x1000, full_frame)),
            table_min_bytes: full_frame,
            pending: Some((Site::PendingWords, 0x2000, 512 * 8)),
            pending_min_bytes: 512 * 8,
            ..AheadSpans::default()
        };
        set.enqueue_spans(&mut ops, AheadRoute::On(5), wide)
            .unwrap();
        assert_eq!(set.slab.as_ref().unwrap().len(), initial_cap);
        set.passed(true);
    }

    #[test]
    fn reply_snapshot_burst_arena_coalesces_dedups_and_guards_unsynced_reuse() {
        let mut arena = super::ReplySnapshotBurstArena::default();
        assert!(!arena.is_unsynced());
        assert!(arena.begin_upload(16 * 1024, 3).unwrap());

        let shared = vec![0x3Cu8; 1024];
        let mut colliding = vec![0x3Cu8; 1024];
        colliding[77] = 0xC3;
        let pages0 = [1i32, 2i32];

        // Lane 0: page table + shared 1024 B + 512 B zero-fill + extra override word.
        arena
            .pack_lane_with(
                Some((0x1000, &pages0, 4)),
                &[(0x10000, 0, 1024), (0x20000, 1, 512)],
                |idx| if idx == 0 { Some(&shared) } else { None },
                Some((0x30000, 9u32.to_le_bytes())),
            )
            .unwrap();
        let after_lane0 = arena.upload_bytes().len();
        assert_eq!(after_lane0, 16 + 1024 + 512 + 4);

        // Lane 1: identical shared 1024 B + smaller 256 B zero-fill -> 0 extra pinned bytes!
        arena
            .pack_lane_with(
                None,
                &[(0x40000, 0, 1024), (0x50000, 1, 256)],
                |idx| if idx == 0 { Some(&shared) } else { None },
                None,
            )
            .unwrap();
        assert_eq!(arena.upload_bytes().len(), after_lane0);
        assert_eq!(arena.lane_copies(0)[1].1, arena.lane_copies(1)[0].1);
        assert_eq!(arena.lane_copies(0)[2].1, arena.lane_copies(1)[1].1);

        // Lane 2: colliding signature allocates fresh bytes without clobbering lane 0/1.
        arena
            .pack_lane_with(None, &[(0x60000, 0, 1024)], |_| Some(&colliding), None)
            .unwrap();
        assert_eq!(arena.upload_bytes().len(), after_lane0 + 1024);
        let (_, off2, len2) = arena.lane_copies(2)[0];
        assert_eq!(&arena.upload_bytes()[off2..off2 + len2], &colliding);

        // `#563` unsynced guard refuses reuse until `mark_synced`.
        arena.mark_unsynced();
        assert!(!arena.begin_upload(64, 2).unwrap());
        arena.mark_synced();
        assert!(arena.begin_upload(64, 2).unwrap());
    }

    #[test]
    fn reply_snapshot_burst_arena_uniform_dedup_matches_materialized_pack_bit_exact() {
        use crate::serve::dp_ep_wave::local_rungs::{BurstPayload, UNIFORM_ALWAYS_DEDUP_BYTES};
        use std::collections::BTreeMap;

        if crate::session::RoundUploadArena::new(64).is_err() {
            return;
        }
        let m = 16usize;
        let zero_len = UNIFORM_ALWAYS_DEDUP_BYTES * 4;
        let ones_len = UNIFORM_ALWAYS_DEDUP_BYTES * 2;
        let ones_vec = vec![0xFFu8; ones_len];
        let ctrl_per_lane: Vec<[u8; 64]> = (0..m)
            .map(|i| {
                let mut buf = [0u8; 64];
                buf[0..8].copy_from_slice(&(i as u64 + 1).to_le_bytes());
                buf[56..64].copy_from_slice(&(0xCAFE_0000u64 + i as u64).to_le_bytes());
                buf
            })
            .collect();

        let mut arena_uni = super::ReplySnapshotBurstArena::default();
        assert!(arena_uni
            .begin_upload_with_uniform(m * 64, zero_len, ones_len, m)
            .expect("begin_upload_with_uniform"));
        for (i, ctrl) in ctrl_per_lane.iter().enumerate() {
            let entries = [
                (0x1000_0000u64, 0usize, zero_len),
                (0x1010_0000u64, 1usize, ones_len),
                (0x1020_0000u64 + (i as u64) * 64, 2usize, 64usize),
            ];
            arena_uni
                .pack_lane_payloads(
                    None,
                    &entries,
                    |k| match k {
                        0 => BurstPayload::Uniform(0x00),
                        1 => BurstPayload::Uniform(0xFF),
                        _ => BurstPayload::Bytes(ctrl.as_slice()),
                    },
                    None,
                )
                .expect("pack_lane_payloads");
        }

        let mut arena_mat = super::ReplySnapshotBurstArena::default();
        assert!(arena_mat
            .begin_upload(m * (zero_len + ones_len + 64), m)
            .expect("begin_upload"));
        for (i, ctrl) in ctrl_per_lane.iter().enumerate() {
            let entries = [
                (0x1000_0000u64, 0usize, zero_len),
                (0x1010_0000u64, 1usize, ones_len),
                (0x1020_0000u64 + (i as u64) * 64, 2usize, 64usize),
            ];
            arena_mat
                .pack_lane_with(
                    None,
                    &entries,
                    |k| match k {
                        0 => None,
                        1 => Some(ones_vec.as_slice()),
                        _ => Some(ctrl.as_slice()),
                    },
                    None,
                )
                .expect("pack_lane_with");
        }

        // Uniform path stages only ONE shared zero slab + ONE shared ones slab + M*64 bytes.
        assert_eq!(arena_uni.upload_bytes().len(), zero_len + ones_len + m * 64);
        for j in 0..m {
            let mut img_uni = BTreeMap::new();
            for &(va, off, len) in arena_uni.lane_copies(j) {
                for (k, &b) in arena_uni.upload_bytes()[off..off + len].iter().enumerate() {
                    img_uni.insert(va + k as u64, b);
                }
            }
            let mut img_mat = BTreeMap::new();
            for &(va, off, len) in arena_mat.lane_copies(j) {
                for (k, &b) in arena_mat.upload_bytes()[off..off + len].iter().enumerate() {
                    img_mat.insert(va + k as u64, b);
                }
            }
            assert_eq!(img_uni, img_mat, "lane {j} device image mismatch");
        }
    }
}

#[cfg(test)]
#[path = "wave_read_tests.rs"]
mod tests;
