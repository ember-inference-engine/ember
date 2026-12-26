//! Asynchronous event-fenced decode-end reply snapshot bursts on `Serving::stream`
//! for multi-rank DP-EP waves.
//!
//! Under `--dp-ep`, when 1–3 speculative lanes finish on a rank while sibling
//! lanes or sibling GPUs are stepping, synchronously calling
//! `cuStreamSynchronize` inside `settle_finished_lanes` stalls all ranks at
//! `world.dp_ep_agree_step` for an optional prefix-cache persistence write
//! whose HTTP/SSE client response and EOF have already been flushed.
//!
//! Because `snapshot1`, its 64-byte `CompletionHeader` D2H read-ahead, any
//! `--snapshot-overflow` D2D/DtoH `overflow_copy`, and subsequent wave steps
//! all execute in strict FIFO order on `self.stream`:
//!
//! 1. **Zero-stall submission (`M >= 1`)**: After flushing client replies/EOFs,
//!    the final conflict-free sub-burst packs into
//!    `self.wave_ahead.reply_burst`, enqueues `H2D + snapshot1 +
//!    CompletionHeader read-ahead (+ overflow_copy)` onto `self.stream`,
//!    records a reusable `CUevent` on `self.stream`, and returns immediately
//!    with **zero `cuStreamSynchronize`**.
//! 2. **Resource lifetime isolation**: Participating finished `Live`s (holding
//!    their `pool_lease`s), `self.reserved_snapshots` destination rows, any
//!    virtual overflow `shared_scratch`, and temporary reader pins on every
//!    `plan.parent` remain held in [`PendingAsyncReplyBurst`] until the
//!    recorded GPU event completes.
//! 3. **Zero-recopy host-only validation**: Wave-boundary polling checks
//!    `cuEventQuery(event)` non-blockingly (typically `Ok(true)` in `< 1 µs`
//!    after the next collective step's stream sync), decodes every lane's
//!    `CompletionHeader` strictly from its pinned `header_slots[j]` read-ahead
//!    buffer (never touching live GPU completion rows that a later wave may
//!    have overwritten), commits valid reply leaves via `store_reply_row`, and
//!    releases remaining KV pages.
//! 4. **DMA-safe error & teardown**: On event error, destination pages,
//!    `reserved_snapshots`, `shared_scratch`, and pinned `reply_burst` arenas
//!    are released ONLY if `sync_stream_watched` proves DMA drained; unproven
//!    DMA leaks `pool_lease`s, keeps `reply_burst` `unsynced = true` (`#563`),
//!    keeps `reserved_snapshots` held, and latches `self.abandoned_launch`.

#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
#[cfg(test)]
use std::sync::Mutex;

use anyhow::Result;

use super::super::*;
use super::burst::PreparedReplySnapshot;
use super::{ReplyPlan, ReplyTurn};
use crate::session::readback::{settle_ahead_slot_at, Ahead, Site};
use ember_core::completion::{read_header, RecordHeader, RecordLayout, StateTransferFacts};

/// One in-flight decode-end reply snapshot inside a [`PendingAsyncReplyBurst`].
pub(crate) struct PendingAsyncReplyItem {
    pub(super) lane_idx: usize,
    pub(super) consumed: usize,
    pub(super) fed: usize,
    pub(super) text: Vec<u32>,
    pub(super) plan: ReplyPlan,
    pub(super) row: i64,
    pub(super) slot: i64,
    pub(super) resume: crate::contract_stage::Resume,
    pub(super) kind: u64,
    pub(super) facts: StateTransferFacts,
    pub(super) ahead: Option<Ahead>,
    pub(super) pinned_parent: Option<i64>,
    #[cfg(test)]
    pub(super) synthetic_header: Option<RecordHeader>,
}

/// Owned in-flight state for at most one asynchronous DP-EP decode-end reply
/// snapshot burst executing on `Serving::stream`.
pub(crate) struct PendingAsyncReplyBurst {
    pub(super) lanes: Vec<Live>,
    pub(super) items: Vec<PendingAsyncReplyItem>,
    pub(super) shared_scratch: Option<i64>,
    pub(super) event: u64,
    pub(super) first_record: Option<(usize, i64)>,
}

impl PendingAsyncReplyBurst {
    #[cfg(test)]
    pub(crate) fn for_test_lane(lane: Live, event: u64) -> Self {
        Self {
            lanes: vec![lane],
            items: Vec::new(),
            shared_scratch: None,
            event,
            first_record: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_shared_scratch_for_test(&mut self, scratch: i64) {
        self.shared_scratch = Some(scratch);
    }

    /// Leak every lane's KV `PageLease` on unproven DMA or stop-drop so
    /// in-flight GPU work can never race with reallocated pages (`#563`).
    pub(crate) fn leak_unproven_leases_for_stop(&mut self) {
        for lane in &mut self.lanes {
            if let Some(lease) = lane.pool_lease.take() {
                std::mem::forget(lease);
            }
        }
    }
}

/// Deterministic CPU test controller for asynchronous decode-end reply
/// snapshot events and rollback `stream_sync` fault injection.
#[cfg(test)]
pub(crate) struct AsyncReplyTestControl {
    defer_events: AtomicBool,
    event_ready: AtomicBool,
    fail_stream_sync: AtomicBool,
    event_records: AtomicUsize,
    stream_syncs: AtomicUsize,
    forced_status: AtomicI64,
    event_error: Mutex<Option<String>>,
}

#[cfg(test)]
impl AsyncReplyTestControl {
    pub(crate) fn new_deferred() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            defer_events: AtomicBool::new(true),
            event_ready: AtomicBool::new(false),
            fail_stream_sync: AtomicBool::new(false),
            event_records: AtomicUsize::new(0),
            stream_syncs: AtomicUsize::new(0),
            forced_status: AtomicI64::new(1),
            event_error: Mutex::new(None),
        })
    }

    pub(crate) fn record_event(&self) -> u64 {
        self.event_records.fetch_add(1, Ordering::Relaxed);
        let ready = !self.defer_events.load(Ordering::Acquire);
        self.event_ready.store(ready, Ordering::Release);
        *self.event_error.lock().unwrap() = None;
        0xA510_0001
    }

    pub(crate) fn complete_event(&self) {
        *self.event_error.lock().unwrap() = None;
        self.event_ready.store(true, Ordering::Release);
    }

    pub(crate) fn fail_event(&self, msg: impl Into<String>) {
        *self.event_error.lock().unwrap() = Some(msg.into());
    }

    pub(crate) fn set_fail_stream_sync(&self, fail: bool) {
        self.fail_stream_sync.store(fail, Ordering::Release);
    }

    #[allow(dead_code)]
    pub(crate) fn set_forced_status(&self, status: i64) {
        self.forced_status.store(status, Ordering::Release);
    }

    pub(crate) fn forced_status(&self) -> i64 {
        self.forced_status.load(Ordering::Acquire)
    }

    pub(crate) fn event_record_count(&self) -> usize {
        self.event_records.load(Ordering::Relaxed)
    }

    pub(crate) fn stream_sync_count(&self) -> usize {
        self.stream_syncs.load(Ordering::Relaxed)
    }

    pub(crate) fn query_event(&self) -> Result<bool> {
        if let Some(msg) = self.event_error.lock().unwrap().clone() {
            anyhow::bail!("{msg}");
        }
        Ok(self.event_ready.load(Ordering::Acquire))
    }

    pub(crate) fn sync_event(&self) -> Result<()> {
        if let Some(msg) = self.event_error.lock().unwrap().clone() {
            anyhow::bail!("{msg}");
        }
        self.event_ready.store(true, Ordering::Release);
        Ok(())
    }

    pub(crate) fn check_stream_sync(&self) -> Result<()> {
        self.stream_syncs.fetch_add(1, Ordering::Relaxed);
        if self.fail_stream_sync.load(Ordering::Acquire) {
            anyhow::bail!("mock async reply stream_sync failed");
        }
        Ok(())
    }
}

/// Decode one `CompletionHeader` strictly from a pre-enqueued pinned read-ahead
/// slot with zero GPU/stream recopy.
fn decode_async_reply_header_from_ahead(
    ahead: Ahead,
    slot_buf: &mut Option<ember_cuda::Pinned>,
) -> Result<RecordHeader> {
    let len = ahead.len();
    // `burst.rs` enqueues each lane into its own dedicated `header_slots[j]`
    // via `Device::enqueue_ahead`, which always places the span at offset 0.
    #[cfg(test)]
    debug_assert_eq!(ahead.offset(), 0);
    let accepted = settle_ahead_slot_at(Site::CompletionHeader, slot_buf, 0, len, |_| {
        anyhow::bail!("async reply snapshot read-ahead unsettled (device recopy forbidden)")
    })?;
    let arena = slot_buf
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("async reply snapshot read-ahead buffer missing"))?;
    let words = len / 8;
    let one_row = RecordLayout::from_shape(&[words as u64])
        .ok_or_else(|| anyhow::anyhow!("async reply snapshot header width {len} B is invalid"))?;
    let bytes = &arena.as_slice()[accepted..accepted + len];
    Ok(read_header(bytes, &one_row, 0, 0)?)
}

impl Serving {
    /// Whether this rank may defer decode-end reply snapshot stream syncs onto
    /// an event-fenced [`PendingAsyncReplyBurst`] on `self.stream`.
    #[inline]
    pub(crate) fn can_defer_dp_ep_reply_snapshot(&self) -> bool {
        if !self.reply_continue_allowed()
            || self.deterministic
            || self.context_dead
            || self.abandoned_launch
            || super::super::state_write_enabled()
            || super::super::shutdown::requested()
            || self.wave_ahead.reply_burst_unsynced()
        {
            return false;
        }
        #[cfg(test)]
        if self.wave_ahead.reply_burst().async_reply_test().is_some() {
            return true;
        }
        self.s.session.is_some()
            && self
                .rank_world_ref()
                .is_some_and(|w| w.parallelism().is_dp_ep() && w.degree() > 1)
    }

    #[inline]
    pub(crate) fn has_pending_async_reply_snapshots(&self) -> bool {
        self.wave_ahead.reply_burst().has_pending_async()
    }

    #[inline]
    pub(crate) fn pending_async_reply_holds_shared_scratch(&self) -> bool {
        self.wave_ahead
            .reply_burst()
            .pending_async()
            .is_some_and(|burst| burst.shared_scratch.is_some())
    }

    /// Finished lanes whose decode-end reply snapshot is still in flight on
    /// `self.stream`. Their physical `slot` (and `live_state_slot(slot)`) must
    /// not be handed to a newly admitted lane or helper scratch slot until the
    /// burst settles.
    #[inline]
    pub(crate) fn pending_async_reply_lanes(&self) -> &[Live] {
        self.wave_ahead
            .reply_burst()
            .pending_async()
            .map_or(&[], |burst| burst.lanes.as_slice())
    }

    /// Lowest free physical request slot in `0..self.max_batch` not occupied by
    /// either `lives` or any in-flight [`PendingAsyncReplyBurst`] lane.
    pub(crate) fn free_slot_avoiding_async_reply(&self, lives: &[Live]) -> Option<usize> {
        let pending = self.pending_async_reply_lanes();
        if pending.is_empty() {
            return crate::serve::pages::free_slot_for_lanes(lives, self.max_batch);
        }
        (0..self.max_batch).find(|&slot| {
            let slot_i64 = slot as i64;
            !lives.iter().any(|l| l.slot == slot_i64) && !pending.iter().any(|l| l.slot == slot_i64)
        })
    }

    /// Ensure any previously submitted async reply burst has settled before
    /// starting a new reply snapshot burst or single-lane reply publish.
    pub(crate) fn drain_pending_async_reply_if_needed(&mut self) {
        if self.has_pending_async_reply_snapshots() {
            self.poll_async_reply_snapshots();
            if self.has_pending_async_reply_snapshots() {
                self.drain_async_reply_snapshots_blocking();
            }
        }
    }

    pub(super) fn ensure_reply_snapshot_event(&mut self) -> Result<u64> {
        if let Some(ev) = self.wave_ahead.reply_burst().event() {
            return Ok(ev);
        }
        let ev = self.s.cuda.event_create_disable_timing()?;
        self.wave_ahead.reply_burst_mut().set_event(ev);
        Ok(ev)
    }

    /// Whether any uncommitted [`PendingAsyncReplyBurst`] item would key an
    /// exact prefix hit for `input` once its GPU `snapshot1` settles.
    ///
    /// Checking the final token of `item.plan.key.prefix.tokens` first rejects
    /// unrelated sessions in O(1) without scanning shared system prompts; when a
    /// returning turn continues an in-flight reply leaf, draining the burst
    /// before `resident_prefix_lookup` avoids missing the reply leaf and
    /// re-prefilling all reply tokens.
    pub(crate) fn pending_async_reply_matches_input(&self, input: &ChatInput) -> bool {
        if !input.images.is_empty()
            || input.audio.is_some()
            || !input.media.is_empty()
            || input.test.bypasses_cache()
        {
            return false;
        }
        let Some(burst) = self.wave_ahead.reply_burst().pending_async() else {
            return false;
        };
        let ids = input.ids.as_slice();
        burst.items.iter().any(|item| {
            let Some(lane) = burst.lanes.get(item.lane_idx) else {
                return false;
            };
            if lane.cache_salt != input.cache_salt
                || lane.reasoning_expected != input.reasoning_expected
            {
                return false;
            }
            let fed = item.plan.key.prefix.tokens.as_slice();
            let span = fed.len();
            span > 0 && ids.len() >= span && ids[span - 1] == fed[span - 1] && ids[..span] == *fed
        })
    }

    /// Move participating lanes into a [`PendingAsyncReplyBurst`], pinning each
    /// item's `plan.parent` against `self.cached` eviction while the GPU
    /// snapshot is in flight.
    ///
    /// When `spans_already_invalidated` is `true`, Phase 2 already ran
    /// surgical [`WaveResident::invalidate_spans`] for every H2D copy enqueued
    /// onto `self.stream` (preserving all untouched live lanes' resident
    /// staging tables and `AdmissionResident`), so a full `WaveResident` wipe
    /// is unnecessary. Callers that bypassed Phase 2 (such as sessionless test
    /// mocks) pass `false` and fail closed with a full `invalidate()`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn install_pending_async_reply_burst(
        &mut self,
        lanes: Vec<Live>,
        prepared: Vec<PreparedReplySnapshot>,
        aheads: Vec<Option<Ahead>>,
        shared_scratch: Option<i64>,
        event: u64,
        spans_already_invalidated: bool,
        #[cfg(test)] synthetic_headers: Vec<Option<RecordHeader>>,
    ) {
        if !spans_already_invalidated {
            // Fallback for callers that did not run Phase 2's per-copy
            // `WaveResident::invalidate_spans(copies)`: fail closed so later
            // `begin_local_state_burst` / `filter_local_write` calls never diff
            // against stale committed bytes.
            self.wave_resident.invalidate();
        }
        let first_record = prepared.first().map(|item| (item.frame_idx, item.slot));
        let mut items = Vec::with_capacity(prepared.len());
        #[cfg(test)]
        let mut synth_iter = synthetic_headers.into_iter();
        for (item, ahead) in prepared.into_iter().zip(aheads) {
            let parent_slot = item.plan.parent;
            // Use the O(1) slot index when already synced without forcing an
            // O(|cached|) `ResidentChainIndex::rebuild` on stale reply rings
            // (where bursts typically hold M = 1..3 lanes).
            let parent_idx = match self
                .resident_chain_index
                .try_find_slot_deque_index(&self.cached, parent_slot)
            {
                Some(Some(idx)) if !self.cached[idx].poisoned => Some(idx),
                Some(Some(_)) | Some(None) => None,
                None => self.cached.iter().position(|e| {
                    #[cfg(test)]
                    note_async_reply_parent_probe();
                    e.slot == parent_slot && !e.poisoned
                }),
            };
            let pinned_parent = parent_idx.map(|idx| {
                self.cached.mutate_metadata_at(
                    idx,
                    &mut self.resident_chain_index,
                    CachedPrefix::claim_reader,
                );
                parent_slot
            });
            items.push(PendingAsyncReplyItem {
                lane_idx: item.lane_idx,
                consumed: item.consumed,
                fed: item.fed,
                text: item.text,
                plan: item.plan,
                row: item.row,
                slot: item.slot,
                resume: item.resume,
                kind: item.kind,
                facts: item.facts,
                ahead,
                pinned_parent,
                #[cfg(test)]
                synthetic_header: synth_iter.next().flatten(),
            });
        }
        self.wave_ahead
            .reply_burst_mut()
            .install_pending_async(Box::new(PendingAsyncReplyBurst {
                lanes,
                items,
                shared_scratch,
                event,
                first_record,
            }));
    }

    /// Non-blocking wave-boundary poll: if an async decode-end reply snapshot
    /// burst is in flight and its GPU completion event has signaled, validate
    /// headers from pinned read-ahead buffers, commit reply leaves into
    /// `self.cached`, and release remaining KV pages.
    ///
    /// Returns `true` if a pending burst settled (committed or rolled back).
    pub(crate) fn poll_async_reply_snapshots(&mut self) -> bool {
        let Some(event) = self
            .wave_ahead
            .reply_burst()
            .pending_async()
            .map(|p| p.event)
        else {
            return false;
        };
        let query_res: Result<bool> = {
            #[cfg(test)]
            {
                if self.context_dead {
                    Err(anyhow::anyhow!(
                        "context dead during async reply snapshot poll"
                    ))
                } else if let Some(ctrl) = self.wave_ahead.reply_burst().async_reply_test() {
                    ctrl.query_event()
                } else if self.s.session.is_some() {
                    self.s.cuda.event_query(event)
                } else {
                    Err(anyhow::anyhow!(
                        "CUDA session unavailable during async reply snapshot poll"
                    ))
                }
            }
            #[cfg(not(test))]
            {
                if self.s.session.is_some() && !self.context_dead {
                    self.s.cuda.event_query(event)
                } else if self.context_dead {
                    Err(anyhow::anyhow!(
                        "context dead during async reply snapshot poll"
                    ))
                } else {
                    Err(anyhow::anyhow!(
                        "CUDA session unavailable during async reply snapshot poll"
                    ))
                }
            }
        };
        match query_res {
            Ok(false) => false,
            Ok(true) => {
                if let Some(burst) = self.wave_ahead.reply_burst_mut().take_pending_async() {
                    self.commit_completed_async_reply_burst(*burst);
                }
                true
            }
            Err(err) => {
                if let Some(burst) = self.wave_ahead.reply_burst_mut().take_pending_async() {
                    self.rollback_failed_async_reply_burst(*burst, &format!("{err:#}"));
                }
                true
            }
        }
    }

    /// Blocking drain called on wave exit, `Done`, `abort_epoch`, overflow
    /// scratch pressure, or before starting a new reply burst while an earlier
    /// one is still in flight.
    pub(crate) fn drain_async_reply_snapshots_blocking(&mut self) {
        let Some(burst) = self.wave_ahead.reply_burst_mut().take_pending_async() else {
            return;
        };
        let sync_res: Result<()> = {
            #[cfg(test)]
            {
                if self.context_dead {
                    Err(anyhow::anyhow!(
                        "context dead during async reply snapshot drain"
                    ))
                } else if let Some(ctrl) = self.wave_ahead.reply_burst().async_reply_test() {
                    ctrl.sync_event()
                } else if self.s.session.is_some() {
                    self.s.cuda.event_sync(burst.event)
                } else {
                    Err(anyhow::anyhow!(
                        "CUDA session unavailable during async reply snapshot drain"
                    ))
                }
            }
            #[cfg(not(test))]
            {
                if self.s.session.is_some() && !self.context_dead {
                    self.s.cuda.event_sync(burst.event)
                } else if self.context_dead {
                    Err(anyhow::anyhow!(
                        "context dead during async reply snapshot drain"
                    ))
                } else {
                    Err(anyhow::anyhow!(
                        "CUDA session unavailable during async reply snapshot drain"
                    ))
                }
            }
        };
        match sync_res {
            Ok(()) => {
                if super::super::shutdown::requested() || self.context_dead {
                    self.release_drained_async_reply_without_store(*burst);
                } else {
                    self.commit_completed_async_reply_burst(*burst);
                }
            }
            Err(err) => {
                self.rollback_failed_async_reply_burst(*burst, &format!("{err:#}"));
            }
        }
    }

    /// Clean `Drop for Serving` drain: proves any in-flight reply snapshot
    /// finished on GPU without publishing new parked checkpoints into
    /// `DualModeWorldState`, then destroys `reply_snapshot_event`.
    pub(crate) fn drain_async_reply_snapshots_for_drop(&mut self) {
        if let Some(burst) = self.wave_ahead.reply_burst_mut().take_pending_async() {
            let sync_res: Result<()> = {
                #[cfg(test)]
                {
                    if self.context_dead {
                        Err(anyhow::anyhow!(
                            "context dead during async reply snapshot drop drain"
                        ))
                    } else if let Some(ctrl) = self.wave_ahead.reply_burst().async_reply_test() {
                        ctrl.sync_event()
                    } else if self.s.session.is_some() {
                        self.s.cuda.event_sync(burst.event)
                    } else {
                        Err(anyhow::anyhow!(
                            "CUDA session unavailable during async reply snapshot drop drain"
                        ))
                    }
                }
                #[cfg(not(test))]
                {
                    if self.s.session.is_some() && !self.context_dead {
                        self.s.cuda.event_sync(burst.event)
                    } else if self.context_dead {
                        Err(anyhow::anyhow!(
                            "context dead during async reply snapshot drop drain"
                        ))
                    } else {
                        Err(anyhow::anyhow!(
                            "CUDA session unavailable during async reply snapshot drop drain"
                        ))
                    }
                }
            };
            match sync_res {
                Ok(()) => self.release_drained_async_reply_without_store(*burst),
                Err(err) => self.rollback_failed_async_reply_burst(*burst, &format!("{err:#}")),
            }
        }
        if self.s.session.is_some() && !self.context_dead {
            if let Some(ev) = self.wave_ahead.reply_burst_mut().take_event() {
                let _ = self.s.cuda.event_destroy(ev);
            }
        }
    }

    /// Stop/dead-context `Drop for Serving` abort: leaks unproven `pool_lease`s
    /// and leaves `reply_burst` `unsynced = true` (`#563`) without touching the
    /// CUDA context.
    pub(crate) fn abort_async_reply_snapshots_for_stop(&mut self) {
        let Some(mut burst) = self.wave_ahead.reply_burst_mut().take_pending_async() else {
            return;
        };
        for item in &burst.items {
            if let Some(parent) = item.pinned_parent {
                self.release_cached_pins(&[parent]);
            }
        }
        burst.leak_unproven_leases_for_stop();
    }

    fn release_drained_async_reply_without_store(&mut self, mut burst: PendingAsyncReplyBurst) {
        self.wave_ahead.reply_burst_mut().mark_synced();
        if let Some(scratch) = burst.shared_scratch.take() {
            self.overflow_release_scratch(scratch);
        }
        for item in burst.items {
            if let Some(parent) = item.pinned_parent {
                self.release_cached_pins(&[parent]);
            }
            self.reserved_snapshots.remove(&item.row);
        }
        for mut lane in burst.lanes {
            self.release_lane_pages(&mut lane);
        }
    }

    fn commit_completed_async_reply_burst(&mut self, mut burst: PendingAsyncReplyBurst) {
        let started = std::time::Instant::now();
        self.wave_ahead.reply_burst_mut().mark_synced();
        if let Some(scratch) = burst.shared_scratch.take() {
            self.overflow_release_scratch(scratch);
        }
        for (j, item) in burst.items.into_iter().enumerate() {
            if let Some(parent) = item.pinned_parent {
                self.release_cached_pins(&[parent]);
            }
            let header_res: Result<RecordHeader> = {
                #[cfg(test)]
                {
                    if let Some(header) = item.synthetic_header {
                        Ok(header)
                    } else if let Some(ahead) = item.ahead {
                        let mut slot_buf = self
                            .wave_ahead
                            .reply_burst_mut()
                            .header_slots
                            .get_mut(j)
                            .and_then(Option::take);
                        let res = decode_async_reply_header_from_ahead(ahead, &mut slot_buf);
                        if let Some(dst) = self.wave_ahead.reply_burst_mut().header_slots.get_mut(j)
                        {
                            *dst = slot_buf;
                        }
                        res
                    } else {
                        Err(anyhow::anyhow!(
                            "async reply snapshot missing read-ahead header"
                        ))
                    }
                }
                #[cfg(not(test))]
                {
                    if let Some(ahead) = item.ahead {
                        let mut slot_buf = self
                            .wave_ahead
                            .reply_burst_mut()
                            .header_slots
                            .get_mut(j)
                            .and_then(Option::take);
                        let res = decode_async_reply_header_from_ahead(ahead, &mut slot_buf);
                        if let Some(dst) = self.wave_ahead.reply_burst_mut().header_slots.get_mut(j)
                        {
                            *dst = slot_buf;
                        }
                        res
                    } else {
                        Err(anyhow::anyhow!(
                            "async reply snapshot missing read-ahead header"
                        ))
                    }
                }
            };
            let row_header = match header_res {
                Ok(header) => header,
                Err(error) => {
                    self.reserved_snapshots.remove(&item.row);
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot failed: {error:#}",
                        item.slot,
                        item.row
                    );
                    self.reply_skip(item.slot, "launch");
                    continue;
                }
            };
            let refusal = if row_header.status == 3 {
                Some(format!(
                    "the package refused the transfer (status 3, error {})",
                    row_header.error
                ))
            } else {
                state_transfer_refusal(item.kind, &item.resume, &row_header, item.facts)
                    .map(|refusal| refusal.to_string())
            };
            let verified = match refusal {
                None => true,
                Some(refusal) => {
                    if !self.reply_snapshot_refusal_waits_for_world() {
                        self.reserved_snapshots.remove(&item.row);
                        self.metrics.reply_rows_refused += 1;
                        serve_err!(
                            "[  warn  ] Reply.   lane {} row {} refused its decode-end \
                             snapshot at {}: {refusal} ({} refused)",
                            item.slot,
                            item.row,
                            item.consumed,
                            self.metrics.reply_rows_refused
                        );
                        self.reply_skip(item.slot, "refused");
                        continue;
                    }
                    serve_err!(
                        "[  warn  ] Reply.   lane {} row {} decode-end snapshot at {} \
                         read refused on this rank ({refusal}); stored, the restore check decides",
                        item.slot,
                        item.row,
                        item.consumed
                    );
                    false
                }
            };
            let lane = &mut burst.lanes[item.lane_idx];
            let turn = ReplyTurn {
                prompt: &lane.ids,
                reply: &item.text[..item.fed],
                reasoning_expected: lane.reasoning_expected,
                cache_salt: lane.cache_salt,
                page_base: lane.resume.page_base,
                pages: &lane.pages,
            };
            let stored = self.store_reply_row(item.row, &turn, item.plan, lane.pool_lease.as_mut());
            self.reserved_snapshots.remove(&item.row);
            if let Err(reason) = stored {
                self.reply_skip(lane.slot, reason);
            } else {
                self.note_session_slot(lane.session.as_deref(), lane.cache_salt, item.row);
                if verified {
                    self.stamp_snapshot_writer(item.row, lane.slot, lane.resume.generation);
                }
            }
        }
        for mut lane in burst.lanes {
            self.release_lane_pages(&mut lane);
        }
        self.metrics.reply_snapshot_us = self
            .metrics
            .reply_snapshot_us
            .saturating_add(started.elapsed().as_micros() as u64);
    }

    fn rollback_failed_async_reply_burst(&mut self, mut burst: PendingAsyncReplyBurst, err: &str) {
        self.wave_resident.invalidate();
        let drained = {
            #[cfg(test)]
            {
                if let Some(ctrl) = self.wave_ahead.reply_burst().async_reply_test() {
                    ctrl.check_stream_sync().is_ok()
                } else if self.s.session.is_some()
                    && !self.context_dead
                    && !super::super::shutdown::requested()
                {
                    self.sync_stream_watched(
                        "async reply snapshot error drain",
                        super::super::stall::RoundShape::prefill(burst.first_record),
                    )
                    .is_ok()
                } else {
                    false
                }
            }
            #[cfg(not(test))]
            {
                if self.s.session.is_some()
                    && !self.context_dead
                    && !super::super::shutdown::requested()
                {
                    self.sync_stream_watched(
                        "async reply snapshot error drain",
                        super::super::stall::RoundShape::prefill(burst.first_record),
                    )
                    .is_ok()
                } else {
                    false
                }
            }
        };
        for item in &burst.items {
            if let Some(parent) = item.pinned_parent {
                self.release_cached_pins(&[parent]);
            }
        }
        if drained {
            self.wave_ahead.reply_burst_mut().mark_synced();
            if let Some(scratch) = burst.shared_scratch.take() {
                self.overflow_release_scratch(scratch);
            }
            for item in burst.items {
                self.reserved_snapshots.remove(&item.row);
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {} async decode-end snapshot failed: {err}",
                    item.slot,
                    item.row
                );
                self.reply_skip(item.slot, "launch");
            }
            for mut lane in burst.lanes {
                self.release_lane_pages(&mut lane);
            }
        } else {
            // Unproven DMA (`#563`): keep `reply_burst` `unsynced = true`,
            // withhold `reserved_snapshots` and `shared_scratch`, leak lane KV
            // `pool_lease`s, and latch `abandoned_launch`.
            self.abandoned_launch = true;
            for item in &burst.items {
                serve_err!(
                    "[  warn  ] Reply.   lane {} row {} async decode-end snapshot drain failed: {err}",
                    item.slot,
                    item.row
                );
                self.reply_skip(item.slot, "launch");
            }
            burst.leak_unproven_leases_for_stop();
        }
    }
}

#[cfg(test)]
thread_local! {
    static ASYNC_REPLY_PARENT_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_async_reply_parent_probe() {
    ASYNC_REPLY_PARENT_PROBES.with(|p| p.set(p.get() + 1));
}

#[cfg(test)]
fn reset_async_reply_parent_probes() {
    ASYNC_REPLY_PARENT_PROBES.with(|p| p.set(0));
}

#[cfg(test)]
fn async_reply_parent_probes() -> usize {
    ASYNC_REPLY_PARENT_PROBES.with(|p| p.get())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::{StateArm, StoreOutcome};

    const PAGE: usize = 128;

    fn make_async_reply_serving() -> (Serving, std::sync::Arc<AsyncReplyTestControl>) {
        let mut serving = crate::serve::tests::continuation_hit_serving(PAGE, 16);
        crate::serve::tests::declare_restore_graph(&mut serving);
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                pending_token: Some("request_pending_token".to_string()),
                name: "resume1".to_string(),
                kind: crate::contract_stage::kind::RESUME,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            });
        serving.exact_resume = true;
        serving.exact_continue = true;
        serving.mtp = true;
        serving.reply_continue = true;
        serving.max_tokens = 32_768;
        let ctrl = AsyncReplyTestControl::new_deferred();
        serving
            .wave_ahead
            .reply_burst_mut()
            .set_async_reply_test(std::sync::Arc::clone(&ctrl));
        assert!(serving.can_defer_dp_ep_reply_snapshot());
        (serving, ctrl)
    }

    fn park_exact_parent(serving: &mut Serving, tokens: &[u32]) -> (i64, Vec<i32>) {
        let whole = tokens.len() / PAGE;
        let mut suffix = serving
            .kv_pool
            .as_ref()
            .expect("kv pool")
            .lease(whole + 1)
            .expect("parent lease");
        let page_ids: Vec<i32> = suffix
            .pages()
            .iter()
            .take(whole)
            .map(|&p| p as i32)
            .collect();
        let row = (serving.slot_lo..=serving.slot_hi)
            .find(|r| {
                !serving.cached.iter().any(|e| e.slot == *r)
                    && !serving.reserved_snapshots.contains(r)
            })
            .expect("free ring row");
        let render = prefix_render(false, &serving.render);
        let key = serving
            .prefix_boot
            .as_ref()
            .expect("prefix boot")
            .key(tokens.to_vec(), render);
        let cap = serving.prefix_boot.as_ref().unwrap().capacity_pages;
        let now_ms = serving.cache_now_ms();
        let mut released = Vec::new();
        let outcome = insert_checkpoint_releasing(
            &mut serving.cached,
            serving.page_tokens,
            cap,
            now_ms,
            key,
            row,
            None,
            0,
            page_ids.clone(),
            Some(&mut suffix),
            0,
            whole,
            StateArm::Speculative,
            CHECKPOINTS_PER_CONVERSATION,
            &mut serving.prefix_seq,
            &mut serving.prefix_hook,
            &mut released,
        );
        serving.clear_released_entries(released);
        assert_eq!(outcome, StoreOutcome::Stored);
        (row, page_ids)
    }

    fn make_finished_reply_lane(
        serving: &Serving,
        slot: i64,
        prompt: Vec<u32>,
        parent_pages: &[i32],
        reply_tokens: Vec<u32>,
    ) -> (Live, std::net::TcpStream) {
        let (conn, client) = crate::serve::tests::pair();
        let (mut lane, _, _) = crate::serve::tests::mtp_advanced_live(8, 2, 8, &[]);
        lane.sink = LaneSink::new(conn);
        lane.slot = slot;
        lane.done = true;
        lane.stopped = true;
        lane.exact_end_ok = true;
        lane.state_arm = StateArm::Speculative;
        lane.eos.ignore_eos = false;
        lane.eos.min_tokens = 0;

        let consumed = prompt.len() + reply_tokens.len();
        let total_pages = consumed.div_ceil(PAGE);
        let need_suffix = total_pages.saturating_sub(parent_pages.len()) + 1;
        let suffix_lease = serving
            .kv_pool
            .as_ref()
            .expect("kv pool")
            .lease(need_suffix)
            .expect("lane suffix lease");
        let mut pages = parent_pages.to_vec();
        pages.extend(suffix_lease.pages().iter().map(|&p| p as i32));
        lane.ids = prompt.into();
        lane.pages = pages;
        lane.pool_lease = Some(suffix_lease);

        let sidecar = lane.mtp.as_mut().expect("mtp sidecar");
        sidecar.host_stopped = false;
        sidecar.lane.end = Some(ember_core::mtp::End::Length);
        sidecar.lane.consumed = consumed;
        sidecar.lane.text = reply_tokens;
        (lane, client)
    }

    #[test]
    fn async_reply_snapshot_defers_without_stream_sync_pins_parent_and_commits_on_event_completion()
    {
        let (mut serving, ctrl) = make_async_reply_serving();
        let prompt0: Vec<u32> = (1000..1000 + (2 * PAGE) as u32).collect();
        let (parent0, parent0_pages) = park_exact_parent(&mut serving, &prompt0);

        let free_before_lane = serving.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        // Single-lane finish (`M == 1`): previously paid a full synchronous
        // `cuStreamSynchronize` between collective steps.
        let (lane0, client0) =
            make_finished_reply_lane(&serving, 0, prompt0, &parent0_pages, vec![77; PAGE + 20]);
        let leased_for_lane =
            free_before_lane - serving.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        assert!(leased_for_lane >= 2);

        let mut lives = Vec::new();
        let mut first_error = None;
        serving.settle_finished_lanes(vec![lane0], &mut lives, &mut first_error);
        assert!(first_error.is_none());

        // Client HTTP 200 response and EOF flushed immediately before GPU completion.
        let http0 = crate::serve::tests::read_reply(client0);
        assert!(http0.starts_with("HTTP/1.1 200 OK\r\n"), "{http0}");

        // Zero blocking stream sync; event recorded and pending async burst armed.
        assert_eq!(ctrl.stream_sync_count(), 0);
        assert_eq!(ctrl.event_record_count(), 1);
        assert!(serving.has_pending_async_reply_snapshots());
        assert!(serving.wave_ahead.reply_burst_unsynced());
        assert_eq!(serving.metrics.reply_rows_stored, 0);
        assert_eq!(serving.reserved_snapshots.len(), 1);

        // Parent checkpoint stays pinned (`in_use`) while async snapshot is in flight.
        let parent_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == parent0)
            .expect("parent resident");
        assert!(parent_entry.in_use);
        assert_eq!(parent_entry.shared_readers, 0);

        // Non-blocking poll while event is still pending is a no-op.
        assert!(!serving.poll_async_reply_snapshots());
        assert!(serving.has_pending_async_reply_snapshots());
        assert_eq!(
            serving.kv_pool.as_ref().unwrap().tier_stats().vram_free,
            free_before_lane - leased_for_lane,
            "lane KV lease must stay held until async reply snapshot settles"
        );

        // GPU event completes -> wave-boundary poll validates header, stores
        // reply leaf (taking 1 whole reply page), releases parent pin & spare pages.
        ctrl.complete_event();
        assert!(serving.poll_async_reply_snapshots());
        assert!(!serving.has_pending_async_reply_snapshots());
        assert!(!serving.wave_ahead.reply_burst_unsynced());
        assert!(serving.reserved_snapshots.is_empty());
        assert_eq!(serving.metrics.reply_rows_stored, 1);
        assert_eq!(ctrl.stream_sync_count(), 0);
        let parent_after = serving
            .cached
            .iter()
            .find(|e| e.slot == parent0)
            .expect("parent resident");
        assert!(!parent_after.in_use);
        assert_eq!(parent_after.shared_readers, 0);
        assert!(serving.cached.iter().any(|e| e.is_reply()));
        // 1 whole reply page kept by cached reply leaf; remaining spare pages released.
        assert_eq!(
            serving.kv_pool.as_ref().unwrap().tier_stats().vram_free,
            free_before_lane - 1
        );
    }

    #[test]
    fn async_reply_burst_parent_pin_uses_indexed_slot_lookup_on_large_resident_ring() {
        let (mut serving, ctrl) = make_async_reply_serving();
        let prompt: Vec<u32> = (1000..1000 + (2 * PAGE) as u32).collect();
        let (parent, parent_pages) = park_exact_parent(&mut serving, &prompt);
        // Zero-page empty-prefix fixtures are valid under CachedPrefix::pages
        // (stored_pages == span/page_tokens == 0), keep capacity unchanged,
        // and place the parent at the back of a 4,097-entry unique-slot ring.
        let fillers: Vec<_> = {
            let boot = serving.prefix_boot.as_ref().expect("prefix boot");
            (0..4_096i64)
                .map(|i| crate::serve::tests::cached_for(boot, &[], 10_000 + i, 0, 0))
                .collect()
        };
        for entry in fillers {
            serving.cached.push_front(entry);
        }
        assert!(serving.cached.len() >= 4_097);
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, serving.page_tokens);
        assert!(serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached));
        let (lane, client) =
            make_finished_reply_lane(&serving, 0, prompt, &parent_pages, vec![77; PAGE + 20]);
        let mut lives = Vec::new();
        let mut first_error = None;
        reset_async_reply_parent_probes();
        serving.settle_finished_lanes(vec![lane], &mut lives, &mut first_error);
        assert!(first_error.is_none());
        let http = crate::serve::tests::read_reply(client);
        assert!(http.starts_with("HTTP/1.1 200 OK\r\n"), "{http}");
        assert!(serving.has_pending_async_reply_snapshots());
        assert_eq!(
            async_reply_parent_probes(),
            0,
            "synced unique parent pin must use the O(1) slot index, not scan the ring"
        );
        assert!(
            serving
                .resident_chain_index
                .is_synced_to_ring(&serving.cached),
            "pinning via mutate_metadata_at must keep the synced slot index valid"
        );
        let parent_entry = serving
            .cached
            .iter()
            .find(|e| e.slot == parent)
            .expect("parent resident");
        assert!(
            parent_entry.in_use,
            "parent must be pinned for the pending async burst"
        );
        ctrl.complete_event();
        assert!(serving.poll_async_reply_snapshots());
    }

    #[test]
    fn async_reply_burst_parent_pin_skips_rebuild_on_stale_ring_and_falls_back_cleanly() {
        let (mut serving, ctrl) = make_async_reply_serving();
        let prompt: Vec<u32> = (2000..2000 + (2 * PAGE) as u32).collect();
        let (_parent, parent_pages) = park_exact_parent(&mut serving, &prompt);
        let filler = {
            let boot = serving.prefix_boot.as_ref().expect("prefix boot");
            crate::serve::tests::cached_for(boot, &[], 20_000, 0, 0)
        };
        // Untracked `push_front` (mirroring an index-staling reply store) leaves
        // `resident_chain_index` unsynced to `self.cached`.
        serving.cached.push_front(filler);
        assert!(
            !serving
                .resident_chain_index
                .is_synced_to_ring(&serving.cached),
            "precondition: index must be stale before burst install"
        );

        let (lane, client) =
            make_finished_reply_lane(&serving, 0, prompt, &parent_pages, vec![66; PAGE + 20]);
        let mut lives = Vec::new();
        let mut first_error = None;
        reset_async_reply_parent_probes();
        serving.settle_finished_lanes(vec![lane], &mut lives, &mut first_error);
        assert!(first_error.is_none());
        let http = crate::serve::tests::read_reply(client);
        assert!(http.starts_with("HTTP/1.1 200 OK\r\n"), "{http}");
        assert!(serving.has_pending_async_reply_snapshots());
        assert!(
            !serving
                .resident_chain_index
                .is_synced_to_ring(&serving.cached),
            "stale ring must fall back without triggering a full ResidentChainIndex::rebuild"
        );
        assert_eq!(
            async_reply_parent_probes(),
            2,
            "stale ring must fall back to the exact linear scan over [filler, parent]"
        );
        assert!(
            serving.cached[1].in_use,
            "parent must still be pinned cleanly on the stale-ring fallback"
        );
        ctrl.complete_event();
        assert!(serving.poll_async_reply_snapshots());
    }

    #[test]
    fn async_reply_burst_parent_pin_falls_back_cleanly_on_poisoned_duplicate_alias() {
        let (mut serving, ctrl) = make_async_reply_serving();
        let prompt: Vec<u32> = (3000..3000 + (2 * PAGE) as u32).collect();
        let (parent, parent_pages) = park_exact_parent(&mut serving, &prompt);
        // Push a poisoned duplicate alias with the same `parent` slot in front
        // of the real unpoisoned parent and sync the index so `has_duplicate_slots`
        // is `true`, exercising the duplicate-slot guard even on a synced index.
        let mut poisoned_alias = {
            let boot = serving.prefix_boot.as_ref().expect("prefix boot");
            crate::serve::tests::cached_for(boot, &[], parent, 0, 0)
        };
        poisoned_alias.poisoned = true;
        serving.cached.push_front(poisoned_alias);
        serving
            .resident_chain_index
            .ensure_synced(&serving.cached, serving.page_tokens);
        assert!(serving
            .resident_chain_index
            .is_synced_to_ring(&serving.cached));
        assert!(serving.resident_chain_index.has_duplicate_slots());
        assert_eq!(serving.cached[0].slot, parent);
        assert!(serving.cached[0].poisoned);
        assert_eq!(serving.cached[1].slot, parent);
        assert!(!serving.cached[1].poisoned);

        let (lane, client) =
            make_finished_reply_lane(&serving, 0, prompt, &parent_pages, vec![88; PAGE + 20]);
        let mut lives = Vec::new();
        let mut first_error = None;
        reset_async_reply_parent_probes();
        serving.settle_finished_lanes(vec![lane], &mut lives, &mut first_error);
        assert!(first_error.is_none());
        let http = crate::serve::tests::read_reply(client);
        assert!(http.starts_with("HTTP/1.1 200 OK\r\n"), "{http}");
        assert!(serving.has_pending_async_reply_snapshots());
        assert_eq!(
            async_reply_parent_probes(),
            2,
            "duplicate-slot fallback must skip poisoned index 0 and match unpoisoned index 1"
        );
        assert!(
            !serving.cached[0].in_use,
            "poisoned alias must never be pinned"
        );
        assert!(
            serving.cached[1].in_use,
            "real unpoisoned parent must be pinned by the duplicate-slot fallback"
        );
        ctrl.complete_event();
        assert!(serving.poll_async_reply_snapshots());
    }

    #[test]
    fn async_reply_snapshot_failed_event_drain_safety_withholds_unproven_dma_resources() {
        let (mut serving, ctrl) = make_async_reply_serving();
        let prompt0: Vec<u32> = (2000..2000 + (2 * PAGE) as u32).collect();
        let (parent0, parent0_pages) = park_exact_parent(&mut serving, &prompt0);

        // Case 1: event fails, `stream_sync` drain succeeds -> DMA proven
        // drained; reserved row, parent pin, and lane KV lease are all freed.
        let free_before_case1 = serving.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        let (lane0, _c0) = make_finished_reply_lane(
            &serving,
            0,
            prompt0.clone(),
            &parent0_pages,
            vec![55; PAGE + 10],
        );
        let mut lives = Vec::new();
        let mut first_error = None;
        serving.settle_finished_lanes(vec![lane0], &mut lives, &mut first_error);
        assert!(serving.has_pending_async_reply_snapshots());

        ctrl.fail_event("injected transient reply event error");
        assert!(serving.poll_async_reply_snapshots());
        assert_eq!(ctrl.stream_sync_count(), 1);
        assert!(!serving.has_pending_async_reply_snapshots());
        assert!(!serving.wave_ahead.reply_burst_unsynced());
        assert!(!serving.abandoned_launch);
        assert!(serving.reserved_snapshots.is_empty());
        assert_eq!(
            serving.kv_pool.as_ref().unwrap().tier_stats().vram_free,
            free_before_case1,
            "drained failed async reply must release all lane KV pages back to PagePool"
        );
        let p0_case1 = serving.cached.iter().find(|e| e.slot == parent0).unwrap();
        assert!(!p0_case1.in_use);
        assert_eq!(p0_case1.shared_readers, 0);
        assert_eq!(serving.metrics.reply_rows_stored, 0);
        assert_eq!(serving.metrics.reply_rows_skipped, 1);

        // Case 2: event fails AND `stream_sync` drain fails -> unproven DMA:
        // keep `reply_burst` unsynced (`#563`), withhold `reserved_snapshots`,
        // leak lane `pool_lease`, latch `abandoned_launch`, release parent pin.
        let free_before_case2 = serving.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        let (lane1, _c1) =
            make_finished_reply_lane(&serving, 1, prompt0, &parent0_pages, vec![66; PAGE + 10]);
        let free_during_case2 = serving.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        assert!(free_during_case2 < free_before_case2);

        serving.settle_finished_lanes(vec![lane1], &mut lives, &mut first_error);
        assert!(serving.has_pending_async_reply_snapshots());
        assert!(
            serving
                .cached
                .iter()
                .find(|e| e.slot == parent0)
                .unwrap()
                .in_use
        );

        ctrl.fail_event("injected fatal reply event error");
        ctrl.set_fail_stream_sync(true);
        assert!(serving.poll_async_reply_snapshots());
        assert_eq!(ctrl.stream_sync_count(), 2);
        assert!(serving.wave_ahead.reply_burst_unsynced());
        assert!(serving.abandoned_launch);
        assert!(
            !serving.reserved_snapshots.is_empty(),
            "unproven DMA destination snapshot row must remain reserved"
        );
        assert_eq!(
            serving.kv_pool.as_ref().unwrap().tier_stats().vram_free,
            free_during_case2,
            "unproven DMA lane KV lease must not return to PagePool when stream_sync fails"
        );
        let p0_case2 = serving.cached.iter().find(|e| e.slot == parent0).unwrap();
        assert!(!p0_case2.in_use);
        assert_eq!(p0_case2.shared_readers, 0);
    }

    #[test]
    fn async_reply_snapshot_back_to_back_drain_and_stop_abort_preserve_safety() {
        let (mut serving, ctrl) = make_async_reply_serving();
        let prompt0: Vec<u32> = (3000..3000 + (2 * PAGE) as u32).collect();
        let prompt1: Vec<u32> = (6000..6000 + (2 * PAGE) as u32).collect();
        let (parent0, parent0_pages) = park_exact_parent(&mut serving, &prompt0);
        let (parent1, parent1_pages) = park_exact_parent(&mut serving, &prompt1);

        let (lane0, _c0) =
            make_finished_reply_lane(&serving, 0, prompt0, &parent0_pages, vec![11; PAGE + 12]);
        let (lane1, _c1) =
            make_finished_reply_lane(&serving, 1, prompt1, &parent1_pages, vec![22; PAGE + 12]);

        let mut lives = Vec::new();
        let mut first_error = None;
        // First finish defers asynchronously.
        serving.settle_finished_lanes(vec![lane0], &mut lives, &mut first_error);
        assert!(serving.has_pending_async_reply_snapshots());
        assert_eq!(serving.metrics.reply_rows_stored, 0);

        // Second finish while first is still pending transparently drains the
        // first burst (committing reply 0) before submitting reply 1 asynchronously.
        serving.settle_finished_lanes(vec![lane1], &mut lives, &mut first_error);
        assert_eq!(serving.metrics.reply_rows_stored, 1);
        assert!(serving.has_pending_async_reply_snapshots());
        let p0_after = serving.cached.iter().find(|e| e.slot == parent0).unwrap();
        assert!(!p0_after.in_use);
        assert_eq!(p0_after.shared_readers, 0);
        let p1_during = serving.cached.iter().find(|e| e.slot == parent1).unwrap();
        assert!(p1_during.in_use);
        assert_eq!(p1_during.shared_readers, 0);
        assert_eq!(ctrl.event_record_count(), 2);

        // Stop-drop abort with unproven reply 1 still pending: leaks lane 1's
        // KV lease, leaves `reply_burst` unsynced (`#563`), releases parent 1 pin.
        let free_during_reply1 = serving.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        serving.abort_async_reply_snapshots_for_stop();
        assert!(!serving.has_pending_async_reply_snapshots());
        assert!(serving.wave_ahead.reply_burst_unsynced());
        assert_eq!(
            serving.kv_pool.as_ref().unwrap().tier_stats().vram_free,
            free_during_reply1,
            "stop-abort must leak unproven KV lease instead of returning pages to PagePool"
        );
        let p1_after = serving.cached.iter().find(|e| e.slot == parent1).unwrap();
        assert!(!p1_after.in_use);
        assert_eq!(p1_after.shared_readers, 0);
    }

    #[test]
    fn async_reply_snapshot_protects_finishing_slot_from_immediate_reuse_until_settled() {
        let (mut serving, ctrl) = make_async_reply_serving();
        serving.max_batch = 4;
        let prompt0: Vec<u32> = (4000..4000 + (2 * PAGE) as u32).collect();
        let (_parent0, parent0_pages) = park_exact_parent(&mut serving, &prompt0);

        let (lane0, _c0) =
            make_finished_reply_lane(&serving, 0, prompt0, &parent0_pages, vec![33; PAGE + 16]);
        let mut lives = Vec::new();
        let mut first_error = None;
        serving.settle_finished_lanes(vec![lane0], &mut lives, &mut first_error);
        assert!(serving.has_pending_async_reply_snapshots());
        assert!(lives.is_empty());

        // While slot 0's decode-end reply snapshot is still in flight on
        // `self.stream`, slot selection must skip slot 0 and allocate slot 1.
        assert_eq!(serving.pending_async_reply_lanes().len(), 1);
        assert_eq!(serving.pending_async_reply_lanes()[0].slot, 0);
        assert_eq!(
            serving.free_slot_avoiding_async_reply(&lives),
            Some(1),
            "helper/admission slot picker must never reuse an in-flight async reply lane's slot"
        );

        // Once the GPU completion event signals and polls, slot 0 becomes free again.
        ctrl.complete_event();
        assert!(serving.poll_async_reply_snapshots());
        assert!(!serving.has_pending_async_reply_snapshots());
        assert_eq!(serving.free_slot_avoiding_async_reply(&lives), Some(0));
    }

    #[test]
    fn async_reply_snapshot_invalidates_wave_resident_and_poll_fails_closed_on_dead_context() {
        let (mut serving, ctrl) = make_async_reply_serving();
        // Seed `WaveResident::committed` with a pre-burst `request_state_rows`
        // row so any stale-committed diff would elide a matching write.
        let va = 0x1_0000_0000u64;
        let pre_burst = ember_core::stage_contract::LocalWritePayload::Bytes(vec![0x5Au8; 64]);
        let mut seed_shadow = serving.wave_resident.begin_local_state_burst();
        assert!(seed_shadow.filter_local_write(
            &serving.wave_resident,
            "request_state_rows",
            va,
            &pre_burst,
        ));
        serving.wave_resident.commit_local_state_burst(seed_shadow);
        let mut check_warm = serving.wave_resident.begin_local_state_burst();
        assert!(
            !check_warm.filter_local_write(
                &serving.wave_resident,
                "request_state_rows",
                va,
                &pre_burst,
            ),
            "precondition: seeded WaveResident should skip identical pre-burst row"
        );

        let prompt0: Vec<u32> = (5000..5000 + (2 * PAGE) as u32).collect();
        let (_parent0, parent0_pages) = park_exact_parent(&mut serving, &prompt0);
        let (lane0, _c0) =
            make_finished_reply_lane(&serving, 0, prompt0, &parent0_pages, vec![44; PAGE + 16]);
        let mut lives = Vec::new();
        let mut first_error = None;
        serving.settle_finished_lanes(vec![lane0], &mut lives, &mut first_error);
        assert!(serving.has_pending_async_reply_snapshots());

        // Installing the async reply burst must invalidate `WaveResident`
        // immediately so subsequent slot reuse never diffs against stale pre-burst bytes.
        let mut after_async = serving.wave_resident.begin_local_state_burst();
        assert!(
            after_async.filter_local_write(
                &serving.wave_resident,
                "request_state_rows",
                va,
                &pre_burst,
            ),
            "async reply snapshot must invalidate WaveResident before returning asynchronously"
        );

        // Non-blocking poll must fail closed (roll back, not commit) when context is dead.
        ctrl.complete_event();
        serving.context_dead = true;
        assert!(serving.poll_async_reply_snapshots());
        assert!(!serving.has_pending_async_reply_snapshots());
        assert_eq!(
            serving.metrics.reply_rows_stored, 0,
            "poll must never commit an async reply snapshot when context_dead is true"
        );
        assert_eq!(serving.metrics.reply_rows_skipped, 1);
    }

    #[test]
    fn async_reply_surgical_span_invalidation_preserves_untouched_live_lanes_and_admission_resident(
    ) {
        let (mut serving, ctrl) = make_async_reply_serving();

        // Seed `WaveResident` with:
        // - finishing lane 0's `request_state_rows` span (`va_lane0`)
        // - untouched live lane 1's `request_state_rows` (`va_lane1`) and `page_tables` (`va_pt1`)
        // - `AdmissionResident` (`admission_histogram` + `admission_grammar_mask`)
        let va_lane0 = 0x1_0000_0000u64;
        let va_lane1 = 0x1_0000_0100u64;
        let va_pt1 = 0x1_0001_0000u64;
        let va_adm_hist = 0x2_0000_0000u64;
        let va_adm_mask = 0x2_0010_0000u64;
        let row0 = ember_core::stage_contract::LocalWritePayload::Bytes(vec![0x11u8; 64]);
        let row1 = ember_core::stage_contract::LocalWritePayload::Bytes(vec![0x22u8; 64]);
        let pt1 = ember_core::stage_contract::LocalWritePayload::Bytes(vec![0x33u8; 64]);
        let adm_hist = ember_core::stage_contract::LocalWritePayload::Uniform {
            byte: 0x00,
            len: 256,
        };
        let adm_mask = ember_core::stage_contract::LocalWritePayload::Uniform {
            byte: 0xFF,
            len: 256,
        };

        let mut seed_local = serving.wave_resident.begin_local_state_burst();
        assert!(seed_local.filter_local_write(
            &serving.wave_resident,
            "request_state_rows",
            va_lane0,
            &row0,
        ));
        assert!(seed_local.filter_local_write(
            &serving.wave_resident,
            "request_state_rows",
            va_lane1,
            &row1,
        ));
        assert!(seed_local.filter_local_write(&serving.wave_resident, "page_tables", va_pt1, &pt1));
        serving.wave_resident.commit_local_state_burst(seed_local);

        let mut seed_adm = serving.wave_resident.begin_admission_burst();
        assert!(seed_adm.filter_local_write("admission_histogram", va_adm_hist, &adm_hist));
        assert!(seed_adm.filter_local_write("admission_grammar_mask", va_adm_mask, &adm_mask));
        serving.wave_resident.commit_admission_burst(seed_adm);
        assert_eq!(serving.wave_resident.admission_committed_len(), 2);

        let epoch_before = serving.wave_resident.epoch();
        let non_dense_before = serving.wave_resident.non_dense_epoch();

        // Simulate real GPU Phase 2 (`burst.rs:1268`): surgical span invalidation
        // for lane 0's touched H2D copy, followed by `install_pending_async_reply_burst`
        // with `spans_already_invalidated = true`.
        let prompt0: Vec<u32> = (6000..6000 + (2 * PAGE) as u32).collect();
        let (_parent0, parent0_pages) = park_exact_parent(&mut serving, &prompt0);
        let (lane0, _c0) =
            make_finished_reply_lane(&serving, 0, prompt0, &parent0_pages, vec![55; PAGE + 16]);
        let ev = ctrl.record_event();
        serving.wave_ahead.reply_burst_mut().mark_unsynced();
        serving.wave_resident.invalidate_spans(&[(va_lane0, 0, 64)]);
        serving.install_pending_async_reply_burst(
            vec![lane0],
            Vec::new(),
            Vec::new(),
            None,
            ev,
            true,
            Vec::new(),
        );

        // Epochs must still advance to invalidate pre-packed speculative windows
        // and DenseResident.
        assert_ne!(serving.wave_resident.epoch(), epoch_before);
        assert_ne!(serving.wave_resident.non_dense_epoch(), non_dense_before);

        // Touched lane 0 span must be invalidated, while untouched live lane 1
        // and `AdmissionResident` remain warm (zero full-fleet re-upload spike).
        let mut check_local = serving.wave_resident.begin_local_state_burst();
        assert!(
            check_local.filter_local_write(
                &serving.wave_resident,
                "request_state_rows",
                va_lane0,
                &row0,
            ),
            "touched lane 0 span must be invalidated by Phase-2 invalidate_spans"
        );
        assert!(
            !check_local.filter_local_write(
                &serving.wave_resident,
                "request_state_rows",
                va_lane1,
                &row1,
            ),
            "untouched live lane 1 request_state_rows must stay resident across async reply"
        );
        assert!(
            !check_local.filter_local_write(&serving.wave_resident, "page_tables", va_pt1, &pt1),
            "untouched live lane 1 page_tables must stay resident across async reply"
        );
        assert_eq!(
            serving.wave_resident.admission_committed_len(),
            2,
            "AdmissionResident must stay warm across unrelated async reply snapshot"
        );
        let mut check_adm = serving.wave_resident.begin_admission_burst();
        assert!(!check_adm.filter_local_write("admission_histogram", va_adm_hist, &adm_hist));
        assert!(!check_adm.filter_local_write("admission_grammar_mask", va_adm_mask, &adm_mask));

        // Failure/rollback still fails closed with full `WaveResident::invalidate()`.
        ctrl.fail_event("simulated async reply failure");
        assert!(serving.poll_async_reply_snapshots());
        assert_eq!(serving.wave_resident.admission_committed_len(), 0);
        let mut after_rollback = serving.wave_resident.begin_local_state_burst();
        assert!(after_rollback.filter_local_write(
            &serving.wave_resident,
            "request_state_rows",
            va_lane1,
            &row1,
        ));
    }

    #[test]
    fn pending_async_reply_matches_input_detects_continuation_and_rejects_unrelated_sessions() {
        let (mut serving, _ctrl) = make_async_reply_serving();
        let prompt0: Vec<u32> = (7000..7000 + (2 * PAGE) as u32).collect();
        let reply0: Vec<u32> = (8000..8000 + (PAGE + 12) as u32).collect();
        let (_parent0, parent0_pages) = park_exact_parent(&mut serving, &prompt0);
        let (lane0, _c0) =
            make_finished_reply_lane(&serving, 0, prompt0.clone(), &parent0_pages, reply0.clone());
        let mut lives = Vec::new();
        let mut first_error = None;
        serving.settle_finished_lanes(vec![lane0], &mut lives, &mut first_error);
        assert!(serving.has_pending_async_reply_snapshots());

        let make_input =
            |ids: Vec<u32>, reasoning: bool, salt: Option<crate::prefix_cache::CacheSalt>| {
                let mut input = crate::serve::ChatInput {
                    ids: std::sync::Arc::new(ids),
                    budget: 16,
                    eos: EosPolicy::default(),
                    token_stops: Vec::new(),
                    sampling: ember_core::stage::Sampling::default(),
                    logprobs: None,
                    grammar: None,
                    packed_grammar: None,
                    tool: false,
                    native: None,
                    reasoning_expected: reasoning,
                    session_boundary: 0,
                    own_session_boundary: 0,
                    replay_anchor: 0,
                    structural_shared_boundary: 0,
                    exact_end_ok: true,
                    shared_head: false,
                    cache_salt: salt,
                    prefix_requirement: crate::serve::PrefixRequirement::default(),
                    images: Vec::new(),
                    audio: None,
                    media: Default::default(),
                    streaming: false,
                    include_usage: false,
                    include_timings: false,
                    continuous_usage_stats: false,
                    test: Default::default(),
                    n: 1,
                };
                input.session_boundary = input.ids.len();
                input
            };

        // Returning turn `prompt0 + reply0 + next_user` matches.
        let mut turn2 = prompt0.clone();
        turn2.extend_from_slice(&reply0);
        turn2.extend_from_slice(&[999_001, 999_002, 999_003]);
        assert!(serving.pending_async_reply_matches_input(&make_input(turn2.clone(), false, None)));

        // Exact span `prompt0 + reply0` also matches.
        let mut exact_span = prompt0.clone();
        exact_span.extend_from_slice(&reply0);
        assert!(serving.pending_async_reply_matches_input(&make_input(exact_span, false, None)));

        // Different reasoning flag or cache salt must NOT match.
        assert!(!serving.pending_async_reply_matches_input(&make_input(turn2.clone(), true, None)));
        let salt = crate::prefix_cache::CacheSalt::from_raw("tenant-other");
        assert!(!serving.pending_async_reply_matches_input(&make_input(
            turn2.clone(),
            false,
            salt
        )));

        // Requests that bypass the prefix cache must NOT trigger a synchronous drain.
        let mut bypass = make_input(turn2, false, None);
        bypass.test = TestControls::parse(
            &serde_json::json!({"ember_test": {"session_cache": false}}),
            true,
        )
        .expect("valid test controls");
        assert!(bypass.test.bypasses_cache());
        assert!(!serving.pending_async_reply_matches_input(&bypass));

        // Different session sharing only `prompt0` with different reply tail must NOT match.
        let mut fork = prompt0.clone();
        fork.extend(vec![12345u32; reply0.len() + 4]);
        assert!(!serving.pending_async_reply_matches_input(&make_input(fork, false, None)));

        // Shorter prompt than reply span must NOT match.
        assert!(!serving.pending_async_reply_matches_input(&make_input(prompt0, false, None)));
    }
}
