//! Asynchronous (`PeerTransferSync::RecordEvent`) Wide-mode cross-rank PCIe
//! BAR1 P2P prefix hydration executing on `Serving::dual_mode_p2p_stream`.
//!
//! Eliminates the 15–40 ms synchronous `cuStreamSynchronize` inter-step stall
//! when admitting deferred DP-EP joins while other lanes or peer ranks are
//! actively decoding:
//!
//! 1. **Zero-stall submission**: During active-wave deferred join admission,
//!    physical-row Wide P2P hydrations submit coalesced BAR1 P2P copies on
//!    `self.dual_mode_p2p_stream` with `PeerTransferSync::RecordEvent(ev)` and
//!    return `WidePeerHydrationStep::AsyncInFlight` immediately without calling
//!    `cuStreamSynchronize`.
//! 2. **Cross-stream GPU ordering (`self.stream` -> `dual_mode_p2p_stream`)**:
//!    Whenever `self.stream` may still have in-flight work touching the
//!    destination buffers — either async `cuMemsetD8Async` clears from
//!    `KvHygiene::ReuseAsync` OR an async `SnapshotOverflow` demotion
//!    (`cuMemcpyDtoHAsync` / `cuMemcpyDtoDAsync` reading a vacated physical hot
//!    row on `self.stream`) — `self.dual_mode_p2p_stream` waits on `self.stream`
//!    via `event_record` + `stream_wait_event` (GPU-only, zero host sync) before
//!    issuing any P2P copy onto those buffers.
//! 3. **Deadlock-free owner eviction**: Each in-flight hydration registers an
//!    [`AsyncWidePinWatcher`] on `DualModeWorldState`. If the source rank enters
//!    `retire_parked_slot_for_eviction_blocking` while the destination rank is
//!    blocked at a world barrier (`world.dp_ep_agree_step`), the source rank
//!    polls `cuEventQuery(ev)` inside `with_context_on_this_thread(dst_ctx, ..)`
//!    and releases the `WidePeerHydrationPin` as soon as the hardware DMA lands.
//! 4. **DMA-safe failure & teardown**: On any event/poll failure, destination
//!    `delta_lease` and `reserved_snapshots` are released ONLY after proving
//!    `stream_sync(p2p_stream)` succeeded; if drain fails (or during stop/drop
//!    with unproven DMA), the lease and snapshot reservation are withheld to
//!    prevent DMA use-after-free.

use std::sync::Arc;

use anyhow::Result;

use super::super::super::*;
use super::{WideHydrationDstTarget, WideHydrationResources};
use crate::dual_mode::p2p_transfer::{
    execute_pinned_wide_peer_hydration, AsyncWidePeerHydrationInFlight, PeerTransferSync,
    PointToPointTransferReceipt, WidePeerHydrationOutcome,
};
#[cfg(test)]
use crate::dual_mode::runtime::TestAsyncWideEventState;
use crate::dual_mode::runtime::{AsyncWidePinSettle, AsyncWidePinWatcher, DualModeWorldState};
#[cfg(test)]
use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
use crate::dual_mode::transfer::CudaPeerBackend;
#[cfg(test)]
use crate::dual_mode::transfer::PeerCopyBackend;
use crate::prefix_cache::{PackageIdentity, StateArm};
use crate::serve::snapshot_overflow::{RowAt, SnapshotOverflow};
use crate::session_cache::BlockChain;

#[cfg(test)]
struct TestAsyncEventBackend<'a> {
    inner: &'a MockVramPeerBackend,
    events: &'a TestAsyncWideEventState,
}

#[cfg(test)]
impl PeerCopyBackend for TestAsyncEventBackend<'_> {
    fn copy_peer_async(
        &self,
        dst_rank: usize,
        stream: u64,
        dst_va: u64,
        dst_ctx: u64,
        src_va: u64,
        src_ctx: u64,
        bytes: usize,
    ) -> Result<()> {
        self.inner
            .copy_peer_async(dst_rank, stream, dst_va, dst_ctx, src_va, src_ctx, bytes)
    }

    fn copy_dtod_async(
        &self,
        rank: usize,
        stream: u64,
        dst_va: u64,
        src_va: u64,
        bytes: usize,
    ) -> Result<()> {
        self.inner
            .copy_dtod_async(rank, stream, dst_va, src_va, bytes)
    }

    fn copy_htod_async(
        &self,
        dst_rank: usize,
        stream: u64,
        dst_va: u64,
        dst_ctx: u64,
        src_host_va: u64,
        bytes: usize,
    ) -> Result<()> {
        self.inner
            .copy_htod_async(dst_rank, stream, dst_va, dst_ctx, src_host_va, bytes)
    }

    fn stream_sync(&self, rank: usize, stream: u64) -> Result<()> {
        self.events.check_stream_sync()?;
        self.inner.stream_sync(rank, stream)
    }

    fn event_record(&self, rank: usize, event: u64, stream: u64) -> Result<()> {
        self.inner.event_record(rank, event, stream)?;
        self.events.record_event(rank, event, stream);
        Ok(())
    }

    fn stream_wait_event(&self, rank: usize, stream: u64, event: u64) -> Result<()> {
        self.events.check_stream_wait(rank, stream, event)?;
        self.inner.stream_wait_event(rank, stream, event)
    }
}

/// Result of attempting Wide cross-rank P2P prefix hydration for a deferred
/// DP-EP join.
pub(in crate::serve) enum WidePeerHydrationStep {
    /// Hydration either completed synchronously, completed asynchronously on a
    /// prior step, or was declined/unneeded; caller may admit the join now.
    Ready {
        hydrated: bool,
        cached_lookup: Option<crate::serve::CachedResidentLookup>,
    },
    /// An asynchronous Wide P2P hydration is in flight on
    /// `Serving::dual_mode_p2p_stream`; caller must keep this join queued in
    /// `deferred_joins` so the wave proceeds without stalling `dp_ep_agree_step`.
    AsyncInFlight,
}

/// Maximum concurrent in-flight asynchronous Wide P2P prefix hydrations per
/// rank. Every entry owns a distinct completion event on the shared
/// `dual_mode_p2p_stream`, so concurrent deferred joins can submit their BAR1
/// copies back-to-back instead of serializing one per wave.
pub(crate) const MAX_ASYNC_WIDE_HYDRATIONS: usize = 8;
/// Maximum completed hydration input keys retained until their waiting join
/// re-enters admission (drop oldest if a disconnected join never consumes).
const MAX_COMPLETED_ASYNC_HYDRATION_KEYS: usize = 64;

/// Per-rank slots owning in-flight asynchronous Wide P2P prefix hydrations on
/// `Serving::dual_mode_p2p_stream`.
#[derive(Default)]
pub(in crate::serve) struct AsyncWideHydrationSlot {
    pending: Vec<PendingAsyncWidePeerHydration>,
    /// `(input.ids.as_ptr() as usize, input.ids.len())` of committed async
    /// hydrations, consumed once when the waiting deferred join re-enters
    /// admission so `lane.per_request.peer_hydrated` stays accurate.
    completed_input_keys: Vec<(usize, usize)>,
}

pub(super) struct PendingAsyncWidePeerHydration {
    pub(super) dm: Arc<DualModeWorldState>,
    pub(super) watcher: Arc<AsyncWidePinWatcher>,
    pub(super) p2p_stream: u64,
    pub(super) dst_slot_i64: i64,
    pub(super) parent_slot: Option<i64>,
    pub(super) pinned_parent_slot: Option<i64>,
    pub(super) delta_lease: Option<ember_core::PageLease>,
    pub(super) src_rank: usize,
    pub(super) src_checkpoint_id: u64,
    pub(super) hit_tokens: usize,
    pub(super) hit_blocks: usize,
    pub(super) state_arm: StateArm,
    pub(super) capacity_pages: Option<u64>,
    pub(super) key: PackageIdentity,
    pub(super) store_chain: Arc<BlockChain>,
    pub(super) waiting_input_key: (usize, usize),
    /// Completion event recorded after this hydration's copies on
    /// `p2p_stream`.
    pub(super) event: u64,
    /// True when `event` was created for this pending hydration and must be
    /// destroyed once settled; false when it reuses `dual_mode_phase1_event`.
    pub(super) owns_event: bool,
}

impl Serving {
    #[inline]
    pub(in crate::serve) fn has_pending_async_wide_peer_hydration(&self) -> bool {
        !self.wide_p2p_async.pending.is_empty()
    }

    #[inline]
    pub(super) fn has_async_wide_hydration_capacity(&self) -> bool {
        self.wide_p2p_async.pending.len() < MAX_ASYNC_WIDE_HYDRATIONS
    }

    #[inline]
    pub(super) fn pending_async_hydration_matches_input(&self, input_key: (usize, usize)) -> bool {
        self.wide_p2p_async
            .pending
            .iter()
            .any(|p| p.waiting_input_key == input_key)
    }

    #[inline]
    pub(super) fn take_completed_async_hydration_match(
        &mut self,
        input_key: (usize, usize),
    ) -> bool {
        let keys = &mut self.wide_p2p_async.completed_input_keys;
        if let Some(pos) = keys.iter().position(|&k| k == input_key) {
            keys.remove(pos);
            true
        } else {
            false
        }
    }

    #[inline]
    fn record_completed_async_hydration(&mut self, input_key: (usize, usize)) {
        let keys = &mut self.wide_p2p_async.completed_input_keys;
        if let Some(pos) = keys.iter().position(|&k| k == input_key) {
            keys.remove(pos);
        }
        keys.push(input_key);
        if keys.len() > MAX_COMPLETED_ASYNC_HYDRATION_KEYS {
            let drop = keys.len() - MAX_COMPLETED_ASYNC_HYDRATION_KEYS;
            keys.drain(..drop);
        }
    }

    /// Allocate a completion event for one async hydration. The first pending
    /// borrows the boot-time `dual_mode_phase1_event` (without clearing the
    /// field, so `Serving` always retains ownership of its boot handle);
    /// additional concurrent slots create their own event.
    fn allocate_async_wide_event(&mut self) -> Result<(u64, bool)> {
        if let Some(event) = self.dual_mode_phase1_event {
            if !self.wide_p2p_async.pending.iter().any(|p| !p.owns_event) {
                return Ok((event, false));
            }
        }
        if self.s.session.is_some() {
            let event = self.s.cuda.event_create_disable_timing()?;
            return Ok((event, true));
        }
        #[cfg(test)]
        {
            let base = self
                .dual_mode_p2p_stream
                .unwrap_or(0x1000)
                .wrapping_add(0x1000);
            let mut event = base;
            while self.wide_p2p_async.pending.iter().any(|p| p.event == event)
                || self.dual_mode_phase1_event == Some(event)
            {
                event = event.wrapping_add(1);
            }
            Ok((event, true))
        }
        #[cfg(not(test))]
        {
            anyhow::bail!("CUDA session unavailable for async Wide P2P event allocation")
        }
    }

    fn release_async_wide_event(&mut self, event: u64, owns_event: bool) {
        if !owns_event {
            return;
        }
        if self.s.session.is_some() && !self.context_dead {
            let _ = self.s.cuda.event_destroy(event);
        }
    }

    /// Build a cross-context completion poller used by owner-rank eviction
    /// retirement (`retire_parked_slot_for_eviction_blocking`, etc.) to settle
    /// completed async Wide P2P hydrations without waiting on `dst_rank`'s
    /// host thread.
    pub(in crate::serve) fn peer_wide_event_poller<'a>(
        &'a self,
        dm: &'a DualModeWorldState,
    ) -> impl FnMut(usize, u64, u64) -> Result<bool> + 'a {
        #[cfg(test)]
        let has_test_backend = dm.test_backend().is_some();
        #[cfg(not(test))]
        let _ = dm;
        move |_dst_rank: usize, dst_ctx: u64, event: u64| {
            #[cfg(test)]
            if has_test_backend {
                return dm.test_async_wide_events().event_query(_dst_rank, event);
            }
            if self.s.session.is_none() || self.context_dead || dst_ctx == 0 || event == 0 {
                return Ok(false);
            }
            // SAFETY: Every registered `AsyncWidePinWatcher` is unregistered
            // and its `state` mutex acquired inside `drain_async_wide_peer_hydration_blocking`
            // / `abort_async_wide_peer_hydration_for_stop` before `dst_rank`
            // can destroy `event` or drop `Session` (`Cuda` context `dst_ctx`).
            // This closure runs while `watcher.state` is locked, so `dst_ctx`
            // and `event` stay live for the full duration of `cuEventQuery`.
            unsafe {
                ember_cuda::with_context_on_this_thread(dst_ctx, || self.s.cuda.event_query(event))?
            }
        }
    }

    pub(super) fn install_pending_async_wide_peer_hydration(
        &mut self,
        pending: PendingAsyncWidePeerHydration,
    ) {
        pending
            .dm
            .register_async_wide_pin_watcher(Arc::clone(&pending.watcher));
        self.wide_p2p_async.pending.push(pending);
    }

    /// Execute one validated, resource-leased Wide P2P prefix hydration either
    /// asynchronously (`PeerTransferSync::RecordEvent` on `dual_mode_p2p_stream`
    /// for physical destinations during active waves) or synchronously
    /// (`PeerTransferSync::StreamSync` on `self.stream`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_or_submit_wide_peer_hydration(
        &mut self,
        dm: &Arc<DualModeWorldState>,
        pinned: crate::dual_mode::runtime::PinnedWidePeerHydration,
        memory: &Arc<crate::dual_mode::transfer::PeerMemoryTable>,
        #[cfg(test)] test_backend: &Option<
            Arc<crate::dual_mode::transfer::test_vram::MockVramPeerBackend>,
        >,
        mut resources: WideHydrationResources,
        dst_target: WideHydrationDstTarget,
        dst_slot_i64: i64,
        parent_slot: Option<i64>,
        delta_lease: Option<ember_core::PageLease>,
        had_dirty_pages: bool,
        hit_tokens: usize,
        hit_blocks: usize,
        state_arm: StateArm,
        page_tokens: usize,
        boot: &PrefixBoot,
        input: &ChatInput,
        local_chain: &Arc<BlockChain>,
        allow_async: bool,
        async_in_flight: &mut bool,
    ) -> (bool, Option<crate::serve::CachedResidentLookup>) {
        let src_rank = pinned.pin.owner_rank();
        let src_snapshot_row = pinned.pin.snapshot_row();
        let src_checkpoint_id = pinned.pin.checkpoint_id();

        let Some(key) = store_key_with_salt_shared(
            boot,
            &input.ids,
            input.reasoning_expected,
            &self.render,
            hit_tokens,
            input.cache_salt,
        ) else {
            drop(delta_lease);
            drop(pinned);
            self.reserved_snapshots.remove(&dst_slot_i64);
            return (false, None);
        };
        let store_chain = if local_chain.domain() == key.domain_digest() {
            if hit_tokens == input.ids.len() {
                Arc::clone(local_chain)
            } else {
                local_chain
                    .extend_from_prefix(key.prefix.tokens.as_slice(), hit_tokens)
                    .map(Arc::new)
                    .unwrap_or_else(|| {
                        crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                            &self.prompt_tokens,
                            key.prefix.tokens.as_slice(),
                            page_tokens,
                            key.domain_digest(),
                        )
                    })
            }
        } else {
            crate::prompt_token_cache::PromptTokenCache::chain_for_mutex(
                &self.prompt_tokens,
                key.prefix.tokens.as_slice(),
                page_tokens,
                key.domain_digest(),
            )
        };

        let async_p2p_stream = (allow_async
            && matches!(dst_target, WideHydrationDstTarget::Physical { .. })
            && self.has_async_wide_hydration_capacity()
            && !self.pending_async_hydration_matches_input((
                input.ids.as_ptr() as usize,
                input.ids.len(),
            ))
            && !dm.mirror_in_flight())
        .then_some(self.dual_mode_p2p_stream)
        .flatten();
        let async_handles = async_p2p_stream.and_then(|p2p_stream| {
            self.allocate_async_wide_event()
                .ok()
                .map(|(event, owns_event)| (p2p_stream, event, owns_event))
        });

        let (transfer_stream, transfer_sync, pinned_parent_slot, async_event) =
            if let Some((p2p_stream, event, owns_event)) = async_handles {
                let pinned_parent = if let Some(ps) = parent_slot {
                    let Some(idx) = self.cached_slot_deque_index_matching(ps, |e| !e.poisoned)
                    else {
                        self.release_async_wide_event(event, owns_event);
                        drop(delta_lease);
                        drop(pinned);
                        self.reserved_snapshots.remove(&dst_slot_i64);
                        return (false, None);
                    };
                    self.cached.mutate_metadata_at(
                        idx,
                        &mut self.resident_chain_index,
                        crate::serve::CachedPrefix::claim_reader,
                    );
                    Some(ps)
                } else {
                    None
                };
                // Order `p2p_stream` strictly after `self.stream` on GPU (zero
                // host sync) before issuing BAR1 P2P copies whenever
                // `self.stream` may still own in-flight work touching the
                // destination buffers:
                // 1. Under `KvHygiene::ReuseAsync`, `clear_lease_pages` enqueued
                //    async `cuMemsetD8Async` onto `self.stream`.
                // 2. When `dst_target` was vacated by `demote_for_room_in` (or
                //    an earlier async overflow demotion on `self.stream` has
                //    not yet settled), `self.stream` may still be reading
                //    `Pool(row)` via `cuMemcpyDtoHAsync` / `cuMemcpyDtoDAsync`;
                //    overwriting `Pool(row)` on `p2p_stream` without this fence
                //    causes a cross-stream WAR race that corrupts the demoted
                //    overflow row (`restore1 status 3, error 72`).
                let demoted_hot_row = matches!(
                    dst_target,
                    WideHydrationDstTarget::Physical { demoted: true, .. }
                );
                if !demoted_hot_row {
                    let _ = self.poll_wide_parked_overflow_epoch();
                }
                let has_unsettled_overflow = demoted_hot_row
                    || self
                        .overflow
                        .as_ref()
                        .is_some_and(SnapshotOverflow::has_unsettled_writes);
                let needs_self_stream_fence = (had_dirty_pages
                    && !self.hygiene.fences_reuse_clear())
                    || has_unsettled_overflow;
                if needs_self_stream_fence {
                    let fence_res: Result<()> = {
                        #[cfg(test)]
                        {
                            if let Some(mock) = test_backend.as_ref() {
                                let wrapped = TestAsyncEventBackend {
                                    inner: mock.as_ref(),
                                    events: dm.test_async_wide_events(),
                                };
                                wrapped
                                    .event_record(self.rank, event, self.stream)
                                    .and_then(|()| {
                                        wrapped.stream_wait_event(self.rank, p2p_stream, event)
                                    })
                            } else {
                                self.s
                                    .cuda
                                    .event_record(event, self.stream)
                                    .and_then(|()| self.s.cuda.stream_wait_event(p2p_stream, event))
                            }
                        }
                        #[cfg(not(test))]
                        {
                            self.s
                                .cuda
                                .event_record(event, self.stream)
                                .and_then(|()| self.s.cuda.stream_wait_event(p2p_stream, event))
                        }
                    };
                    if let Err(err) = fence_res {
                        serve_err!(
                        "[  warn  ] Async Wide P2P self.stream fence failed on rank {}: {err:#}",
                        self.rank
                    );
                        self.release_async_wide_event(event, owns_event);
                        if let Some(ps) = pinned_parent {
                            self.release_cached_pins(&[ps]);
                        }
                        drop(delta_lease);
                        drop(pinned);
                        self.reserved_snapshots.remove(&dst_slot_i64);
                        return (false, None);
                    }
                }
                (
                    p2p_stream,
                    PeerTransferSync::RecordEvent(event),
                    pinned_parent,
                    Some((event, owns_event)),
                )
            } else {
                (self.stream, PeerTransferSync::StreamSync, None, None)
            };

        let transfer_res: Result<WidePeerHydrationOutcome> = {
            #[cfg(test)]
            {
                if let Some(mock) = test_backend.as_ref() {
                    let wrapped = TestAsyncEventBackend {
                        inner: mock.as_ref(),
                        events: dm.test_async_wide_events(),
                    };
                    execute_pinned_wide_peer_hydration(
                        dm,
                        pinned,
                        memory,
                        transfer_stream,
                        transfer_sync,
                        &wrapped,
                        &mut resources,
                    )
                } else {
                    let backend = CudaPeerBackend::new(self.rank, &self.s.cuda);
                    execute_pinned_wide_peer_hydration(
                        dm,
                        pinned,
                        memory,
                        transfer_stream,
                        transfer_sync,
                        &backend,
                        &mut resources,
                    )
                }
            }
            #[cfg(not(test))]
            {
                let backend = CudaPeerBackend::new(self.rank, &self.s.cuda);
                execute_pinned_wide_peer_hydration(
                    dm,
                    pinned,
                    memory,
                    transfer_stream,
                    transfer_sync,
                    &backend,
                    &mut resources,
                )
            }
        };

        let receipt = match transfer_res {
            Ok(WidePeerHydrationOutcome::Completed(receipt)) => {
                if let Some((event, owns_event)) = async_event {
                    self.release_async_wide_event(event, owns_event);
                }
                receipt
            }
            Ok(WidePeerHydrationOutcome::AsyncInFlight(guard)) => {
                if let PeerTransferSync::RecordEvent(event) = transfer_sync {
                    let (event, owns_event) = async_event.unwrap_or((event, true));
                    let dst_ctx = if self.s.session.is_some() {
                        self.s.cuda.context_handle()
                    } else {
                        memory.rank_memory(self.rank).map_or(0, |m| m.context)
                    };
                    let watcher = AsyncWidePinWatcher::new(
                        src_rank,
                        src_snapshot_row,
                        self.rank,
                        dst_ctx,
                        event,
                        guard,
                    );
                    self.install_pending_async_wide_peer_hydration(PendingAsyncWidePeerHydration {
                        dm: Arc::clone(dm),
                        watcher,
                        p2p_stream: transfer_stream,
                        dst_slot_i64,
                        parent_slot,
                        pinned_parent_slot,
                        delta_lease,
                        src_rank,
                        src_checkpoint_id,
                        hit_tokens,
                        hit_blocks,
                        state_arm,
                        capacity_pages: boot.capacity_pages,
                        key,
                        store_chain,
                        waiting_input_key: (input.ids.as_ptr() as usize, input.ids.len()),
                        event,
                        owns_event,
                    });
                    *async_in_flight = true;
                    return (false, None);
                }
                guard.abort();
                if let Some((event, owns_event)) = async_event {
                    self.release_async_wide_event(event, owns_event);
                }
                if let Some(ps) = pinned_parent_slot {
                    self.release_cached_pins(&[ps]);
                }
                drop(delta_lease);
                self.reserved_snapshots.remove(&dst_slot_i64);
                return (false, None);
            }
            Err(err) => {
                serve_err!(
                    "[  warn  ] Wide P2P hydration rank {} <- rank {} ({hit_tokens} tok) rolled back: {err:#}",
                    self.rank,
                    src_rank
                );
                if let Some((event, owns_event)) = async_event {
                    self.release_async_wide_event(event, owns_event);
                }
                if let Some(ps) = pinned_parent_slot {
                    self.release_cached_pins(&[ps]);
                }
                let drained = if self.s.session.is_some() {
                    !self.context_dead && self.s.cuda.stream_sync(transfer_stream).is_ok()
                } else {
                    true
                };
                if drained {
                    drop(delta_lease);
                    self.reserved_snapshots.remove(&dst_slot_i64);
                } else {
                    std::mem::forget(delta_lease);
                    self.abandoned_launch = true;
                }
                return (false, None);
            }
        };

        // `execute_pinned_wide_peer_hydration(..., StreamSync)` just synchronized
        // `self.stream`, proving every earlier async overflow write has landed.
        self.note_overflow_stream_synced();
        // When hydrating through the carved physical transfer row into a virtual
        // overflow destination, move the sealed state row off `transfer_row` on
        // `self.stream` before inserting `virtual_slot` into `self.cached`.
        if let WideHydrationDstTarget::VirtualViaTransfer {
            virtual_slot,
            transfer_row,
        } = dst_target
        {
            if let Err(err) =
                self.overflow_copy(RowAt::Overflow(virtual_slot), RowAt::Pool(transfer_row))
            {
                serve_err!(
                    "[  warn  ] Wide P2P hydration rank {} <- rank {} ({hit_tokens} tok) \
                     virtual overflow copy {transfer_row} -> {virtual_slot} failed: {err:#}",
                    self.rank,
                    src_rank
                );
                drop(delta_lease);
                self.reserved_snapshots.remove(&dst_slot_i64);
                return (false, None);
            }
        }

        let stored = self.commit_hydrated_wide_peer_checkpoint(
            receipt,
            dst_slot_i64,
            parent_slot,
            pinned_parent_slot,
            delta_lease,
            src_checkpoint_id,
            hit_blocks,
            state_arm,
            boot.capacity_pages,
            key,
            store_chain,
        );
        (stored, None)
    }

    /// Commit one completed Wide P2P prefix hydration (`receipt`) into
    /// `self.cached`, release any temporary parent reader pin and snapshot
    /// reservation, and publish updated parked checkpoints into
    /// `DualModeWorldState`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn commit_hydrated_wide_peer_checkpoint(
        &mut self,
        receipt: PointToPointTransferReceipt,
        dst_slot_i64: i64,
        parent_slot: Option<i64>,
        pinned_parent_slot: Option<i64>,
        mut delta_lease: Option<ember_core::PageLease>,
        src_checkpoint_id: u64,
        hit_blocks: usize,
        state_arm: StateArm,
        capacity_pages: Option<u64>,
        key: PackageIdentity,
        store_chain: Arc<BlockChain>,
    ) -> bool {
        let parent_still_valid = parent_slot.is_none_or(|ps| {
            self.cached_entry_by_slot_matching(ps, |e| !e.poisoned)
                .is_some()
        });
        if !parent_still_valid {
            drop(delta_lease);
            if let Some(ps) = pinned_parent_slot {
                self.release_cached_pins(&[ps]);
            }
            self.reserved_snapshots.remove(&dst_slot_i64);
            return false;
        }
        let composed_pages: Vec<i32> = receipt.dst_page_table.iter().map(|&p| p as i32).collect();
        let page_base = composed_pages.first().copied().map_or(0, i64::from);
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let evictions_before = self.prefix_hook.metrics().evictions;
        let now_ms = self.cache_now_ms();
        let outcome = insert_checkpoint_releasing_with_victims_and_chain(
            &mut self.cached,
            self.page_tokens,
            capacity_pages,
            Some(&self.continuations),
            now_ms,
            key,
            dst_slot_i64,
            parent_slot,
            page_base,
            composed_pages,
            delta_lease.as_mut(),
            0,
            hit_blocks,
            state_arm,
            CHECKPOINTS_PER_CONVERSATION,
            &mut self.prefix_seq,
            &mut self.prefix_hook,
            &mut released,
            &mut victims,
            Some(store_chain),
        );
        let stored = matches!(outcome, StoreOutcome::Stored);
        if stored {
            if let Some(entry) = self.cached.front().filter(|e| e.slot == dst_slot_i64) {
                self.wide_p2p_hydrated_sources
                    .insert(entry.seq, src_checkpoint_id);
            }
            let alias = self.snapshot_alias(dst_slot_i64);
            self.claim_cached_snapshot(dst_slot_i64, alias);
        }
        self.park_policy_victims(&mut victims);
        self.clear_released_entries_caused(victims, "capacity");
        self.clear_released_entries_caused(released, "wide_p2p_hydration");
        if self.session_cache {
            self.metrics.session_evictions +=
                self.prefix_hook.metrics().evictions - evictions_before;
        }
        if let Some(ps) = pinned_parent_slot {
            self.release_cached_pins(&[ps]);
        }
        self.reserved_snapshots.remove(&dst_slot_i64);
        if stored {
            self.sync_wide_parked_checkpoints_if_dirty();
        }
        stored
    }

    fn rollback_failed_async_wide_peer_hydration(
        &mut self,
        pending: PendingAsyncWidePeerHydration,
        err: &str,
        guard: Option<AsyncWidePeerHydrationInFlight>,
    ) {
        serve_err!(
            "[  warn  ] Async Wide P2P hydration rank {} <- rank {} ({} tok) failed: {err}",
            self.rank,
            pending.src_rank,
            pending.hit_tokens
        );
        let drained = {
            #[cfg(test)]
            {
                if let Some(mock) = pending.dm.test_backend() {
                    pending
                        .dm
                        .test_async_wide_events()
                        .check_stream_sync()
                        .and_then(|()| mock.stream_sync(self.rank, pending.p2p_stream))
                        .is_ok()
                } else if self.s.session.is_some() && !self.context_dead {
                    self.s.cuda.stream_sync(pending.p2p_stream).is_ok()
                } else {
                    false
                }
            }
            #[cfg(not(test))]
            {
                if self.s.session.is_some() && !self.context_dead {
                    self.s.cuda.stream_sync(pending.p2p_stream).is_ok()
                } else {
                    false
                }
            }
        };
        // Release any still-held source pin AFTER attempting `stream_sync` so
        // transient event-query errors drain `p2p_stream` before the source
        // rank can reclaim its KV pages, while still unblocking sibling ranks
        // on fatal device/context errors.
        if let Some(g) = guard {
            g.abort();
        }
        if drained {
            drop(pending.delta_lease);
            self.reserved_snapshots.remove(&pending.dst_slot_i64);
        } else {
            // Unproven DMA: keep destination VRAM pages and snapshot row
            // withheld so no subsequent allocation can overwrite or read memory
            // that an in-flight BAR1 P2P copy might still touch.
            std::mem::forget(pending.delta_lease);
            self.abandoned_launch = true;
        }
        if let Some(ps) = pending.pinned_parent_slot {
            self.release_cached_pins(&[ps]);
        }
    }

    /// Non-blocking wave-boundary poll: if an async Wide P2P prefix hydration
    /// is in flight and its GPU completion event has signaled, commit the
    /// materialized `CachedPrefix` into `self.cached` and release its slot.
    ///
    /// Returns `true` if a pending hydration settled (committed or rolled back).
    pub(in crate::serve) fn poll_async_wide_peer_hydration(&mut self) -> bool {
        let mut settled_any = false;
        let mut index = 0usize;
        while index < self.wide_p2p_async.pending.len() {
            let pending_ref = &self.wide_p2p_async.pending[index];
            #[cfg(test)]
            let has_test_backend = pending_ref.dm.test_backend().is_some();
            let has_session = self.s.session.is_some();
            let context_dead = self.context_dead;
            let settle = pending_ref.watcher.try_take_settled(|_dst_rank, _ctx, ev| {
                #[cfg(test)]
                if has_test_backend {
                    if context_dead {
                        anyhow::bail!("context dead during async wide peer hydration poll");
                    }
                    return pending_ref
                        .dm
                        .test_async_wide_events()
                        .event_query(_dst_rank, ev);
                }
                if has_session && !context_dead {
                    self.s.cuda.event_query(ev)
                } else if context_dead {
                    anyhow::bail!("context dead during async wide peer hydration poll")
                } else {
                    anyhow::bail!("CUDA session unavailable during async wide peer hydration poll")
                }
            });
            if matches!(settle, AsyncWidePinSettle::InFlight) {
                index += 1;
                continue;
            }
            let pending = self.wide_p2p_async.pending.remove(index);
            let (event, owns_event) = (pending.event, pending.owns_event);
            pending
                .dm
                .unregister_async_wide_pin_watcher(&pending.watcher);
            match settle {
                AsyncWidePinSettle::Completed(receipt) => {
                    let input_key = pending.waiting_input_key;
                    let stored = self.commit_hydrated_wide_peer_checkpoint(
                        receipt,
                        pending.dst_slot_i64,
                        pending.parent_slot,
                        pending.pinned_parent_slot,
                        pending.delta_lease,
                        pending.src_checkpoint_id,
                        pending.hit_blocks,
                        pending.state_arm,
                        pending.capacity_pages,
                        pending.key,
                        pending.store_chain,
                    );
                    if stored {
                        self.record_completed_async_hydration(input_key);
                    }
                }
                AsyncWidePinSettle::Failed { err, guard } => {
                    self.rollback_failed_async_wide_peer_hydration(pending, &err, guard);
                }
                AsyncWidePinSettle::InFlight => unreachable!(),
            }
            self.release_async_wide_event(event, owns_event);
            settled_any = true;
        }
        settled_any
    }

    /// Bounded, stop-observing WaitJoin helper: poll once, and if a hydration
    /// is still in flight, poll the oldest pending completion event (copies are
    /// FIFO on `dual_mode_p2p_stream`) through `ember_cuda::poll_within` (25 µs
    /// tight spin + <= 125 µs backoff, bounded by `max_wait`, immediately
    /// observing `shutdown::requested()`) instead of sleeping a flat 1 ms
    /// quantum or blocking unboundedly in `cuEventSynchronize`.
    /// Returns true when at least one pending hydration settled.
    pub(in crate::serve) fn wait_async_wide_peer_hydration_event(
        &mut self,
        max_wait: std::time::Duration,
    ) -> bool {
        if self.poll_async_wide_peer_hydration() {
            return true;
        }
        let Some((event, dm)) = self
            .wide_p2p_async
            .pending
            .first()
            .map(|p| (p.event, Arc::clone(&p.dm)))
        else {
            return false;
        };
        #[cfg(test)]
        let has_test_backend = dm.test_backend().is_some();
        #[cfg(not(test))]
        let has_test_backend = {
            let _ = &dm;
            false
        };
        if has_test_backend {
            #[cfg(test)]
            let _ = dm.test_async_wide_events().event_sync(self.rank, event);
        } else if self.s.session.is_some() && !self.context_dead {
            let _ = ember_cuda::poll_within(
                || self.s.cuda.event_query(event),
                max_wait,
                crate::serve::shutdown::requested,
            );
        } else if self.s.session.is_none() {
            std::thread::yield_now();
            return false;
        }
        self.poll_async_wide_peer_hydration()
    }

    /// Blocking drain called before reusing `dual_mode_p2p_stream` /
    /// `dual_mode_phase1_event`, ending or aborting an epoch, or dropping
    /// `Serving`. Unregisters the pin watcher first and synchronizes its mutex
    /// so no sibling thread can access `dst_ctx` or `event` afterwards.
    pub(in crate::serve) fn drain_async_wide_peer_hydration_blocking(&mut self) {
        while !self.wide_p2p_async.pending.is_empty() {
            let pending = self.wide_p2p_async.pending.remove(0);
            let (event, owns_event) = (pending.event, pending.owns_event);
            pending
                .dm
                .unregister_async_wide_pin_watcher(&pending.watcher);
            #[cfg(test)]
            let has_test_backend = pending.dm.test_backend().is_some();
            let has_session = self.s.session.is_some();
            let context_dead = self.context_dead;
            let settle = pending
                .watcher
                .force_finish_blocking(|_dst_rank, _ctx, ev| {
                    #[cfg(test)]
                    if has_test_backend {
                        if context_dead {
                            anyhow::bail!("context dead during async wide peer hydration drain");
                        }
                        return pending
                            .dm
                            .test_async_wide_events()
                            .event_sync(_dst_rank, ev);
                    }
                    if has_session && !context_dead {
                        self.s.cuda.event_sync(ev)
                    } else if context_dead {
                        anyhow::bail!("context dead during async wide peer hydration drain")
                    } else {
                        anyhow::bail!(
                            "CUDA session unavailable during async wide peer hydration drain"
                        )
                    }
                });
            match settle {
                AsyncWidePinSettle::Completed(receipt) => {
                    if crate::serve::shutdown::requested() || self.context_dead {
                        drop(pending.delta_lease);
                        if let Some(ps) = pending.pinned_parent_slot {
                            self.release_cached_pins(&[ps]);
                        }
                        self.reserved_snapshots.remove(&pending.dst_slot_i64);
                    } else {
                        let input_key = pending.waiting_input_key;
                        let stored = self.commit_hydrated_wide_peer_checkpoint(
                            receipt,
                            pending.dst_slot_i64,
                            pending.parent_slot,
                            pending.pinned_parent_slot,
                            pending.delta_lease,
                            pending.src_checkpoint_id,
                            pending.hit_blocks,
                            pending.state_arm,
                            pending.capacity_pages,
                            pending.key,
                            pending.store_chain,
                        );
                        if stored {
                            self.record_completed_async_hydration(input_key);
                        }
                    }
                }
                AsyncWidePinSettle::Failed { err, guard } => {
                    self.rollback_failed_async_wide_peer_hydration(pending, &err, guard);
                }
                AsyncWidePinSettle::InFlight => unreachable!(),
            }
            self.release_async_wide_event(event, owns_event);
        }
    }

    /// Stop/shutdown abort path used by `Drop for Serving` when
    /// `shutdown::requested() || self.context_dead`: releases any held peer pin
    /// immediately and leaks the unproven destination `delta_lease`.
    pub(in crate::serve) fn abort_async_wide_peer_hydration_for_stop(&mut self) {
        while !self.wide_p2p_async.pending.is_empty() {
            let pending = self.wide_p2p_async.pending.remove(0);
            pending
                .dm
                .unregister_async_wide_pin_watcher(&pending.watcher);
            pending.watcher.force_abort_for_stop();
            std::mem::forget(pending.delta_lease);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::super::tests::{
        make_mock_world, make_text_input, make_wide_serving, park_checkpoint_with_vram_pattern,
        read_kv_page, read_state_row, PAGE_TOKENS,
    };
    use super::*;

    fn make_batch_lane(tokens: Vec<u32>) -> BatchLane {
        BatchLane {
            input: make_text_input(tokens, None),
            session: None,
            req: Arc::new(serde_json::json!({})),
            reply: crate::serve::LaneReply::Chat,
            stamp: crate::serve::RequestStamp::now(),
            precomputed_local_chain: None,
            precomputed_dm_chain: None,
        }
    }

    #[test]
    fn async_wide_p2p_hydration_defers_without_stream_sync_and_commits_on_event_completion() {
        let (world, table, backend) = make_mock_world(2);
        let dm = world.dual_mode_arc().expect("dm");
        let events = dm.test_async_wide_events();
        events.set_defer_recorded_events(true);

        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.dual_mode_p2p_stream = Some(0x1001);
        r1.dual_mode_phase1_event = Some(0x2001);

        let prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 1_000 + i).collect();
        let src_slot = 5i64;
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0, &table, &backend, &prefix, src_slot, None, 0x41,
        );
        assert_eq!(dm.parked_checkpoint_count(), 1);

        let mut prompt = prefix.clone();
        prompt.extend((0..256u32).map(|i| 90_000 + i));
        let lane = make_batch_lane(prompt);

        // Active-wave deferred join admission submits async BAR1 P2P on
        // `dual_mode_p2p_stream` with zero blocking `stream_sync`.
        let step = r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true);
        assert!(
            matches!(step, WidePeerHydrationStep::AsyncInFlight),
            "active-wave hydration must return AsyncInFlight instead of blocking"
        );
        assert_eq!(
            events.stream_sync_count(),
            0,
            "async Wide P2P hydration must not call stream_sync on admission"
        );
        assert_eq!(events.event_record_count(), 1);
        assert_eq!(dm.wide_peer_hydration_stats().async_in_flight_submitted, 1);
        assert!(r1.has_pending_async_wide_peer_hydration());
        assert!(
            r0.is_slot_p2p_pinned(src_slot),
            "source checkpoint must remain P2P-pinned while async DMA is in flight"
        );
        assert!(
            r1.cached.is_empty(),
            "destination checkpoint must not publish into self.cached before DMA completes"
        );

        // Polling while GPU event is still pending is a non-blocking no-op, and
        // re-probing the same queued join exits in O(1) without double-counting attempts.
        let attempts_after_submit = dm.wide_peer_hydration_stats().attempts;
        assert!(!r1.poll_async_wide_peer_hydration());
        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        assert_eq!(
            dm.wide_peer_hydration_stats().attempts,
            attempts_after_submit,
            "re-probing the waiting join must not double-count hydration attempts"
        );
        assert_eq!(events.event_record_count(), 1);

        // Unrelated cold join must still admit immediately while `lane` hydrates.
        let cold_prompt: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32)
            .map(|i| 500_000 + i)
            .collect();
        let cold_lane = make_batch_lane(cold_prompt);
        assert!(
            matches!(
                r1.try_hydrate_wide_peer_prefix_for_lane_async(&cold_lane, &[], true),
                WidePeerHydrationStep::Ready {
                    hydrated: false,
                    ..
                }
            ),
            "unrelated cold join must not block behind an in-flight async hydration"
        );

        // Signal GPU completion event; next wave-boundary poll commits into `r1.cached`.
        events.complete_event(1, 0x2001);
        assert!(r1.poll_async_wide_peer_hydration());
        assert!(!r1.has_pending_async_wide_peer_hydration());
        assert!(
            !r0.is_slot_p2p_pinned(src_slot),
            "source pin must release once async hydration completes"
        );
        assert_eq!(r1.cached.len(), 1);
        assert_eq!(dm.wide_peer_hydration_stats().hits, 1);
        assert_eq!(events.stream_sync_count(), 0);

        // Verify bit-exact KV pages and state row landed on rank 1.
        let hydrated_entry = &r1.cached[0];
        assert_eq!(hydrated_entry.pages.len(), 16);
        let dst_row = hydrated_entry.slot as usize;
        assert_eq!(
            read_state_row(&table, &backend, 1, dst_row),
            read_state_row(&table, &backend, 0, src_slot as usize)
        );
        for (blk, &dst_p) in hydrated_entry.pages.iter().enumerate() {
            let src_p = r0.cached[0].pages[blk] as u32;
            for plane in 0..8 {
                assert_eq!(
                    read_kv_page(&table, &backend, 1, plane, dst_p as u32),
                    read_kv_page(&table, &backend, 0, plane, src_p)
                );
            }
        }

        // Re-entering admission for the waiting join hits locally at 0 ms and
        // preserves `hydrated = true` for `lane.per_request.peer_hydrated`.
        match r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true) {
            WidePeerHydrationStep::Ready {
                hydrated,
                cached_lookup,
            } => {
                assert!(hydrated, "waiting join must report peer_hydrated=true");
                assert!(cached_lookup.is_some());
            }
            WidePeerHydrationStep::AsyncInFlight => {
                panic!("completed async hydration must admit immediately on next pass");
            }
        }
    }

    #[test]
    fn async_wide_p2p_hydration_accepts_concurrent_slots_and_event_wait_commits_oldest() {
        let (world, table, backend) = make_mock_world(2);
        let dm = world.dual_mode_arc().expect("dm");
        let events = dm.test_async_wide_events();
        events.set_defer_recorded_events(true);

        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.dual_mode_p2p_stream = Some(0x1005);
        r1.dual_mode_phase1_event = Some(0x2005);

        let prefix_a: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 2_000 + i).collect();
        let prefix_b: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 60_000 + i).collect();
        let src_slot_a = 5i64;
        let src_slot_b = 6i64;
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0, &table, &backend, &prefix_a, src_slot_a, None, 0x41,
        );
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0, &table, &backend, &prefix_b, src_slot_b, None, 0x52,
        );
        assert_eq!(dm.parked_checkpoint_count(), 2);

        let mut prompt_a = prefix_a.clone();
        prompt_a.extend((0..256u32).map(|i| 90_000 + i));
        let mut prompt_b = prefix_b.clone();
        prompt_b.extend((0..128u32).map(|i| 80_000 + i));
        let lane_a = make_batch_lane(prompt_a);
        let lane_b = make_batch_lane(prompt_b);

        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane_a, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        assert_eq!(r1.wide_p2p_async.pending.len(), 1);
        assert_eq!(events.event_record_count(), 1);

        // A second distinct peer-matched join submits on the same P2P stream
        // instead of deferring behind the single slot and falling through cold.
        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane_b, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        assert_eq!(r1.wide_p2p_async.pending.len(), 2);
        assert_eq!(events.event_record_count(), 2);
        assert_eq!(dm.wide_peer_hydration_stats().async_in_flight_submitted, 2);
        assert!(r0.is_slot_p2p_pinned(src_slot_a));
        assert!(r0.is_slot_p2p_pinned(src_slot_b));
        let events_in_flight: Vec<u64> =
            r1.wide_p2p_async.pending.iter().map(|p| p.event).collect();
        assert_ne!(
            events_in_flight[0], events_in_flight[1],
            "concurrent hydrations must own distinct completion events"
        );
        assert!(!r1.poll_async_wide_peer_hydration());

        // WaitJoin's event-driven helper blocks on (and completes) the oldest
        // pending hydration, committing only that checkpoint and releasing its
        // source pin while the second copy remains in flight.
        assert!(r1.wait_async_wide_peer_hydration_event(std::time::Duration::from_millis(2)));
        assert_eq!(r1.dual_mode_phase1_event, Some(0x2005));
        assert_eq!(r1.wide_p2p_async.pending.len(), 1);
        assert_eq!(r1.cached.len(), 1);
        assert!(!r0.is_slot_p2p_pinned(src_slot_a));
        assert!(r0.is_slot_p2p_pinned(src_slot_b));
        match r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane_a, &[], true) {
            WidePeerHydrationStep::Ready {
                hydrated,
                cached_lookup,
            } => {
                assert!(hydrated);
                assert!(cached_lookup.is_some());
            }
            WidePeerHydrationStep::AsyncInFlight => {
                panic!("first completed slot must admit its waiting join");
            }
        }

        events.complete_event(1, events_in_flight[1]);
        assert!(r1.poll_async_wide_peer_hydration());
        assert!(!r1.has_pending_async_wide_peer_hydration());
        assert_eq!(r1.cached.len(), 2);
        assert!(!r0.is_slot_p2p_pinned(src_slot_b));
        assert_eq!(dm.wide_peer_hydration_stats().hits, 2);
        assert_eq!(events.stream_sync_count(), 0);
        match r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane_b, &[], true) {
            WidePeerHydrationStep::Ready {
                hydrated,
                cached_lookup,
            } => {
                assert!(hydrated);
                assert!(cached_lookup.is_some());
            }
            WidePeerHydrationStep::AsyncInFlight => {
                panic!("second completed slot must admit its waiting join");
            }
        }
    }

    #[test]
    fn async_wide_p2p_hydration_eviction_retirement_unblocks_deadlock_free_when_event_completes() {
        let (world, table, backend) = make_mock_world(2);
        let dm = world.dual_mode_arc().expect("dm");
        let events = dm.test_async_wide_events();
        events.set_defer_recorded_events(true);

        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.dual_mode_p2p_stream = Some(0x1002);
        r1.dual_mode_phase1_event = Some(0x2002);

        let prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 5_000 + i).collect();
        let src_slot = 6i64;
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0, &table, &backend, &prefix, src_slot, None, 0x55,
        );

        let mut prompt = prefix.clone();
        prompt.extend((0..256u32).map(|i| 80_000 + i));
        let lane = make_batch_lane(prompt);

        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        assert!(r0.is_slot_p2p_pinned(src_slot));

        // Simulate `r1` blocked in `world.dp_ep_agree_step` (never polling)
        // while `r0` concurrently evicts `src_slot` via blocking retirement.
        let dm_evict = Arc::clone(&dm);
        let retired = Arc::new(AtomicBool::new(false));
        let retired_bg = Arc::clone(&retired);
        let evict_thread = std::thread::spawn(move || {
            dm_evict.retire_parked_slots_for_eviction_blocking(0, &[src_slot as usize]);
            retired_bg.store(true, Ordering::Release);
        });

        // While GPU event is still pending, owner retirement must stay blocked.
        std::thread::sleep(Duration::from_millis(10));
        assert!(
            !retired.load(Ordering::Acquire),
            "owner retirement must wait while destination P2P event is still in flight"
        );

        // GPU hardware finishes DMA on rank 1 -> owner's retirement poller
        // releases the pin and unblocks WITHOUT rank 1's host thread polling.
        events.complete_event(1, 0x2002);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !retired.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        evict_thread
            .join()
            .expect("owner retirement thread must not deadlock");
        assert!(
            retired.load(Ordering::Acquire),
            "owner eviction must unblock once destination GPU event signals"
        );
        assert!(!r0.is_slot_p2p_pinned(src_slot));

        // When rank 1 later leaves the barrier and polls, it still commits the
        // completed receipt into `r1.cached` with exact single-counted hit telemetry.
        assert!(r1.poll_async_wide_peer_hydration());
        assert_eq!(r1.cached.len(), 1);
        assert_eq!(dm.wide_peer_hydration_stats().hits, 1);
    }

    #[test]
    fn async_wide_p2p_hydration_failed_event_drain_safety_withholds_unproven_dma_resources() {
        let (world, table, backend) = make_mock_world(2);
        let dm = world.dual_mode_arc().expect("dm");
        let events = dm.test_async_wide_events();
        events.set_defer_recorded_events(true);

        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.dual_mode_p2p_stream = Some(0x1003);
        r1.dual_mode_phase1_event = Some(0x2003);

        let prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 7_000 + i).collect();
        let src_slot = 7i64;
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0, &table, &backend, &prefix, src_slot, None, 0x63,
        );

        let mut prompt = prefix.clone();
        prompt.extend((0..256u32).map(|i| 70_000 + i));
        let lane = make_batch_lane(prompt);

        // Case 1: event fails, `stream_sync` succeeds -> DMA proven drained,
        // destination pages and snapshot reservation are reclaimed cleanly.
        let free_before_clean = r1.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        events.fail_event(1, 0x2003, "injected transient event error");
        assert!(r1.poll_async_wide_peer_hydration());
        assert_eq!(events.stream_sync_count(), 1);
        assert!(!r0.is_slot_p2p_pinned(src_slot));
        assert!(!r1.abandoned_launch);
        assert_eq!(
            r1.kv_pool.as_ref().unwrap().tier_stats().vram_free,
            free_before_clean,
            "drained failed async hydration must release destination pages back to PagePool"
        );
        assert!(r1.reserved_snapshots.is_empty());
        assert_eq!(dm.wide_peer_hydration_stats().rollbacks, 1);

        // Case 2: event fails AND `stream_sync` drain fails -> unproven DMA:
        // destination lease + snapshot reservation must be withheld, `abandoned_launch`
        // latched, while source pin releases cleanly.
        let free_before_unproven = r1.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        let free_during = r1.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        assert_eq!(free_before_unproven - free_during, 16);

        events.fail_event(1, 0x2003, "injected fatal event error");
        events.set_fail_stream_sync(true);
        assert!(r1.poll_async_wide_peer_hydration());
        assert_eq!(events.stream_sync_count(), 2);
        assert!(!r0.is_slot_p2p_pinned(src_slot));
        assert!(r1.abandoned_launch);
        assert_eq!(
            r1.kv_pool.as_ref().unwrap().tier_stats().vram_free,
            free_during,
            "unproven DMA lease must not return to PagePool when stream_sync fails"
        );
        assert!(
            !r1.reserved_snapshots.is_empty(),
            "unproven DMA destination snapshot row must remain reserved"
        );
        assert_eq!(dm.wide_peer_hydration_stats().rollbacks, 2);
    }

    #[test]
    fn async_wide_p2p_hydration_owner_poll_keeps_pin_on_query_error_and_unrecorded_event_fails() {
        let (world, table, backend) = make_mock_world(2);
        let dm = world.dual_mode_arc().expect("dm");
        let events = dm.test_async_wide_events();
        // Unrecorded events must fail closed rather than reporting completion.
        assert!(events.event_query(1, 0x9999).is_err());
        assert!(events.event_sync(1, 0x9999).is_err());

        events.set_defer_recorded_events(true);
        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.dual_mode_p2p_stream = Some(0x1004);
        r1.dual_mode_phase1_event = Some(0x2004);

        let prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 9_000 + i).collect();
        let src_slot = 7i64;
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0, &table, &backend, &prefix, src_slot, None, 0x71,
        );
        let mut prompt = prefix.clone();
        prompt.extend((0..256u32).map(|i| 90_000 + i));
        let lane = make_batch_lane(prompt);

        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        assert!(r0.is_slot_p2p_pinned(src_slot));

        // On an event-query error, owner-side eviction poll must NOT abort or
        // release the source pin before destination runs `stream_sync(p2p_stream)`.
        events.fail_event(1, 0x2004, "injected non-fatal owner query error");
        assert!(!r0.try_retire_parked_slot_for_mutation(src_slot));
        assert!(
            r0.is_slot_p2p_pinned(src_slot),
            "owner poll must keep source pin held until destination drains p2p_stream"
        );
        assert_eq!(events.stream_sync_count(), 0);

        // Once destination polls, it observes the error, runs `stream_sync`, and
        // only then releases the source pin cleanly.
        assert!(r1.poll_async_wide_peer_hydration());
        assert_eq!(events.stream_sync_count(), 1);
        assert!(!r0.is_slot_p2p_pinned(src_slot));
        assert_eq!(dm.wide_peer_hydration_stats().rollbacks, 1);

        // Non-blocking destination poll must also fail closed when context is dead.
        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        events.complete_event(1, 0x2004);
        r1.context_dead = true;
        assert!(r1.poll_async_wide_peer_hydration());
        assert!(
            r1.cached.is_empty(),
            "poll must never commit hydration receipt when context_dead is true"
        );
        assert_eq!(dm.wide_peer_hydration_stats().rollbacks, 2);
    }

    #[test]
    fn async_wide_p2p_hydration_fences_p2p_stream_after_overflow_demotion_even_with_clean_pages() {
        for hygiene in [
            ember_core::KvHygiene::Off,
            ember_core::KvHygiene::Boot,
            ember_core::KvHygiene::ReuseAsync,
            ember_core::KvHygiene::Strict,
        ] {
            let (world, table, backend) = make_mock_world(2);
            let dm = world.dual_mode_arc().expect("dm");
            let events = dm.test_async_wide_events();
            events.set_defer_recorded_events(true);

            let mut r0 = make_wide_serving(0, &world, true);
            let mut r1 = make_wide_serving(1, &world, true);
            r1.hygiene = hygiene;
            r1.stream = 0x0100;
            r1.dual_mode_p2p_stream = Some(0x1006);
            r1.dual_mode_phase1_event = Some(0x2006);
            let (_raw_top, _transfer) = super::super::virtual_tests::attach_backed_overflow(
                &mut r1,
                &table,
                &backend,
                4,
                8,
                true,
                super::super::virtual_tests::DEV_OVF_BASE_RANK1,
                super::super::virtual_tests::HOST_OVF_BASE_RANK1,
            );

            // Saturate every physical hot snapshot row on Rank 1 (`slot_lo..=slot_hi`)
            // with distinct idle 2-page local prefixes so async Wide P2P hydration
            // must call `demote_for_room_in` onto `r1.stream`.
            let hot_lo = r1.slot_lo;
            let hot_hi = r1.slot_hi;
            let mut expected_local_rows = Vec::new();
            for row in hot_lo..=hot_hi {
                let local_prefix: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
                    .map(|i| 200_000 + (row as u32) * 1_000 + i)
                    .collect();
                let seed = 0x20u8.wrapping_add(row as u8);
                let _ = park_checkpoint_with_vram_pattern(
                    &mut r1,
                    &table,
                    &backend,
                    &local_prefix,
                    row,
                    None,
                    seed,
                );
                expected_local_rows.push((row, read_state_row(&table, &backend, 1, row as usize)));
            }
            assert!(
                r1.kv_pool.as_ref().unwrap().tier_stats().vram_free >= 16,
                "clean VRAM headroom must cover peer hydration so had_dirty_pages is false"
            );

            // Park a 16-page peer prefix on Rank 0.
            let peer_prefix: Vec<u32> =
                (0..(16 * PAGE_TOKENS) as u32).map(|i| 11_000 + i).collect();
            let src_slot = 5i64;
            let _ = park_checkpoint_with_vram_pattern(
                &mut r0,
                &table,
                &backend,
                &peer_prefix,
                src_slot,
                None,
                0x91,
            );
            let expected_peer_state = read_state_row(&table, &backend, 0, src_slot as usize);

            let mut prompt = peer_prefix.clone();
            prompt.extend((0..128u32).map(|i| 90_000 + i));
            let lane = make_batch_lane(prompt);

            let step = r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true);
            assert!(
                matches!(step, WidePeerHydrationStep::AsyncInFlight),
                "hygiene={hygiene:?}: full-ring demotion hydration must stay async"
            );
            assert_eq!(
                r1.overflow.as_ref().unwrap().demotions,
                1,
                "hygiene={hygiene:?}: saturated hot ring must trigger demote_for_room_in"
            );
            assert_eq!(
                events.stream_sync_count(),
                0,
                "hygiene={hygiene:?}: GPU event fence must not stall the host with stream_sync"
            );
            assert_eq!(
                events.stream_wait_count(),
                1,
                "hygiene={hygiene:?}: p2p_stream must wait on self.stream before overwriting demoted hot row"
            );
            assert_eq!(
                events.event_record_count(),
                2,
                "hygiene={hygiene:?}: expected self.stream fence record + p2p_stream completion record"
            );
            assert_eq!(
                events.take_stream_ops(),
                vec![
                    ("event_record", 1, 0x0100, 0x2006),
                    ("stream_wait_event", 1, 0x1006, 0x2006),
                    ("event_record", 1, 0x1006, 0x2006),
                ],
                "hygiene={hygiene:?}: p2p_stream must strictly wait on self.stream before recording completion"
            );

            // Signal DMA completion and verify both the demoted overflow row and
            // the newly hydrated hot row retain bit-exact state bytes.
            events.complete_event(1, 0x2006);
            assert!(r1.poll_async_wide_peer_hydration());
            let hydrated_entry = r1
                .cached
                .iter()
                .find(|e| e.pages.len() == 16)
                .expect("hydrated peer checkpoint must commit into r1.cached");
            assert!(
                hydrated_entry.slot >= hot_lo && hydrated_entry.slot <= hot_hi,
                "hydrated checkpoint must land in the demoted physical hot row"
            );
            assert_eq!(
                read_state_row(&table, &backend, 1, hydrated_entry.slot as usize),
                expected_peer_state,
                "hydrated state row must match Rank 0 source bit-for-bit"
            );
            let demoted_entry = r1
                .cached
                .iter()
                .find(|e| r1.overflow_virtual(e.slot))
                .expect("demoted local checkpoint must live in the overflow tier");
            let tier = r1.overflow.as_ref().unwrap();
            let (ovf_ctx, ovf_va) = match tier
                .peer_state_row_source(demoted_entry.slot)
                .expect("settled demoted overflow source")
            {
                crate::dual_mode::p2p_transfer::PeerStateRowSource::HostOverflowVa(va) => {
                    (0u64, va)
                }
                crate::dual_mode::p2p_transfer::PeerStateRowSource::DeviceOverflowVa(va) => {
                    (table.rank_memory(1).unwrap().context, va)
                }
                other => panic!("expected overflow source for demoted slot, got {other:?}"),
            };
            let demoted_bytes =
                backend.read_bytes(ovf_ctx, ovf_va, super::super::tests::SNAP_ROW_BYTES);
            let original_bytes = expected_local_rows
                .iter()
                .find(|&&(row, _)| row == hydrated_entry.slot)
                .map(|(_, bytes)| bytes)
                .expect("demoted row must match the vacated hot row");
            assert_eq!(
                &demoted_bytes, original_bytes,
                "demoted overflow row must retain the evicted local checkpoint bytes intact"
            );
        }
    }

    #[test]
    fn async_wide_p2p_hydration_fences_free_row_while_overflow_writes_unsettled_and_skips_once_settled(
    ) {
        let (world, table, backend) = make_mock_world(2);
        let dm = world.dual_mode_arc().expect("dm");
        let events = dm.test_async_wide_events();
        events.set_defer_recorded_events(true);

        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.hygiene = ember_core::KvHygiene::Off;
        r1.stream = 0x0101;
        r1.dual_mode_p2p_stream = Some(0x1007);
        r1.dual_mode_phase1_event = Some(0x2007);
        let (raw_top, _transfer) = super::super::virtual_tests::attach_backed_overflow(
            &mut r1,
            &table,
            &backend,
            4,
            8,
            true,
            super::super::virtual_tests::DEV_OVF_BASE_RANK1,
            super::super::virtual_tests::HOST_OVF_BASE_RANK1,
        );

        // Park two distinct 16-page peer prefixes on Rank 0.
        let prefix_a: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 13_000 + i).collect();
        let prefix_b: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 33_000 + i).collect();
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix_a, 5, None, 0x31);
        let _ =
            park_checkpoint_with_vram_pattern(&mut r0, &table, &backend, &prefix_b, 6, None, 0x32);

        let mut prompt_a = prefix_a.clone();
        prompt_a.extend((0..128u32).map(|i| 91_000 + i));
        let mut prompt_b = prefix_b.clone();
        prompt_b.extend((0..128u32).map(|i| 92_000 + i));
        let lane_a = make_batch_lane(prompt_a);
        let lane_b = make_batch_lane(prompt_b);

        // Simulate an earlier async overflow demotion on `r1.stream` that freed
        // a hot row (so this call takes `free_row` with `demoted: false`), while
        // the overflow write has not yet settled.
        r1.overflow
            .as_ref()
            .unwrap()
            .mark_slot_unsettled_for_test(raw_top + 1);
        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane_a, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        assert_eq!(r1.overflow.as_ref().unwrap().demotions, 0);
        assert_eq!(events.stream_wait_count(), 1);
        assert_eq!(events.event_record_count(), 2);
        assert_eq!(
            events.take_stream_ops(),
            vec![
                ("event_record", 1, 0x0101, 0x2007),
                ("stream_wait_event", 1, 0x1007, 0x2007),
                ("event_record", 1, 0x1007, 0x2007),
            ]
        );

        // Once earlier overflow writes settle, a clean free-row async hydration
        // must skip the extra self.stream fence (zero steady-state overhead).
        r1.overflow.as_ref().unwrap().settle_writes_for_test();
        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane_b, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        assert_eq!(
            events.stream_wait_count(),
            1,
            "settled overflow tier with clean free row must not emit an extra fence"
        );
        assert_eq!(events.event_record_count(), 3);
        let ops_b = events.take_stream_ops();
        assert_eq!(ops_b.len(), 1);
        assert_eq!(ops_b[0].0, "event_record");
        assert_eq!(ops_b[0].1, 1);
        assert_eq!(ops_b[0].2, 0x1007);
    }

    #[test]
    fn async_wide_p2p_hydration_overflow_fence_failure_rolls_back_without_leaking_resources() {
        let (world, table, backend) = make_mock_world(2);
        let dm = world.dual_mode_arc().expect("dm");
        let events = dm.test_async_wide_events();
        events.set_defer_recorded_events(true);
        events.set_fail_stream_wait(true);

        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.hygiene = ember_core::KvHygiene::Off;
        r1.stream = 0x0102;
        r1.dual_mode_p2p_stream = Some(0x1008);
        r1.dual_mode_phase1_event = Some(0x2008);
        let (_raw_top, transfer) = super::super::virtual_tests::attach_backed_overflow(
            &mut r1,
            &table,
            &backend,
            4,
            8,
            true,
            super::super::virtual_tests::DEV_OVF_BASE_RANK1,
            super::super::virtual_tests::HOST_OVF_BASE_RANK1,
        );

        for row in r1.slot_lo..=r1.slot_hi {
            let local_prefix: Vec<u32> = (0..(2 * PAGE_TOKENS) as u32)
                .map(|i| 300_000 + (row as u32) * 1_000 + i)
                .collect();
            let _ = park_checkpoint_with_vram_pattern(
                &mut r1,
                &table,
                &backend,
                &local_prefix,
                row,
                None,
                0x40u8.wrapping_add(row as u8),
            );
        }

        let peer_prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 15_000 + i).collect();
        let src_slot = 5i64;
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &peer_prefix,
            src_slot,
            None,
            0xA5,
        );
        let mut prompt = peer_prefix.clone();
        prompt.extend((0..128u32).map(|i| 93_000 + i));
        let lane = make_batch_lane(prompt);

        let free_before = r1.kv_pool.as_ref().unwrap().tier_stats().vram_free;
        let step = r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true);
        assert!(matches!(
            step,
            WidePeerHydrationStep::Ready {
                hydrated: false,
                cached_lookup: None,
            }
        ));
        assert_eq!(
            backend.peer_copy_count(),
            0,
            "failed self.stream fence must abort before submitting any P2P DMA"
        );
        assert!(
            !r0.is_slot_p2p_pinned(src_slot),
            "source checkpoint pin must release cleanly on fence failure"
        );
        assert_eq!(
            r1.kv_pool.as_ref().unwrap().tier_stats().vram_free,
            free_before,
            "delta_lease VRAM pages must return to PagePool on fence failure"
        );
        assert!(
            !r1.has_pending_async_wide_peer_hydration(),
            "no async hydration slot may remain pending on fence failure"
        );
        assert_eq!(
            r1.dual_mode_phase1_event,
            Some(0x2008),
            "reusable async event must be returned cleanly on fence failure"
        );
        let expected_reserved: std::collections::BTreeSet<i64> = transfer.into_iter().collect();
        assert_eq!(
            r1.reserved_snapshots, expected_reserved,
            "vacated destination hot row reservation must release cleanly on fence failure"
        );
    }

    #[test]
    fn async_wide_p2p_hydration_fences_after_vram_reclaim_plus_overflow_demotion() {
        let (world, table, backend) = make_mock_world(2);
        let dm = world.dual_mode_arc().expect("dm");
        let events = dm.test_async_wide_events();
        events.set_defer_recorded_events(true);

        let mut r0 = make_wide_serving(0, &world, true);
        let mut r1 = make_wide_serving(1, &world, true);
        r1.hygiene = ember_core::KvHygiene::Off;
        r1.stream = 0x0103;
        r1.dual_mode_p2p_stream = Some(0x1009);
        r1.dual_mode_phase1_event = Some(0x2009);
        let (_raw_top, _transfer) = super::super::virtual_tests::attach_backed_overflow(
            &mut r1,
            &table,
            &backend,
            4,
            8,
            true,
            super::super::virtual_tests::DEV_OVF_BASE_RANK1,
            super::super::virtual_tests::HOST_OVF_BASE_RANK1,
        );

        // Fill the physical hot ring with 10 × 11-page prefixes (110 pages),
        // demote the oldest hot row into virtual overflow, and refill that hot
        // row with another 11-page prefix (121/128 pages used, `vram_free = 7`).
        // Hydrating a 16-page peer prefix then enters the `need_vram_reclaim`
        // branch, reclaims the oldest virtual overflow entry (`vram_free = 18`)
        // while keeping every physical hot row occupied, and runs the second
        // `demote_for_room_in` path (`wide_p2p_hydration.rs:1738`).
        let hot_lo = r1.slot_lo;
        let hot_hi = r1.slot_hi;
        for row in hot_lo..=hot_hi {
            let local_prefix: Vec<u32> = (0..(11 * PAGE_TOKENS) as u32)
                .map(|i| 400_000 + (row as u32) * 4_000 + i)
                .collect();
            let _ = park_checkpoint_with_vram_pattern(
                &mut r1,
                &table,
                &backend,
                &local_prefix,
                row,
                None,
                0x50u8.wrapping_add(row as u8),
            );
        }
        let freed_hot = r1
            .demote_for_room_in(hot_lo, hot_hi, |_| true)
            .expect("initial demotion into overflow");
        let refill_prefix: Vec<u32> = (0..(11 * PAGE_TOKENS) as u32)
            .map(|i| 600_000 + i)
            .collect();
        let _ = park_checkpoint_with_vram_pattern(
            &mut r1,
            &table,
            &backend,
            &refill_prefix,
            freed_hot,
            None,
            0x77,
        );
        r1.overflow.as_ref().unwrap().settle_writes_for_test();
        let demotions_before = r1.overflow.as_ref().unwrap().demotions;
        assert!(
            r1.kv_pool.as_ref().unwrap().tier_stats().vram_free < 16,
            "setup must force the need_vram_reclaim branch"
        );

        let peer_prefix: Vec<u32> = (0..(16 * PAGE_TOKENS) as u32).map(|i| 19_000 + i).collect();
        let _ = park_checkpoint_with_vram_pattern(
            &mut r0,
            &table,
            &backend,
            &peer_prefix,
            5,
            None,
            0xB3,
        );
        let mut prompt = peer_prefix.clone();
        prompt.extend((0..128u32).map(|i| 94_000 + i));
        let lane = make_batch_lane(prompt);

        assert!(matches!(
            r1.try_hydrate_wide_peer_prefix_for_lane_async(&lane, &[], true),
            WidePeerHydrationStep::AsyncInFlight
        ));
        assert_eq!(
            r1.overflow.as_ref().unwrap().demotions,
            demotions_before + 1,
            "need_vram_reclaim branch with full hot ring must demote via demote_for_room_in"
        );
        assert_eq!(events.stream_sync_count(), 0);
        assert_eq!(events.stream_wait_count(), 1);
        assert_eq!(events.event_record_count(), 2);
        assert_eq!(
            events.take_stream_ops(),
            vec![
                ("event_record", 1, 0x0103, 0x2009),
                ("stream_wait_event", 1, 0x1009, 0x2009),
                ("event_record", 1, 0x1009, 0x2009),
            ]
        );
    }
}
