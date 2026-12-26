//! Shadow-overlapped host-tier H2D restore and D2H pre-park scheduling.
//!
//! Overlaps bounded host-tier transfers on `HostTransfer::write_stream` /
//! `read_stream` behind GPU execution on `Serving::stream`:
//! - Credited decode rounds (`enqueue_host_return_shadow_phase`): `phase = 0`
//!   overlaps split Phase 1 (`packed-proposal`) and `phase = 1` overlaps
//!   Phase 2 (`packed-verify`) or single-phase decode, doubling split decode
//!   PCIe throughput (`32 -> 64 MiB`/round H2D, `4 -> 8 MiB`/round D2H) while
//!   preserving single-increment `peer_rounds` and two-round `PreparkWatch`
//!   quiescence.
//! - Uncredited non-decode launches (`enqueue_host_return_shadow_uncredited`):
//!   overlaps DP-EP zero-live collective participation and DP-EP up-cast
//!   prefill launches with a bounded `32 MiB` H2D drain slice (accounted in
//!   `drain_bytes`/`drain_us`, never `peer_rounds`) or an already-quiesced
//!   D2H pre-park slice, letting post-step `advance_host_return_uncredited`
//!   skip redundant synchronous post-sync copies.

use super::*;

impl HostTier {
    /// Resident cache slot currently undergoing an incremental multi-round
    /// shadow D2H pre-park on `HostTransfer::read_stream`, if any.
    ///
    /// Two-Tier Host-NUMA VMM maintenance treats this slot (and its entire
    /// ancestor chain) as actively pinned so VMM migration can never swap or
    /// retire pages while `GatherCursor` is reading them asynchronously.
    #[inline]
    pub(crate) fn active_prepark_slot(&self) -> Option<i64> {
        let live = self.active_prepark.as_ref().map(|active| active.slot);
        #[cfg(test)]
        {
            live.or(self.test_active_prepark_slot)
        }
        #[cfg(not(test))]
        {
            live
        }
    }

    /// Clear any pending shadow pre-park quiescence observer (`PreparkWatch`)
    /// when a VMM migration on `vmm_copy_stream` mutated `watch.slot` (or any
    /// ancestor whose page swaps propagated into `watch.slot`), ensuring
    /// unfenced `HostTransfer::read_stream` gathers never start on freshly
    /// migrated pages before two settled compute rounds while unrelated
    /// migrations never starve cold L2 pre-parking.
    #[inline]
    pub(crate) fn clear_prepark_watch_if_slot_in(&mut self, slots: &[i64]) {
        if let Some(watch) = self.prepark_watch {
            if slots.contains(&watch.slot) {
                self.prepark_watch = None;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn test_arm_prepark_watch(&mut self, slot: i64, seq: u64, pages_sig: u64) {
        self.prepark_watch = Some(PreparkWatch {
            origin: [0x5A; 32],
            slot,
            seq,
            last_round: 1,
            synced_rounds: PREPARK_QUIESCE_ROUNDS.saturating_sub(1),
            pages_sig,
        });
    }

    #[cfg(test)]
    pub(crate) fn test_has_prepark_watch(&self) -> bool {
        self.prepark_watch.is_some()
    }

    #[cfg(test)]
    pub(crate) fn test_set_active_prepark_slot(&mut self, slot: Option<i64>) {
        self.test_active_prepark_slot = slot;
    }
}

/// Fast deterministic fingerprint of a [`CachedPrefix`]'s resident physical
/// page IDs so [`PreparkWatch`] detects any page-table rewrite on the watched
/// entry or its ancestors without resetting on unrelated VMM migrations.
#[inline]
pub(super) fn entry_pages_sig(entry: &CachedPrefix) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(entry.pages.len() as u64);
    mix(entry.page_base as u64);
    for &pid in &entry.pages {
        mix(pid as u64);
    }
    h
}

/// Remaining synchronous post-step budget after a shadow slice finishes.
#[inline]
pub(super) fn next_shadow_remaining(
    prev: Option<(u64, u8, usize)>,
    round: u64,
    sync_budget: usize,
    moved_bytes: usize,
) -> usize {
    let base = match prev {
        Some((r, _, rem)) if r == round => rem,
        _ => sync_budget,
    };
    base.saturating_sub(moved_bytes)
}

/// Returns `true` when `pages` contains at least one Host-NUMA VMM L2 page
/// within `[vram_boundary, total_capacity)`.
#[inline]
pub(super) fn pages_hit_host_vmm(pages: &[u32], host_vmm_bounds: Option<(u64, u64)>) -> bool {
    let Some((vram_boundary, total_capacity)) = host_vmm_bounds else {
        return false;
    };
    pages.iter().any(|&pid| {
        let p = u64::from(pid);
        p >= vram_boundary && p < total_capacity
    })
}

/// Returns `true` when `entry`'s own [`ember_core::PageLease`] holds at least
/// one Host-NUMA VMM L2 page within `[vram_boundary, total_capacity)`.
///
/// Because `entry.lease` owns only `entry`'s own delta pages (never strictly
/// shorter ancestor pages stripped by `RecordPages::Delta`), a `true` result
/// guarantees that `entry`'s synchronous gather slice hits Host-VMM.
#[inline]
pub(super) fn entry_lease_hits_host_vmm(
    entry: &CachedPrefix,
    host_vmm_bounds: Option<(u64, u64)>,
) -> bool {
    let Some((vram_boundary, total_capacity)) = host_vmm_bounds else {
        return false;
    };
    entry.lease.as_ref().is_some_and(|lease| {
        lease
            .pages()
            .iter()
            .any(|&pid| pid >= vram_boundary && pid < total_capacity)
    })
}

impl Serving {
    /// Returns `(vram_boundary, total_capacity)` when this boot's `PagePool`
    /// has a live Host-NUMA VMM L2 tier (`None` on pure-VRAM or unpooled boots).
    #[inline]
    pub(super) fn host_vmm_page_bounds(&self) -> Option<(u64, u64)> {
        self.kv_pool
            .as_ref()
            .filter(|p| p.has_host_vmm_tier())
            .map(|p| {
                let ts = p.tier_stats();
                (
                    ts.vram_capacity as u64,
                    ts.vram_capacity.saturating_add(ts.host_vmm_capacity) as u64,
                )
            })
    }

    /// Promote already shadow-preparked victims into [`HostTier`] in O(1)
    /// without ever running synchronous D2H gathers on the critical serving
    /// thread. Used by `evict_idle_host_vmm_pages_with_fence_slots` so L2
    /// Host-VMM evictions never bounce pages `Host-VMM -> PCIe -> GPU -> PCIe
    /// -> Host` synchronously during wave maintenance or hit promotion.
    pub(crate) fn promote_preparked_policy_victims(&mut self, victims: &mut [CachedPrefix]) {
        self.park_policy_victims_with(victims, false);
    }

    /// Returns `true` when `record` still satisfies shadow pre-park promotion
    /// invariants for `meta` / `origin` under `excluded_slots`.
    pub(super) fn prepark_record_promotable(
        &self,
        record: &HostRecord,
        meta: &CachedPrefix,
        origin: [u8; 32],
        excluded_slots: &[i64],
    ) -> bool {
        let base_still_valid = match record.pages_kind {
            RecordPages::Full => true,
            RecordPages::Delta {
                base_origin,
                base_span,
                base_pages,
            } => {
                !self.host_tier.has_delta_referencing(origin)
                    && (self.host_tier.has_committed_full_origin(base_origin)
                        || self
                            .find_compatible_resident_base_slot_fast(meta, base_span, base_pages)
                            .is_some_and(|slot| !excluded_slots.contains(&slot)))
            }
        };
        let total_pages = meta.key.span() / self.page_tokens.max(1);
        base_still_valid
            && Some(record.image.pages()) == record.pages_kind.expected_image_pages(total_pages)
    }

    /// Inspect any matching shadow pre-park for `origin` before registering a
    /// cross-rank `PublishClaimGuard`: return its [`RecordPages`] kind when
    /// promotable, or immediately recycle stale pre-parks and return `None` so
    /// pre-claim guards (`!allow_sync_gather`, Host-VMM double-PCIe skip,
    /// `can_fit_park`) execute before sibling ranks can deduplicate against a
    /// doomed in-flight claim.
    pub(super) fn inspect_or_recycle_stale_prepark(
        &mut self,
        entry: &CachedPrefix,
        origin: [u8; 32],
        excluded_slots: &[i64],
    ) -> Option<RecordPages> {
        let mut meta: Option<CachedPrefix> = None;
        while let Some(idx) = self
            .host_tier
            .preparked
            .iter()
            .position(|pre| pre.record.origin == origin)
        {
            let meta_ref = meta.get_or_insert_with(|| stripped_meta(entry, origin));
            let kind = self.host_tier.preparked[idx].record.pages_kind;
            if self.prepark_record_promotable(
                &self.host_tier.preparked[idx].record,
                meta_ref,
                origin,
                excluded_slots,
            ) {
                return Some(kind);
            }
            if let Some(stale) = self.host_tier.remove_preparked_at(idx) {
                self.host_tier.recycle_record(stale);
            }
        }
        None
    }

    pub(super) fn kv_pool_under_prepark_pressure(&self) -> bool {
        let Some(pool) = self.kv_pool.as_ref() else {
            return false;
        };
        if pool.has_host_vmm_tier() {
            let stats = pool.tier_stats();
            return stats.host_vmm_capacity > 0
                && stats.host_vmm_free.saturating_mul(PREPARK_KV_FREE_DEN)
                    <= stats.host_vmm_capacity.saturating_mul(PREPARK_KV_FREE_NUM);
        }
        let cap = pool.capacity();
        cap > 0
            && pool.free_pages().saturating_mul(PREPARK_KV_FREE_DEN)
                <= cap.saturating_mul(PREPARK_KV_FREE_NUM)
    }

    /// Enqueue one bounded host-tier restore slice onto `HostTransfer`'s
    /// dedicated `write_stream` while a GPU decode wave executes on
    /// `self.stream`, without calling `cuEventSynchronize`. When no H2D
    /// restore is pending and the KV pool is under pressure (`<= 20%` free),
    /// falls back to shadow-overlapped D2H pre-parking of the next idle
    /// eviction victim onto `HostTransfer::read_stream`.
    ///
    /// When this returns `true`, the caller MUST invoke
    /// [`Self::finish_host_return_shadow`] unconditionally right after the
    /// decode wave's stream sync completes — even on sync error — so no
    /// transfer DMA ever outlives the wave or conflicts with later
    /// parks/rollbacks.
    pub(crate) fn enqueue_host_return_shadow(&mut self, round: u64) -> bool {
        self.enqueue_host_return_shadow_phase(round, 1)
    }

    /// Whether the most recent graph launch on this rank was synchronously
    /// drained on the device by `LaunchGate::launch` as a peer-copy epoch,
    /// leaving zero GPU execution shadow for overlapped host-tier transfers.
    #[inline]
    pub(in crate::serve) fn last_launch_peer_drained(&self) -> bool {
        #[cfg(test)]
        if self.host_tier.force_peer_drained_for_test {
            return true;
        }
        self.s
            .session
            .as_ref()
            .is_some_and(|session| session.cuda.last_launch_peer_drained())
    }

    /// Sub-phase variant of [`Self::enqueue_host_return_shadow`]: `phase = 0`
    /// runs during split Phase 1 (`packed-proposal`) and `phase = 1` runs
    /// during Phase 2 (`packed-verify`) or single-phase decode, doubling
    /// overlapped PCIe throughput across unchained split decode rounds.
    pub(crate) fn enqueue_host_return_shadow_phase(&mut self, round: u64, phase: u8) -> bool {
        if self.deterministic
            || round == u64::MAX
            || self.host_tier.shadow_inflight.is_some()
            || self.host_tier.shadow_prepark_inflight.is_some()
        {
            return false;
        }
        self.host_tier.uncredited_shadow_remaining = None;
        if self.last_launch_peer_drained() {
            // `LaunchGate::launch` already drained `self.stream` synchronously
            // across ranks: there is no active GPU compute shadow to hide
            // behind. Skip synchronous background D2H pre-parks and leave
            // urgent H2D restores to post-step `advance_host_return` at the
            // conservative synchronous `upload_quantum`.
            return false;
        }
        // A deferred DP-EP join can be waiting for an earlier migration.
        // Retire completed leases and republish settled checkpoints during
        // decode, rather than doing that work on the next admission edge.
        // Only sample the final phase; the pre-admit poll still handles
        // events that are not ready. Never admit or launch a join here.
        if phase == 1
            && self.vram_busy_gate.is_some_and(|gate| {
                gate.in_flight_vram_pages != 0 || gate.unsettled_promoted_slots != 0
            })
        {
            self.poll_vmm_retirements();
        }
        if !self.host_tier.pending.is_empty() {
            return self.enqueue_host_restore_shadow_inner(round, phase);
        }
        self.enqueue_host_prepark_shadow(round, phase)
    }

    /// Uncredited shadow overlap for non-decode GPU launches (DP-EP zero-live
    /// collective participation and DP-EP up-cast prefill): moves up to one
    /// 32 MiB H2D slice (accounted in `drain_bytes`, never `peer_rounds`) or
    /// steps an already-quiesced D2H pre-park while the GPU executes.
    pub(crate) fn enqueue_host_return_shadow_uncredited(&mut self) -> bool {
        if self.deterministic
            || self.last_launch_peer_drained()
            || self.host_tier.shadow_inflight.is_some()
            || self.host_tier.shadow_prepark_inflight.is_some()
        {
            return false;
        }
        if !self.host_tier.pending.is_empty() {
            return self.enqueue_host_restore_shadow_inner(u64::MAX, 0);
        }
        if self.host_tier.active_prepark.is_some() {
            return self.enqueue_host_prepark_shadow(u64::MAX, 0);
        }
        false
    }

    fn enqueue_host_restore_shadow_inner(&mut self, round: u64, phase: u8) -> bool {
        if round != u64::MAX
            && self
                .host_tier
                .shadow_round
                .is_some_and(|(r, p, _)| r == round && p >= phase)
        {
            return false;
        }
        let Some(idx) = self.host_tier.pending.iter().position(|t| !t.is_done()) else {
            return false;
        };
        if !matches!(self.host_tier.pending[idx], PendingTicket::Active(_)) {
            return false;
        }
        let budget = self.host_tier.shadow_upload_quantum().max(1);
        let Serving { host_tier, s, .. } = self;
        let Some(transfer) = host_tier.transfer.as_mut() else {
            return false;
        };
        let PendingTicket::Active(pending) = &mut host_tier.pending[idx] else {
            unreachable!("checked Active above");
        };
        let now = Instant::now();
        pending
            .timing
            .note_wait(elapsed_us(pending.last_touch, now));
        let res =
            transfer.upload_enqueue(&s.cuda, &mut pending.cursor, &pending.record.image, budget);
        let enqueue_us = elapsed_us(now, Instant::now());
        host_tier.shadow_inflight = Some(ShadowUpload {
            ticket_id: pending.id,
            round,
            phase,
            enqueue_us,
            enqueue_err: res.err(),
        });
        true
    }

    fn enqueue_host_prepark_shadow(&mut self, round: u64, phase: u8) -> bool {
        if (round != u64::MAX
            && self
                .host_tier
                .shadow_prepark_round
                .is_some_and(|(r, p)| r == round && p >= phase))
            || self.s.session.is_none()
            || !self.prefix_cache
            || !self.session_cache
            || !self.host_tier.vote_scope
            || self.abandoned_launch
            || self.kv_planes.is_empty()
        {
            return false;
        }
        if !self.kv_pool_under_prepark_pressure() {
            self.host_tier.prepark_watch = None;
            return false;
        }
        let Some(row_bytes) = state_row_stride(&self.s.plan) else {
            return false;
        };
        if !self.host_tier.preparked.is_empty() || self.host_tier.active_prepark.is_some() {
            self.resident_chain_index
                .ensure_synced(&self.cached, self.page_tokens);
        }
        self.host_tier
            .prune_orphaned_preparked_with_index(&self.cached, &self.resident_chain_index);

        // Verify any in-progress shadow pre-park is still resident and idle at
        // the exact same `(slot, seq)` so neither a demotion nor a reader hit
        // can race with D2H reads.
        if let Some(active) = self.host_tier.active_prepark.as_ref() {
            let (slot, seq) = (active.slot, active.seq);
            let matched_entry = match self
                .resident_chain_index
                .try_find_slot_deque_index(&self.cached, slot)
            {
                Some(Some(idx)) => self.cached.get(idx).filter(|entry| entry.seq == seq),
                Some(None) => None,
                None => self
                    .cached
                    .iter()
                    .find(|entry| entry.slot == slot && entry.seq == seq),
            };
            let still_valid = matched_entry.is_some_and(|entry| {
                let ring = self.snapshot_row_in_ring(entry.slot);
                let virtual_row = self.overflow_virtual(entry.slot);
                park_eligible(entry, self.mtp, ring, virtual_row)
            });
            if !still_valid {
                let _ = self.host_tier.abort_active_prepark(true);
                self.host_tier.prepark_watch = None;
            }
        }

        if self.host_tier.active_prepark.is_none() {
            let trimmed = self
                .host_tier
                .refresh_live_headroom(LIVE_HEADROOM_REFRESH_INTERVAL, None);
            if trimmed > 0 {
                self.host_tier.prune_orphaned_deltas(&self.cached);
            }
            if round == u64::MAX || self.host_tier.preparked.len() >= MAX_PREPARKED_RECORDS {
                return false;
            }
            let Some((cached_idx, origin)) = self.select_prepark_candidate(row_bytes) else {
                self.host_tier.prepark_watch = None;
                return false;
            };
            let (slot, seq, pages_sig) = {
                let entry = &self.cached[cached_idx];
                (entry.slot, entry.seq, entry_pages_sig(entry))
            };
            if self.slot_has_unsettled_vmm_copy(slot) {
                self.host_tier.clear_prepark_watch_if_slot_in(&[slot]);
                return false;
            }
            match self.host_tier.prepark_watch.as_mut() {
                Some(watch)
                    if watch.origin == origin
                        && watch.slot == slot
                        && watch.seq == seq
                        && watch.pages_sig == pages_sig =>
                {
                    if watch.last_round == round {
                        return false;
                    }
                    watch.synced_rounds = watch.synced_rounds.saturating_add(1);
                    watch.last_round = round;
                    if watch.synced_rounds < PREPARK_QUIESCE_ROUNDS {
                        return false;
                    }
                    self.host_tier.prepark_watch = None;
                }
                _ => {
                    self.host_tier.prepark_watch = Some(PreparkWatch {
                        origin,
                        slot,
                        seq,
                        last_round: round,
                        synced_rounds: 0,
                        pages_sig,
                    });
                    return false;
                }
            }
            if !self.host_tier_ready() {
                return false;
            }
            let Ok(pages) = Self::checkpoint_pages(&self.cached[cached_idx]) else {
                return false;
            };
            let pages_kind = self
                .delta_base_for_park(&self.cached[cached_idx], origin, &[], row_bytes)
                .unwrap_or(RecordPages::Full);
            let gather_pages = &pages[pages_kind.base_pages()..];
            let backing_key = self.entry_backing_key(&self.cached[cached_idx], row_bytes);
            let meta = stripped_meta(&self.cached[cached_idx], origin);
            let has_direct_host_row = self
                .overflow
                .as_ref()
                .and_then(|tier| tier.host_row_slice(slot))
                .is_some();
            let row_va = if has_direct_host_row {
                None
            } else {
                match state_row_va(&self.s.plan, self.overflow.as_ref(), slot, row_bytes) {
                    Ok(va) => Some(va),
                    Err(_) => return false,
                }
            };
            let Ok(payload) = self
                .host_tier
                .transfer
                .as_ref()
                .context("the host tier transfer was not prepared")
                .and_then(|transfer| transfer.payload_bytes(gather_pages.len()))
            else {
                return false;
            };
            // Look up the session before admission so both the exact-fit and
            // spare-capacity checks charge the same session metadata that
            // `ActivePrepark::bytes` charges once the pre-park is installed.
            let session = self.session_owners.key_for_seq(seq);
            let meta_charge = metadata_bytes(&meta)
                .saturating_add(super::session_purge::session_key_bytes(&session));
            let Some(spare) = self.host_tier.ensure_prepark_room(payload, meta_charge) else {
                return false;
            };
            let cursor = match self
                .host_tier
                .transfer
                .as_ref()
                .context("the host tier transfer was not prepared")
                .and_then(|transfer| transfer.gather_begin(gather_pages, row_va, spare))
            {
                Ok(cursor) => cursor,
                Err(_) => return false,
            };
            self.host_tier.set_active_prepark(ActivePrepark {
                origin,
                slot,
                seq,
                meta,
                pages_kind,
                backing_key,
                session,
                cursor,
            });
        }

        let Serving { host_tier, s, .. } = self;
        let Some(transfer) = host_tier.transfer.as_mut() else {
            let _ = host_tier.abort_active_prepark(true);
            return false;
        };
        let Some(active) = host_tier.active_prepark.as_mut() else {
            return false;
        };
        match transfer.gather_enqueue_shadow(&s.cuda, &mut active.cursor) {
            Ok(has_device_dma) => {
                host_tier.shadow_prepark_inflight = Some(ShadowPrepark {
                    round,
                    phase,
                    has_device_dma,
                    enqueue_err: None,
                });
                true
            }
            Err(error) => {
                host_tier.shadow_prepark_inflight = Some(ShadowPrepark {
                    round,
                    phase,
                    has_device_dma: false,
                    enqueue_err: Some(error),
                });
                true
            }
        }
    }

    /// Fence and commit (or cleanly roll back) the shadow-overlapped host-tier
    /// H2D restore or D2H pre-park slice submitted by
    /// [`Self::enqueue_host_return_shadow`],
    /// [`Self::enqueue_host_return_shadow_phase`], or
    /// [`Self::enqueue_host_return_shadow_uncredited`]. Always called
    /// immediately after the launch's stream sync settles so the shared pinned
    /// staging window is idle before `settle_decoded_lanes`, victim parks, or
    /// wave-abort rollbacks run.
    pub(crate) fn finish_host_return_shadow(&mut self) {
        if self.host_tier.shadow_inflight.is_none() {
            if self.host_tier.shadow_prepark_inflight.is_some() {
                self.finish_host_prepark_shadow();
            }
            return;
        }
        let Some(shadow) = self.host_tier.shadow_inflight.take() else {
            return;
        };
        let uncredited = shadow.round == u64::MAX;
        let record_shadow_zero = |tier: &mut HostTier| {
            if uncredited {
                tier.uncredited_shadow_remaining = Some(0);
            } else {
                tier.shadow_round = Some((shadow.round, shadow.phase, 0));
            }
        };
        let Some(idx) = self
            .host_tier
            .pending
            .iter()
            .position(|t| t.id() == shadow.ticket_id)
        else {
            record_shadow_zero(&mut self.host_tier);
            return;
        };
        let outcome = {
            let Serving { host_tier, s, .. } = self;
            let PendingTicket::Active(pending) = &mut host_tier.pending[idx] else {
                record_shadow_zero(&mut self.host_tier);
                return;
            };
            if let Some(error) = shadow.enqueue_err {
                Err((
                    pending.id,
                    pending.lane_slot,
                    pending.uploaded,
                    pending.total,
                    error,
                ))
            } else {
                let fence_start = Instant::now();
                let res = match host_tier.transfer.as_mut() {
                    Some(transfer) => transfer.upload_complete_slice(&s.cuda, &mut pending.cursor),
                    None => Err(anyhow::anyhow!("the host tier transfer was not prepared")),
                };
                let fenced_at = Instant::now();
                let fence_us = elapsed_us(fence_start, fenced_at);
                match res {
                    Ok(slice) => {
                        pending.record_fence(fenced_at);
                        let slice_us = shadow.enqueue_us.saturating_add(fence_us);
                        if uncredited {
                            if slice.bytes > 0 {
                                pending.timing.note_drain(slice.bytes, slice_us);
                            }
                        } else {
                            pending
                                .timing
                                .note_slice(slice.bytes, slice.pieces, slice_us);
                            if slice.bytes > 0 && pending.last_round != Some(shadow.round) {
                                pending.last_round = Some(shadow.round);
                                pending.first_round.get_or_insert(shadow.round);
                                pending.timing.peer_rounds =
                                    pending.timing.peer_rounds.saturating_add(1);
                            }
                        }
                        Ok(slice)
                    }
                    Err(error) => Err((
                        pending.id,
                        pending.lane_slot,
                        pending.uploaded,
                        pending.total,
                        error,
                    )),
                }
            }
        };
        match outcome {
            Ok(slice) => {
                // Keep any leftover post-sync fallback budget capped to the
                // conservative synchronous quantum across all phases of a round.
                let sync_budget = self.host_tier.upload_quantum();
                if uncredited {
                    let prev = self
                        .host_tier
                        .uncredited_shadow_remaining
                        .unwrap_or(sync_budget);
                    self.host_tier.uncredited_shadow_remaining =
                        Some(prev.saturating_sub(slice.bytes));
                } else {
                    let rem = next_shadow_remaining(
                        self.host_tier.shadow_round,
                        shadow.round,
                        sync_budget,
                        slice.bytes,
                    );
                    self.host_tier.shadow_round = Some((shadow.round, shadow.phase, rem));
                }
            }
            Err((id, lane_slot, uploaded, total, error)) => {
                self.freeze_pool_after_fault();
                if let Some(PendingTicket::Active(pending)) =
                    self.host_tier.remove_pending_ticket_at(idx)
                {
                    self.return_taken_pending(*pending, "failed");
                    self.host_tier.failed_lanes.insert(lane_slot);
                }
                serve_err!(
                    "[  warn  ] Host tier. upload of image {id} failed after \
                     {uploaded}/{total} B ({error:#}); candidate kept"
                );
                record_shadow_zero(&mut self.host_tier);
            }
        }
    }

    fn finish_host_prepark_shadow(&mut self) {
        let Some(shadow) = self.host_tier.shadow_prepark_inflight.take() else {
            return;
        };
        if shadow.round != u64::MAX {
            self.host_tier.shadow_prepark_round = Some((shadow.round, shadow.phase));
        }
        if let Some(error) = shadow.enqueue_err {
            self.freeze_pool_after_fault();
            let _ = self.host_tier.abort_active_prepark(true);
            serve_err!(
                "[  warn  ] Host tier. shadow pre-park enqueue failed ({error:#}); \
                 will park on eviction"
            );
            return;
        }
        if shadow.has_device_dma {
            let outcome = {
                let Serving { host_tier, s, .. } = self;
                match (
                    host_tier.transfer.as_mut(),
                    host_tier.active_prepark.as_mut(),
                ) {
                    (Some(transfer), Some(active)) => {
                        transfer.gather_complete_shadow(&s.cuda, &mut active.cursor)
                    }
                    _ => Err(anyhow::anyhow!(
                        "shadow pre-park state vanished before completion"
                    )),
                }
            };
            if let Err(error) = outcome {
                self.freeze_pool_after_fault();
                let _ = self.host_tier.abort_active_prepark(true);
                serve_err!(
                    "[  warn  ] Host tier. shadow pre-park read failed ({error:#}); \
                     will park on eviction"
                );
                return;
            }
        }
        let needs_host_row = self
            .host_tier
            .active_prepark
            .as_ref()
            .is_some_and(|active| active.cursor.is_device_done() && active.cursor.needs_host_row());
        if needs_host_row {
            let (slot, seq) = match self.host_tier.active_prepark.as_ref() {
                Some(active) => (active.slot, active.seq),
                None => return,
            };
            let still_resident = match self
                .resident_chain_index
                .try_find_slot_deque_index(&self.cached, slot)
            {
                Some(Some(idx)) => self.cached.get(idx).is_some_and(|entry| entry.seq == seq),
                Some(None) => false,
                None => self
                    .cached
                    .iter()
                    .any(|entry| entry.slot == slot && entry.seq == seq),
            };
            let finished = if still_resident {
                let Serving {
                    host_tier,
                    overflow,
                    ..
                } = self;
                match (
                    host_tier.active_prepark.as_mut(),
                    overflow.as_ref().and_then(|tier| tier.host_row_slice(slot)),
                ) {
                    (Some(active), Some(slice)) => active.cursor.finish_host_row(slice),
                    _ => Err(anyhow::anyhow!(
                        "host overflow row vanished before shadow pre-park completion"
                    )),
                }
            } else {
                Err(anyhow::anyhow!(
                    "resident checkpoint vanished before shadow pre-park completion"
                ))
            };
            if finished.is_err() {
                let _ = self.host_tier.abort_active_prepark(true);
                return;
            }
        }
        let is_complete = self
            .host_tier
            .active_prepark
            .as_ref()
            .is_some_and(|active| active.cursor.is_complete());
        if is_complete {
            let Some(active) = self.host_tier.active_prepark.take() else {
                return;
            };
            self.host_tier.active_prepark_bytes = 0;
            if let Ok(image) = active.cursor.into_image() {
                let record = HostRecord {
                    id: 0,
                    origin: active.origin,
                    meta: active.meta,
                    image: Arc::new(image),
                    pages_kind: active.pages_kind,
                    backing_key: active.backing_key,
                    peer_sourced: false,
                    session: active.session,
                };
                self.host_tier
                    .push_preparked_with_slot(active.seq, active.slot, record);
            } else {
                self.host_tier.sync_metrics();
            }
        }
    }

    /// Consume the remaining per-round budget if a shadow-overlapped slice
    /// already ran on `round`: returns `Some(0)` when the full quantum was
    /// spent in the shadow, `Some(rem)` when a short final tail left `rem`
    /// bytes for a successor, or `None` when no shadow slice ran on `round`.
    pub(crate) fn host_restore_take_shadow_remaining(&mut self, round: u64) -> Option<usize> {
        self.host_tier.uncredited_shadow_remaining = None;
        let (done_round, _phase, remaining) = self.host_tier.shadow_round.take()?;
        (done_round == round).then_some(remaining)
    }

    /// Consume the remaining uncredited post-step budget if an uncredited
    /// shadow H2D slice already ran during this step's GPU launch.
    pub(crate) fn host_restore_take_uncredited_shadow_remaining(&mut self) -> Option<usize> {
        self.host_tier.uncredited_shadow_remaining.take()
    }

    /// O(1) indexed equivalent of [`find_compatible_resident_base_slot`] using
    /// [`ResidentChainIndex::for_each_endpoint_match`] when synced, falling back
    /// to a linear scan when `resident_chain_index` is unsynced, contains
    /// duplicate slots, or `meta` carries no chain.
    pub(super) fn find_compatible_resident_base_slot_fast(
        &self,
        meta: &CachedPrefix,
        base_span: usize,
        base_pages: usize,
    ) -> Option<i64> {
        if base_span == 0 || base_pages == 0 || base_span >= meta.key.span() {
            return None;
        }
        let page = self.page_tokens.max(1);
        let anc_blocks = base_span / page;
        if anc_blocks > 0 {
            if let Some(meta_blocks) = meta.chain.as_ref().map(|chain| chain.hashes()) {
                if let Some(target_digest) = meta_blocks.get(anc_blocks - 1) {
                    let mut best: Option<(u64, u64, i64)> = None;
                    let used_index = self.resident_chain_index.for_each_endpoint_match(
                        &self.cached,
                        page,
                        target_digest,
                        |idx| {
                            let entry = &self.cached[idx];
                            if !entry.in_chain()
                                || entry.poisoned
                                || entry.lease.is_none()
                                || !entry.snapshot_pages.is_empty()
                                || entry.row_reuse_inflight
                                || (entry.in_use && !entry.may_share_reader())
                                || entry.key.span() != base_span
                                || entry.stored_pages != base_pages
                                || entry.pages.len() != base_pages
                                || (meta.arm != StateArm::Dense
                                    && entry.arm != StateArm::Speculative)
                            {
                                return;
                            }
                            let rank = (entry.last_used, entry.seq);
                            if best.is_some_and(|(b_used, b_seq, _)| rank <= (b_used, b_seq)) {
                                return;
                            }
                            if !chain_prefix_compatible(entry.chain.as_deref(), Some(meta_blocks)) {
                                return;
                            }
                            if entry.key.same_domain(&meta.key)
                                && meta.key.prefix.tokens.starts_with(&entry.key.prefix.tokens)
                            {
                                best = Some((entry.last_used, entry.seq, entry.slot));
                            }
                        },
                    );
                    if used_index {
                        return best.map(|(_, _, slot)| slot);
                    }
                }
            }
        }
        find_compatible_resident_base_slot(&self.cached, meta, base_span, base_pages)
    }

    #[inline]
    pub(super) fn has_compatible_resident_base_fast(
        &self,
        meta: &CachedPrefix,
        base_span: usize,
        base_pages: usize,
    ) -> bool {
        self.find_compatible_resident_base_slot_fast(meta, base_span, base_pages)
            .is_some()
    }

    /// Select the next un-parked, park-eligible idle victim in exact
    /// [`crate::serve::cache::take_idle_victims_for_pages`] priority order,
    /// skipping entries already in `records`/`preparked` or superseded by a
    /// parked/pre-parked strict descendant, and avoiding SHA-256 hashing on
    /// every skipped or already-watched entry.
    ///
    /// Reuses [`PreparkScratch`] buffers on [`HostTier`] and resolves parent
    /// slots in O(1) through [`ResidentChainIndex`] when synced (zero per-step
    /// SipHash `HashMap`, `Vec`, or `BinaryHeap` allocations under KV pressure).
    pub(super) fn select_prepark_candidate(&self, row_bytes: usize) -> Option<(usize, [u8; 32])> {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;

        let len = self.cached.len();
        if len == 0 {
            return None;
        }
        let mut scratch = self.host_tier.prepark_scratch.borrow_mut();
        let PreparkScratch {
            child_count,
            parent_idx,
            heap_buf,
            fallback_slots,
        } = &mut *scratch;

        child_count.clear();
        child_count.resize(len, 0);
        parent_idx.clear();
        parent_idx.resize(len, usize::MAX);

        if self.resident_chain_index.is_synced_to_ring(&self.cached) {
            if self.resident_chain_index.has_duplicate_slots() {
                return None;
            }
            for (index, entry) in self.cached.iter().enumerate() {
                if let Some(parent_slot) = entry.parent_slot() {
                    if let Some(pidx) = self.resident_chain_index.slot_deque_index(parent_slot) {
                        if self.cached.get(pidx).is_some_and(|p| p.slot == parent_slot) {
                            parent_idx[index] = pidx;
                            child_count[pidx] = child_count[pidx].saturating_add(1);
                        }
                    }
                }
            }
        } else {
            fallback_slots.clear();
            if fallback_slots.capacity() < len {
                fallback_slots.reserve(len - fallback_slots.len());
            }
            for (index, entry) in self.cached.iter().enumerate() {
                if fallback_slots.insert(entry.slot, index).is_some() {
                    return None;
                }
            }
            for (index, entry) in self.cached.iter().enumerate() {
                if let Some(parent_slot) = entry.parent_slot() {
                    if let Some(&pidx) = fallback_slots.get(&parent_slot) {
                        parent_idx[index] = pidx;
                        child_count[pidx] = child_count[pidx].saturating_add(1);
                    }
                }
            }
        }

        let now_ms = self.cache_now_ms();
        let (preparked_buf, preparked_len) = self.host_tier.preparked_seqs();
        let evict_ctx = crate::serve::cache::EvictionContext::new(
            &preparked_buf[..preparked_len],
            Some(&self.host_tier.prefix_hits),
        );
        let host_vmm_bounds = self.host_vmm_page_bounds();
        let not_host_vmm = |entry: &CachedPrefix| -> bool {
            host_vmm_bounds.is_some() && !entry_lease_hits_host_vmm(entry, host_vmm_bounds)
        };
        heap_buf.clear();
        for (index, entry) in self.cached.iter().enumerate() {
            if !entry.in_use && child_count[index] == 0 {
                heap_buf.push(Reverse(PreparkVictimKey::from_entry(
                    entry,
                    now_ms,
                    &evict_ctx,
                    index,
                    not_host_vmm(entry),
                )));
            }
        }
        let mut heap = BinaryHeap::from(std::mem::take(heap_buf));
        let mut selected: Option<(usize, [u8; 32])> = None;
        while let Some(Reverse(victim)) = heap.pop() {
            let idx = victim.index;
            let entry = &self.cached[idx];
            let unlock_parent =
                |child_count: &mut [u32], heap: &mut BinaryHeap<Reverse<PreparkVictimKey>>| {
                    let pidx = parent_idx[idx];
                    if pidx != usize::MAX {
                        child_count[pidx] = child_count[pidx].saturating_sub(1);
                        if child_count[pidx] == 0 && !self.cached[pidx].in_use {
                            let parent = &self.cached[pidx];
                            heap.push(Reverse(PreparkVictimKey::from_entry(
                                parent,
                                now_ms,
                                &evict_ctx,
                                pidx,
                                not_host_vmm(parent),
                            )));
                        }
                    }
                };

            if self.slot_has_unsettled_vmm_copy(entry.slot) {
                continue;
            }
            if self.host_tier.has_preparked_seq(entry.seq) {
                unlock_parent(child_count, &mut heap);
                continue;
            }
            let ring = self.snapshot_row_in_ring(entry.slot);
            let virtual_row = self.overflow_virtual(entry.slot);
            if !park_eligible(entry, self.mtp, ring, virtual_row) {
                unlock_parent(child_count, &mut heap);
                continue;
            }
            if let Some(origin) = entry.host_origin {
                if self.host_tier.has_preparked_origin(origin)
                    || self.host_tier.has_local_origin(origin)
                {
                    unlock_parent(child_count, &mut heap);
                    continue;
                }
            }
            if entry.in_chain()
                && !entry.is_shared_or_forked()
                && self.host_tier.has_parked_or_preparked_descendant(entry)
            {
                unlock_parent(child_count, &mut heap);
                continue;
            }
            let origin = match self.host_tier.prepark_watch {
                Some(watch) if watch.slot == entry.slot && watch.seq == entry.seq => watch.origin,
                _ => match self.entry_park_origin(entry, row_bytes) {
                    Some(origin) => origin,
                    None => {
                        unlock_parent(child_count, &mut heap);
                        continue;
                    }
                },
            };
            if self.host_tier.has_preparked_origin(origin)
                || self.host_tier.has_local_origin(origin)
            {
                unlock_parent(child_count, &mut heap);
                continue;
            }
            // Skip shadow pre-parking entries already backed or actively being
            // parked by a peer DP-EP rank in `SharedHostTier` (unless local
            // parked deltas anchor on this origin).
            if !self.host_tier.has_delta_referencing(origin)
                && self.entry_backing_key(entry, row_bytes).is_some_and(|bk| {
                    self.host_tier.shared.as_ref().is_some_and(|shared| {
                        shared.has_safe_peer_or_inflight(
                            self.host_tier.owner_id,
                            bk,
                            origin,
                            |base_span, base_pages| {
                                self.has_compatible_resident_base_fast(entry, base_span, base_pages)
                            },
                        )
                    })
                })
            {
                unlock_parent(child_count, &mut heap);
                continue;
            }
            selected = Some((idx, origin));
            break;
        }
        *heap_buf = heap.into_vec();
        selected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::tests::join_restore_serving;

    #[test]
    fn split_two_phase_and_uncredited_shadow_handshake_preserves_budgets_and_clears_stale_state() {
        const SYNC_Q: usize = 8 << 20;
        const SHADOW_Q: usize = 32 << 20;

        // 1. Two-phase split decode (`phase 0` proposal + `phase 1` verify) on round 11:
        //    Phase 0 moves 32 MiB -> remaining = 0; Phase 1 moves a short 2 MiB tail ->
        //    remaining stays 0 (never re-arming a post-sync 6 MiB blocking stall!).
        let rem0 = next_shadow_remaining(None, 11, SYNC_Q, SHADOW_Q);
        assert_eq!(rem0, 0);
        let rem1 = next_shadow_remaining(Some((11, 0, rem0)), 11, SYNC_Q, 2 << 20);
        assert_eq!(rem1, 0);

        // 2. Short Phase-0 tail (3 MiB) with no Phase-1 active ticket leaves exact 5 MiB
        //    remainder for post-sync `advance_host_return` to activate a queued successor.
        let rem_tail = next_shadow_remaining(None, 12, SYNC_Q, 3 << 20);
        assert_eq!(rem_tail, 5 << 20);
        // If Phase 1 then moves 2 MiB on the same round, remaining drops to 3 MiB.
        let rem_tail_p1 = next_shadow_remaining(Some((12, 0, rem_tail)), 12, SYNC_Q, 2 << 20);
        assert_eq!(rem_tail_p1, 3 << 20);
        // New round (13) resets base to `SYNC_Q`.
        let rem_new = next_shadow_remaining(Some((12, 1, 0)), 13, SYNC_Q, 1 << 20);
        assert_eq!(rem_new, 7 << 20);

        // 3. Serving-level handshake: `uncredited_shadow_remaining` is consumed once by
        //    `host_restore_take_uncredited_shadow_remaining` and cleared on credited decode
        //    transitions so a later `WaitHostReturn` never skips its drain slice.
        let mut serving = join_restore_serving(16);
        serving.host_tier.uncredited_shadow_remaining = Some(0);
        assert_eq!(
            serving.host_restore_take_uncredited_shadow_remaining(),
            Some(0)
        );
        assert_eq!(
            serving.host_restore_take_uncredited_shadow_remaining(),
            None
        );

        serving.host_tier.uncredited_shadow_remaining = Some(0);
        serving.host_tier.shadow_round = Some((20, 1, 0));
        assert_eq!(serving.host_restore_take_shadow_remaining(20), Some(0));
        assert_eq!(
            serving.host_restore_take_uncredited_shadow_remaining(),
            None,
            "credited round transition must clear any stale uncredited shadow flag"
        );

        // 4. Credited `enqueue_host_return_shadow_phase` clears stale uncredited flag even
        //    when no transfer is armed, and `--deterministic` refuses both paths.
        serving.host_tier.uncredited_shadow_remaining = Some(0);
        assert!(!serving.enqueue_host_return_shadow_phase(21, 0));
        assert_eq!(
            serving.host_restore_take_uncredited_shadow_remaining(),
            None
        );

        serving.deterministic = true;
        assert!(!serving.enqueue_host_return_shadow_phase(22, 0));
        assert!(!serving.enqueue_host_return_shadow_uncredited());
        serving.deterministic = false;

        // 5. Uncredited shadow never starts a new `PreparkWatch` when `pending` and
        //    `active_prepark` are both empty.
        assert!(!serving.enqueue_host_return_shadow_uncredited());
        assert!(serving.host_tier.prepark_watch.is_none());

        // 6. `advance_host_return_uncredited` skips synchronous advance when
        //    `uncredited_shadow_remaining == Some(0)` without failing or removing a
        //    pending ticket (even when no GPU transfer engine is prepared).
        serving.kv_pool = Some(ember_core::PagePool::new(16));
        let mut live = crate::serve::tests::test_live(NetConn::new(crate::serve::tests::pair().1));
        live.slot = 0;
        let record_bytes = 3usize;
        let image = HostImage::test_payload(vec![1, 2, 3], vec![2], 16, 1).unwrap();
        let boot = serving.prefix_boot.clone().expect("prefix boot");
        let meta = CachedPrefix {
            key: boot.key(
                vec![1; 16],
                RenderIdentity {
                    style: 0,
                    thinking: false,
                },
            ),
            slot: 0,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: 1,
            page_count: 1,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: Some([0xAA; 32]),
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm: StateArm::Dense,
            chain: None,
            link: None,
            writer: Some((1, 1)),
        };
        let record = HostRecord {
            id: 77,
            origin: [0xAA; 32],
            meta,
            image: Arc::new(image),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.inflight_bytes = record.bytes();
        serving
            .host_tier
            .pending
            .push_back(PendingTicket::Queued(QueuedRestore {
                id: 77,
                lane_slot: 0,
                record,
                total: record_bytes as u64,
                lookup_us: 0,
                started: Instant::now(),
                queued_at: Instant::now(),
                journal: None,
            }));
        serving.host_tier.uncredited_shadow_remaining = Some(0);
        serving.advance_host_return_uncredited(&[live]);
        // Ticket must remain intact (skipped synchronous advance cleanly).
        assert_eq!(serving.host_restore_pending_for(0), Some((0, 3)));
        assert_eq!(
            serving.host_restore_take_uncredited_shadow_remaining(),
            None
        );
        serving.host_restore_abort_all();
    }

    #[test]
    fn peer_drained_launch_skips_shadow_h2d_and_prepark_leaving_sync_quantum_intact() {
        let mut serving = join_restore_serving(16);
        let pool = ember_core::PagePool::new(10);
        // Lease 9/10 pages (10% free <= 20% pre-park threshold) so pre-park
        // pressure is active.
        let pressure_lease = pool.lease(9).expect("pressure lease");
        serving.kv_pool = Some(pool);
        assert!(serving.kv_pool_under_prepark_pressure());

        let boot = serving.prefix_boot.clone().expect("prefix boot");
        let make_meta = || CachedPrefix {
            key: boot.key(
                vec![1; 16],
                RenderIdentity {
                    style: 0,
                    thinking: false,
                },
            ),
            slot: 0,
            page_base: 0,
            pages: vec![0],
            lease: None,
            stored_pages: 1,
            page_count: 1,
            snapshot_pages: 0..1,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: Some([0xBB; 32]),
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm: StateArm::Dense,
            chain: None,
            link: None,
            writer: Some((1, 1)),
        };
        serving.cached.push_back(make_meta());

        // 1. Peer-drained credited launch clears stale `uncredited_shadow_remaining`
        //    and skips both background D2H pre-park and shadow H2D without
        //    arming `prepark_watch` or consuming `shadow_round`.
        serving.host_tier.force_peer_drained_for_test = true;
        serving.host_tier.uncredited_shadow_remaining = Some(0);
        assert!(!serving.enqueue_host_return_shadow_phase(30, 0));
        assert_eq!(
            serving.host_restore_take_uncredited_shadow_remaining(),
            None,
            "credited peer-drained round must still clear stale uncredited shadow state"
        );
        assert!(serving.host_tier.prepark_watch.is_none());
        assert!(serving.host_tier.shadow_inflight.is_none());
        assert!(serving.host_tier.shadow_prepark_inflight.is_none());
        assert_eq!(serving.host_restore_take_shadow_remaining(30), None);

        // 2. Mixed two-phase split decode: Phase 0 ran async (recording
        //    `shadow_round = Some((31, 0, 0))`), then Phase 1 is peer-drained ->
        //    Phase 1 returns false and preserves Phase 0's `shadow_round` so
        //    post-step `advance_host_return` skips redundant sync work.
        serving.host_tier.shadow_round = Some((31, 0, 0));
        assert!(!serving.enqueue_host_return_shadow_phase(31, 1));
        assert_eq!(serving.host_restore_take_shadow_remaining(31), Some(0));

        // 3. Peer-drained uncredited launch (e.g. peer-copy prefill rung) skips
        //    unoverlapped 32 MiB shadow H2D and leaves `uncredited_shadow_remaining`
        //    unset so post-step `advance_host_return_uncredited` uses `upload_quantum`.
        let image = HostImage::test_payload(vec![7, 8, 9], vec![2], 16, 1).unwrap();
        let record = HostRecord {
            id: 88,
            origin: [0xBB; 32],
            meta: make_meta(),
            image: Arc::new(image),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.inflight_bytes = record.bytes();
        serving
            .host_tier
            .pending
            .push_back(PendingTicket::Queued(QueuedRestore {
                id: 88,
                lane_slot: 0,
                record,
                total: 3,
                lookup_us: 0,
                started: Instant::now(),
                queued_at: Instant::now(),
                journal: None,
            }));
        assert!(!serving.enqueue_host_return_shadow_uncredited());
        assert!(serving.host_tier.shadow_inflight.is_none());
        assert_eq!(
            serving.host_restore_take_uncredited_shadow_remaining(),
            None
        );

        serving.host_tier.force_peer_drained_for_test = false;
        assert!(!serving.last_launch_peer_drained());
        serving.host_restore_abort_all();
        drop(pressure_lease);
    }

    #[test]
    fn host_vmm_prepark_pressure_and_candidate_selection_prioritize_host_vmm_leaves() {
        use crate::serve::tests::{cached_for, replay_serving, test_boot};
        use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

        let boot = test_boot(0x61, 16);
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.prefix_boot = Some(boot.clone());
        serving.kv_planes = vec![KvPlane {
            va: 0x1000,
            page_bytes: 64,
            pages: 16,
            ..Default::default()
        }];
        let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
        serving.kv_pool = Some(pool.clone());
        serving.slot_lo = 1;
        serving.slot_hi = 16;
        serving.host_tier = HostTier::with_bound(1 << 20);

        // 1. Two-tier Host-VMM boot: VRAM 100% full (8/8) while Host-VMM is
        //    only 50% full (4/8) must NOT trigger shadow pre-park pressure.
        let vram_hold = pool.lease_in_tier(PageTier::Vram, 6).unwrap();
        let host_hold = pool.lease_in_tier(PageTier::HostVmm, 4).unwrap();
        let vram_entry_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        assert_eq!(pool.tier_stats().vram_free, 0);
        assert_eq!(pool.tier_stats().host_vmm_free, 4);
        assert!(
            !serving.kv_pool_under_prepark_pressure(),
            "plenty of Host-VMM L2 headroom must not arm shadow pre-park"
        );

        // Fill Host-VMM to 7/8 (12.5% free <= 20%) -> L2 pre-park pressure engages.
        let host_entry_lease = pool.lease_in_tier(PageTier::HostVmm, 3).unwrap();
        assert_eq!(pool.tier_stats().host_vmm_free, 1);
        assert!(
            serving.kv_pool_under_prepark_pressure(),
            "Host-VMM <= 20% free must arm shadow pre-park ahead of L2 eviction"
        );

        // 2. Cold pure-VRAM leaf (slot 2, older last_used=1) vs newer Host-VMM
        //    leaf (slot 4, last_used=9): `select_prepark_candidate` must prefer
        //    the direct Host-VMM leaf ahead of the pure-VRAM leaf!
        let mut vram_cold = cached_for(&boot, &(0..32).collect::<Vec<_>>(), 2, 0, 1);
        vram_cold.pages = vram_entry_lease.pages().iter().map(|&p| p as i32).collect();
        vram_cold.lease = Some(vram_entry_lease);
        vram_cold.writer = Some((1, 2));
        vram_cold.seq = 1;
        vram_cold.last_used = 1;

        let mut host_leaf = cached_for(&boot, &(200..248).collect::<Vec<_>>(), 4, 10, 1);
        host_leaf.pages = host_entry_lease.pages().iter().map(|&p| p as i32).collect();
        host_leaf.lease = Some(host_entry_lease);
        host_leaf.writer = Some((1, 4));
        host_leaf.seq = 3;
        host_leaf.last_used = 9;

        let sig_before = entry_pages_sig(&host_leaf);
        serving.cached.push_back(vram_cold);
        serving.cached.push_back(host_leaf);

        let (chosen_idx, _) = serving
            .select_prepark_candidate(64)
            .expect("must select direct Host-VMM leaf");
        assert_eq!(
            serving.cached[chosen_idx].slot, 4,
            "must prefer direct Host-VMM leaf slot 4 over colder pure-VRAM leaf slot 2"
        );

        // 3. `clear_prepark_watch_if_slot_in` keeps watch on slot 4 across
        //    unrelated slot 99 migration, and clears it when slot 4 is touched.
        serving.host_tier.test_arm_prepark_watch(4, 3, sig_before);
        serving.host_tier.clear_prepark_watch_if_slot_in(&[99, 100]);
        assert!(
            serving.host_tier.test_has_prepark_watch(),
            "unrelated VMM migration must not cancel quiet cold Host-VMM PreparkWatch"
        );
        serving.host_tier.clear_prepark_watch_if_slot_in(&[10, 4]);
        assert!(
            !serving.host_tier.test_has_prepark_watch(),
            "migrated slot/descendant must immediately clear PreparkWatch"
        );

        // `entry_pages_sig` changes on any page-table rewrite.
        serving.cached[chosen_idx].pages[0] = 0;
        assert_ne!(entry_pages_sig(&serving.cached[chosen_idx]), sig_before);

        drop((vram_hold, host_hold));
    }

    #[test]
    fn promote_preparked_policy_victims_promotes_preparked_and_skips_sync_gather() {
        use crate::serve::tests::{cached_for, replay_plan, replay_serving, test_boot};

        let boot = test_boot(0x62, 16);
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.prefix_boot = Some(boot.clone());
        serving.kv_planes = vec![KvPlane {
            va: 0x1000,
            page_bytes: 64,
            pages: 16,
            ..Default::default()
        }];
        serving.slot_lo = 1;
        serving.slot_hi = 16;
        serving.host_tier = HostTier::with_bound(1 << 20);
        let mut plan = replay_plan();
        plan.buffers.push(ember_core::plan::BufferBinding {
            name: "state_pool".to_string(),
            capacity: 16 * 64,
            dtype: "uint8".to_string(),
            shape: vec![16, 64],
            device: None,
            offset: Some(0),
            arena_selector: None,
        });
        serving.plan_override = Some(plan);

        // Victim A: NOT shadow-preparked.
        let mut unpreparked = cached_for(&boot, &(0..16).collect::<Vec<_>>(), 2, 0, 1);
        unpreparked.pages = vec![8];
        unpreparked.writer = Some((1, 2));
        unpreparked.seq = 10;

        // Victim B: ALREADY shadow-preparked.
        let mut preparked = cached_for(&boot, &(100..116).collect::<Vec<_>>(), 3, 9, 1);
        preparked.pages = vec![9];
        preparked.writer = Some((1, 3));
        preparked.seq = 11;
        let origin_b = serving
            .entry_park_origin(&preparked, 64)
            .expect("origin for preparked victim");
        let image_b = HostImage::test_payload(vec![1u8; 128], vec![64], 16, 64).unwrap();
        let rec_b = HostRecord {
            id: 0,
            origin: origin_b,
            meta: stripped_meta(&preparked, origin_b),
            image: Arc::new(image_b),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.preparked_bytes = rec_b.bytes();
        serving.host_tier.preparked.push_back(PreparkedEntry {
            seq: preparked.seq,
            record: rec_b,
        });

        // 1. Un-preparked victim with `allow_sync_gather = false`: skips sync
        //    D2H cleanly (`Ok(())`, 0 records, never touches `host_tier.transfer`).
        let mut fence = ParkBurstFence::Pending;
        serving
            .park_one_victim(&unpreparked, &[2, 3], &mut fence, false)
            .expect(
                "allow_sync_gather=false must skip un-preparked victim without touching transfer",
            );
        assert!(serving.host_tier.records.is_empty());

        // Contrast: `allow_sync_gather = true` attempts synchronous transfer and
        // fails because `host_tier.transfer` is absent.
        let sync_err = serving
            .park_one_victim(&unpreparked, &[2, 3], &mut fence, true)
            .expect_err("allow_sync_gather=true must reach synchronous transfer path");
        assert!(
            format!("{sync_err:#}").contains("host tier transfer was not prepared"),
            "unexpected error: {sync_err:#}"
        );

        // 2. Pre-parked victim with `allow_sync_gather = false`: O(1)-promotes
        //    into `records` without touching `host_tier.transfer`.
        serving
            .park_one_victim(&preparked, &[2, 3], &mut fence, false)
            .expect("allow_sync_gather=false must O(1)-promote pre-parked victim");
        assert!(serving.host_tier.preparked.is_empty());
        assert_eq!(serving.host_tier.records.len(), 1);
        assert!(serving.host_tier.has_local_origin(origin_b));

        // 3. `promote_preparked_policy_victims` always clears a watch targeting
        //    an evicted victim even when `preparked` is empty.
        serving.host_tier.test_arm_prepark_watch(2, 10, 0);
        let mut evicted = vec![unpreparked];
        serving.promote_preparked_policy_victims(&mut evicted);
        assert!(!serving.host_tier.test_has_prepark_watch());
    }

    #[test]
    fn park_policy_victims_skips_sync_gather_for_host_vmm_pages_and_keeps_prepark_and_vram() {
        use crate::serve::tests::{cached_for, replay_plan, replay_serving, test_boot};
        use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

        let boot = test_boot(0x63, 16);
        let pool = PagePool::with_tiers(8, 8, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.prefix_boot = Some(boot.clone());
        serving.kv_pool = Some(pool.clone());
        serving.kv_planes = vec![KvPlane {
            va: 0x1000,
            page_bytes: 64,
            pages: 16,
            ..Default::default()
        }];
        serving.slot_lo = 1;
        serving.slot_hi = 16;
        serving.host_tier = HostTier::with_bound(1 << 20);
        let mut plan = replay_plan();
        plan.buffers.push(ember_core::plan::BufferBinding {
            name: "state_pool".to_string(),
            capacity: 16 * 64,
            dtype: "uint8".to_string(),
            shape: vec![16, 64],
            device: None,
            offset: Some(0),
            arena_selector: None,
        });
        serving.plan_override = Some(plan);

        // 1. Un-preparked Host-VMM victim (`pages = [8]` in `[8, 16)`) with
        //    `allow_sync_gather = true` (all non-L2 eviction call sites):
        //    skips sync double-PCIe D2H cleanly without touching `transfer`.
        let host_lease = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        let host_pid = host_lease.pages()[0] as i32;
        assert!(host_pid >= 8);
        let mut host_victim = cached_for(&boot, &(0..16).collect::<Vec<_>>(), 2, 0, 1);
        host_victim.pages = vec![host_pid];
        host_victim.lease = Some(host_lease);
        host_victim.writer = Some((1, 2));
        host_victim.seq = 10;

        let mut fence = ParkBurstFence::Pending;
        serving
            .park_one_victim(&host_victim, &[2], &mut fence, true)
            .expect("un-preparked HostVmm victim must skip sync gather even when allow_sync_gather=true");
        assert!(serving.host_tier.records.is_empty());

        // 2. Contrast: un-preparked pure-VRAM victim (`pages = [0]` in `[0, 8)`)
        //    on the same two-tier pool STILL reaches the single-hop VRAM gather path.
        let vram_lease = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let vram_pid = vram_lease.pages()[0] as i32;
        assert!(vram_pid < 8);
        let mut vram_victim = cached_for(&boot, &(16..32).collect::<Vec<_>>(), 3, 0, 1);
        vram_victim.pages = vec![vram_pid];
        vram_victim.lease = Some(vram_lease);
        vram_victim.writer = Some((1, 3));
        vram_victim.seq = 11;

        let vram_err = serving
            .park_one_victim(&vram_victim, &[3], &mut fence, true)
            .expect_err("pure-VRAM victim must still attempt single-hop sync gather");
        assert!(
            format!("{vram_err:#}").contains("host tier transfer was not prepared"),
            "unexpected error: {vram_err:#}"
        );

        // 3. Pre-parked Host-VMM victim with `allow_sync_gather = true`:
        //    still O(1)-promotes into `records` with zero device I/O.
        let host_lease_b = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        let host_pid_b = host_lease_b.pages()[0] as i32;
        let mut preparked_host = cached_for(&boot, &(32..48).collect::<Vec<_>>(), 4, 0, 1);
        preparked_host.pages = vec![host_pid_b];
        preparked_host.lease = Some(host_lease_b);
        preparked_host.writer = Some((1, 4));
        preparked_host.seq = 12;
        let origin_b = serving
            .entry_park_origin(&preparked_host, 64)
            .expect("origin for preparked host victim");
        let image_b = HostImage::test_payload(vec![2u8; 128], vec![64], 16, 64).unwrap();
        let rec_b = HostRecord {
            id: 0,
            origin: origin_b,
            meta: stripped_meta(&preparked_host, origin_b),
            image: Arc::new(image_b),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.preparked_bytes = rec_b.bytes();
        serving.host_tier.preparked.push_back(PreparkedEntry {
            seq: preparked_host.seq,
            record: rec_b,
        });

        serving
            .park_one_victim(&preparked_host, &[4], &mut fence, true)
            .expect("pre-parked HostVmm victim must O(1)-promote under allow_sync_gather=true");
        assert!(serving.host_tier.preparked.is_empty());
        assert_eq!(serving.host_tier.records.len(), 1);
        assert!(serving.host_tier.has_local_origin(origin_b));

        // 4. Stale pre-park (Delta whose base is missing) on a Host-VMM victim:
        //    recycles the stale pre-park and skips sync fallback instead of
        //    falling through to double-PCIe `gather_with_row`.
        let host_lease_c = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        let host_pid_c = host_lease_c.pages()[0] as i32;
        let mut stale_host = cached_for(&boot, &(48..64).collect::<Vec<_>>(), 5, 0, 1);
        stale_host.pages = vec![host_pid_c];
        stale_host.lease = Some(host_lease_c);
        stale_host.writer = Some((1, 5));
        stale_host.seq = 13;
        let origin_c = serving
            .entry_park_origin(&stale_host, 64)
            .expect("origin for stale prepark victim");
        let image_c = HostImage::test_payload(vec![3u8; 64], vec![64], 16, 64).unwrap();
        let rec_c = HostRecord {
            id: 0,
            origin: origin_c,
            meta: stripped_meta(&stale_host, origin_c),
            image: Arc::new(image_c),
            pages_kind: RecordPages::Delta {
                base_origin: [0xEE; 32],
                base_span: 16,
                base_pages: 1,
            },
            backing_key: None,
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.preparked_bytes = rec_c.bytes();
        serving.host_tier.preparked.push_back(PreparkedEntry {
            seq: stale_host.seq,
            record: rec_c,
        });

        serving
            .park_one_victim(&stale_host, &[5], &mut fence, true)
            .expect("stale HostVmm pre-park rejection must not fall through to sync D2H");
        assert!(serving.host_tier.preparked.is_empty());
        assert_eq!(serving.host_tier.records.len(), 1);

        // 5. Mixed-tier Delta vs Full: a child whose resident ancestor base is
        //    in Host-VMM (`[host_pid]`) and whose own delta page is in VRAM
        //    (`[vram_pid2]`) gathers only `[vram_pid2]` when delta-eligible,
        //    but skips sync gather when its ancestor is co-evicted (`Full`).
        let anc_lease = pool.lease_in_tier(PageTier::HostVmm, 1).unwrap();
        let anc_pid = anc_lease.pages()[0] as i32;
        let mut anc = cached_for(&boot, &(100..116).collect::<Vec<_>>(), 6, 0, 1);
        anc.pages = vec![anc_pid];
        anc.lease = Some(anc_lease);
        anc.writer = Some((1, 6));
        anc.seq = 14;
        anc.link = Some(ChainLink {
            parent: None,
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: true,
            shared_or_forked: true,
            reused: true,
        });
        serving.cached.push_back(anc);

        let child_lease = pool.lease_in_tier(PageTier::Vram, 1).unwrap();
        let child_pid = child_lease.pages()[0] as i32;
        let mut child = cached_for(&boot, &(100..132).collect::<Vec<_>>(), 7, 0, 2);
        child.pages = vec![anc_pid, child_pid];
        child.lease = Some(child_lease);
        child.writer = Some((1, 7));
        child.seq = 15;
        child.link = Some(ChainLink {
            parent: Some(6),
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
            reused: false,
        });

        // With ancestor slot 6 still resident, `delta_base_for_park` selects
        // `Delta { base_pages: 1 }`, so `gather_pages = [child_pid]` (VRAM only)
        // and reaches single-hop sync transfer.
        let delta_err = serving
            .park_one_victim(&child, &[7], &mut fence, true)
            .expect_err("VRAM-only delta tail must still reach single-hop sync gather");
        assert!(
            format!("{delta_err:#}").contains("host tier transfer was not prepared"),
            "unexpected error: {delta_err:#}"
        );

        // When ancestor slot 6 is co-evicted (`excluded_slots = &[6, 7]`), the
        // child falls back to `Full` (`gather_pages = [anc_pid, child_pid]`,
        // hitting Host-VMM) and skips sync gather cleanly.
        serving
            .park_one_victim(&child, &[6, 7], &mut fence, true)
            .expect("Full gather spanning HostVmm ancestor must skip sync double-PCIe D2H");

        // 6. Early fast-skip in `park_policy_victims` when HostTier is empty and
        //    every victim's lease lives in Host-VMM: still clears `prepark_watch`
        //    and avoids lazily activating HostTier (`host_tier_ready()`).
        serving.host_tier = HostTier::with_bound(1 << 20);
        serving.host_tier.test_arm_prepark_watch(2, 10, 0);
        let mut early_victims = vec![host_victim];
        serving.park_policy_victims(&mut early_victims);
        assert!(!serving.host_tier.test_has_prepark_watch());
        assert!(serving.host_tier.transfer.is_none());
        assert_eq!(serving.host_tier.headroom_declines, 0);
    }

    #[test]
    fn stale_prepark_rejection_does_not_register_doomed_shared_publish_claim() {
        use crate::serve::tests::{cached_for, replay_plan, replay_serving, test_boot};
        use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

        let boot = test_boot(0x64, 16);
        let pool = PagePool::with_tiers(4, 4, KvHygiene::Off, PageAllocPolicy::Buddy);
        let mut serving = replay_serving(false, &[], false);
        serving.page_tokens = 16;
        serving.prefix_boot = Some(boot.clone());
        serving.kv_pool = Some(pool.clone());
        serving.kv_planes = vec![KvPlane {
            va: 0x1000,
            page_bytes: 64,
            pages: 8,
            ..Default::default()
        }];
        serving.slot_lo = 1;
        serving.slot_hi = 8;
        let shared = Arc::new(SharedHostTier::new());
        serving.host_tier = HostTier::with_bound(1 << 20);
        serving.host_tier.attach_shared(Arc::clone(&shared));
        let mut plan = replay_plan();
        plan.buffers.push(ember_core::plan::BufferBinding {
            name: "state_pool".to_string(),
            capacity: 8 * 64,
            dtype: "uint8".to_string(),
            shape: vec![8, 64],
            device: None,
            offset: Some(0),
            arena_selector: None,
        });
        serving.plan_override = Some(plan);

        // 1. Stale `Delta` pre-park (missing base, valid 1-page delta image for
        //    a 2-page Host-VMM victim) under `allow_sync_gather = true`:
        //    recycled BEFORE registering a cross-rank `PublishClaimGuard`, so
        //    `SharedHostTier` never sees a doomed in-flight claim.
        let host_lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let host_pages: Vec<i32> = host_lease.pages().iter().map(|&p| p as i32).collect();
        let mut stale_host = cached_for(&boot, &(0..32).collect::<Vec<_>>(), 1, 0, 2);
        stale_host.pages = host_pages;
        stale_host.lease = Some(host_lease);
        stale_host.writer = Some((1, 1));
        stale_host.seq = 21;
        let origin_stale_host = serving
            .entry_park_origin(&stale_host, 64)
            .expect("origin for stale host victim");
        let backing_key_host = serving
            .entry_backing_key(&stale_host, 64)
            .expect("test fixture must exercise SharedHostTier claim path");
        let stale_img = HostImage::test_payload(vec![1u8; 128], vec![64], 16, 64).unwrap();
        assert_eq!(stale_img.pages(), 1);
        let stale_rec = HostRecord {
            id: 0,
            origin: origin_stale_host,
            meta: stripped_meta(&stale_host, origin_stale_host),
            image: Arc::new(stale_img),
            pages_kind: RecordPages::Delta {
                base_origin: [0xAB; 32],
                base_span: 16,
                base_pages: 1,
            },
            backing_key: Some(backing_key_host),
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.preparked_bytes = stale_rec.bytes();
        serving.host_tier.preparked.push_back(PreparkedEntry {
            seq: stale_host.seq,
            record: stale_rec,
        });

        let mut fence = ParkBurstFence::Pending;
        serving
            .park_one_victim(&stale_host, &[1], &mut fence, true)
            .expect("stale HostVmm pre-park must recycle and skip sync gather");
        assert!(serving.host_tier.preparked.is_empty());
        assert_eq!(shared.test_claim_count(), 0);
        assert_eq!(shared.inflight_len(), 0);
        assert_eq!(shared.len(), 0);

        // 2. Stale `Delta` pre-park on a 2-page VRAM victim under
        //    `allow_sync_gather = false` (`promote_preparked_policy_victims`):
        //    recycled BEFORE claiming as well.
        let vram_lease = pool.lease_in_tier(PageTier::Vram, 2).unwrap();
        let vram_pages: Vec<i32> = vram_lease.pages().iter().map(|&p| p as i32).collect();
        let mut stale_vram = cached_for(&boot, &(32..64).collect::<Vec<_>>(), 2, 0, 2);
        stale_vram.pages = vram_pages;
        stale_vram.lease = Some(vram_lease);
        stale_vram.writer = Some((1, 2));
        stale_vram.seq = 22;
        let origin_stale_vram = serving
            .entry_park_origin(&stale_vram, 64)
            .expect("origin for stale vram victim");
        let backing_key_vram = serving
            .entry_backing_key(&stale_vram, 64)
            .expect("backing key for vram victim");
        let stale_img2 = HostImage::test_payload(vec![2u8; 128], vec![64], 16, 64).unwrap();
        let stale_rec2 = HostRecord {
            id: 0,
            origin: origin_stale_vram,
            meta: stripped_meta(&stale_vram, origin_stale_vram),
            image: Arc::new(stale_img2),
            pages_kind: RecordPages::Delta {
                base_origin: [0xCD; 32],
                base_span: 16,
                base_pages: 1,
            },
            backing_key: Some(backing_key_vram),
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.preparked_bytes = stale_rec2.bytes();
        serving.host_tier.preparked.push_back(PreparkedEntry {
            seq: stale_vram.seq,
            record: stale_rec2,
        });

        serving
            .park_one_victim(&stale_vram, &[2], &mut fence, false)
            .expect("stale pre-park under allow_sync_gather=false must skip without claiming");
        assert!(serving.host_tier.preparked.is_empty());
        assert_eq!(shared.test_claim_count(), 0);
        assert_eq!(shared.inflight_len(), 0);
        assert_eq!(shared.len(), 0);

        // 3. Mismatched-page `Full` pre-park (1 page instead of 2) on Host-VMM
        //    victim: also recycled BEFORE claiming (`test_claim_count == 0`).
        let bad_pages_img = HostImage::test_payload(vec![4u8; 128], vec![64], 16, 64).unwrap();
        assert_eq!(bad_pages_img.pages(), 1);
        let bad_pages_rec = HostRecord {
            id: 0,
            origin: origin_stale_host,
            meta: stripped_meta(&stale_host, origin_stale_host),
            image: Arc::new(bad_pages_img),
            pages_kind: RecordPages::Full,
            backing_key: Some(backing_key_host),
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.preparked_bytes = bad_pages_rec.bytes();
        serving.host_tier.preparked.push_back(PreparkedEntry {
            seq: stale_host.seq,
            record: bad_pages_rec,
        });

        serving
            .park_one_victim(&stale_host, &[1], &mut fence, true)
            .expect("page-mismatched pre-park must recycle and skip sync gather without claiming");
        assert!(serving.host_tier.preparked.is_empty());
        assert_eq!(shared.test_claim_count(), 0);
        assert_eq!(shared.inflight_len(), 0);
        assert_eq!(shared.len(), 0);

        // 4. Valid 2-page `Full` pre-park (2*64 + 64 = 192 B) on a Host-VMM
        //    victim STILL claims, O(1)-promotes, and publishes into `SharedHostTier`.
        let valid_img = HostImage::test_payload(vec![3u8; 192], vec![64], 16, 64).unwrap();
        assert_eq!(valid_img.pages(), 2);
        let valid_rec = HostRecord {
            id: 0,
            origin: origin_stale_host,
            meta: stripped_meta(&stale_host, origin_stale_host),
            image: Arc::new(valid_img),
            pages_kind: RecordPages::Full,
            backing_key: Some(backing_key_host),
            peer_sourced: false,
            session: None,
        };
        serving.host_tier.preparked_bytes = valid_rec.bytes();
        serving.host_tier.preparked.push_back(PreparkedEntry {
            seq: stale_host.seq,
            record: valid_rec,
        });

        serving
            .park_one_victim(&stale_host, &[1], &mut fence, true)
            .expect("valid Full pre-park must still claim, promote, and publish");
        assert!(serving.host_tier.preparked.is_empty());
        assert_eq!(shared.test_claim_count(), 1);
        assert_eq!(shared.inflight_len(), 0);
        assert_eq!(shared.len(), 1);
    }
}
