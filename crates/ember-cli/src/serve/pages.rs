//! Strict page clears, the snapshot ring, lease/evict and page placement; moved out of `serve.rs` unchanged (wave 0).
use super::*;

impl Serving {
    /// Clear the KV pages a new owner is about to write (`strict` only).
    ///
    /// A hit inherits the first `restored` pages from its cache entry; those
    /// bytes are the prefix the entry advertises and must survive. Every page
    /// after them is newly owned by this request and may hold the previous
    /// owner's tail, so it is cleared before the first launch that can write it.
    pub(crate) fn strict_clear_window(
        &mut self,
        resume: &crate::contract_stage::Resume,
        window: &[i32],
    ) -> Result<()> {
        if self.hygiene != KvHygiene::Strict || window.is_empty() {
            return Ok(());
        }
        let cleared = strict_clear_window_with(
            &self.s.cuda,
            self.stream,
            &self.kv_planes,
            resume.prefix_len,
            self.page_tokens,
            window,
        )?;
        self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
        Ok(())
    }

    /// Clear a fresh pool lease's reported reuse pages before it is staged.
    ///
    /// `PageLease::clear_list` names the ids the pool handed out after a
    /// previous owner released them; clearing them at grant means a request
    /// never writes KV on top of retained bytes (and partially filled final
    /// pages never leak stale bytes into DSA supertiles), even if its window
    /// arithmetic later skips a page.
    ///
    /// - `KvHygiene::ReuseAsync` queues coalesced `cuMemsetD8Async` directly on
    ///   `self.stream` with zero host `cuStreamSynchronize` (`0` fences).
    /// - `KvHygiene::Strict` fences `self.stream` after the clears.
    ///
    /// The list is consumed only after the clear succeeds, so a failed clear
    /// stays dirty for the next lease.
    pub(crate) fn clear_lease_pages(&mut self, lease: &mut ember_core::PageLease) {
        if !self.hygiene.clears_on_reuse() || self.kv_planes.is_empty() {
            return;
        }
        let clear_list = lease.clear_list();
        if clear_list.is_empty() {
            return;
        }
        const INLINE_CLEAR_IDS: usize = 64;
        let result = if clear_list.len() <= INLINE_CLEAR_IDS {
            let mut stack = [0i32; INLINE_CLEAR_IDS];
            for (dst, &page) in stack.iter_mut().zip(clear_list.iter()) {
                *dst = page as i32;
            }
            self.clear_lease_ids(&stack[..clear_list.len()])
        } else {
            let tls_result = CLEAR_LEASE_IDS_SCRATCH
                .try_with(|cell| {
                    let Ok(mut ids) = cell.try_borrow_mut() else {
                        return None;
                    };
                    ids.clear();
                    ids.extend(clear_list.iter().map(|&page| page as i32));
                    let res = self.clear_lease_ids(&ids);
                    ids.clear();
                    if ids.capacity() > 4_096 {
                        ids.shrink_to(512);
                    }
                    Some(res)
                })
                .ok()
                .flatten();
            if let Some(res) = tls_result {
                res
            } else {
                let ids: Vec<i32> = clear_list.iter().map(|&page| page as i32).collect();
                self.clear_lease_ids(&ids)
            }
        };
        let cleared = match result {
            Ok(cleared) => cleared,
            Err(error) => {
                serve_err!("[  warn  ] Hygiene.  could not clear a reused page lease: {error:#}");
                return;
            }
        };
        lease.mark_cleared();
        self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
    }

    fn clear_lease_ids(&self, ids: &[i32]) -> Result<u64> {
        let fence = self.hygiene.fences_reuse_clear();
        #[cfg(test)]
        if let Some(device) = self.clear_probe.clone() {
            return if fence {
                strict_clear_ids_with(&*device, self.stream, &self.kv_planes, ids)
            } else {
                async_clear_ids_with(&*device, self.stream, &self.kv_planes, ids)
            };
        }
        if fence {
            strict_clear_ids_with(&self.s.cuda, self.stream, &self.kv_planes, ids)
        } else {
            async_clear_ids_with(&self.s.cuda, self.stream, &self.kv_planes, ids)
        }
    }

    /// Clear the pages a finished lane owned before its lease is returned.
    ///
    /// The request boundary is a release path of its own: a pooled lane's lease
    /// is the suffix the request owned (the store split the prefix off), and a
    /// static lane's owned ids are `pages[ceil(prefix/page)..]`. Clearing here
    /// keeps a completed request's bytes out of the pool/window even if the next
    /// owner never grants a lease for them (`strict` only; `reuse-async` leaves
    /// the returned ids marked dirty in the pool bitset and clears them
    #[inline]
    pub(in crate::serve) fn phase1_source_hold_overlaps_lease(
        &self,
        lease: &ember_core::PageLease,
    ) -> bool {
        !self.phase1_source_hold.active_pages.is_empty()
            && lease.pages().iter().any(|&p| {
                u32::try_from(p)
                    .is_ok_and(|pid| self.phase1_source_hold.active_pages.contains(&pid))
            })
    }

    #[inline]
    fn intercept_phase1_source_lease(&mut self, slot: &mut Option<ember_core::PageLease>) -> bool {
        if self.phase1_source_hold.active_pages.is_empty() {
            return false;
        }
        let overlaps = slot
            .as_ref()
            .is_some_and(|lease| self.phase1_source_hold_overlaps_lease(lease));
        if overlaps {
            if let Some(lease) = slot.take() {
                self.phase1_source_hold.held_leases.push(lease);
                return true;
            }
        }
        false
    }

    fn intercept_phase1_source_entries(&mut self, entries: &mut Vec<CachedPrefix>) {
        if self.phase1_source_hold.active_pages.is_empty() || entries.is_empty() {
            return;
        }
        let mut keep = Vec::with_capacity(entries.len());
        for entry in entries.drain(..) {
            let overlaps = entry.lease.as_ref().is_some_and(|l| {
                l.pages().iter().any(|&p| {
                    u32::try_from(p)
                        .is_ok_and(|pid| self.phase1_source_hold.active_pages.contains(&pid))
                })
            }) || self
                .phase1_source_hold
                .active_pages
                .iter()
                .any(|&pid| entry.owns_page(i64::from(pid)));
            if overlaps {
                self.phase1_source_hold.held_entries.push(entry);
            } else {
                keep.push(entry);
            }
        }
        *entries = keep;
    }

    /// Publish live per-rank SA-tail host memory gauges when SA telemetry is
    /// armed (preserving Class A isolation on non-SA packages).
    #[inline]
    pub(in crate::serve) fn sync_sa_tail_memory_metrics(&self) {
        if self.metrics.phase.is_sa_tail_armed() {
            let (prefix_bytes, slot_bytes) = self.mtp_split_depth.sa_tail.memory_bytes();
            self.metrics
                .phase
                .set_sa_tail_memory_bytes(prefix_bytes, slot_bytes);
        }
    }

    /// Release one `(slot, generation)` entry from the per-rank SA tail table
    /// and refresh live SA host-RAM gauges when armed.
    #[inline]
    pub(in crate::serve) fn release_sa_tail_slot_id(&mut self, slot: i64, generation: i64) {
        if let (Ok(slot), Ok(gen)) = (usize::try_from(slot), u64::try_from(generation)) {
            self.mtp_split_depth.sa_tail.release_slot(slot, gen);
            self.sync_sa_tail_memory_metrics();
        }
    }

    /// Resolve the tenant-isolated [`ember_core::FleetCorpusSa`] scope for
    /// `lane`. Fails closed (`None`) under `--deterministic`, for any unsalted
    /// request (preventing cross-user speculative timing side-channels on
    /// shared-key or unauthenticated deployments), or for unauthenticated lanes
    /// on an API-key-protected boot.
    #[inline]
    pub(in crate::serve) fn lane_sa_fleet_scope(&self, lane: &Live) -> Option<u64> {
        if self.deterministic {
            return None;
        }
        let salt = lane.cache_salt?;
        let token: Option<&str> = lane.sink.token().map(std::convert::AsRef::as_ref);
        if self.api_keys.is_some() && token.is_none() {
            return None;
        }
        Some(crate::dp_ep_spec_policy::hybrid::compute_fleet_scope_id(
            token,
            Some(salt),
        ))
    }

    /// Release any per-rank SA tail table entry owned by `lane` across all
    /// retirement paths (normal finish, dense decode, cancel/disconnect,
    /// fault, and rebalance departure), and ingest strictly cleanly-finished
    /// (`lane.done && lane.failure.is_none() && !lane.gone`) explicit-salt
    /// completions into `FleetCorpusSa` at most once.
    #[inline]
    pub(in crate::serve) fn release_sa_tail_lane(&mut self, lane: &Live) {
        let mut touched = false;
        if lane.done
            && lane.failure.is_none()
            && !lane.gone
            && lane.out.len() >= ember_core::FLEET_MIN_INGEST_TOKENS
        {
            if let Some(scope) = self.lane_sa_fleet_scope(lane) {
                if self.mtp_split_depth.sa_tail.ingest_fleet_corpus_segment(
                    Some(scope),
                    lane.cache_salt,
                    &lane.out,
                ) {
                    touched = true;
                }
            }
        }
        if let Ok(slot) = usize::try_from(lane.slot) {
            if let Some(sidecar) = lane.mtp.as_ref() {
                if let Ok(gen) = u64::try_from(sidecar.lane.generation) {
                    self.mtp_split_depth.sa_tail.release_slot(slot, gen);
                    touched = true;
                }
            }
            if let Ok(gen) = u64::try_from(lane.resume.generation) {
                self.mtp_split_depth.sa_tail.release_slot(slot, gen);
                touched = true;
            }
        }
        if touched {
            self.sync_sa_tail_memory_metrics();
        }
    }

    /// asynchronously on next grant without fencing on release).
    pub(crate) fn release_lane_pages(&mut self, lane: &mut Live) {
        // Releasing host SA slot memory touches no GPU stream, so always drop
        // it even on abandoned launches or hygiene-off boots.
        self.release_sa_tail_lane(lane);
        // A stop that abandoned a launch may not touch the serving stream: the
        // clear fences it (`KvClearDevice::fence_stream` is
        // `cuStreamSynchronize`) and the abandoned launch may still be queued
        // there, so the pages are left to the frozen pool (`docs/561` §6).
        if self.abandoned_launch {
            return;
        }
        if self.intercept_phase1_source_lease(&mut lane.pool_lease) {
            return;
        }
        if !self.hygiene.clears_on_release() || self.kv_planes.is_empty() {
            return;
        }
        #[cfg(test)]
        if let Some(device) = self.clear_probe.clone() {
            release_lane_pages_with(
                &*device,
                self.stream,
                &self.kv_planes,
                self.kv_pool.as_ref(),
                self.page_tokens,
                &mut self.pages_cleared_on_reuse,
                lane,
            );
            return;
        }
        let cuda = Rc::clone(&self.s.cuda);
        release_lane_pages_with(
            &cuda,
            self.stream,
            &self.kv_planes,
            self.kv_pool.as_ref(),
            self.page_tokens,
            &mut self.pages_cleared_on_reuse,
            lane,
        );
    }

    /// Clear every page a pooled lease names (`strict` only), then drop it and
    /// consume the pool's dirty mark. Under `off`, `boot`, and `reuse-async`,
    /// simply drop the lease so its pages return to the pool without fencing.
    /// A failed strict clear is logged; the drop still returns the pages and
    /// the next grant retries them.
    pub(crate) fn release_leased_pages(&mut self, lease: ember_core::PageLease) {
        // Same stop disposition as `release_lane_pages`: no stream fence on a
        // stream an abandoned launch may still own.
        if self.abandoned_launch {
            return;
        }
        self.fence_compute_stream_if_lease_holds_host_vmm(&lease);
        if self.phase1_source_hold_overlaps_lease(&lease) {
            self.phase1_source_hold.held_leases.push(lease);
            return;
        }
        // Only `strict` clears on release; a boot with no mapped KV plane also
        // has no byte to clear. Dropping the lease returns its pages (and under
        // `reuse-async`, records them in the pool's dirty bitset for the next
        // async grant clear).
        if !self.hygiene.clears_on_release() || self.kv_planes.is_empty() {
            drop(lease);
            return;
        }
        #[cfg(test)]
        if let Some(device) = self.clear_probe.clone() {
            release_leased_pages_with(
                &*device,
                self.stream,
                &self.kv_planes,
                self.kv_pool.as_ref(),
                &mut self.pages_cleared_on_reuse,
                lease,
            );
            return;
        }
        release_leased_pages_with(
            &self.s.cuda,
            self.stream,
            &self.kv_planes,
            self.kv_pool.as_ref(),
            &mut self.pages_cleared_on_reuse,
            lease,
        );
    }

    /// Clear every live lane of a wave that will never finish, then release its
    /// snapshot rows.
    ///
    /// A wave abort drops each `Live`; `PageLease::Drop` only returns its ids,
    /// so without this pass an aborted lane's owned bytes stay readable until a
    /// later lease happens to cover them (or forever if one never does). The
    /// lanes are still intact after `abandon_wave` returned their pins and
    /// reservations, so this is the release boundary for the abort path.
    pub(crate) fn clear_abandoned_lanes(&mut self, lives: &mut [Live]) {
        if self.abandoned_launch {
            return;
        }
        // Hold any abandoned lane's lease that overlaps in-flight Phase-1 BAR1
        // source pages before strict clearing or `Live` drop returns them.
        if !self.phase1_source_hold.active_pages.is_empty() {
            for lane in lives.iter_mut() {
                let _ = self.intercept_phase1_source_lease(&mut lane.pool_lease);
            }
        }
        if self.hygiene != KvHygiene::Strict || self.kv_planes.is_empty() {
            return;
        }
        #[cfg(test)]
        if let Some(device) = self.clear_probe.clone() {
            self.clear_abandoned_lanes_with(&*device, lives);
            return;
        }
        let cuda = Rc::clone(&self.s.cuda);
        self.clear_abandoned_lanes_with(&cuda, lives);
    }

    /// The device half of [`Self::clear_abandoned_lanes`].
    ///
    /// On devices supporting stream-ordered async clears (`cuMemsetD8Async`),
    /// coalesces every abandoned lane's owned KV pages and unowned snapshot
    /// aliases into one batched async pass behind a single `fence_stream`
    /// (`4 * lanes -> 1` syncs), falling back to per-lane clears on error so
    /// healthy lanes still clear cleanly.
    pub(crate) fn clear_abandoned_lanes_with<D: crate::session::KvClearDevice + ?Sized>(
        &mut self,
        device: &D,
        lives: &mut [Live],
    ) {
        if self.abandoned_launch || self.hygiene != KvHygiene::Strict || self.kv_planes.is_empty() {
            return;
        }
        if device.supports_async_clear() && !lives.is_empty() {
            let page = self.page_tokens.max(1);
            let mut all_ids: Vec<i32> = Vec::new();
            let mut lane_pool_ids: Vec<Vec<u64>> = Vec::with_capacity(lives.len());
            let mut lane_static_counts: Vec<u64> = Vec::with_capacity(lives.len());
            let mut lane_aliases: Vec<(Vec<u64>, u64)> = Vec::new();
            let mut seen_slots: Vec<i64> = Vec::new();
            let mut batch_eligible = true;

            for lane in lives.iter() {
                if let Some(lease) = lane.pool_lease.as_ref() {
                    let pages = lease.pages();
                    let mut u64s = Vec::with_capacity(pages.len());
                    for &id in pages {
                        if let Ok(id_i32) = i32::try_from(id) {
                            all_ids.push(id_i32);
                            u64s.push(id);
                        } else {
                            batch_eligible = false;
                            break;
                        }
                    }
                    lane_pool_ids.push(u64s);
                    lane_static_counts.push(0);
                } else {
                    let restored = (lane.resume.prefix_len / page).min(lane.pages.len());
                    let slice = &lane.pages[restored..];
                    if slice.iter().any(|&id| id < 0) {
                        batch_eligible = false;
                    }
                    all_ids.extend_from_slice(slice);
                    lane_pool_ids.push(Vec::new());
                    let mut uniq = slice.to_vec();
                    uniq.sort_unstable();
                    uniq.dedup();
                    lane_static_counts.push(uniq.len() as u64);
                }
                if !batch_eligible {
                    break;
                }
                let slot = lane.resume.snapshot_slot;
                if !seen_slots.contains(&slot) {
                    if let Some(alias) = self.snapshot_alias(slot) {
                        if !alias.is_empty()
                            && !self.cached.iter().any(|entry| entry.names_alias(&alias))
                        {
                            seen_slots.push(slot);
                            let mut alias_u64 = Vec::with_capacity(alias.len());
                            for p in alias {
                                if let Ok(p_i32) = i32::try_from(p) {
                                    all_ids.push(p_i32);
                                    alias_u64.push(u64::from(p));
                                } else {
                                    batch_eligible = false;
                                    break;
                                }
                            }
                            let len = alias_u64.len() as u64;
                            lane_aliases.push((alias_u64, len));
                        }
                    }
                }
                if !batch_eligible {
                    break;
                }
            }

            if batch_eligible {
                if let Some(pool) = self.kv_pool.as_ref() {
                    for (alias_pages, _) in &lane_aliases {
                        let _ = pool.release_alias(alias_pages);
                    }
                }
                let ok = if all_ids.is_empty() {
                    true
                } else {
                    crate::session::clear_kv_page_ids_on_with(
                        device,
                        self.stream,
                        &self.kv_planes,
                        &all_ids,
                    )
                    .and_then(|_| {
                        device
                            .fence_stream(self.stream)
                            .context("fencing abandoned wave strict KV clears")
                    })
                    .is_ok()
                };
                if ok {
                    for (lane, (pool_ids, static_count)) in lives
                        .iter_mut()
                        .zip(lane_pool_ids.into_iter().zip(lane_static_counts))
                    {
                        if let Some(lease) = lane.pool_lease.take() {
                            drop(lease);
                            if let Some(pool) = self.kv_pool.as_ref() {
                                pool.note_cleared(&pool_ids);
                            }
                            self.pages_cleared_on_reuse = self
                                .pages_cleared_on_reuse
                                .saturating_add(pool_ids.len() as u64);
                        } else {
                            self.pages_cleared_on_reuse =
                                self.pages_cleared_on_reuse.saturating_add(static_count);
                        }
                    }
                    for (alias_pages, alias_count) in lane_aliases {
                        if let Some(pool) = self.kv_pool.as_ref() {
                            pool.alias_cleared(&alias_pages);
                        }
                        self.alias_pages_cleared =
                            self.alias_pages_cleared.saturating_add(alias_count);
                        self.pages_cleared_on_reuse =
                            self.pages_cleared_on_reuse.saturating_add(alias_count);
                    }
                    return;
                }
            }
        }
        for lane in lives.iter_mut() {
            release_lane_pages_with(
                device,
                self.stream,
                &self.kv_planes,
                self.kv_pool.as_ref(),
                self.page_tokens,
                &mut self.pages_cleared_on_reuse,
                lane,
            );
            // `abandon_wave` already removed the reservation, so an alias no
            // surviving entry names is unowned now.
            if let Some(alias) = self.snapshot_alias(lane.resume.snapshot_slot) {
                if !alias.is_empty() && !self.cached.iter().any(|entry| entry.names_alias(&alias)) {
                    let pool_pages: Vec<u64> = alias.clone().map(u64::from).collect();
                    if let Some(pool) = self.kv_pool.as_ref() {
                        let _ = pool.release_alias(&pool_pages);
                    }
                    match strict_release_alias_with(
                        device,
                        self.stream,
                        &self.kv_planes,
                        Some(alias),
                        &self.cached,
                    ) {
                        Ok(cleared) => {
                            if let Some(pool) = self.kv_pool.as_ref() {
                                pool.alias_cleared(&pool_pages);
                            }
                            self.alias_pages_cleared =
                                self.alias_pages_cleared.saturating_add(cleared);
                            self.pages_cleared_on_reuse =
                                self.pages_cleared_on_reuse.saturating_add(cleared);
                        }
                        Err(error) => serve_err!(
                            "[  warn  ] Hygiene.  could not clear released snapshot alias {}: {error:#}",
                            lane.resume.snapshot_slot
                        ),
                    }
                }
            }
        }
    }

    /// Release an abandoned wave and clear what its lanes owned.
    pub(crate) fn abandon_wave_and_clear(
        &mut self,
        lives: &mut [Live],
        queued: impl IntoIterator<Item = WaveRow>,
        held: Vec<Job>,
        err: &anyhow::Error,
        context_dead: bool,
        skip_gone: bool,
    ) {
        self.wave_resident.invalidate();
        // Every lane's last committed round reaches its client before the
        // abort's terminal, as it does when publication is inline.
        if let Err(e) = self.settle_owed_publications(lives) {
            crate::serve_log::err(format_args!(
                "[  warn  ] a deferred publication failed before the wave abort: {e:#}"
            ));
        }
        // A deferred host return that has published nothing is not part of
        // the aborted wave's device state. Return its lease, row and image
        // before the lane releases run; the record stays a candidate for the
        // next wave. This is unconditional because the owning lane may be in
        // `joining`, which this signature does not receive.
        self.host_restore_abort_all();
        // A prepared join is part of this wave's work: its client must get the
        // same typed abort answer as a held row, and its lease must return
        // before the next wave maps pages.
        for prepared in std::mem::take(&mut self.prepared_joins) {
            self.retire_prepared_join(prepared, &format!("{err:#}"));
        }
        // The wave is abandoned: every armed Engram ticket belongs to a launch
        // no later `finish` will consume, so the ledger is cleared before the
        // lane leases are released.
        self.abort_engram();
        let mut released = Vec::new();
        abandon_wave_releasing(
            lives,
            queued,
            held,
            &mut self.cached,
            &mut self.reserved_snapshots,
            &mut self.prefix_hook,
            &mut self.metrics,
            err,
            context_dead,
            skip_gone,
            &self.cors_origins,
            &mut released,
        );
        self.forget_wide_p2p_hydrated_sources(&released);
        self.session_owners.forget_entries(&released);
        self.retire_p2p_pinned_entries(&released);
        self.intercept_phase1_source_entries(&mut released);
        drop(released);
        self.clear_abandoned_lanes(lives);
    }

    /// Clear the bytes a cache entry owned when it was evicted or invalidated.
    ///
    /// This is the release half of `strict`: eviction is not a request boundary,
    /// so no later first-use pass can be relied on to touch a row nobody writes
    /// again. The entry's stored prefix and its snapshot alias are cleared only
    /// where no remaining entry names an id; a live entry's hit source is never
    /// destroyed. A failed memset is logged and leaves the pool's dirty mark in
    /// place, so a later lease clears it again.
    fn forget_wide_p2p_hydrated_sources(&mut self, entries: &[CachedPrefix]) {
        if self.wide_p2p_hydrated_sources.is_empty() {
            return;
        }
        for entry in entries {
            self.wide_p2p_hydrated_sources.remove(&entry.seq);
        }
    }

    pub(crate) fn clear_released_entries(&mut self, mut entries: Vec<CachedPrefix>) {
        // Order `compute_stream` behind any in-flight `copy_stream` VMM
        // demotion before clearing or returning `HostVmm` leases to `PagePool`.
        self.fence_compute_stream_if_entries_hold_host_vmm(&entries);
        // Retire Wide P2P slot advertisement and credit reply-release
        // accounting BEFORE deferring KV page reclamation into
        // `phase1_source_hold`, so a newly allocated lane reusing `entry.slot`
        // never collides with stale `DualModeWorldState` metadata while its old
        // KV pages stay pinned for peer BAR1 reads.
        self.forget_wide_p2p_hydrated_sources(&entries);
        self.session_owners.forget_entries(&entries);
        self.retire_p2p_pinned_entries(&entries);
        let replies = entries.iter().filter(|entry| entry.is_reply()).count();
        if replies > 0 {
            self.prefix_hook.reply_released(replies as u64);
        }
        if !self.phase1_source_hold.active_pages.is_empty() {
            self.intercept_phase1_source_entries(&mut entries);
            if entries.is_empty() {
                return;
            }
        }
        self.flush_held_phase1_entries(entries);
    }

    /// Perform ONLY the KV-page clear and `PageLease` drop phase for evicted
    /// `CachedPrefix` entries whose Wide P2P slot retirement and reply-release
    /// accounting were already committed before `phase1_source_hold` deferred
    /// their KV pages.
    pub(in crate::serve) fn flush_held_phase1_entries(&mut self, entries: Vec<CachedPrefix>) {
        if entries.is_empty() {
            return;
        }
        // A frozen, stop-abandoned rank clears nothing: the device pass fences
        // the serving stream. The entries' leases stay owned by the frozen pool.
        // The ledger still records the release, with the zero device time it
        // actually paid, so the row does not vanish from the account.
        if self.abandoned_launch {
            for entry in &entries {
                self.note_evicted_entry(entry, "frozen", 0);
            }
            drop(entries);
            return;
        }
        if self.hygiene != KvHygiene::Strict || self.kv_planes.is_empty() {
            for entry in &entries {
                self.note_evicted_entry(entry, "released", 0);
            }
            drop(entries);
            return;
        }
        #[cfg(test)]
        if let Some(device) = self.clear_probe.clone() {
            self.clear_released_entries_with(&*device, entries);
            return;
        }
        let cuda = Rc::clone(&self.s.cuda);
        self.clear_released_entries_with(&cuda, entries);
    }

    /// The same release under a known policy cause. The cause is a transient
    /// field the per-entry recorder reads, so no per-entry signature changes.
    pub(crate) fn clear_released_entries_caused(
        &mut self,
        entries: Vec<CachedPrefix>,
        cause: &'static str,
    ) {
        if entries.is_empty() {
            return;
        }
        let previous = self.cache_events.release_cause;
        self.cache_events.release_cause = cause;
        self.clear_released_entries(entries);
        self.cache_events.release_cause = previous;
        self.flush_cache_maintenance();
    }

    /// Release a sequence of entries evicted one after another (e.g. leaves
    /// followed by newly-unblocked parents) in one batched strict-clear pass
    /// and a single `fence_stream`.
    ///
    /// Each entry `entries[k]` clears the exact same `(prefix, alias)` ids it
    /// would have cleared if evicted sequentially when `self.cached` still held
    /// `entries[k+1..]`, avoiding duplicate memsets and double-counted clears
    /// across parent-child chains while collapsing `K` fences to 1.
    pub(crate) fn clear_released_entries_sequential_caused(
        &mut self,
        entries: Vec<CachedPrefix>,
        cause: &'static str,
    ) {
        if entries.len() <= 1 {
            self.clear_released_entries_caused(entries, cause);
            return;
        }
        let previous = self.cache_events.release_cause;
        self.cache_events.release_cause = cause;
        self.clear_released_entries_sequential(entries);
        self.cache_events.release_cause = previous;
        self.flush_cache_maintenance();
    }

    fn clear_released_entries_sequential(&mut self, mut entries: Vec<CachedPrefix>) {
        // Order `compute_stream` behind any in-flight `copy_stream` VMM
        // demotion before clearing or returning `HostVmm` leases to `PagePool`.
        self.fence_compute_stream_if_entries_hold_host_vmm(&entries);
        // Retire Wide P2P slot advertisement and credit reply-release
        // accounting BEFORE deferring KV page reclamation into
        // `phase1_source_hold`.
        self.forget_wide_p2p_hydrated_sources(&entries);
        self.session_owners.forget_entries(&entries);
        self.retire_p2p_pinned_entries(&entries);
        let replies = entries.iter().filter(|entry| entry.is_reply()).count();
        if replies > 0 {
            self.prefix_hook.reply_released(replies as u64);
        }
        if !self.phase1_source_hold.active_pages.is_empty() {
            self.intercept_phase1_source_entries(&mut entries);
            if entries.is_empty() {
                return;
            }
        }
        if self.abandoned_launch {
            for entry in &entries {
                self.note_evicted_entry(entry, "frozen", 0);
            }
            drop(entries);
            return;
        }
        if self.hygiene != KvHygiene::Strict || self.kv_planes.is_empty() {
            for entry in &entries {
                self.note_evicted_entry(entry, "released", 0);
            }
            drop(entries);
            return;
        }
        #[cfg(test)]
        if let Some(device) = self.clear_probe.clone() {
            self.clear_released_entries_sequential_with(&*device, entries);
            return;
        }
        let cuda = Rc::clone(&self.s.cuda);
        self.clear_released_entries_sequential_with(&cuda, entries);
    }

    fn clear_released_entries_sequential_with<D: crate::session::KvClearDevice + ?Sized>(
        &mut self,
        device: &D,
        entries: Vec<CachedPrefix>,
    ) {
        let mut resident = ResidentOwnedPages::build_with_extra_capacity(&self.cached, &entries);
        // Walk back-to-front so `entries[k]` is filtered against
        // `self.cached ∪ entries[k+1..]`, matching sequential eviction exactly,
        // staging all emitted page IDs in one flat buffer instead of 2*K Vecs.
        let mut rev_ids: Vec<i32> = Vec::new();
        let mut entry_ranges: Vec<(usize, usize, usize)> = vec![(0, 0, 0); entries.len()];
        let mut batch_eligible = device.supports_async_clear();
        for (idx, entry) in entries.iter().enumerate().rev() {
            let id_start = rev_ids.len();
            let (prefix_len, alias_len, any_negative) =
                append_released_entry_pages_into(entry, &resident, &mut rev_ids);
            if batch_eligible && any_negative {
                batch_eligible = false;
            }
            entry_ranges[idx] = (id_start, prefix_len, alias_len);
            resident.insert_entry(entry);
        }

        if batch_eligible {
            let clear_started = self.cache_events.enabled().then(std::time::Instant::now);
            let total_ids = rev_ids.len();
            let mut all_ids: Vec<i32> = Vec::with_capacity(total_ids);
            let mut all_pool_pages: Vec<u64> = Vec::with_capacity(total_ids);
            let mut planned: Vec<(u64, u64, usize, usize)> = Vec::with_capacity(entries.len());
            for &(id_start, prefix_len, alias_len) in &entry_ranges {
                let slice = &rev_ids[id_start..id_start + prefix_len + alias_len];
                let pool_start = all_pool_pages.len();
                all_ids.extend_from_slice(slice);
                all_pool_pages.extend(slice.iter().map(|&page| u64::from(page as u32)));
                let pool_end = all_pool_pages.len();
                planned.push((prefix_len as u64, alias_len as u64, pool_start, pool_end));
            }
            let batched_ok = if all_ids.is_empty() {
                true
            } else {
                crate::session::clear_kv_page_ids_on_with(
                    device,
                    self.stream,
                    &self.kv_planes,
                    &all_ids,
                )
                .and_then(|_| {
                    device
                        .fence_stream(self.stream)
                        .context("fencing evicted cache strict KV clears")
                })
                .is_ok()
            };
            if batched_ok {
                let duration_us = clear_started.map_or(0, |started| {
                    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
                });
                for (entry, (cleared, cleared_alias, pool_start, pool_end)) in
                    entries.into_iter().zip(planned)
                {
                    self.pages_cleared_on_reuse =
                        self.pages_cleared_on_reuse.saturating_add(cleared);
                    self.alias_pages_cleared =
                        self.alias_pages_cleared.saturating_add(cleared_alias);
                    self.note_evicted_entry(&entry, "cleared", duration_us);
                    drop(entry);
                    if let Some(pool) = self.kv_pool.as_ref() {
                        pool.note_cleared(&all_pool_pages[pool_start..pool_end]);
                    }
                }
                return;
            }
        }

        for (entry, (id_start, prefix_len, alias_len)) in entries.into_iter().zip(entry_ranges) {
            let prefix = &rev_ids[id_start..id_start + prefix_len];
            let alias = &rev_ids[id_start + prefix_len..id_start + prefix_len + alias_len];
            let clear_started = self.cache_events.enabled().then(std::time::Instant::now);
            let (cleared, cleared_alias, pool_pages, failed) = match clear_entry_page_sets_with(
                device,
                self.stream,
                &self.kv_planes,
                prefix,
                alias,
            ) {
                Ok(result) => result,
                Err(error) => {
                    serve_err!(
                        "[  warn  ] Hygiene.  could not clear an evicted cache entry: {error:#}"
                    );
                    (0, 0, Vec::new(), true)
                }
            };
            self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
            self.alias_pages_cleared = self.alias_pages_cleared.saturating_add(cleared_alias);
            let duration_us = clear_started.map_or(0, |started| {
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
            });
            self.note_evicted_entry(
                &entry,
                if failed { "clear_failed" } else { "cleared" },
                duration_us,
            );
            drop(entry);
            if let Some(pool) = self.kv_pool.as_ref() {
                if failed {
                    let _ = pool.release_alias(&pool_pages);
                } else {
                    pool.note_cleared(&pool_pages);
                }
            }
        }
    }

    /// Record one released checkpoint with its identity and the time this rank
    /// spent clearing/freeing it. Called before the lease is dropped.
    fn note_evicted_entry(
        &mut self,
        entry: &CachedPrefix,
        outcome: &'static str,
        duration_us: u64,
    ) {
        if !self.cache_events.enabled() {
            return;
        }
        let page_bytes: u64 = self.kv_planes.iter().map(|plane| plane.page_bytes).sum();
        let cause = self.cache_events.release_cause;
        let now_ms = self.cache_now_ms();
        let event = crate::serve::cache_events::ResidencyEvent::evicted(
            entry,
            page_bytes,
            self.page_tokens,
            cause,
            outcome,
            duration_us,
            now_ms,
        );
        self.cache_events.push(event);
    }

    /// The device half of `clear_released_entries`.
    pub(crate) fn clear_released_entries_with<D: crate::session::KvClearDevice + ?Sized>(
        &mut self,
        device: &D,
        entries: Vec<CachedPrefix>,
    ) {
        let resident = (self.hygiene == KvHygiene::Strict
            && !self.kv_planes.is_empty()
            && !entries.is_empty())
        .then(|| ResidentOwnedPages::build(&self.cached));
        if let Some(resident) = resident.as_ref() {
            if device.supports_async_clear() {
                let clear_started = self.cache_events.enabled().then(std::time::Instant::now);
                let mut all_ids: Vec<i32> = Vec::new();
                let mut all_pool_pages: Vec<u64> = Vec::new();
                let mut planned: Vec<(u64, u64, usize, usize)> = Vec::with_capacity(entries.len());
                let mut batch_eligible = true;
                for entry in &entries {
                    let id_start = all_ids.len();
                    let (prefix_len, alias_len, any_negative) =
                        append_released_entry_pages_into(entry, resident, &mut all_ids);
                    if any_negative {
                        batch_eligible = false;
                        break;
                    }
                    let pool_start = all_pool_pages.len();
                    all_pool_pages.extend(
                        all_ids[id_start..]
                            .iter()
                            .map(|&page| u64::from(page as u32)),
                    );
                    let pool_end = all_pool_pages.len();
                    planned.push((prefix_len as u64, alias_len as u64, pool_start, pool_end));
                }
                if batch_eligible {
                    let batched_ok = if all_ids.is_empty() {
                        true
                    } else {
                        crate::session::clear_kv_page_ids_on_with(
                            device,
                            self.stream,
                            &self.kv_planes,
                            &all_ids,
                        )
                        .and_then(|_| {
                            device
                                .fence_stream(self.stream)
                                .context("fencing evicted cache strict KV clears")
                        })
                        .is_ok()
                    };
                    if batched_ok {
                        let duration_us = clear_started.map_or(0, |started| {
                            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
                        });
                        for (entry, (cleared, cleared_alias, pool_start, pool_end)) in
                            entries.into_iter().zip(planned)
                        {
                            self.pages_cleared_on_reuse =
                                self.pages_cleared_on_reuse.saturating_add(cleared);
                            self.alias_pages_cleared =
                                self.alias_pages_cleared.saturating_add(cleared_alias);
                            self.note_evicted_entry(&entry, "cleared", duration_us);
                            // Drop after the fenced memsets so the lease's
                            // return cannot hand the ids to another request
                            // while the device is still clearing.
                            drop(entry);
                            if let Some(pool) = self.kv_pool.as_ref() {
                                pool.note_cleared(&all_pool_pages[pool_start..pool_end]);
                            }
                        }
                        return;
                    }
                }
            }
        }
        for entry in entries {
            let clear_started = self.cache_events.enabled().then(std::time::Instant::now);
            if let Some(resident) = resident.as_ref() {
                let (cleared, cleared_alias, pool_pages, failed) =
                    match clear_released_entry_with_resident(
                        device,
                        self.stream,
                        &self.kv_planes,
                        &entry,
                        resident,
                    ) {
                        Ok(result) => result,
                        Err(error) => {
                            serve_err!(
                            "[  warn  ] Hygiene.  could not clear an evicted cache entry: {error:#}"
                        );
                            (0, 0, Vec::new(), true)
                        }
                    };
                self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
                self.alias_pages_cleared = self.alias_pages_cleared.saturating_add(cleared_alias);
                let duration_us = clear_started.map_or(0, |started| {
                    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
                });
                self.note_evicted_entry(
                    &entry,
                    if failed { "clear_failed" } else { "cleared" },
                    duration_us,
                );
                // Drop after the memsets so the lease's return cannot hand the
                // ids to another request while the device is still clearing.
                drop(entry);
                if let Some(pool) = self.kv_pool.as_ref() {
                    if failed {
                        // The entry's lease drop marks its prefix ids dirty;
                        // the alias ids are not part of that lease. Keep the
                        // whole reported set dirty so the next lease retries
                        // every id a failed memset left behind.
                        let _ = pool.release_alias(&pool_pages);
                    } else {
                        pool.note_cleared(&pool_pages);
                    }
                }
                continue;
            }
            let duration_us = clear_started.map_or(0, |started| {
                u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
            });
            self.note_evicted_entry(&entry, "released", duration_us);
            drop(entry);
        }
    }
}

/// The physical window a hit restores into and then extends.
///
/// The cached entry owns exactly `restored_pages` whole pages. Everything after
/// them is the new request's own suffix: it is written at `page_base +
/// restored_pages` and must be admitted by `lease_admission` against live lanes,
/// cached ownership and the backing. A window that would run past the mapped
/// plane is not a hit: the request falls back to a full prefill at a base the
/// allocator can place, rather than restoring into a page nobody mapped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RestoreWindow {
    pub(crate) page_base: i64,
    pub(crate) restored_pages: usize,
    pub(crate) total_pages: usize,
}

/// `exact` (`Serving::prefix_exact`) admits an entry whose span is the whole
/// prompt. Its window must still own a suffix page past the restored ones:
/// the decode budget's pages, which the first decode step writes, so no
/// restored page is ever written.
pub(crate) fn restore_destination(
    entry: &CachedPrefix,
    prompt_len: usize,
    budget: u32,
    page_tokens: usize,
    backed_pages: Option<u64>,
    exact: PrefixExact,
) -> Option<RestoreWindow> {
    let page_tokens = page_tokens.max(1);
    let span = entry.key.span();
    let whole_prompt = exact.full_hit() && prompt_len == span;
    if span == 0 || (prompt_len <= span && !whole_prompt) {
        return None;
    }
    // An unaligned span is restorable only when the policy allows it and the
    // entry owns an exact pooled id list: the row carries the partial tail
    // page and the reader stages that page from its own lease, which the
    // static base-arithmetic path below cannot express.
    let pooled = entry.pooled();
    if !span.is_multiple_of(page_tokens) && (!exact.unaligned() || !pooled) {
        return None;
    }
    // A pooled span inside its first page restores no whole page: the row
    // carries page 0 and the reader stages it from its own lease.
    let restored_pages = span / page_tokens;
    if (restored_pages == 0 && !pooled) || restored_pages > entry.page_count {
        return None;
    }
    let total_pages = page_count_for(page_tokens, prompt_len, budget);
    if total_pages < restored_pages || (whole_prompt && total_pages == restored_pages) {
        return None;
    }
    // A pooled entry owns an exact id list, in token order. The window is
    // satisfied by those ids followed by a freshly leased suffix; there is no
    // base arithmetic and no requirement that the ids be consecutive. Every id
    // must still address memory this boot mapped.
    if pooled {
        if entry.pages.len() != restored_pages {
            return None;
        }
        if entry.pages.iter().any(|page| {
            *page < 0 || backed_pages.is_some_and(|backed| u64::from(*page as u32) >= backed)
        }) {
            return None;
        }
        return Some(RestoreWindow {
            page_base: entry
                .pages
                .first()
                .map_or(entry.page_base.max(0), |page| i64::from(*page)),
            restored_pages,
            total_pages,
        });
    }
    let page_base = entry.page_base.max(0);
    if let Some(backed) = backed_pages {
        if (page_base as u64).saturating_add(total_pages as u64) > backed {
            return None;
        }
    }
    Some(RestoreWindow {
        page_base,
        restored_pages,
        total_pages,
    })
}

/// Whether a hit's whole destination window touches a lane already admitted to
/// this wave.
///
/// The entry owns only `restored_pages`; the suffix is new KV written at
/// `page_base + restored_pages`. A live lane may legally sit just above the
/// entry's stored pages (the entry does not own its old answer tail), so checking
/// only the stored prefix misses a suffix collision. Treating the whole window
/// as the lease is what lets admission fall back to a full prefill instead of
/// answering `503 page_lease_busy` for a request whose prefix is merely
/// adjacent to another live lane.
pub(crate) fn restore_window_overlaps_live(window: &RestoreWindow, live: &[(i64, usize)]) -> bool {
    live.iter().any(|&(base, pages)| {
        page_ranges_overlap(window.page_base, window.total_pages, base, pages)
    })
}

/// The physical KV ids a live lane **owns**, not the read-only prefix it
/// restored.
///
/// A pooled hit stages `entry.pages ++ suffix lease` (`compose_pool_window`).
/// The source entry owns the prefix ids; the lane owns only the suffix after
/// `resume.prefix_len`. A second admission must compare its source against
/// that suffix, never the whole composed window, or every lane reading a
/// shared head looks like the owner of that head and the next conversation is
/// refused as `window_overlap` (the C4 shared-head misses). A miss has
/// `prefix_len == 0`, so its whole lease is owned.
pub(crate) fn live_owned_pages(lane: &Live, page_tokens: usize) -> &[i32] {
    // Floor: a prefix that ends inside a page stages that page from the
    // lane's own lease (`compose_pool_window`), so it is owned, not restored.
    // Ceil would hand the entry a page the pool granted this lane.
    let restored = lane.prefix_page_count(page_tokens).min(lane.pages.len());
    &lane.pages[restored..]
}

/// The page ids resident entries own, in a form that answers "does this
/// snapshot-row alias cover any of them?" without rebuilding an entry/page
/// pair list or scanning every page per candidate row.
///
/// Pooled entries contribute their exact ids to a bitmap (the mapped page
/// space is dense and bounded); a bitmap that would be unreasonable for a
/// pathological fixture falls back to a hash set. Legacy entries contribute one
/// contiguous range each, coalesced into disjoint sorted `[start, end)` spans
/// for `O(log R)` alias overlap checks.
pub(crate) struct ResidentPages {
    ranges: Vec<(u64, u64)>,
    bits: Vec<u64>,
    sparse: Option<std::collections::HashSet<u32>>,
}

fn coalesce_u64(spans: &mut Vec<(u64, u64)>) {
    if spans.len() <= 1 {
        return;
    }
    if !spans.windows(2).all(|pair| pair[0].0 <= pair[1].0) {
        spans.sort_unstable_by_key(|&(start, _)| start);
    }
    let mut write = 0usize;
    for read in 1..spans.len() {
        let (start, end) = spans[read];
        if start <= spans[write].1 {
            spans[write].1 = spans[write].1.max(end);
        } else {
            write += 1;
            spans[write] = (start, end);
        }
    }
    spans.truncate(write + 1);
}

pub(crate) fn coalesce_page_windows(
    windows: impl IntoIterator<Item = (i64, usize)>,
) -> Vec<(u64, u64)> {
    let mut spans = Vec::new();
    for (base, pages) in windows {
        if pages == 0 {
            continue;
        }
        let lo = base.max(0) as u64;
        let hi = lo.saturating_add(pages as u64);
        if lo < hi {
            spans.push((lo, hi));
        }
    }
    coalesce_u64(&mut spans);
    spans
}

pub(crate) fn spans_overlap_alias(spans: &[(u64, u64)], alias: &std::ops::Range<u32>) -> bool {
    if alias.is_empty() || spans.is_empty() {
        return false;
    }
    let a_lo = u64::from(alias.start);
    let a_hi = u64::from(alias.end);
    let pos = spans.partition_point(|&(start, _)| start < a_hi);
    pos > 0 && spans[pos - 1].1 > a_lo
}

impl ResidentPages {
    const MAX_BITMAP_WORDS: usize = 1 << 20; // 64 Mi pages, 8 MiB of bits

    const fn empty() -> Self {
        Self {
            ranges: Vec::new(),
            bits: Vec::new(),
            sparse: None,
        }
    }

    fn maybe_shrink(&mut self) {
        self.ranges.clear();
        self.bits.clear();
        self.sparse = None;
        if self.bits.capacity() > 4_096 {
            self.bits.shrink_to(1_024);
        }
        if self.ranges.capacity() > 1_024 {
            self.ranges.shrink_to(256);
        }
    }

    #[cold]
    #[inline(never)]
    fn insert_slow(
        bits: &mut Vec<u64>,
        sparse: &mut Option<std::collections::HashSet<u32>>,
        u: u32,
        max_bitmap_words: usize,
    ) {
        if let Some(set) = sparse.as_mut() {
            set.insert(u);
            return;
        }
        let word = (u as usize) >> 6;
        if word < max_bitmap_words {
            let new_len = (word + 1).next_power_of_two().clamp(64, max_bitmap_words);
            bits.resize(new_len, 0);
            bits[word] |= 1u64 << (u & 63);
        } else {
            let mut set = std::collections::HashSet::new();
            for (wi, &w) in bits.iter().enumerate() {
                let mut rem = w;
                while rem != 0 {
                    let tz = rem.trailing_zeros() as usize;
                    set.insert(((wi << 6) | tz) as u32);
                    rem &= rem - 1;
                }
            }
            bits.clear();
            set.insert(u);
            *sparse = Some(set);
        }
    }

    pub(crate) fn rebuild_from(&mut self, cached: &std::collections::VecDeque<CachedPrefix>) {
        self.ranges.clear();
        self.bits.clear();
        self.sparse = None;

        // O(1) capacity hint from boundary entries avoids repeated bitmap growth
        // during the single-pass walk below without scanning `cached` twice.
        let mut hint_word = 0usize;
        for edge in [cached.front(), cached.back()].into_iter().flatten() {
            for &page in [edge.pages.first(), edge.pages.last()]
                .into_iter()
                .flatten()
            {
                if let Ok(u) = u32::try_from(page) {
                    let w = (u as usize) >> 6;
                    if w < Self::MAX_BITMAP_WORDS {
                        hint_word = hint_word.max(w + 1);
                    }
                }
            }
        }
        if hint_word > 0 {
            self.bits.resize(hint_word.min(Self::MAX_BITMAP_WORDS), 0);
        }

        let (s0, s1) = cached.as_slices();
        for slice in [s0, s1] {
            for entry in slice {
                if entry.pages.is_empty() {
                    if entry.stored_pages != 0 {
                        let lo = entry.page_base.max(0) as u64;
                        let hi = lo.saturating_add(entry.stored_pages as u64);
                        if lo < hi {
                            self.ranges.push((lo, hi));
                        }
                    }
                    continue;
                }
                if let Some(set) = self.sparse.as_mut() {
                    for &page in &entry.pages {
                        if let Ok(u) = u32::try_from(page) {
                            set.insert(u);
                        } else {
                            self.ranges.push((0, 1));
                        }
                    }
                    continue;
                }
                // Accumulate consecutive same-word page bits in registers so dense
                // pooled prefixes perform one RMW per 64-page word instead of per page.
                let mut limit = (self.bits.len() as u64).saturating_mul(64);
                let mut cur_w = usize::MAX;
                let mut cur_m = 0u64;
                for &page in &entry.pages {
                    let Ok(u) = u32::try_from(page) else {
                        self.ranges.push((0, 1));
                        continue;
                    };
                    if u64::from(u) < limit {
                        let w = (u as usize) >> 6;
                        let bit = 1u64 << (u & 63);
                        if w == cur_w {
                            cur_m |= bit;
                        } else {
                            if cur_w != usize::MAX {
                                self.bits[cur_w] |= cur_m;
                            }
                            cur_w = w;
                            cur_m = bit;
                        }
                    } else {
                        if cur_w != usize::MAX {
                            self.bits[cur_w] |= cur_m;
                            cur_w = usize::MAX;
                            cur_m = 0;
                        }
                        Self::insert_slow(
                            &mut self.bits,
                            &mut self.sparse,
                            u,
                            Self::MAX_BITMAP_WORDS,
                        );
                        limit = if self.sparse.is_some() {
                            0
                        } else {
                            (self.bits.len() as u64).saturating_mul(64)
                        };
                    }
                }
                if cur_w != usize::MAX {
                    self.bits[cur_w] |= cur_m;
                }
            }
        }
        coalesce_u64(&mut self.ranges);
    }

    pub(crate) fn build(cached: &std::collections::VecDeque<CachedPrefix>) -> Self {
        let mut out = Self::empty();
        out.rebuild_from(cached);
        out
    }

    pub(crate) fn overlaps_alias(&self, alias: &std::ops::Range<u32>) -> bool {
        if alias.is_empty() {
            return false;
        }
        if spans_overlap_alias(&self.ranges, alias) {
            return true;
        }
        if let Some(sparse) = self.sparse.as_ref() {
            // Iterate the smaller side: a package may declare a row alias
            // wider than the resident page set, and a huge alias must not turn
            // one membership test into a walk over the whole u32 range.
            let span = u64::from(alias.end - alias.start);
            return if span <= sparse.len() as u64 {
                alias.clone().any(|page| sparse.contains(&page))
            } else {
                sparse
                    .iter()
                    .any(|page| *page >= alias.start && *page < alias.end)
            };
        }
        let bits = self.bits.as_slice();
        let limit = bits.len() * 64;
        let start = (alias.start as usize).min(limit);
        let end = (alias.end as usize).min(limit);
        if start >= end {
            return false;
        }
        let first = start / 64;
        let last = (end - 1) / 64;
        if first == last {
            let mask = (!0u64 << (start % 64)) & (!0u64 >> (63 - (end - 1) % 64));
            return bits[first] & mask != 0;
        }
        let head = bits[first] & (!0u64 << (start % 64));
        if head != 0 {
            return true;
        }
        if bits[first + 1..last].iter().any(|word| *word != 0) {
            return true;
        }
        let tail = bits[last] & (!0u64 >> (63 - (end - 1) % 64));
        tail != 0
    }
}

/// Ownership index covering every surviving entry's stored prefix (`owns_page`)
/// and snapshot alias (`snapshot_pages`).
///
/// Built once per release batch in `clear_released_entries_with` so strict
/// hygiene filters each evicted entry's pages in O(1) per pooled id and
/// O(log R) per legacy/alias span instead of O(C * P) linear scans.
pub(crate) struct ResidentOwnedPages {
    ranges: Vec<(i64, i64)>,
    aliases: Vec<(u32, u32)>,
    bits: Vec<u64>,
    sparse: Option<std::collections::HashSet<u32>>,
}

impl ResidentOwnedPages {
    const MAX_BITMAP_WORDS: usize = 1 << 20; // 64 Mi pages, 8 MiB of bits

    pub(crate) fn build(cached: &std::collections::VecDeque<CachedPrefix>) -> Self {
        Self::build_with_extra_capacity(cached, &[])
    }

    pub(crate) fn build_with_extra_capacity(
        cached: &std::collections::VecDeque<CachedPrefix>,
        extra_hint: &[CachedPrefix],
    ) -> Self {
        let mut out = Self {
            ranges: Vec::new(),
            aliases: Vec::new(),
            bits: Vec::new(),
            sparse: None,
        };

        // O(1) capacity hint from boundary cached entries plus `extra_hint` avoids
        // scanning `cached` twice while pre-sizing `bits` for subsequent inserts.
        let mut hint_words = 0usize;
        let mut force_sparse = false;
        let mut note_hint = |u: u32| {
            let w = (u as usize) >> 6;
            if w >= Self::MAX_BITMAP_WORDS {
                force_sparse = true;
            } else {
                hint_words = hint_words.max(w + 1);
            }
        };
        for edge in [cached.front(), cached.back()].into_iter().flatten() {
            for &page in [edge.pages.first(), edge.pages.last()]
                .into_iter()
                .flatten()
            {
                if let Ok(u) = u32::try_from(page) {
                    note_hint(u);
                }
            }
        }
        for entry in extra_hint {
            for &page in &entry.pages {
                if let Ok(u) = u32::try_from(page) {
                    note_hint(u);
                }
            }
            if entry.snapshot_pages.start < entry.snapshot_pages.end
                && entry.snapshot_pages.end <= i32::MAX as u32
            {
                note_hint(entry.snapshot_pages.end - 1);
            }
        }
        if force_sparse {
            out.sparse = Some(std::collections::HashSet::new());
        } else if hint_words > 0 {
            out.bits.resize(hint_words.min(Self::MAX_BITMAP_WORDS), 0);
        }

        let (s0, s1) = cached.as_slices();
        for slice in [s0, s1] {
            for entry in slice {
                if entry.snapshot_pages.start < entry.snapshot_pages.end {
                    out.aliases
                        .push((entry.snapshot_pages.start, entry.snapshot_pages.end));
                }
                if entry.pages.is_empty() {
                    if entry.stored_pages != 0 {
                        let start = entry.page_base;
                        let end = start.saturating_add(entry.stored_pages as i64);
                        if start < end {
                            out.ranges.push((start, end));
                        }
                    }
                    continue;
                }
                if let Some(set) = out.sparse.as_mut() {
                    for &page in &entry.pages {
                        if let Ok(u) = u32::try_from(page) {
                            set.insert(u);
                        } else {
                            let start = i64::from(page);
                            out.ranges.push((start, start.saturating_add(1)));
                        }
                    }
                    continue;
                }
                // Accumulate same-word bits in registers to avoid per-page RMW chains
                // while preserving single-pass dynamic growth and sparse spillover.
                let mut limit = (out.bits.len() as u64).saturating_mul(64);
                let mut cur_w = usize::MAX;
                let mut cur_m = 0u64;
                for &page in &entry.pages {
                    let Ok(u) = u32::try_from(page) else {
                        let start = i64::from(page);
                        out.ranges.push((start, start.saturating_add(1)));
                        continue;
                    };
                    if u64::from(u) < limit {
                        let w = (u as usize) >> 6;
                        let bit = 1u64 << (u & 63);
                        if w == cur_w {
                            cur_m |= bit;
                        } else {
                            if cur_w != usize::MAX {
                                out.bits[cur_w] |= cur_m;
                            }
                            cur_w = w;
                            cur_m = bit;
                        }
                    } else {
                        if cur_w != usize::MAX {
                            out.bits[cur_w] |= cur_m;
                            cur_w = usize::MAX;
                            cur_m = 0;
                        }
                        out.insert_u32(u);
                        limit = if out.sparse.is_some() {
                            0
                        } else {
                            (out.bits.len() as u64).saturating_mul(64)
                        };
                    }
                }
                if cur_w != usize::MAX {
                    out.bits[cur_w] |= cur_m;
                }
            }
        }
        Self::coalesce_i64(&mut out.ranges);
        Self::coalesce_u32(&mut out.aliases);
        out
    }

    #[inline]
    fn insert_u32(&mut self, u: u32) {
        if let Some(sparse) = self.sparse.as_mut() {
            sparse.insert(u);
            return;
        }
        let word = (u as usize) >> 6;
        if word < Self::MAX_BITMAP_WORDS {
            if word >= self.bits.len() {
                let new_len = (word + 1)
                    .next_power_of_two()
                    .clamp(64, Self::MAX_BITMAP_WORDS);
                self.bits.resize(new_len, 0);
            }
            self.bits[word] |= 1u64 << (u & 63);
        } else {
            let mut sparse = std::collections::HashSet::new();
            for (wi, &w) in self.bits.iter().enumerate() {
                let mut bits = w;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    sparse.insert(((wi << 6) | tz) as u32);
                    bits &= bits - 1;
                }
            }
            self.bits.clear();
            sparse.insert(u);
            self.sparse = Some(sparse);
        }
    }

    pub(crate) fn insert_entry(&mut self, entry: &CachedPrefix) {
        if entry.snapshot_pages.start < entry.snapshot_pages.end {
            let start = entry.snapshot_pages.start;
            let end = entry.snapshot_pages.end;
            let len = end - start;
            if len <= 64 && end <= i32::MAX as u32 {
                if let Some(sparse) = self.sparse.as_mut() {
                    for page in start..end {
                        sparse.insert(page);
                    }
                } else {
                    let last_u = end - 1;
                    let last_w = (last_u as usize) >> 6;
                    if last_w < Self::MAX_BITMAP_WORDS {
                        if last_w >= self.bits.len() {
                            let new_len = (last_w + 1)
                                .next_power_of_two()
                                .clamp(64, Self::MAX_BITMAP_WORDS);
                            self.bits.resize(new_len, 0);
                        }
                        let first_w = (start as usize) >> 6;
                        debug_assert!(last_w <= first_w + 1);
                        let start_bit = start & 63;
                        let end_bit = last_u & 63;
                        if first_w == last_w {
                            let mask = (!0u64 << start_bit) & (!0u64 >> (63 - end_bit));
                            self.bits[first_w] |= mask;
                        } else {
                            self.bits[first_w] |= !0u64 << start_bit;
                            self.bits[last_w] |= !0u64 >> (63 - end_bit);
                        }
                    } else {
                        for page in start..end {
                            self.insert_u32(page);
                        }
                    }
                }
            } else {
                self.aliases.push((start, end));
                Self::coalesce_u32(&mut self.aliases);
            }
        }
        if entry.pages.is_empty() {
            if entry.stored_pages != 0 {
                let start = entry.page_base;
                let end = start.saturating_add(entry.stored_pages as i64);
                if start < end {
                    self.ranges.push((start, end));
                    Self::coalesce_i64(&mut self.ranges);
                }
            }
            return;
        }
        let mut need_ranges_coalesce = false;
        if let Some(sparse) = self.sparse.as_mut() {
            for &page in &entry.pages {
                if let Ok(u) = u32::try_from(page) {
                    sparse.insert(u);
                } else {
                    let start = i64::from(page);
                    self.ranges.push((start, start.saturating_add(1)));
                    need_ranges_coalesce = true;
                }
            }
        } else {
            let mut limit = (self.bits.len() as u64).saturating_mul(64);
            let mut cur_w = usize::MAX;
            let mut cur_m = 0u64;
            for &page in &entry.pages {
                let Ok(u) = u32::try_from(page) else {
                    let start = i64::from(page);
                    self.ranges.push((start, start.saturating_add(1)));
                    need_ranges_coalesce = true;
                    continue;
                };
                if u64::from(u) < limit {
                    let w = (u as usize) >> 6;
                    let bit = 1u64 << (u & 63);
                    if w == cur_w {
                        cur_m |= bit;
                    } else {
                        if cur_w != usize::MAX {
                            self.bits[cur_w] |= cur_m;
                        }
                        cur_w = w;
                        cur_m = bit;
                    }
                } else {
                    if cur_w != usize::MAX {
                        self.bits[cur_w] |= cur_m;
                        cur_w = usize::MAX;
                        cur_m = 0;
                    }
                    self.insert_u32(u);
                    limit = if self.sparse.is_some() {
                        0
                    } else {
                        (self.bits.len() as u64).saturating_mul(64)
                    };
                }
            }
            if cur_w != usize::MAX {
                self.bits[cur_w] |= cur_m;
            }
        }
        if need_ranges_coalesce {
            Self::coalesce_i64(&mut self.ranges);
        }
    }

    fn coalesce_i64(spans: &mut Vec<(i64, i64)>) {
        if spans.len() <= 1 {
            return;
        }
        if !spans.windows(2).all(|pair| pair[0].0 <= pair[1].0) {
            spans.sort_unstable_by_key(|&(start, _)| start);
        }
        let mut write = 0usize;
        for read in 1..spans.len() {
            let (start, end) = spans[read];
            if start <= spans[write].1 {
                spans[write].1 = spans[write].1.max(end);
            } else {
                write += 1;
                spans[write] = (start, end);
            }
        }
        spans.truncate(write + 1);
    }

    fn coalesce_u32(spans: &mut Vec<(u32, u32)>) {
        if spans.len() <= 1 {
            return;
        }
        if !spans.windows(2).all(|pair| pair[0].0 <= pair[1].0) {
            spans.sort_unstable_by_key(|&(start, _)| start);
        }
        let mut write = 0usize;
        for read in 1..spans.len() {
            let (start, end) = spans[read];
            if start <= spans[write].1 {
                spans[write].1 = spans[write].1.max(end);
            } else {
                write += 1;
                spans[write] = (start, end);
            }
        }
        spans.truncate(write + 1);
    }

    pub(crate) fn contains(&self, id: i32) -> bool {
        if let Ok(u) = u32::try_from(id) {
            if let Some(sparse) = self.sparse.as_ref() {
                if sparse.contains(&u) {
                    return true;
                }
            } else if let Some(&word) = self.bits.get(u as usize / 64) {
                if word & (1u64 << (u % 64)) != 0 {
                    return true;
                }
            }
        }
        if !self.ranges.is_empty() {
            let v = i64::from(id);
            let pos = self.ranges.partition_point(|&(start, _)| start <= v);
            if pos > 0 && v < self.ranges[pos - 1].1 {
                return true;
            }
        }
        if !self.aliases.is_empty() {
            let u = id as u32;
            let pos = self.aliases.partition_point(|&(start, _)| start <= u);
            if pos > 0 && u < self.aliases[pos - 1].1 {
                return true;
            }
        }
        false
    }
}

struct AllocRingScratch {
    live_spans: Vec<(u64, u64)>,
    resident: ResidentPages,
}

impl AllocRingScratch {
    const fn new() -> Self {
        Self {
            live_spans: Vec::new(),
            resident: ResidentPages::empty(),
        }
    }

    fn maybe_shrink(&mut self) {
        self.live_spans.clear();
        if self.live_spans.capacity() > 1_024 {
            self.live_spans.shrink_to(256);
        }
        self.resident.maybe_shrink();
    }
}

thread_local! {
    static WAVE_ALIAS_SPANS_SCRATCH: std::cell::RefCell<Vec<(u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static CLEAR_LEASE_IDS_SCRATCH: std::cell::RefCell<Vec<i32>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static ALLOC_SLOT_BITS_SCRATCH: std::cell::RefCell<Vec<u64>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static LEAF_BLOCKED_SCRATCH: std::cell::RefCell<Vec<u64>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static ALLOC_RING_SCRATCH: std::cell::RefCell<AllocRingScratch> =
        const { std::cell::RefCell::new(AllocRingScratch::new()) };
    static LEASE_OCCUPIED_SCRATCH: std::cell::RefCell<Vec<(i64, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static FRESH_RANGES_SCRATCH: std::cell::RefCell<Vec<(i64, i64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline(always)]
fn scan_free_word<F: FnMut(i64) -> bool>(
    word: u64,
    valid_mask: u64,
    word_idx: usize,
    slot_lo: i64,
    usable: &mut F,
) -> Option<i64> {
    let mut free = (!word) & valid_mask;
    while free != 0 {
        let bit = free.trailing_zeros() as usize;
        free &= free - 1;
        let slot = slot_lo + ((word_idx << 6) | bit) as i64;
        if usable(slot) {
            return Some(slot);
        }
    }
    None
}

/// Scan a packed occupancy bitset (`1` = cached or reserved, `0` = free) in
/// exact wrap-around order starting at `start_off`, returning the first slot
/// accepted by `usable`.
#[inline]
fn find_usable_in_bitset<F: FnMut(i64) -> bool>(
    bits: &[u64],
    span: usize,
    slot_lo: i64,
    start_off: usize,
    usable: &mut F,
) -> Option<i64> {
    debug_assert!(span > 0 && start_off < span);
    let last_word = (span - 1) >> 6;
    let rem = span & 63;
    let tail_mask = if rem == 0 {
        u64::MAX
    } else {
        (1u64 << rem) - 1
    };
    let w0 = start_off >> 6;
    let b0 = start_off & 63;

    let first_mask = (!0u64 << b0) & if w0 == last_word { tail_mask } else { u64::MAX };
    if let Some(slot) = scan_free_word(bits[w0], first_mask, w0, slot_lo, usable) {
        return Some(slot);
    }
    if w0 < last_word {
        for (idx, &word) in bits.iter().enumerate().take(last_word).skip(w0 + 1) {
            if word != u64::MAX {
                if let Some(slot) = scan_free_word(word, u64::MAX, idx, slot_lo, usable) {
                    return Some(slot);
                }
            }
        }
        if let Some(slot) = scan_free_word(bits[last_word], tail_mask, last_word, slot_lo, usable) {
            return Some(slot);
        }
    }
    for (idx, &word) in bits.iter().enumerate().take(w0) {
        if word != u64::MAX {
            if let Some(slot) = scan_free_word(word, u64::MAX, idx, slot_lo, usable) {
                return Some(slot);
            }
        }
    }
    if b0 > 0 {
        let wrap_mask = (1u64 << b0) - 1;
        if let Some(slot) = scan_free_word(bits[w0], wrap_mask, w0, slot_lo, usable) {
            return Some(slot);
        }
    }
    None
}

fn allocate_snapshot_slot_dense<F: FnMut(i64) -> bool>(
    slot_lo: i64,
    slot_hi: i64,
    span: usize,
    next_slot: &mut i64,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved: &mut std::collections::BTreeSet<i64>,
    usable: &mut F,
    released: &mut Vec<CachedPrefix>,
    park_victims: &mut Vec<CachedPrefix>,
    bits: &mut [u64],
) -> Option<i64> {
    // Pre-populate both cached entries and reserved slots in `[slot_lo, slot_hi]`
    // so the wrap-around scan never touches `BTreeSet::contains` and skips 64
    // occupied rows per word via `trailing_zeros`.
    let (s0, s1) = cached.as_slices();
    for entry in s0.iter().chain(s1.iter()) {
        if entry.slot >= slot_lo && entry.slot <= slot_hi {
            let off = (entry.slot - slot_lo) as usize;
            bits[off >> 6] |= 1u64 << (off & 63);
        }
    }
    for &slot in reserved.range(slot_lo..=slot_hi) {
        let off = (slot - slot_lo) as usize;
        bits[off >> 6] |= 1u64 << (off & 63);
    }

    let mut merged = false;
    loop {
        let start_slot = (*next_slot).clamp(slot_lo, slot_hi);
        let start_off = (start_slot - slot_lo) as usize;
        if let Some(slot) = find_usable_in_bitset(bits, span, slot_lo, start_off, usable) {
            *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
            reserved.insert(slot);
            return Some(slot);
        }
        // A reply leaf (`--reply-continue`) goes before any exact turn
        // boundary, the merge included: a reply row never costs an exact
        // checkpoint its row.
        if !merged {
            if let Some(at) = leaf_row_victim(cached, slot_lo, slot_hi, reserved, usable, true) {
                return Some(take_leaf_row(
                    at,
                    slot_lo,
                    slot_hi,
                    next_slot,
                    cached,
                    reserved,
                    park_victims,
                ));
            }
        }
        // A full ring must not take a session's longest prefix while an
        // older turn boundary can be merged into its child. The merge
        // releases one row and keeps every leaf, so a returning session
        // still restores its latest checkpoint. One merge is tried per
        // allocation; when the released row cannot serve this request the
        // leaf fallback below still applies.
        let released_before = released.len();
        if merged
            || !crate::serve::cache::reclaim_interior_row(
                cached, slot_lo, slot_hi, reserved, usable, released,
            )
        {
            return None;
        }
        for entry in &released[released_before..] {
            if entry.slot >= slot_lo
                && entry.slot <= slot_hi
                && !cached.iter().any(|other| other.slot == entry.slot)
                && !reserved.contains(&entry.slot)
            {
                let off = (entry.slot - slot_lo) as usize;
                bits[off >> 6] &= !(1u64 << (off & 63));
            }
        }
        merged = true;
    }
}

pub(crate) fn allocate_snapshot_slot_where_releasing(
    slot_lo: i64,
    slot_hi: i64,
    next_slot: &mut i64,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved: &mut std::collections::BTreeSet<i64>,
    usable: impl FnMut(i64) -> bool,
    released: &mut Vec<CachedPrefix>,
    park_victims: &mut Vec<CachedPrefix>,
) -> Option<i64> {
    let mut usable = usable;
    if slot_hi >= slot_lo {
        const INLINE_SLOT_WORDS: usize = 16; // 1,024 slots on stack (128 B).
        const INLINE_SLOT_LIMIT: u64 = (INLINE_SLOT_WORDS * 64) as u64;
        const DENSE_OCCUPIED_LIMIT: u64 = 65_536; // <= 8 KiB packed u64 bitset in TLS.
        let span_u64 = slot_hi.abs_diff(slot_lo).saturating_add(1);
        if span_u64 <= INLINE_SLOT_LIMIT {
            let span = span_u64 as usize;
            let words = span.div_ceil(64);
            let mut bits = [0u64; INLINE_SLOT_WORDS];
            if let Some(slot) = allocate_snapshot_slot_dense(
                slot_lo,
                slot_hi,
                span,
                next_slot,
                cached,
                reserved,
                &mut usable,
                released,
                park_victims,
                &mut bits[..words],
            ) {
                return Some(slot);
            }
        } else if span_u64 <= DENSE_OCCUPIED_LIMIT {
            let span = span_u64 as usize;
            let words = span.div_ceil(64);
            let mut tls_ran = false;
            let tls_slot = ALLOC_SLOT_BITS_SCRATCH
                .try_with(|cell| {
                    let Ok(mut bits) = cell.try_borrow_mut() else {
                        return None;
                    };
                    tls_ran = true;
                    bits.clear();
                    bits.resize(words, 0);
                    let got = allocate_snapshot_slot_dense(
                        slot_lo,
                        slot_hi,
                        span,
                        next_slot,
                        cached,
                        reserved,
                        &mut usable,
                        released,
                        park_victims,
                        &mut bits,
                    );
                    bits.clear();
                    if bits.capacity() > 1_024 {
                        bits.shrink_to(256);
                    }
                    got
                })
                .ok()
                .flatten();
            if tls_slot.is_some() {
                return tls_slot;
            }
            if !tls_ran {
                let mut bits = vec![0u64; words];
                if let Some(slot) = allocate_snapshot_slot_dense(
                    slot_lo,
                    slot_hi,
                    span,
                    next_slot,
                    cached,
                    reserved,
                    &mut usable,
                    released,
                    park_victims,
                    &mut bits,
                ) {
                    return Some(slot);
                }
            }
        } else {
            let mut occupied: std::collections::HashSet<i64> = cached
                .iter()
                .map(|entry| entry.slot)
                .filter(|slot| (slot_lo..=slot_hi).contains(slot))
                .collect();
            let span = slot_hi - slot_lo + 1;
            let mut merged = false;
            loop {
                let mut slot = (*next_slot).clamp(slot_lo, slot_hi);
                for _ in 0..span {
                    if !occupied.contains(&slot) && !reserved.contains(&slot) && usable(slot) {
                        *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                        reserved.insert(slot);
                        return Some(slot);
                    }
                    slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                }
                if !merged {
                    if let Some(at) =
                        leaf_row_victim(cached, slot_lo, slot_hi, reserved, &mut usable, true)
                    {
                        return Some(take_leaf_row(
                            at,
                            slot_lo,
                            slot_hi,
                            next_slot,
                            cached,
                            reserved,
                            park_victims,
                        ));
                    }
                }
                let released_before = released.len();
                if merged
                    || !crate::serve::cache::reclaim_interior_row(
                        cached,
                        slot_lo,
                        slot_hi,
                        reserved,
                        &mut usable,
                        released,
                    )
                {
                    break;
                }
                for entry in &released[released_before..] {
                    if !cached.iter().any(|other| other.slot == entry.slot) {
                        occupied.remove(&entry.slot);
                    }
                }
                merged = true;
            }
        }
    }
    if let Some(at) = leaf_row_victim(cached, slot_lo, slot_hi, reserved, &mut usable, false) {
        return Some(take_leaf_row(
            at,
            slot_lo,
            slot_hi,
            next_slot,
            cached,
            reserved,
            park_victims,
        ));
    }
    // When every remaining hot row is a parent (no childless leaf exists — e.g.
    // an ABI-6 ring packed with private branch roots whose exact children sit
    // in a full overflow tier), fold the LRU private branch root into its sole
    // exact child before breaking an outside reply pair or refusing (503).
    if slot_hi >= slot_lo {
        if let Some(slot) = crate::serve::cache::reclaim_interior_row_with(
            cached,
            slot_lo,
            slot_hi,
            reserved,
            &mut usable,
            crate::serve::cache::InteriorReclaimOptions {
                only_unhit_private: false,
                allow_private_branch_root: true,
            },
            released,
        ) {
            if !reserved.contains(&slot) && !cached.iter().any(|other| other.slot == slot) {
                *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                reserved.insert(slot);
                return Some(slot);
            }
        }
    }
    // `--snapshot-overflow`: a hot-tier row whose only child is a reply leaf
    // on an overflow row is a parent, so neither step above can take it, and
    // a hot tier full of such rows refuses (#998, card c57916; the
    // `--reply-ring` arm (d) shape). Retire the least-recently used such
    // leaf, which frees no package row of its own, and take its parent's row
    // as the leaf it now is.
    let (reply, parent) = outside_reply_pair(cached, slot_lo, slot_hi, reserved, &mut usable)?;
    let leaf = cached.remove(reply).expect("the reply index is live");
    park_victims.push(leaf);
    let at = cached
        .iter()
        .position(|entry| entry.slot == parent)
        .expect("the reply's parent is resident");
    Some(take_leaf_row(
        at,
        slot_lo,
        slot_hi,
        next_slot,
        cached,
        reserved,
        park_victims,
    ))
}

/// Lazily sized, generation-stamped per-thread scratch for [`outside_reply_pair`]
/// packing a 13-bit generation tag and 3 flag bits per slot (`0..DENSE_SLOT_LIMIT`)
/// in a single `u16` array (8 KiB at 4,096 slots, at most 64 KiB at 32,768).
struct OutsideReplyScratch {
    gen: u16,
    cells: Vec<u16>,
}

impl OutsideReplyScratch {
    const FLAG_MASK: u16 = 0x7;
    const GEN_MASK: u16 = !Self::FLAG_MASK;
    const MAX_GEN: u16 = (u16::MAX >> 3);

    const fn new() -> Self {
        Self {
            gen: 0,
            cells: Vec::new(),
        }
    }

    #[inline]
    fn next_tag(&mut self) -> u16 {
        if self.gen >= Self::MAX_GEN {
            self.cells.fill(0);
            self.gen = 0;
        }
        self.gen += 1;
        self.gen << 3
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, slot: usize, limit: usize) {
        let new_len = (slot + 1).next_power_of_two().clamp(256, limit);
        self.cells.resize(new_len, 0);
    }

    #[inline]
    fn ensure(&mut self, slot: usize, limit: usize) {
        if slot >= self.cells.len() {
            self.grow(slot, limit);
        }
    }
}

thread_local! {
    static OUTSIDE_REPLY_SCRATCH: std::cell::RefCell<OutsideReplyScratch> =
        const { std::cell::RefCell::new(OutsideReplyScratch::new()) };
}

/// Release the calling thread's lazily grown [`OutsideReplyScratch`] buffer
/// back to the allocator so worker pools can drop peak C2048 scratch cleanly.
#[allow(dead_code)]
pub(crate) fn reset_outside_reply_scratch() {
    OUTSIDE_REPLY_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            *scratch = OutsideReplyScratch::new();
        }
    });
}

/// The least-recently used reply leaf held outside `[slot_lo, slot_hi]` (a
/// `--snapshot-overflow` virtual row) that is its parent's only child, where
/// the parent is a ring row [`leaf_row_victim`] would take once the leaf
/// leaves: the leaf's deque index and the parent's row.
fn outside_reply_pair(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
) -> Option<(usize, i64)> {
    use crate::serve::cache::{SlotBuildHasher, SlotMap, SlotSet, DENSE_SLOT_LIMIT};

    const SEEN_ONCE: u16 = 0x01;
    const SEEN_MULTI: u16 = 0x02;
    const IDLE_RING: u16 = 0x04;

    if !cached.iter().any(|entry| {
        entry.is_reply() && !entry.in_use && !(slot_lo..=slot_hi).contains(&entry.slot)
    }) {
        return None;
    }

    // Lazily sized, generation-stamped dense-slot path (`0..DENSE_SLOT_LIMIT`,
    // covering C64–C2048 up to 32,768 slots without per-call stack memset, heap
    // allocation, or hashing). Falls back to `SlotMap`/`SlotSet` if any parent
    // or idle ring slot falls outside `0..DENSE_SLOT_LIMIT` or on re-entrancy.
    if let Some(result) = OUTSIDE_REPLY_SCRATCH.with(|cell| {
        let Ok(mut scratch) = cell.try_borrow_mut() else {
            return None;
        };
        let tag = scratch.next_tag();
        let (s0, s1) = cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            if let Some(parent) = entry.parent_slot() {
                let Ok(p) = usize::try_from(parent) else {
                    return None;
                };
                if p >= DENSE_SLOT_LIMIT {
                    return None;
                }
                scratch.ensure(p, DENSE_SLOT_LIMIT);
                let cell = &mut scratch.cells[p];
                let v = *cell;
                if (v & OutsideReplyScratch::GEN_MASK) != tag {
                    *cell = tag | SEEN_ONCE;
                } else if (v & SEEN_ONCE) != 0 {
                    *cell = v | SEEN_MULTI;
                } else {
                    *cell = v | SEEN_ONCE;
                }
            }
            if !entry.in_use
                && entry.shared_readers == 0
                && !entry.row_reuse_inflight
                && (slot_lo..=slot_hi).contains(&entry.slot)
            {
                let Ok(s) = usize::try_from(entry.slot) else {
                    return None;
                };
                if s >= DENSE_SLOT_LIMIT {
                    return None;
                }
                scratch.ensure(s, DENSE_SLOT_LIMIT);
                let cell = &mut scratch.cells[s];
                let v = *cell;
                if (v & OutsideReplyScratch::GEN_MASK) != tag {
                    *cell = tag | IDLE_RING;
                } else {
                    *cell = v | IDLE_RING;
                }
            }
        }

        let cells = scratch.cells.as_slice();
        let mut best: Option<(u64, u64, usize, i64)> = None;
        for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
            if !entry.is_reply()
                || entry.in_use
                || entry.shared_readers > 0
                || entry.row_reuse_inflight
                || (slot_lo..=slot_hi).contains(&entry.slot)
            {
                continue;
            }
            if let Ok(s) = usize::try_from(entry.slot) {
                if let Some(&v) = cells.get(s) {
                    if (v & OutsideReplyScratch::GEN_MASK) == tag && (v & SEEN_ONCE) != 0 {
                        continue;
                    }
                }
            }
            let Some(parent) = entry.parent_slot() else {
                continue;
            };
            if best.is_some_and(|(used, seq, _, _)| (entry.last_used, entry.seq) >= (used, seq)) {
                continue;
            }
            let Ok(p) = usize::try_from(parent) else {
                debug_assert!(
                    false,
                    "dense path guarantees non-negative parent slot {parent}"
                );
                continue;
            };
            debug_assert!(
                p < DENSE_SLOT_LIMIT,
                "dense path guarantees parent slot {parent} is in 0..{DENSE_SLOT_LIMIT}"
            );
            let Some(&v) = cells.get(p) else {
                continue;
            };
            if (v & OutsideReplyScratch::GEN_MASK) != tag {
                continue;
            }
            if (v & (IDLE_RING | SEEN_ONCE | SEEN_MULTI)) == (IDLE_RING | SEEN_ONCE)
                && !reserved.contains(&parent)
                && usable(parent)
            {
                best = Some((entry.last_used, entry.seq, index, parent));
            }
        }
        Some(best.map(|(_, _, index, parent)| (index, parent)))
    }) {
        return result;
    }

    let mut child_counts: SlotMap<usize> =
        SlotMap::with_capacity_and_hasher(cached.len(), SlotBuildHasher::default());
    let mut idle_ring_slots: SlotSet = SlotSet::with_hasher(SlotBuildHasher::default());
    for entry in cached {
        if let Some(parent) = entry.parent_slot() {
            *child_counts.entry(parent).or_default() += 1;
        }
        if !entry.in_use
            && entry.shared_readers == 0
            && !entry.row_reuse_inflight
            && (slot_lo..=slot_hi).contains(&entry.slot)
        {
            idle_ring_slots.insert(entry.slot);
        }
    }
    let mut best: Option<(u64, u64, usize, i64)> = None;
    for (index, entry) in cached.iter().enumerate() {
        if !entry.is_reply()
            || entry.in_use
            || entry.shared_readers > 0
            || entry.row_reuse_inflight
            || (slot_lo..=slot_hi).contains(&entry.slot)
            || child_counts.contains_key(&entry.slot)
        {
            continue;
        }
        let Some(parent) = entry.parent_slot() else {
            continue;
        };
        if best.is_some_and(|(used, seq, _, _)| (entry.last_used, entry.seq) >= (used, seq)) {
            continue;
        }
        if idle_ring_slots.contains(&parent)
            && !reserved.contains(&parent)
            && child_counts.get(&parent).copied() == Some(1)
            && usable(parent)
        {
            best = Some((entry.last_used, entry.seq, index, parent));
        }
    }
    best.map(|(_, _, index, parent)| (index, parent))
}

fn leaf_row_victim_dense(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    reply_only: bool,
    blocked: &mut [u64],
) -> Option<usize> {
    let (s0, s1) = cached.as_slices();
    for entry in s0.iter().chain(s1.iter()) {
        if let Some(parent) = entry.parent_slot() {
            if parent >= slot_lo && parent <= slot_hi {
                let off = (parent - slot_lo) as usize;
                blocked[off >> 6] |= 1u64 << (off & 63);
            }
        }
    }
    for &slot in reserved.range(slot_lo..=slot_hi) {
        let off = (slot - slot_lo) as usize;
        blocked[off >> 6] |= 1u64 << (off & 63);
    }
    let mut best: Option<((bool, u64, u64, i64), usize)> = None;
    for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
        if (reply_only && !entry.is_reply())
            || entry.in_use
            || entry.shared_readers > 0
            || entry.row_reuse_inflight
            || entry.slot < slot_lo
            || entry.slot > slot_hi
        {
            continue;
        }
        // A reply leaf (`--reply-continue`) before any exact boundary.
        let key = (!entry.is_reply(), entry.last_used, entry.seq, entry.slot);
        if best.is_some_and(|(best_key, _)| key >= best_key) {
            continue;
        }
        let off = (entry.slot - slot_lo) as usize;
        if (blocked[off >> 6] & (1u64 << (off & 63))) == 0 && usable(entry.slot) {
            best = Some((key, index));
        }
    }
    best.map(|(_, index)| index)
}

/// The least-recently used cached leaf row that is safe for this request
/// (`reply_only`: only a reply leaf). Only an unpinned, unreserved leaf
/// qualifies: a parent checkpoint's row is not reclaimable while its
/// descendants name its pages; retiring leaves first is what keeps every
/// surviving chain restorable.
fn leaf_row_victim(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
    reply_only: bool,
) -> Option<usize> {
    if slot_hi < slot_lo {
        return None;
    }
    let (s0, s1) = cached.as_slices();
    if reply_only
        && !s0.iter().chain(s1.iter()).any(|entry| {
            entry.is_reply() && !entry.in_use && entry.slot >= slot_lo && entry.slot <= slot_hi
        })
    {
        return None;
    }
    if let Some(span) = slot_hi
        .checked_sub(slot_lo)
        .and_then(|diff| usize::try_from(diff).ok())
        .and_then(|diff| diff.checked_add(1))
        .filter(|&span| span <= crate::serve::cache::DENSE_SLOT_LIMIT)
    {
        let words = span.div_ceil(64);
        if words <= 16 {
            let mut blocked = [0u64; 16];
            return leaf_row_victim_dense(
                cached,
                slot_lo,
                slot_hi,
                reserved,
                usable,
                reply_only,
                &mut blocked[..words],
            );
        }
        if words <= 64 {
            let mut blocked = [0u64; 64];
            return leaf_row_victim_dense(
                cached,
                slot_lo,
                slot_hi,
                reserved,
                usable,
                reply_only,
                &mut blocked[..words],
            );
        }
        if let Some(res) = LEAF_BLOCKED_SCRATCH
            .try_with(|cell| {
                let Ok(mut blocked) = cell.try_borrow_mut() else {
                    return None;
                };
                blocked.clear();
                blocked.resize(words, 0);
                let out = leaf_row_victim_dense(
                    cached,
                    slot_lo,
                    slot_hi,
                    reserved,
                    usable,
                    reply_only,
                    &mut blocked,
                );
                blocked.clear();
                Some(out)
            })
            .ok()
            .flatten()
        {
            return res;
        }
        let mut blocked = vec![0u64; words];
        return leaf_row_victim_dense(
            cached,
            slot_lo,
            slot_hi,
            reserved,
            usable,
            reply_only,
            &mut blocked,
        );
    }
    let children = crate::serve::cache::SlotPresence::from_parents(cached);
    let mut best: Option<((bool, u64, u64, i64), usize)> = None;
    for (index, entry) in s0.iter().chain(s1.iter()).enumerate() {
        if (reply_only && !entry.is_reply())
            || entry.in_use
            || entry.shared_readers > 0
            || entry.row_reuse_inflight
            || entry.slot < slot_lo
            || entry.slot > slot_hi
        {
            continue;
        }
        // A reply leaf (`--reply-continue`) before any exact boundary.
        let key = (!entry.is_reply(), entry.last_used, entry.seq, entry.slot);
        if best.is_some_and(|(best_key, _)| key >= best_key) {
            continue;
        }
        if !reserved.contains(&entry.slot) && !children.contains(entry.slot) && usable(entry.slot) {
            best = Some((key, index));
        }
    }
    best.map(|(_, index)| index)
}

/// Release the leaf at deque index `at` and reserve its row.
fn take_leaf_row(
    at: usize,
    slot_lo: i64,
    slot_hi: i64,
    next_slot: &mut i64,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved: &mut std::collections::BTreeSet<i64>,
    park_victims: &mut Vec<CachedPrefix>,
) -> i64 {
    let entry = cached.remove(at).expect("the leaf index is live");
    let slot = entry.slot;
    park_victims.push(entry);
    *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
    reserved.insert(slot);
    slot
}

pub(crate) fn snapshot_alias_at(
    row_lo: i64,
    aliases: &[std::ops::Range<u32>],
    slot: i64,
) -> Option<std::ops::Range<u32>> {
    let at = usize::try_from(slot.checked_sub(row_lo)?).ok()?;
    aliases.get(at).cloned().filter(|range| !range.is_empty())
}

pub(crate) fn range_overlaps_alias(base: i64, pages: usize, alias: &std::ops::Range<u32>) -> bool {
    page_ranges_overlap(
        base,
        pages,
        alias.start as i64,
        alias.end.saturating_sub(alias.start) as usize,
    )
}

/// Validate both directions of every KV/snapshot pair in a wave, including each
/// request's own pair. Snapshot/snapshot hulls are deliberately not compared:
/// adjacent rows can share a partial page while their physical bytes are disjoint.
pub(crate) fn validate_wave_aliases(
    windows: &[(i64, usize, i64)],
    row_lo: i64,
    aliases: &[std::ops::Range<u32>],
) -> Result<()> {
    if aliases.is_empty() || windows.is_empty() {
        return Ok(());
    }
    if windows.len() <= 8 {
        for &(base, pages, _) in windows {
            for &(_, _, snapshot) in windows {
                if let Some(alias) = snapshot_alias_at(row_lo, aliases, snapshot) {
                    if range_overlaps_alias(base, pages, &alias) {
                        anyhow::bail!("live KV pages overlap snapshot row {snapshot}");
                    }
                }
            }
        }
        return Ok(());
    }

    // Coalesce live KV spans once in O(B log B) and check every active snapshot
    // alias in O(log B); only fall back to the exact ordered scan on conflict so
    // the reported snapshot row matches the nested loop verbatim.
    let mut has_conflict = false;
    let ran_tls = WAVE_ALIAS_SPANS_SCRATCH
        .try_with(|cell| {
            let Ok(mut spans) = cell.try_borrow_mut() else {
                return false;
            };
            spans.clear();
            for &(base, pages, _) in windows {
                if pages == 0 {
                    continue;
                }
                let lo = base.max(0) as u64;
                let hi = lo.saturating_add(pages as u64);
                if lo < hi {
                    spans.push((lo, hi));
                }
            }
            coalesce_u64(&mut spans);
            if !spans.is_empty() {
                for &(_, _, snapshot) in windows {
                    if let Some(alias) = snapshot_alias_at(row_lo, aliases, snapshot) {
                        if spans_overlap_alias(&spans, &alias) {
                            has_conflict = true;
                            break;
                        }
                    }
                }
            }
            if spans.capacity() > 1024 {
                spans.clear();
                spans.shrink_to(256);
            }
            true
        })
        .unwrap_or(false);
    if !ran_tls {
        let spans = coalesce_page_windows(windows.iter().map(|&(base, pages, _)| (base, pages)));
        if !spans.is_empty() {
            for &(_, _, snapshot) in windows {
                if let Some(alias) = snapshot_alias_at(row_lo, aliases, snapshot) {
                    if spans_overlap_alias(&spans, &alias) {
                        has_conflict = true;
                        break;
                    }
                }
            }
        }
    }
    if has_conflict {
        for &(base, pages, _) in windows {
            for &(_, _, snapshot) in windows {
                if let Some(alias) = snapshot_alias_at(row_lo, aliases, snapshot) {
                    if range_overlaps_alias(base, pages, &alias) {
                        anyhow::bail!("live KV pages overlap snapshot row {snapshot}");
                    }
                }
            }
        }
    }

    Ok(())
}

/// A replacement lane in physical slot 0 has a stale-looking scalar slot, so
/// fall back to its vector index. That index can equal a survivor's physical
/// slot after lanes compact, handing both the same scratch row. Pick the
/// preferred row only when no other live lane already names it; otherwise take
/// the first unused dedicated scratch row.
pub(crate) fn scratch_snapshot_row_for_lane(lives: &[Live], index: usize, batch_cap: usize) -> i64 {
    let lane = if lives[index].slot > 0 {
        lives[index].slot as usize
    } else {
        index
    };
    let preferred = scratch_snapshot_row(batch_cap, lane);
    let preferred_used = lives
        .iter()
        .enumerate()
        .any(|(at, other)| at != index && other.resume.snapshot_slot == preferred);
    if !preferred_used {
        return preferred;
    }
    let width = batch_cap.max(1);
    let base = scratch_snapshot_row(batch_cap, 0);
    const INLINE_WORDS: usize = 16; // Covers up to 1,024 lanes on the stack.
    let words_len = width.div_ceil(64);
    let mut inline = [0u64; INLINE_WORDS];
    let mut heap: Vec<u64> = Vec::new();
    let words: &mut [u64] = if words_len <= INLINE_WORDS {
        &mut inline[..words_len]
    } else {
        heap.resize(words_len, 0);
        &mut heap
    };
    for (at, other) in lives.iter().enumerate() {
        if at == index {
            continue;
        }
        if let Some(diff) = other.resume.snapshot_slot.checked_sub(base) {
            if let Ok(off) = usize::try_from(diff) {
                if off < width {
                    words[off >> 6] |= 1u64 << (off & 63);
                }
            }
        }
    }
    for (word_idx, &word) in words.iter().enumerate() {
        if word != u64::MAX {
            let candidate_lane = (word_idx << 6) + (!word).trailing_zeros() as usize;
            if candidate_lane < width {
                return base + candidate_lane as i64;
            }
        }
    }
    preferred
}
#[cfg(test)]
pub(crate) fn tower_repair_windows(
    mut windows: Vec<(i64, usize, i64)>,
    repaired: usize,
    page_base: i64,
    pages: usize,
) -> Vec<(i64, usize, i64)> {
    windows.remove(repaired);
    windows.push((page_base, pages, 0));
    windows
}

pub(crate) fn scratch_snapshot_row(batch_cap: usize, lane: usize) -> i64 {
    batch_cap.max(1) as i64 + 1 + lane as i64
}

/// Move every lane named by `conflicts` onto a scratch row that no other live
/// lane names, dropping its previous reserved row first.
///
/// This is the single assignment both production demotion sites use. It is a
/// free function so the admission path can be driven in a test without a
/// `Serving`: `lease_admission_with` calls it with the conflict list it derived
/// from the real candidate window.
pub(crate) fn assign_replacement_scratch_rows(
    lives: &mut [Live],
    conflicts: impl IntoIterator<Item = usize>,
    scratch_width: Option<usize>,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
) -> anyhow::Result<()> {
    for index in conflicts {
        // A static lease can intersect a survivor's snapshot alias. Without
        // dedicated scratch the candidate must wait, not move that survivor
        // into another request's live block or release its reservation.
        let batch_cap = scratch_width.ok_or(PageLeaseBusy)?;
        let old = lives[index].resume.snapshot_slot;
        reserved_snapshots.remove(&old);
        let scratch = scratch_snapshot_row_for_lane(lives, index, batch_cap);
        lives[index].resume.snapshot_slot = scratch;
    }
    Ok(())
}

#[inline]
fn live_window_for_lane(page_tokens: usize, lane: &Live) -> (i64, usize, i64) {
    let pages = if lane.pages.is_empty() {
        page_count_for(page_tokens, lane.ids.len(), lane.budget)
    } else {
        lane.pages.len()
    };
    (lane.resume.page_base, pages, lane.resume.snapshot_slot)
}

pub(crate) fn live_windows_for(page_tokens: usize, lives: &[Live]) -> Vec<(i64, usize, i64)> {
    lives
        .iter()
        .map(|lane| live_window_for_lane(page_tokens, lane))
        .collect()
}

/// The snapshot-row ring, as the fields admission needs rather than the whole
/// `Serving`. Production and the CPU lane harness allocate from this one type,
/// so a row that is handed to a second live lane, or a generation that does not
/// advance across a reused row, fails the shared allocator.
pub(crate) struct SnapshotRing<'a> {
    pub(crate) slot_lo: i64,
    pub(crate) slot_hi: i64,
    pub(crate) snapshot_row_lo: i64,
    pub(crate) page_tokens: usize,
    pub(crate) max_batch: usize,
    pub(crate) snapshot_pages: &'a [std::ops::Range<u32>],
    pub(crate) next_slot: &'a mut i64,
    pub(crate) cached: &'a mut std::collections::VecDeque<CachedPrefix>,
    pub(crate) reserved_snapshots: &'a mut std::collections::BTreeSet<i64>,
    pub(crate) released: &'a mut Vec<CachedPrefix>,
    /// Ring-pressure victims that may be copied to the host tier before their
    /// row is reused. A merge-away interior stays in `released`: its row is
    /// folded into its child and there is no standalone image to take.
    pub(crate) park_victims: &'a mut Vec<CachedPrefix>,
}

impl SnapshotRing<'_> {
    pub(crate) fn has_ring(&self) -> bool {
        self.snapshot_row_lo > 0 && self.slot_hi >= self.slot_lo
    }

    #[allow(dead_code)]
    pub(crate) fn row_in_ring(&self, slot: i64) -> bool {
        self.has_ring() && (self.slot_lo..=self.slot_hi).contains(&slot)
    }

    #[allow(dead_code)]
    pub(crate) fn alias(&self, slot: i64) -> Option<std::ops::Range<u32>> {
        snapshot_alias_at(self.snapshot_row_lo, self.snapshot_pages, slot)
    }

    #[allow(dead_code)]
    pub(crate) fn live_windows(&self, lives: &[Live]) -> Vec<(i64, usize, i64)> {
        live_windows_for(self.page_tokens, lives)
    }

    fn alloc_where(
        &mut self,
        mut predicate: impl FnMut(i64) -> bool,
        pinned_slots: Option<&crate::serve::cache::SlotSet>,
    ) -> Option<i64> {
        let usable = |slot: i64| -> bool {
            !pinned_slots.is_some_and(|protected| protected.contains(&slot)) && predicate(slot)
        };
        allocate_snapshot_slot_where_releasing(
            self.slot_lo,
            self.slot_hi,
            self.next_slot,
            self.cached,
            self.reserved_snapshots,
            usable,
            self.released,
            self.park_victims,
        )
    }

    fn alloc_with_window_iter<I>(
        &mut self,
        windows: I,
        page_base: i64,
        total: usize,
        pinned_slots: Option<&crate::serve::cache::SlotSet>,
    ) -> Option<i64>
    where
        I: Iterator<Item = (i64, usize, i64)> + Clone,
    {
        let row_lo = self.snapshot_row_lo;
        let aliases = self.snapshot_pages;
        let mut tls_ran = false;
        let tls_result = ALLOC_RING_SCRATCH
            .try_with(|cell| {
                let Ok(mut scratch) = cell.try_borrow_mut() else {
                    return None;
                };
                tls_ran = true;
                let scratch_ref = &mut *scratch;
                scratch_ref.live_spans.clear();
                for (base, pages, _) in windows.clone() {
                    if pages == 0 {
                        continue;
                    }
                    let lo = base.max(0) as u64;
                    let hi = lo.saturating_add(pages as u64);
                    if lo < hi {
                        scratch_ref.live_spans.push((lo, hi));
                    }
                }
                if total != 0 {
                    let lo = page_base.max(0) as u64;
                    let hi = lo.saturating_add(total as u64);
                    if lo < hi {
                        scratch_ref.live_spans.push((lo, hi));
                    }
                }
                coalesce_u64(&mut scratch_ref.live_spans);
                for (_, _, existing_snapshot) in windows.clone() {
                    if let Some(alias) = snapshot_alias_at(row_lo, aliases, existing_snapshot) {
                        if spans_overlap_alias(&scratch_ref.live_spans, &alias) {
                            scratch_ref.maybe_shrink();
                            return None;
                        }
                    }
                }
                scratch_ref.resident.rebuild_from(self.cached);
                let live_spans = &scratch_ref.live_spans;
                let occupied = &scratch_ref.resident;
                let got = self.alloc_where(
                    |slot| {
                        let Some(alias) = snapshot_alias_at(row_lo, aliases, slot) else {
                            return true;
                        };
                        !occupied.overlaps_alias(&alias) && !spans_overlap_alias(live_spans, &alias)
                    },
                    pinned_slots,
                );
                scratch_ref.maybe_shrink();
                got
            })
            .ok()
            .flatten();
        if tls_ran {
            return tls_result;
        }
        // Coalesce all live KV page spans (existing lanes + candidate) once so
        // slot-independent wave alias checks run once in O(W log W) rather than
        // O(W^2) per candidate snapshot row.
        let live_spans = coalesce_page_windows(
            windows
                .clone()
                .map(|(base, pages, _)| (base, pages))
                .chain(std::iter::once((page_base, total))),
        );
        for (_, _, existing_snapshot) in windows {
            if let Some(alias) = snapshot_alias_at(row_lo, aliases, existing_snapshot) {
                if spans_overlap_alias(&live_spans, &alias) {
                    return None;
                }
            }
        }
        // Every live entry's stored prefix is protected, not only a pinned
        // restore source: a snapshot write into a row whose alias covers those
        // pages would destroy an entry no request is currently reading. The
        // occupancy is built once; each candidate row then asks O(log R + log W)
        // range questions instead of walking every entry page and wave pair.
        let occupied = ResidentPages::build(self.cached);
        self.alloc_where(
            |slot| {
                let Some(alias) = snapshot_alias_at(row_lo, aliases, slot) else {
                    return true;
                };
                !occupied.overlaps_alias(&alias) && !spans_overlap_alias(&live_spans, &alias)
            },
            pinned_slots,
        )
    }

    #[cfg(test)]
    pub(crate) fn alloc_with_windows(
        &mut self,
        windows: Vec<(i64, usize, i64)>,
        page_base: i64,
        total: usize,
    ) -> Option<i64> {
        self.alloc_with_window_iter(windows.iter().copied(), page_base, total, None)
    }

    /// Choose a row safe for the candidate and every admitted lane. Returns the
    /// row and how many cached entries ring pressure invalidated.
    pub(crate) fn alloc_for(
        &mut self,
        lives: &[Live],
        ids: &[u32],
        budget: u32,
        page_base: i64,
        pinned_slots: Option<&crate::serve::cache::SlotSet>,
    ) -> (Option<i64>, usize) {
        let before = self.cached.len();
        let slot = if self.snapshot_pages.iter().all(|alias| alias.is_empty()) {
            // Dedicated rows share no bytes with KV. Row reservations, pins and
            // reclamation still apply; only the alias predicate is vacuous.
            self.alloc_where(|_| true, pinned_slots)
        } else {
            let total = page_count_for(self.page_tokens, ids.len(), budget);
            let page_tokens = self.page_tokens;
            self.alloc_with_window_iter(
                lives
                    .iter()
                    .map(|lane| live_window_for_lane(page_tokens, lane)),
                page_base,
                total,
                pinned_slots,
            )
        };
        (slot, before.saturating_sub(self.cached.len()))
    }

    fn is_full_dense<const WORDS: usize>(
        &self,
        span: usize,
        pins: Option<&crate::serve::cache::SlotSet>,
    ) -> bool {
        let mut blocked = [0u64; WORDS];
        for &slot in self.reserved_snapshots.range(self.slot_lo..=self.slot_hi) {
            let off = (slot - self.slot_lo) as usize;
            blocked[off >> 6] |= 1u64 << (off & 63);
        }
        let (s0, s1) = self.cached.as_slices();
        for entry in s0.iter().chain(s1.iter()) {
            if (entry.in_use || pins.is_some_and(|set| set.contains(&entry.slot)))
                && entry.slot >= self.slot_lo
                && entry.slot <= self.slot_hi
            {
                let off = (entry.slot - self.slot_lo) as usize;
                blocked[off >> 6] |= 1u64 << (off & 63);
            }
            if let Some(parent) = entry.parent_slot() {
                if parent >= self.slot_lo && parent <= self.slot_hi {
                    let off = (parent - self.slot_lo) as usize;
                    blocked[off >> 6] |= 1u64 << (off & 63);
                }
            }
        }
        let full_words = span >> 6;
        if blocked[..full_words].iter().any(|&word| word != u64::MAX) {
            return false;
        }
        let rem = span & 63;
        if rem == 0 {
            return true;
        }
        let tail_mask = (1u64 << rem) - 1;
        (blocked[full_words] & tail_mask) == tail_mask
    }

    /// Whether every ring row is reserved by a live lane or pinned by a
    /// restore. A row held by an unpinned cached entry is reclaimable, so it is
    /// not "full": if such a row cannot serve this request it is an alias
    /// conflict, and the request falls back to a scratch row rather than a 503.
    pub(crate) fn is_full(&self, pins: Option<&crate::serve::cache::SlotSet>) -> bool {
        if !self.has_ring() {
            return false;
        }
        if let Some(span) = self
            .slot_hi
            .checked_sub(self.slot_lo)
            .and_then(|diff| usize::try_from(diff).ok())
            .and_then(|diff| diff.checked_add(1))
        {
            // Each reserved slot blocks at most 1 row and each cached entry
            // blocks at most 2 rows (`entry.slot` if `in_use` + `parent_slot`).
            if self
                .reserved_snapshots
                .len()
                .saturating_add(self.cached.len().saturating_mul(2))
                < span
            {
                return false;
            }
            if span <= 1_024 {
                return self.is_full_dense::<16>(span, pins);
            }
            if span <= 4_096 {
                return self.is_full_dense::<64>(span, pins);
            }
            if span <= crate::serve::cache::DENSE_SLOT_LIMIT {
                return self.is_full_dense::<{ crate::serve::cache::DENSE_WORDS }>(span, pins);
            }
        }
        let in_use = crate::serve::cache::SlotPresence::from_in_use(self.cached);
        let children = crate::serve::cache::SlotPresence::from_parents(self.cached);
        (self.slot_lo..=self.slot_hi).all(|slot| {
            self.reserved_snapshots.contains(&slot)
                || in_use.contains(slot)
                || pins.is_some_and(|set| set.contains(&slot))
                || children.contains(slot)
        })
    }

    /// A fresh admission's destination: the next safe ring row, or the lane's
    /// scratch row when the boot has no ring. `None` means every ring row is
    /// reserved or pinned, so even reclaiming unpinned entries cannot make
    /// room; the caller answers the typed `snapshot_capacity` refusal instead
    /// of quietly dropping the turn's checkpoint onto a scratch row (a
    /// `--snapshot-overflow` boot degrades to the scratch row instead,
    /// `fresh_snapshot_slot`). An alias conflict with a reclaimable row is not
    /// a full ring: that request still runs on a scratch row, as docs/43
    /// requires.
    pub(crate) fn fresh_slot(
        &mut self,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        page_base: i64,
        pinned_slots: Option<&crate::serve::cache::SlotSet>,
    ) -> (Option<i64>, usize) {
        let scratch = scratch_snapshot_row(self.max_batch, lane);
        if !self.has_ring() {
            return (Some(scratch), 0);
        }
        let (slot, invalidated) = self.alloc_for(lives, ids, budget, page_base, pinned_slots);
        if slot.is_some() {
            (slot, invalidated)
        } else if self.is_full(pinned_slots) {
            (None, invalidated)
        } else {
            (Some(scratch), invalidated)
        }
    }
}

/// The admission state `lease_admission_with` reads and mutates.
///
/// `Serving::lease_admission` is a thin wrapper around this so the production
/// admission path - including the C8 replacement-scratch assignment - can be
/// driven by a test without constructing a session or a device.
pub(crate) struct LeaseState<'a> {
    pub(crate) page_tokens: usize,
    pub(crate) snapshot_row_lo: i64,
    pub(crate) snapshot_pages: &'a [std::ops::Range<u32>],
    pub(crate) scratch_width: Option<usize>,
    pub(crate) cached: &'a mut std::collections::VecDeque<CachedPrefix>,
    pub(crate) reserved_snapshots: &'a mut std::collections::BTreeSet<i64>,
    pub(crate) released: &'a mut Vec<CachedPrefix>,
}

/// Admit one lane against the live lanes and the cache.
///
/// Returns the number of cached entries the admission invalidated; the caller
/// applies that to `prefix_hook` so this function stays free of `Serving`.
pub(crate) fn lease_admission_with(
    state: LeaseState<'_>,
    lives: &mut [Live],
    ids: &[u32],
    budget: u32,
    resume: &mut crate::contract_stage::Resume,
    ceiling: Option<u64>,
) -> anyhow::Result<usize> {
    let page_tokens = state.page_tokens;
    let pages = page_count_for(page_tokens, ids.len(), budget);
    if resume.prefix_len == 0 {
        // A fresh lane's base must avoid both the cache's stored prefixes
        // and every already-admitted lane's full window. The latter is what
        // keeps a fresh lane out of the suffix a concurrent restore writes:
        // the cache entry above it owns only its stored pages, not the
        // restore's answer tail.
        let mut placed = None;
        let tls_ran = LEASE_OCCUPIED_SCRATCH
            .try_with(|cell| {
                let Ok(mut occupied) = cell.try_borrow_mut() else {
                    return false;
                };
                occupied.clear();
                occupied.extend(lives.iter().map(|lane| {
                    let (base, lane_pages, _) = live_window_for_lane(page_tokens, lane);
                    (base, lane_pages)
                }));
                placed = free_page_base_avoiding(
                    state.cached,
                    &occupied,
                    resume.page_base,
                    pages,
                    ceiling,
                );
                occupied.clear();
                if occupied.capacity() > 1_024 {
                    occupied.shrink_to(256);
                }
                true
            })
            .unwrap_or(false);
        if !tls_ran {
            let occupied: Vec<(i64, usize)> = lives
                .iter()
                .map(|lane| {
                    let (base, lane_pages, _) = live_window_for_lane(page_tokens, lane);
                    (base, lane_pages)
                })
                .collect();
            placed =
                free_page_base_avoiding(state.cached, &occupied, resume.page_base, pages, ceiling);
        }
        resume.page_base = placed.unwrap_or(resume.page_base);
    }
    let mut inline_conflicts = [0usize; 8];
    let mut inline_len = 0usize;
    let mut extra_conflicts: Vec<usize> = Vec::new();
    if !state.snapshot_pages.is_empty() {
        for (index, lane) in lives.iter().enumerate() {
            if snapshot_alias_at(
                state.snapshot_row_lo,
                state.snapshot_pages,
                lane.resume.snapshot_slot,
            )
            .is_some_and(|alias| range_overlaps_alias(resume.page_base, pages, &alias))
            {
                if inline_len < inline_conflicts.len() {
                    inline_conflicts[inline_len] = index;
                    inline_len += 1;
                } else {
                    extra_conflicts.push(index);
                }
            }
        }
    }
    if inline_len > 0 {
        assign_replacement_scratch_rows(
            lives,
            inline_conflicts[..inline_len]
                .iter()
                .copied()
                .chain(extra_conflicts),
            state.scratch_width,
            state.reserved_snapshots,
        )?;
    }
    let mut invalidated = 0u64;
    invalidated += lease_pages_releasing(
        state.cached,
        lives.iter().map(|lane| {
            let (base, lane_pages, _) = live_window_for_lane(page_tokens, lane);
            (base, lane_pages)
        }),
        resume.page_base,
        pages,
        resume.prefix_len == 0,
        state.released,
    )? as u64;
    if resume.prefix_len > 0 {
        let restored = resume.prefix_len / state.page_tokens.max(1);
        invalidated += evict_restore_suffix_releasing(
            state.cached,
            resume.page_base + restored as i64,
            pages.saturating_sub(restored),
            resume.prefix_slot,
            state.released,
        )? as u64;
    }
    if let Some(alias) = snapshot_alias_at(
        state.snapshot_row_lo,
        state.snapshot_pages,
        resume.snapshot_slot,
    ) {
        // A snapshot write overwrites the row's alias bytes, so only an
        // entry whose stored prefix actually sits in that range is lost.
        // Row allocation avoids live entries, making this a defence.
        invalidated += evict_snapshot_write_releasing(
            state.cached,
            alias.start as i64,
            alias.end.saturating_sub(alias.start) as usize,
            state.released,
        )? as u64;
    }
    Ok(invalidated as usize)
}

#[cfg(test)]
pub(crate) fn conflicting_live_snapshots(
    windows: &[(i64, usize, i64)],
    candidate_base: i64,
    candidate_pages: usize,
    row_lo: i64,
    aliases: &[std::ops::Range<u32>],
) -> Vec<usize> {
    windows
        .iter()
        .enumerate()
        .filter(|(_, (_, _, slot))| {
            snapshot_alias_at(row_lo, aliases, *slot)
                .is_some_and(|alias| range_overlaps_alias(candidate_base, candidate_pages, &alias))
        })
        .map(|(index, _)| index)
        .collect()
}

/// Whether `[base, base + pages)` destroys a cached entry.
///
/// Only two ranges belong to an entry: the whole pages of its stored span
/// (`page_base..page_base + stored_pages`) and the KV pages its snapshot row
/// aliases (the state a restore reads). The answer tail of the storing request
/// is not owned, so a write over it is harmless. Callers that write a snapshot
/// row use the stored-span half only: a snapshot write targets the row's alias,
/// which is state storage, not a KV lease.
pub(crate) fn entry_conflicts_with_write(entry: &CachedPrefix, base: i64, pages: usize) -> bool {
    entry.owns_range(base, pages) || range_overlaps_alias(base, pages, &entry.snapshot_pages)
}

/// Appends `entry`'s unshared prefix and snapshot-alias KV page IDs directly
/// into `out`, returning `(prefix_len, alias_len, any_negative)` with zero
/// per-entry intermediate allocations.
fn append_released_entry_pages_into(
    entry: &CachedPrefix,
    resident: &ResidentOwnedPages,
    out: &mut Vec<i32>,
) -> (usize, usize, bool) {
    let prefix_start = out.len();
    let mut any_negative = false;
    if entry.pages.is_empty() {
        let lo = entry.page_base.max(0);
        let hi = entry
            .page_base
            .saturating_add(entry.stored_pages as i64)
            .max(lo);
        for page in lo..hi {
            if let Ok(page) = i32::try_from(page) {
                if !resident.contains(page) {
                    out.push(page);
                }
            }
        }
    } else {
        let mut prev: Option<i32> = None;
        let mut strictly_sorted = true;
        for &id in &entry.pages {
            if !resident.contains(id) {
                if id < 0 {
                    any_negative = true;
                }
                if let Some(p) = prev {
                    if id <= p {
                        strictly_sorted = false;
                    }
                }
                prev = Some(id);
                out.push(id);
            }
        }
        if !strictly_sorted {
            let slice = &mut out[prefix_start..];
            slice.sort_unstable();
            // Deduplicate the newly appended prefix slice in place.
            let mut write = 0usize;
            for read in 0..slice.len() {
                if write == 0 || slice[read] != slice[write - 1] {
                    slice[write] = slice[read];
                    write += 1;
                }
            }
            out.truncate(prefix_start + write);
        }
    }
    let prefix_len = out.len() - prefix_start;
    let alias_start = out.len();
    for page in entry.snapshot_pages.clone() {
        let id = page as i32;
        if !resident.contains(id) {
            if id < 0 {
                any_negative = true;
            }
            out.push(id);
        }
    }
    let alias_len = out.len() - alias_start;
    (prefix_len, alias_len, any_negative)
}

/// The KV ids a released entry still owns, split into its stored prefix and its
/// snapshot alias, tested against a prebuilt [`ResidentOwnedPages`] index.
pub(crate) fn released_entry_pages_with(
    entry: &CachedPrefix,
    resident: &ResidentOwnedPages,
) -> (Vec<i32>, Vec<i32>) {
    let prefix: Vec<i32> = if entry.pages.is_empty() {
        let lo = entry.page_base.max(0);
        let hi = entry
            .page_base
            .saturating_add(entry.stored_pages as i64)
            .max(lo);
        let mut out = Vec::new();
        for page in lo..hi {
            if let Ok(page) = i32::try_from(page) {
                if !resident.contains(page) {
                    out.push(page);
                }
            }
        }
        out
    } else {
        let mut out = Vec::with_capacity(entry.pages.len());
        let mut prev: Option<i32> = None;
        let mut strictly_sorted = true;
        for &id in &entry.pages {
            if !resident.contains(id) {
                if let Some(p) = prev {
                    if id <= p {
                        strictly_sorted = false;
                    }
                }
                prev = Some(id);
                out.push(id);
            }
        }
        if !strictly_sorted {
            out.sort_unstable();
            out.dedup();
        }
        out
    };
    let alias: Vec<i32> = entry
        .snapshot_pages
        .clone()
        .map(|page| page as i32)
        .filter(|&id| !resident.contains(id))
        .collect();
    (prefix, alias)
}

/// The KV ids a released entry still owns, split into its stored prefix and its
/// snapshot alias. An id another live entry still names is excluded: clearing
/// it would destroy that entry's bytes.
#[cfg(test)]
pub(crate) fn released_entry_pages(
    entry: &CachedPrefix,
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> (Vec<i32>, Vec<i32>) {
    let resident = ResidentOwnedPages::build(cached);
    released_entry_pages_with(entry, &resident)
}

fn clear_entry_page_sets_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    prefix: &[i32],
    alias: &[i32],
) -> Result<(u64, u64, Vec<u64>, bool)> {
    let ids: Vec<u64> = prefix
        .iter()
        .chain(alias.iter())
        .map(|page| u64::from(*page as u32))
        .collect();
    if device.supports_async_clear()
        && !prefix.is_empty()
        && !alias.is_empty()
        && !prefix.iter().any(|&id| id < 0)
        && !alias.iter().any(|&id| id < 0)
    {
        let mut combined = Vec::with_capacity(prefix.len() + alias.len());
        combined.extend_from_slice(prefix);
        combined.extend_from_slice(alias);
        if crate::session::clear_kv_page_ids_on_with(device, stream, planes, &combined)
            .and_then(|_| {
                device
                    .fence_stream(stream)
                    .context("fencing a strict KV clear")
            })
            .is_ok()
        {
            return Ok((prefix.len() as u64, alias.len() as u64, ids, false));
        }
    }
    let mut cleared = 0u64;
    let mut cleared_alias = 0u64;
    let mut failed = false;
    if !prefix.is_empty() {
        match strict_clear_ids_with(device, stream, planes, prefix) {
            Ok(n) => cleared = cleared.saturating_add(n),
            Err(_) => failed = true,
        }
    }
    if !alias.is_empty() {
        match strict_clear_ids_with(device, stream, planes, alias) {
            Ok(n) => cleared_alias = n,
            Err(_) => failed = true,
        }
    }
    Ok((cleared, cleared_alias, ids, failed))
}

/// The device half of a cache-entry release against a prebuilt surviving-page
/// index: clear the prefix and alias ids the entry still owns.
fn clear_released_entry_with_resident<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    entry: &CachedPrefix,
    resident: &ResidentOwnedPages,
) -> Result<(u64, u64, Vec<u64>, bool)> {
    let (prefix, alias) = released_entry_pages_with(entry, resident);
    clear_entry_page_sets_with(device, stream, planes, &prefix, &alias)
}

/// The device half of a cache-entry release: clear the prefix and alias ids the
/// entry still owns, after filtering what a surviving entry names.
#[cfg(test)]
pub(crate) fn clear_released_entry_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    entry: &CachedPrefix,
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> Result<(u64, u64, Vec<u64>, bool)> {
    let resident = ResidentOwnedPages::build(cached);
    clear_released_entry_with_resident(device, stream, planes, entry, &resident)
}

/// Whether `alias` (a snapshot row's KV mapping) overlaps any live entry's
/// stored prefix. Allocating such a row would let the row's snapshot overwrite
/// KV a hit still reads, so the allocator skips it while the entry lives.
#[cfg(test)]
pub(crate) fn alias_overlaps_entry_pages(
    cached: &std::collections::VecDeque<CachedPrefix>,
    alias: &std::ops::Range<u32>,
) -> bool {
    cached.iter().any(|entry| entry.intersects_alias(alias))
}

/// Remove every entry the predicate selects, preserving the order of the
/// survivors. `VecDeque::extract_if` is still unstable on the pinned toolchain.
pub(crate) fn take_matching(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    select: impl FnMut(&CachedPrefix) -> bool,
) -> Vec<CachedPrefix> {
    // A chain child names its ancestors' pages, so a selected checkpoint takes
    // its whole subtree: leaving a child behind would advertise a page list
    // whose owning lease is gone.
    take_with_descendants(cached, select)
}

struct IntervalScratch {
    intervals: Vec<(u64, u64)>,
    snap_intervals: Vec<(u64, u64)>,
    small_streak: u32,
}

impl IntervalScratch {
    const fn new() -> Self {
        Self {
            intervals: Vec::new(),
            snap_intervals: Vec::new(),
            small_streak: 0,
        }
    }

    fn maybe_shrink(&mut self, used: usize) {
        self.intervals.clear();
        self.snap_intervals.clear();
        if self.intervals.capacity() <= DENSE_RETAIN_SLOTS
            && self.snap_intervals.capacity() <= DENSE_RETAIN_SLOTS
        {
            self.small_streak = 0;
            return;
        }
        if used <= DENSE_RETAIN_SLOTS {
            self.small_streak = self.small_streak.saturating_add(1);
            if self.small_streak >= DENSE_SHRINK_STREAK {
                self.intervals.shrink_to(DENSE_RETAIN_SLOTS);
                self.snap_intervals.shrink_to(DENSE_RETAIN_SLOTS);
                self.small_streak = 0;
            }
        } else {
            self.small_streak = 0;
        }
    }
}

thread_local! {
    static FREE_BASE_SCRATCH: std::cell::RefCell<IntervalScratch> =
        const { std::cell::RefCell::new(IntervalScratch::new()) };
}

fn free_page_base_avoiding_with_buf(
    cached: &std::collections::VecDeque<CachedPrefix>,
    active: &[(i64, usize)],
    base: i64,
    pages: usize,
    ceiling: Option<u64>,
    intervals: &mut Vec<(u64, u64)>,
    snap_intervals: &mut Vec<(u64, u64)>,
) -> Option<i64> {
    intervals.clear();
    snap_intervals.clear();
    let mut cur = base as u64;
    let want = pages as u64;
    let base_end = cur.saturating_add(want);
    let mut min_lo = u64::MAX;
    let (s0, s1) = cached.as_slices();
    for slice in [s0, s1] {
        for entry in slice {
            if entry.stored_pages != 0 {
                let lo = entry.page_base.max(0) as u64;
                let hi = lo.saturating_add(entry.stored_pages as u64);
                if hi > cur {
                    min_lo = min_lo.min(lo);
                    intervals.push((lo, hi));
                }
            }
            if entry.snapshot_pages.start < entry.snapshot_pages.end {
                let lo = u64::from(entry.snapshot_pages.start);
                let hi = u64::from(entry.snapshot_pages.end);
                if hi > cur {
                    min_lo = min_lo.min(lo);
                    snap_intervals.push((lo, hi));
                }
            }
        }
    }
    for &(other_base, other_pages) in active {
        if other_pages != 0 {
            let lo = other_base.max(0) as u64;
            let hi = lo.saturating_add(other_pages as u64);
            if hi > cur {
                min_lo = min_lo.min(lo);
                intervals.push((lo, hi));
            }
        }
    }
    // If every relevant interval starts at or above `cur + want`, `base` is
    // already free — skip combining and O(N log N) sorting completely.
    if min_lo >= base_end {
        return Some(base);
    }
    // Appending `snap_intervals` after `intervals` preserves natural monotonic
    // runs in both ranges instead of interleaving a worst-case sawtooth pattern.
    intervals.extend_from_slice(snap_intervals);
    intervals.sort_unstable_by_key(|&(lo, _)| lo);
    for &(lo, hi) in intervals.iter() {
        if lo >= cur.saturating_add(want) {
            break;
        }
        if hi > cur {
            cur = hi;
            let cur_i64 = i64::try_from(cur).unwrap_or(i64::MAX);
            if ceiling.is_some_and(|end| cur_i64.saturating_add(pages as i64) > end as i64) {
                return None;
            }
        }
    }
    Some(i64::try_from(cur).unwrap_or(i64::MAX))
}

#[inline]
fn range_overlaps_sorted_intervals(lo: i64, hi: i64, merged: &[(i64, i64)]) -> bool {
    if lo >= hi {
        return false;
    }
    let first = merged[0];
    let last = merged[merged.len() - 1];
    if hi <= first.0 || lo >= last.1 {
        return false;
    }
    if merged.len() == 1 {
        return true;
    }
    let pos = merged.partition_point(|&(_, end)| end <= lo);
    pos < merged.len() && merged[pos].0 < hi
}

fn entry_conflicts_with_sorted_intervals(
    entry: &CachedPrefix,
    merged: &[(i64, i64)],
) -> Option<bool> {
    let min_lo = merged[0].0;
    let max_hi = merged[merged.len() - 1].1;
    let kv = if entry.pages.is_empty() {
        if entry.stored_pages == 0 {
            false
        } else {
            let lo = entry.page_base.max(0);
            let stored = i64::try_from(entry.stored_pages).ok()?;
            let hi = lo.checked_add(stored)?;
            range_overlaps_sorted_intervals(lo, hi, merged)
        }
    } else if merged.len() == 1 {
        entry.pages.iter().any(|&page| {
            let p = i64::from(page);
            p >= min_lo && p < max_hi
        })
    } else {
        entry.pages.iter().any(|&page| {
            let p = i64::from(page);
            if p < min_lo || p >= max_hi {
                return false;
            }
            let pos = merged.partition_point(|&(_, end)| end <= p);
            pos < merged.len() && merged[pos].0 <= p
        })
    };
    if kv {
        return Some(true);
    }
    if entry.snapshot_pages.start < entry.snapshot_pages.end {
        let alias_lo = i64::from(entry.snapshot_pages.start);
        let alias_hi = i64::from(entry.snapshot_pages.end);
        return Some(range_overlaps_sorted_intervals(alias_lo, alias_hi, merged));
    }
    Some(false)
}

pub(crate) fn evict_write(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    restore_source: i64,
    snapshot_write: bool,
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    if pages == 0 || cached.is_empty() {
        return Ok(0);
    }
    let conflicts = |entry: &CachedPrefix| {
        if snapshot_write {
            // The write is the row's own alias being overwritten; only stored
            // prefix pages inside it are corrupted.
            entry.owns_range(base, pages)
        } else if entry.slot == restore_source {
            // The restore owns its source KV lease and may write only its suffix;
            // the source snapshot itself still needs protection.
            range_overlaps_alias(base, pages, &entry.snapshot_pages)
        } else {
            entry.owns_range(base, pages)
                || range_overlaps_alias(base, pages, &entry.snapshot_pages)
        }
    };
    // A conflict selected for removal must not own pages a live child still
    // reads: a chain child's composed span names its ancestors, so the child is
    // pinned in that subtree even when the write does not touch its own tail.
    let (any_conflict, any_blocked) = any_matching_in_live_subtree(cached, conflicts);
    if any_blocked {
        anyhow::bail!("write overlaps a pinned restore source or its snapshot");
    }
    if !any_conflict {
        return Ok(0);
    }
    let dropped = take_matching(cached, |entry| !entry.in_use && conflicts(entry));
    let removed = dropped.len();
    released.extend(dropped);
    Ok(removed)
}

#[cfg(test)]
pub(crate) fn evict_pages_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    released: &mut Vec<CachedPrefix>,
) -> usize {
    if pages == 0 || cached.is_empty() {
        return 0;
    }
    let mut any_candidate = false;
    let mut any_in_use = false;
    let (s0, s1) = cached.as_slices();
    for entry in s0.iter().chain(s1.iter()) {
        if entry.in_use {
            any_in_use = true;
        } else if !any_candidate && entry_conflicts_with_write(entry, base, pages) {
            any_candidate = true;
        }
        if any_candidate && any_in_use {
            break;
        }
    }
    if !any_candidate {
        return 0;
    }
    // A conflicting ancestor stays when a live child still reads its pages;
    // the caller's pinned check refuses the write instead.
    let blocked = if any_in_use {
        live_subtree_presence(cached)
    } else {
        None
    };
    let dropped = take_matching(cached, |entry| {
        !entry.in_use
            && entry_conflicts_with_write(entry, base, pages)
            && blocked.as_ref().is_none_or(|b| !b.contains(entry.slot))
    });
    let removed = dropped.len();
    released.extend(dropped);
    removed
}

/// Lowest base at or above `base` (below `ceiling`) whose window avoids every
/// live entry's stored prefix **and** its snapshot alias. `None` = the lane slice
/// has no such window, so the caller keeps its fallback (and its eviction is
/// counted as ownership invalidation, never silently).
///
/// Skipping the alias is what stops an unrelated fresh request from writing over
/// a live entry's snapshot state. Such a write would not touch the stored prefix,
/// but it would destroy the state a hit restores from, and the old result was
/// churn: the entry vanished with no policy eviction.
///
/// `active` carries the full KV windows of lanes already admitted to this wave.
/// An entry owns only its stored prefix pages, so a fresh lane placed just above
/// them would otherwise land in the suffix a concurrent restore is about to
/// write. Admission validates the whole window against those live lanes before
/// staging; placement must reserve the same window, not just the entry's stored
/// pages.
pub(crate) fn free_page_base_avoiding(
    cached: &std::collections::VecDeque<CachedPrefix>,
    active: &[(i64, usize)],
    mut base: i64,
    pages: usize,
    ceiling: Option<u64>,
) -> Option<i64> {
    base = base.max(0);
    if ceiling.is_some_and(|end| base.saturating_add(pages as i64) > end as i64) {
        return None;
    }
    if pages == 0 {
        return Some(base);
    }
    if let Some(res) = FREE_BASE_SCRATCH.with(|cell| {
        cell.try_borrow_mut().ok().map(|mut scratch| {
            let scratch_ref = &mut *scratch;
            let out = free_page_base_avoiding_with_buf(
                cached,
                active,
                base,
                pages,
                ceiling,
                &mut scratch_ref.intervals,
                &mut scratch_ref.snap_intervals,
            );
            let used = scratch_ref
                .intervals
                .len()
                .max(scratch_ref.snap_intervals.len());
            scratch_ref.maybe_shrink(used);
            out
        })
    }) {
        return res;
    }
    let mut intervals: Vec<(u64, u64)> =
        Vec::with_capacity(cached.len().saturating_add(active.len()));
    let mut snap_intervals: Vec<(u64, u64)> = Vec::with_capacity(cached.len());
    free_page_base_avoiding_with_buf(
        cached,
        active,
        base,
        pages,
        ceiling,
        &mut intervals,
        &mut snap_intervals,
    )
}

/// Placement with no already-admitted lanes. The production paths pass their
/// sibling windows to `free_page_base_avoiding`; the unit tests use this
/// zero-lane form to pin the cache/alias rules in isolation.
#[cfg(test)]
pub(crate) fn free_page_base(
    cached: &std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    ceiling: Option<u64>,
) -> Option<i64> {
    free_page_base_avoiding(cached, &[], base, pages, ceiling)
}

/// Revalidate a fresh write against pinned sources before dropping unpinned
/// advertisements. Admission and staging both use this guard. Returns how many
/// unpinned entries its KV range actually overwrote.
pub(crate) fn evict_fresh_pages_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    if pages == 0 || cached.is_empty() {
        return Ok(0);
    }
    let (any_conflict, any_blocked) = any_matching_in_live_subtree(cached, |entry| {
        entry_conflicts_with_write(entry, base, pages)
    });
    if any_blocked {
        anyhow::bail!("write overlaps a pinned restore source or its snapshot");
    }
    if !any_conflict {
        return Ok(0);
    }
    // Every conflicting entry is guaranteed outside all live subtrees (and not
    // `in_use`), so a single `take_matching` removes them without recomputing
    // `slots_with_live_subtree`.
    let dropped = take_matching(cached, |entry| {
        !entry.in_use && entry_conflicts_with_write(entry, base, pages)
    });
    let removed = dropped.len();
    released.extend(dropped);
    Ok(removed)
}

pub(crate) fn evict_restore_suffix_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    source_slot: i64,
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    evict_write(cached, base, pages, source_slot, false, released)
}

pub(crate) fn evict_snapshot_write_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    evict_write(cached, base, pages, 0, true, released)
}

fn evict_fresh_lane_pages_with_buf(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    lives: &[Live],
    released: &mut Vec<CachedPrefix>,
    fresh_ranges: &mut Vec<(i64, i64)>,
) -> Result<usize> {
    fresh_ranges.clear();
    let mut all_nonneg_checked = true;
    let mut is_sorted = true;
    let mut prev_lo = i64::MIN;
    for lane in lives {
        if lane.resume.prefix_len != 0 || lane.pages.is_empty() {
            continue;
        }
        let base = lane.resume.page_base;
        let pages = lane.pages.len();
        if base >= 0 {
            if let Some(hi) = i64::try_from(pages).ok().and_then(|p| base.checked_add(p)) {
                if base < prev_lo {
                    is_sorted = false;
                }
                prev_lo = base;
                fresh_ranges.push((base, hi));
                continue;
            }
        }
        all_nonneg_checked = false;
        break;
    }
    if all_nonneg_checked {
        if fresh_ranges.is_empty() {
            return Ok(0);
        }
        if fresh_ranges.len() >= 2 {
            if !is_sorted {
                fresh_ranges.sort_unstable_by_key(|&(lo, _)| lo);
            }
            let mut merged_len = 0usize;
            for i in 0..fresh_ranges.len() {
                let (lo, hi) = fresh_ranges[i];
                if merged_len > 0 && lo <= fresh_ranges[merged_len - 1].1 {
                    if hi > fresh_ranges[merged_len - 1].1 {
                        fresh_ranges[merged_len - 1].1 = hi;
                    }
                } else {
                    fresh_ranges[merged_len] = (lo, hi);
                    merged_len += 1;
                }
            }
            fresh_ranges.truncate(merged_len);
            let mut single_conflict_idx: Option<usize> = None;
            let mut conflict_count = 0usize;
            let mut overflowed = false;
            let (s0, s1) = cached.as_slices();
            for (idx, entry) in s0.iter().chain(s1.iter()).enumerate() {
                match entry_conflicts_with_sorted_intervals(entry, fresh_ranges) {
                    Some(true) => {
                        conflict_count += 1;
                        if conflict_count == 1 {
                            single_conflict_idx = Some(idx);
                        } else {
                            break;
                        }
                    }
                    Some(false) => {}
                    None => {
                        overflowed = true;
                        break;
                    }
                }
            }
            if !overflowed {
                if conflict_count == 0 {
                    return Ok(0);
                }
                if conflict_count == 1 {
                    let target_idx = single_conflict_idx.expect("conflict_count == 1");
                    for lane in lives
                        .iter()
                        .filter(|lane| lane.resume.prefix_len == 0 && !lane.pages.is_empty())
                    {
                        if entry_conflicts_with_write(
                            &cached[target_idx],
                            lane.resume.page_base,
                            lane.pages.len(),
                        ) {
                            return evict_fresh_pages_releasing(
                                cached,
                                lane.resume.page_base,
                                lane.pages.len(),
                                released,
                            );
                        }
                    }
                    return Ok(0);
                }
            }
        }
    }
    let mut invalidated = 0usize;
    for lane in lives.iter().filter(|lane| lane.resume.prefix_len == 0) {
        invalidated +=
            evict_fresh_pages_releasing(cached, lane.resume.page_base, lane.pages.len(), released)?;
    }
    Ok(invalidated)
}

/// Initial-wave admission can interleave a single-path request that publishes
/// after the text lanes were admitted. Recheck every fresh range immediately
/// before any batch prefill so that publication cannot survive its overwrite.
pub(crate) fn evict_fresh_lane_pages_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    lives: &[Live],
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    if cached.is_empty() {
        return Ok(0);
    }
    if let Some(res) = FRESH_RANGES_SCRATCH
        .try_with(|cell| {
            let Ok(mut fresh_ranges) = cell.try_borrow_mut() else {
                return None;
            };
            let out = evict_fresh_lane_pages_with_buf(cached, lives, released, &mut fresh_ranges);
            fresh_ranges.clear();
            if fresh_ranges.capacity() > 1_024 {
                fresh_ranges.shrink_to(256);
            }
            Some(out)
        })
        .ok()
        .flatten()
    {
        return res;
    }
    let mut fresh_ranges = Vec::new();
    evict_fresh_lane_pages_with_buf(cached, lives, released, &mut fresh_ranges)
}

/// Admit one actual KV range before any staging or eviction. Existing `Live`
/// values supply the active ranges; once admitted, the new `Live` is its lease.
pub(crate) fn lease_pages_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    active: impl IntoIterator<Item = (i64, usize)>,
    base: i64,
    pages: usize,
    fresh: bool,
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    for (other_base, other_pages) in active {
        if page_ranges_overlap(base, pages, other_base, other_pages) {
            anyhow::bail!(
                "KV page range {base}..{} overlaps a live lane at {other_base}",
                base.saturating_add(pages as i64)
            );
        }
    }
    if fresh {
        evict_fresh_pages_releasing(cached, base, pages, released)
    } else {
        Ok(0)
    }
}

/// First free physical lane slot. Completed lanes leave holes; the next request
/// must take one without renumbering the survivors.
#[cfg(test)]
pub(crate) fn free_lane_slot(used: &[bool]) -> Option<usize> {
    used.iter().position(|used| !*used)
}

/// Internal bitset kernel shared by [`free_slot_for_lanes`] and large-width
/// unit tests without allocating OS sockets for every simulated lane.
fn free_slot_in_slots(slots: impl IntoIterator<Item = i64>, max_batch: usize) -> Option<usize> {
    if max_batch == 0 {
        return None;
    }
    const INLINE_WORDS: usize = 8; // Covers up to 512 physical lanes/rank on the stack.
    let words_len = max_batch.div_ceil(64);
    let mut inline = [0u64; INLINE_WORDS];
    let mut heap: Vec<u64> = Vec::new();
    let words: &mut [u64] = if words_len <= INLINE_WORDS {
        &mut inline[..words_len]
    } else {
        heap.resize(words_len, 0);
        &mut heap
    };
    for raw_slot in slots {
        if let Ok(slot) = usize::try_from(raw_slot) {
            if slot < max_batch {
                words[slot >> 6] |= 1u64 << (slot & 63);
            }
        }
    }
    for (word_idx, &word) in words.iter().enumerate() {
        if word != u64::MAX {
            let slot = (word_idx << 6) + (!word).trailing_zeros() as usize;
            return (slot < max_batch).then_some(slot);
        }
    }
    None
}

/// The physical slot `handle_batch`'s continuous-admission boundary gives the
/// next job. The lanes are the real live wave (sidecars included), so a hole
/// left by a finished MTP lane is visible without constructing a `Serving`.
///
/// Uses an inline 512-bit stack bitset (spilling to `Vec<u64>` only when
/// `max_batch > 512`) so slot selection runs in `O(lanes.len() + max_batch / 64)`
/// with zero heap allocation instead of `O(max_batch * lanes.len())`.
pub(crate) fn free_slot_for_lanes(lanes: &[Live], max_batch: usize) -> Option<usize> {
    free_slot_in_slots(lanes.iter().map(|lane| lane.slot), max_batch)
}

/// Whether two `[base, base + pages)` KV leases touch. Adjacent ranges are
/// disjoint; an overlap means a fresh write invalidates the cached entry.
pub(crate) fn page_ranges_overlap(
    a_base: i64,
    a_pages: usize,
    b_base: i64,
    b_pages: usize,
) -> bool {
    if a_pages == 0 || b_pages == 0 {
        return false;
    }
    let a_lo = a_base.max(0) as u64;
    let a_hi = a_lo.saturating_add(a_pages as u64);
    let b_lo = b_base.max(0) as u64;
    let b_hi = b_lo.saturating_add(b_pages as u64);
    a_lo < b_hi && b_lo < a_hi
}

/// The row bound a plan's `page_tables` buffer puts on an addressable sequence,
/// or 0 when the plan has no such buffer.
///
/// [`crate::session::page_table_reach`] answers `1` for an absent buffer: that is
/// a real row width, not a "no bound" sentinel, and the absence is signalled
/// separately by whether the buffer exists. A contract/static-slice boot without
/// the buffer keeps the declared window (docs/368 §1.1); only a boot that
/// declares the buffer is bounded by its row, exactly as `kv_pool_boot` refuses
/// before using the width.
pub(crate) fn page_table_row_bound(plan: &ember_core::LoadPlan) -> u64 {
    if plan.buffers.iter().any(|b| b.name == "page_tables") {
        crate::session::page_table_reach(plan)
    } else {
        0
    }
}

/// The largest sequence this boot can address: the declared context, bounded by
/// the page ids one `page_tables` row can name (`reach * page_tokens`). Zero
/// means neither is declared and no bound applies.
pub(crate) fn effective_context(declared: u64, reach: u64, page_tokens: u64) -> u64 {
    let row_limit = if reach > 0 {
        reach.saturating_mul(page_tokens.max(1))
    } else {
        0
    };
    match (declared, row_limit) {
        (0, 0) => 0,
        (0, limit) => limit,
        (declared, 0) => declared,
        (declared, limit) => declared.min(limit),
    }
}

/// The pre-launch context decision for one request or batch lane: the declared
/// window first, then the pages this boot mapped. `None` admits. Both causes are
/// 400 `context_limit`; declared is checked first because it is the model
/// contract even when the cache has room.
pub(crate) fn context_refusal(
    prompt_len: usize,
    budget: i64,
    declared: u64,
    page_tokens: u32,
    backed: Option<u64>,
    page_base: i64,
) -> Option<anyhow::Error> {
    if let Err(e) = crate::contract_stage::check_declared_context(prompt_len, budget, declared) {
        return Some(e);
    }
    crate::contract_stage::check_page_window(
        page_tokens,
        prompt_len,
        budget.max(1) as u32,
        page_base,
        backed,
    )
    .err()
}

/// The outcome of asking for a page window sized by the request, not by a
/// static lane slice.
pub(crate) enum PagePlacement {
    /// The window fits at this base and overlaps no live lane or cached prefix.
    Fit(i64),
    /// The pool could hold the request, but the live lanes/prefixes leave no
    /// contiguous window right now. The dispatcher parks the row and retries
    /// after a lane releases its pages.
    Wait,
    /// The request needs more pages than this boot mapped; that can never fit,
    /// so it is the typed `context_limit` refusal with the real page math.
    TooLarge(anyhow::Error),
}

/// Place one request's prompt+answer window in the whole KV pool.
///
/// The old batch seam split `backed / max_batch` pages per lane and refused a
/// larger request even when the lane was the only one live. This places the
/// actual window: `free_page_base_avoiding` scans upward from page 0, skips
/// every live lane and every cached prefix, and is bounded by the backing. A
/// request larger than the whole backing is still refused with
/// [`crate::contract_stage::ContextLimit`].
pub(crate) fn place_page_window(
    page_tokens: u32,
    prompt_len: usize,
    budget: u32,
    backed: Option<u64>,
    cached: &std::collections::VecDeque<CachedPrefix>,
    active: &[(i64, usize)],
) -> PagePlacement {
    let pages = page_count_for(page_tokens.max(1) as usize, prompt_len, budget);
    let Some(backed) = backed else {
        return PagePlacement::Fit(0);
    };
    if pages as u64 > backed {
        let err = crate::contract_stage::check_page_window(
            page_tokens,
            prompt_len,
            budget,
            0,
            Some(backed),
        )
        .expect_err("a window past the backing must be refused");
        return PagePlacement::TooLarge(err);
    }
    match free_page_base_avoiding(cached, active, 0, pages, Some(backed)) {
        Some(base) => PagePlacement::Fit(base),
        // With no live lane there is nothing to wait for. Base 0 lets
        // `lease_admission` evict an unpinned cached prefix (and refuse a
        // pinned one with `page_lease_busy`); waiting would hold the row
        // forever behind cache entries a later write is allowed to drop.
        None if active.is_empty() => PagePlacement::Fit(0),
        None => PagePlacement::Wait,
    }
}

#[cfg(test)]
#[path = "pages_tests.rs"]
mod resident_pages_tests;
