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
    /// never writes KV on top of retained bytes, even if its window arithmetic
    /// later skips a page. The list is consumed only after every memset and
    /// fence succeeded, so a failed clear stays dirty for the next lease.
    pub(crate) fn clear_lease_pages(&mut self, lease: &mut ember_core::PageLease) {
        if self.hygiene != KvHygiene::Strict || self.kv_planes.is_empty() {
            return;
        }
        let ids: Vec<i32> = lease.clear_list().iter().map(|page| *page as i32).collect();
        if ids.is_empty() {
            return;
        }
        let cleared = match strict_clear_ids_with(&self.s.cuda, self.stream, &self.kv_planes, &ids)
        {
            Ok(cleared) => cleared,
            Err(error) => {
                serve_err!("[  warn  ] Hygiene.  could not clear a reused page lease: {error:#}");
                return;
            }
        };
        lease.mark_cleared();
        self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
    }

    /// Clear the pages a finished lane owned before its lease is returned.
    ///
    /// The request boundary is a release path of its own: a pooled lane's lease
    /// is the suffix the request owned (the store split the prefix off), and a
    /// static lane's owned ids are `pages[ceil(prefix/page)..]`. Clearing here
    /// keeps a completed request's bytes out of the pool/window even if the next
    /// owner never grants a lease for them.
    pub(crate) fn release_lane_pages(&mut self, lane: &mut Live) {
        // A stop that abandoned a launch may not touch the serving stream: the
        // clear fences it (`KvClearDevice::fence_stream` is
        // `cuStreamSynchronize`) and the abandoned launch may still be queued
        // there, so the pages are left to the frozen pool.
        if self.abandoned_launch {
            return;
        }
        if self.hygiene != KvHygiene::Strict || self.kv_planes.is_empty() {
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

    /// Clear every page a pooled lease names, then drop it and consume the
    /// pool's dirty mark. A failed clear is logged; the drop still returns the
    /// pages and the next grant retries them.
    pub(crate) fn release_leased_pages(&mut self, lease: ember_core::PageLease) {
        // Same stop disposition as `release_lane_pages`: no stream fence on a
        // stream an abandoned launch may still own.
        if self.abandoned_launch {
            return;
        }
        // A boot with no mapped KV plane has no byte to clear; the lease still
        // drops and returns its pages. A CPU replay (or a package with no
        // declared cache) takes this arm without a device session.
        if self.kv_planes.is_empty() {
            drop(lease);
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
        abandon_wave(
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
        );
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
    pub(crate) fn clear_released_entries(&mut self, entries: Vec<CachedPrefix>) {
        let replies = entries.iter().filter(|entry| entry.is_reply()).count();
        if replies > 0 {
            self.prefix_hook.reply_released(replies as u64);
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

    fn clear_released_entries_sequential(&mut self, entries: Vec<CachedPrefix>) {
        let replies = entries.iter().filter(|entry| entry.is_reply()).count();
        if replies > 0 {
            self.prefix_hook.reply_released(replies as u64);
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
        // `self.cached ∪ entries[k+1..]`, matching sequential eviction exactly.
        let mut per_entry: Vec<(Vec<i32>, Vec<i32>)> =
            vec![(Vec::new(), Vec::new()); entries.len()];
        let mut batch_eligible = device.supports_async_clear();
        for (idx, entry) in entries.iter().enumerate().rev() {
            let (prefix, alias) = released_entry_pages_with(entry, &resident);
            if batch_eligible && (prefix.iter().any(|&id| id < 0) || alias.iter().any(|&id| id < 0))
            {
                batch_eligible = false;
            }
            per_entry[idx] = (prefix, alias);
            resident.insert_entry(entry);
        }

        if batch_eligible {
            let clear_started = self.cache_events.enabled().then(std::time::Instant::now);
            let total_ids: usize = per_entry.iter().map(|(p, a)| p.len() + a.len()).sum();
            let mut all_ids: Vec<i32> = Vec::with_capacity(total_ids);
            let mut planned: Vec<(u64, u64, Vec<u64>)> = Vec::with_capacity(entries.len());
            for (prefix, alias) in &per_entry {
                all_ids.extend_from_slice(prefix);
                all_ids.extend_from_slice(alias);
                let pool_pages: Vec<u64> = prefix
                    .iter()
                    .chain(alias.iter())
                    .map(|page| u64::from(*page as u32))
                    .collect();
                planned.push((prefix.len() as u64, alias.len() as u64, pool_pages));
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
                for (entry, (cleared, cleared_alias, pool_pages)) in
                    entries.into_iter().zip(planned)
                {
                    self.pages_cleared_on_reuse =
                        self.pages_cleared_on_reuse.saturating_add(cleared);
                    self.alias_pages_cleared =
                        self.alias_pages_cleared.saturating_add(cleared_alias);
                    self.note_evicted_entry(&entry, "cleared", duration_us);
                    drop(entry);
                    if let Some(pool) = self.kv_pool.as_ref() {
                        pool.note_cleared(&pool_pages);
                    }
                }
                return;
            }
        }

        for (entry, (prefix, alias)) in entries.into_iter().zip(per_entry) {
            let clear_started = self.cache_events.enabled().then(std::time::Instant::now);
            let (cleared, cleared_alias, pool_pages, failed) = match clear_entry_page_sets_with(
                device,
                self.stream,
                &self.kv_planes,
                &prefix,
                &alias,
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
                let mut planned: Vec<(u64, u64, Vec<u64>)> = Vec::with_capacity(entries.len());
                let mut batch_eligible = true;
                for entry in &entries {
                    let (prefix, alias) = released_entry_pages_with(entry, resident);
                    if prefix.iter().any(|&id| id < 0) || alias.iter().any(|&id| id < 0) {
                        batch_eligible = false;
                        break;
                    }
                    all_ids.extend_from_slice(&prefix);
                    all_ids.extend_from_slice(&alias);
                    let pool_pages: Vec<u64> = prefix
                        .iter()
                        .chain(alias.iter())
                        .map(|page| u64::from(*page as u32))
                        .collect();
                    planned.push((prefix.len() as u64, alias.len() as u64, pool_pages));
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
                        for (entry, (cleared, cleared_alias, pool_pages)) in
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
                                pool.note_cleared(&pool_pages);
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
    let restored = (lane.resume.prefix_len / page_tokens.max(1)).min(lane.pages.len());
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
    spans.sort_unstable_by_key(|&(start, _)| start);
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
    pub(crate) fn build(cached: &std::collections::VecDeque<CachedPrefix>) -> Self {
        const MAX_BITMAP_WORDS: usize = 1 << 20; // 64 Mi pages, 8 MiB of bits
        let mut ranges = Vec::new();
        let mut high: Option<u32> = None;
        for entry in cached {
            if entry.pages.is_empty() {
                if entry.stored_pages != 0 {
                    let lo = entry.page_base.max(0) as u64;
                    let hi = lo.saturating_add(entry.stored_pages as u64);
                    if lo < hi {
                        ranges.push((lo, hi));
                    }
                }
                continue;
            }
            for page in &entry.pages {
                if let Ok(page) = u32::try_from(*page) {
                    high = Some(high.map_or(page, |seen| seen.max(page)));
                } else {
                    ranges.push((0, 1));
                }
            }
        }
        coalesce_u64(&mut ranges);
        let Some(high_page) = high else {
            return Self {
                ranges,
                bits: Vec::new(),
                sparse: None,
            };
        };
        let words = high_page as usize / 64 + 1;
        if words > MAX_BITMAP_WORDS {
            let sparse: std::collections::HashSet<u32> = cached
                .iter()
                .flat_map(|entry| entry.pages.iter())
                .filter_map(|page| u32::try_from(*page).ok())
                .collect();
            return Self {
                ranges,
                bits: Vec::new(),
                sparse: Some(sparse),
            };
        }
        let mut bits = vec![0u64; words];
        for entry in cached {
            for page in &entry.pages {
                let Ok(page) = u32::try_from(*page) else {
                    continue;
                };
                bits[page as usize / 64] |= 1u64 << (page % 64);
            }
        }
        Self {
            ranges,
            bits,
            sparse: None,
        }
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
        let mut ranges: Vec<(i64, i64)> = Vec::new();
        let mut aliases: Vec<(u32, u32)> = Vec::new();
        let mut high: Option<u32> = None;
        for entry in cached {
            if entry.snapshot_pages.start < entry.snapshot_pages.end {
                aliases.push((entry.snapshot_pages.start, entry.snapshot_pages.end));
            }
            if entry.pages.is_empty() {
                if entry.stored_pages != 0 {
                    let start = entry.page_base;
                    let end = start.saturating_add(entry.stored_pages as i64);
                    if start < end {
                        ranges.push((start, end));
                    }
                }
                continue;
            }
            for &page in &entry.pages {
                if let Ok(page) = u32::try_from(page) {
                    high = Some(high.map_or(page, |seen| seen.max(page)));
                } else {
                    let start = i64::from(page);
                    ranges.push((start, start.saturating_add(1)));
                }
            }
        }
        let mut hint_high = high;
        for entry in extra_hint {
            for &page in &entry.pages {
                if let Ok(page) = u32::try_from(page) {
                    hint_high = Some(hint_high.map_or(page, |seen| seen.max(page)));
                }
            }
            if entry.snapshot_pages.start < entry.snapshot_pages.end
                && entry.snapshot_pages.end <= i32::MAX as u32
            {
                let last = entry.snapshot_pages.end - 1;
                hint_high = Some(hint_high.map_or(last, |seen| seen.max(last)));
            }
        }
        Self::coalesce_i64(&mut ranges);
        Self::coalesce_u32(&mut aliases);
        let words = hint_high.map_or(0, |h| h as usize / 64 + 1);
        if words > Self::MAX_BITMAP_WORDS {
            let sparse: std::collections::HashSet<u32> = cached
                .iter()
                .flat_map(|entry| entry.pages.iter())
                .filter_map(|page| u32::try_from(*page).ok())
                .collect();
            return Self {
                ranges,
                aliases,
                bits: Vec::new(),
                sparse: Some(sparse),
            };
        }
        let mut bits = vec![0u64; words];
        for entry in cached {
            for &page in &entry.pages {
                let Ok(page) = u32::try_from(page) else {
                    continue;
                };
                bits[page as usize / 64] |= 1u64 << (page % 64);
            }
        }
        Self {
            ranges,
            aliases,
            bits,
            sparse: None,
        }
    }

    #[inline]
    fn insert_u32(&mut self, u: u32) {
        if let Some(sparse) = self.sparse.as_mut() {
            sparse.insert(u);
            return;
        }
        let word = u as usize / 64;
        if word < Self::MAX_BITMAP_WORDS {
            if word >= self.bits.len() {
                self.bits.resize(word + 1, 0);
            }
            self.bits[word] |= 1u64 << (u % 64);
        } else {
            let mut sparse = std::collections::HashSet::new();
            for (wi, &w) in self.bits.iter().enumerate() {
                let mut bits = w;
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    sparse.insert((wi * 64 + tz) as u32);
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
            let len = entry.snapshot_pages.end - entry.snapshot_pages.start;
            if len <= 64 && entry.snapshot_pages.end <= i32::MAX as u32 {
                for page in entry.snapshot_pages.clone() {
                    self.insert_u32(page);
                }
            } else {
                self.aliases
                    .push((entry.snapshot_pages.start, entry.snapshot_pages.end));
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
        for &page in &entry.pages {
            if let Ok(u) = u32::try_from(page) {
                self.insert_u32(u);
            } else {
                let start = i64::from(page);
                self.ranges.push((start, start.saturating_add(1)));
                need_ranges_coalesce = true;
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
        spans.sort_unstable_by_key(|&(start, _)| start);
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
        spans.sort_unstable_by_key(|&(start, _)| start);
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
        let span = slot_hi - slot_lo + 1;
        const DENSE_OCCUPIED_LIMIT: i64 = 65_536;
        enum Occupied {
            Dense(Vec<bool>),
            Sparse(std::collections::HashSet<i64>),
        }
        impl Occupied {
            #[inline]
            fn contains(&self, slot: i64, slot_lo: i64) -> bool {
                match self {
                    Self::Dense(bits) => bits[(slot - slot_lo) as usize],
                    Self::Sparse(set) => set.contains(&slot),
                }
            }
            #[inline]
            fn remove(&mut self, slot: i64, slot_lo: i64, slot_hi: i64) {
                match self {
                    Self::Dense(bits) => {
                        if slot >= slot_lo && slot <= slot_hi {
                            bits[(slot - slot_lo) as usize] = false;
                        }
                    }
                    Self::Sparse(set) => {
                        set.remove(&slot);
                    }
                }
            }
        }
        let mut occupied = if span <= DENSE_OCCUPIED_LIMIT {
            let mut bits = vec![false; span as usize];
            for entry in cached.iter() {
                if entry.slot >= slot_lo && entry.slot <= slot_hi {
                    bits[(entry.slot - slot_lo) as usize] = true;
                }
            }
            Occupied::Dense(bits)
        } else {
            Occupied::Sparse(
                cached
                    .iter()
                    .map(|entry| entry.slot)
                    .filter(|slot| (slot_lo..=slot_hi).contains(slot))
                    .collect(),
            )
        };
        let mut merged = false;
        loop {
            let mut slot = (*next_slot).clamp(slot_lo, slot_hi);
            for _ in 0..span {
                if !reserved.contains(&slot) && !occupied.contains(slot, slot_lo) && usable(slot) {
                    *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                    reserved.insert(slot);
                    return Some(slot);
                }
                slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
            }
            // A reply leaf (`--reply-continue`) goes before any exact turn
            // boundary, the merge included: a reply row never costs an exact
            // checkpoint its row.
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
            // A full ring must not take a session's longest prefix while an
            // older turn boundary can be merged into its child. The merge
            // releases one row and keeps every leaf, so a returning session
            // still restores its latest checkpoint. One merge is tried per
            // allocation; when the released row cannot serve this request the
            // leaf fallback below still applies.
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
                    occupied.remove(entry.slot, slot_lo, slot_hi);
                }
            }
            merged = true;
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

/// The least-recently used reply leaf held outside `[slot_lo, slot_hi]` (a
/// `--snapshot-overflow` virtual row) that is its parent's only child, where
/// the parent is a ring row [`leaf_row_victim`] would take once the leaf
/// left: the leaf's deque index and the parent's row.
fn outside_reply_pair(
    cached: &std::collections::VecDeque<CachedPrefix>,
    slot_lo: i64,
    slot_hi: i64,
    reserved: &std::collections::BTreeSet<i64>,
    usable: &mut impl FnMut(i64) -> bool,
) -> Option<(usize, i64)> {
    if !cached.iter().any(|entry| {
        entry.is_reply() && !entry.in_use && !(slot_lo..=slot_hi).contains(&entry.slot)
    }) {
        return None;
    }
    let mut child_counts: std::collections::HashMap<i64, usize> =
        std::collections::HashMap::with_capacity(cached.len());
    let mut idle_ring_slots: std::collections::HashSet<i64> = std::collections::HashSet::new();
    for entry in cached {
        if let Some(parent) = entry.parent_slot() {
            *child_counts.entry(parent).or_default() += 1;
        }
        if !entry.in_use && (slot_lo..=slot_hi).contains(&entry.slot) {
            idle_ring_slots.insert(entry.slot);
        }
    }
    let mut best: Option<(u64, u64, usize, i64)> = None;
    for (index, entry) in cached.iter().enumerate() {
        if !entry.is_reply()
            || entry.in_use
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
    if reply_only
        && !cached.iter().any(|entry| {
            entry.is_reply() && !entry.in_use && (slot_lo..=slot_hi).contains(&entry.slot)
        })
    {
        return None;
    }
    let children = crate::serve::cache::slots_with_children(cached);
    let mut best: Option<((bool, u64, u64, i64), usize)> = None;
    for (index, entry) in cached.iter().enumerate() {
        if (reply_only && !entry.is_reply())
            || entry.in_use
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
        if !reserved.contains(&entry.slot) && !children.contains(&entry.slot) && usable(entry.slot)
        {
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
    for &(base, pages, _) in windows {
        for &(_, _, snapshot) in windows {
            if let Some(alias) = snapshot_alias_at(row_lo, aliases, snapshot) {
                if range_overlaps_alias(base, pages, &alias) {
                    anyhow::bail!("live KV pages overlap snapshot row {snapshot}");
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
    let used = |row: i64| {
        lives
            .iter()
            .enumerate()
            .any(|(at, lane)| at != index && lane.resume.snapshot_slot == row)
    };
    if !used(preferred) {
        return preferred;
    }
    for lane in 0..batch_cap.max(1) {
        let candidate = scratch_snapshot_row(batch_cap, lane);
        if !used(candidate) {
            return candidate;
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
    batch_cap: usize,
    reserved_snapshots: &mut std::collections::BTreeSet<i64>,
) {
    for index in conflicts {
        let old = lives[index].resume.snapshot_slot;
        reserved_snapshots.remove(&old);
        let scratch = scratch_snapshot_row_for_lane(lives, index, batch_cap);
        lives[index].resume.snapshot_slot = scratch;
    }
}

pub(crate) fn live_windows_for(page_tokens: usize, lives: &[Live]) -> Vec<(i64, usize, i64)> {
    lives
        .iter()
        .map(|lane| {
            let pages = if lane.pages.is_empty() {
                page_count_for(page_tokens, lane.ids.len(), lane.budget)
            } else {
                lane.pages.len()
            };
            (lane.resume.page_base, pages, lane.resume.snapshot_slot)
        })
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

    pub(crate) fn live_windows(&self, lives: &[Live]) -> Vec<(i64, usize, i64)> {
        live_windows_for(self.page_tokens, lives)
    }

    pub(crate) fn alloc_with_windows(
        &mut self,
        windows: Vec<(i64, usize, i64)>,
        page_base: i64,
        total: usize,
    ) -> Option<i64> {
        let row_lo = self.snapshot_row_lo;
        let aliases = self.snapshot_pages;
        // Coalesce all live KV page spans (existing lanes + candidate) once so
        // slot-independent wave alias checks run once in O(W log W) rather than
        // O(W^2) per candidate snapshot row.
        let live_spans = coalesce_page_windows(
            windows
                .iter()
                .map(|&(base, pages, _)| (base, pages))
                .chain(std::iter::once((page_base, total))),
        );
        for &(_, _, existing_snapshot) in &windows {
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
        allocate_snapshot_slot_where_releasing(
            self.slot_lo,
            self.slot_hi,
            self.next_slot,
            self.cached,
            self.reserved_snapshots,
            |slot| {
                let Some(alias) = snapshot_alias_at(row_lo, aliases, slot) else {
                    return true;
                };
                !occupied.overlaps_alias(&alias) && !spans_overlap_alias(&live_spans, &alias)
            },
            self.released,
            self.park_victims,
        )
    }

    /// Choose a row safe for the candidate and every admitted lane. Returns the
    /// row and how many cached entries ring pressure invalidated.
    pub(crate) fn alloc_for(
        &mut self,
        lives: &[Live],
        ids: &[u32],
        budget: u32,
        page_base: i64,
    ) -> (Option<i64>, usize) {
        let total = page_count_for(self.page_tokens, ids.len(), budget);
        let windows = self.live_windows(lives);
        let before = self.cached.len();
        let slot = self.alloc_with_windows(windows, page_base, total);
        (slot, before.saturating_sub(self.cached.len()))
    }

    /// Whether every ring row is reserved by a live lane or pinned by a
    /// restore. A row held by an unpinned cached entry is reclaimable, so it is
    /// not "full": if such a row cannot serve this request it is an alias
    /// conflict, and the request falls back to a scratch row rather than a 503.
    pub(crate) fn is_full(&self) -> bool {
        if !self.has_ring() {
            return false;
        }
        let in_use: std::collections::HashSet<i64> = self
            .cached
            .iter()
            .filter(|entry| entry.in_use)
            .map(|entry| entry.slot)
            .collect();
        let children = crate::serve::cache::slots_with_children(self.cached);
        (self.slot_lo..=self.slot_hi).all(|slot| {
            self.reserved_snapshots.contains(&slot)
                || in_use.contains(&slot)
                || children.contains(&slot)
        })
    }

    pub(crate) fn fresh_slot(
        &mut self,
        lives: &[Live],
        lane: usize,
        ids: &[u32],
        budget: u32,
        page_base: i64,
    ) -> (Option<i64>, usize) {
        let scratch = scratch_snapshot_row(self.max_batch, lane);
        if !self.has_ring() {
            return (Some(scratch), 0);
        }
        let (slot, invalidated) = self.alloc_for(lives, ids, budget, page_base);
        if slot.is_some() {
            (slot, invalidated)
        } else if self.is_full() {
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
    pub(crate) max_batch: usize,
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
    let pages = page_count_for(state.page_tokens, ids.len(), budget);
    let active = live_windows_for(state.page_tokens, lives);
    if resume.prefix_len == 0 {
        // A fresh lane's base must avoid both the cache's stored prefixes
        // and every already-admitted lane's full window. The latter is what
        // keeps a fresh lane out of the suffix a concurrent restore writes:
        // the cache entry above it owns only its stored pages, not the
        // restore's answer tail.
        let occupied: Vec<(i64, usize)> = active
            .iter()
            .map(|(base, pages, _)| (*base, *pages))
            .collect();
        resume.page_base =
            free_page_base_avoiding(state.cached, &occupied, resume.page_base, pages, ceiling)
                .unwrap_or(resume.page_base);
    }
    let conflicts = conflicting_live_snapshots(
        &active,
        resume.page_base,
        pages,
        state.snapshot_row_lo,
        state.snapshot_pages,
    );
    assign_replacement_scratch_rows(lives, conflicts, state.max_batch, state.reserved_snapshots);
    let mut invalidated = 0u64;
    invalidated += lease_pages_releasing(
        state.cached,
        active.iter().map(|(base, pages, _)| (*base, *pages)),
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
        let mut out: Vec<i32> = entry
            .pages
            .iter()
            .copied()
            .filter(|&id| !resident.contains(id))
            .collect();
        out.sort_unstable();
        out.dedup();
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

pub(crate) fn evict_write(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    restore_source: i64,
    snapshot_write: bool,
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    if pages == 0 {
        return Ok(0);
    }
    let conflicts = |entry: &CachedPrefix| {
        let kv = entry.owns_range(base, pages);
        let alias = range_overlaps_alias(base, pages, &entry.snapshot_pages);
        if snapshot_write {
            // The write is the row's own alias being overwritten; only stored
            // prefix pages inside it are corrupted.
            kv
        } else if entry.slot == restore_source {
            // The restore owns its source KV lease and may write only its suffix;
            // the source snapshot itself still needs protection.
            alias
        } else {
            kv || alias
        }
    };
    // A conflict selected for removal must not own pages a live child still
    // reads: a chain child's composed span names its ancestors, so the child is
    // pinned in that subtree even when the write does not touch its own tail.
    let blocked = slots_with_live_subtree(cached);
    if cached
        .iter()
        .any(|entry| conflicts(entry) && blocked.contains(&entry.slot))
    {
        anyhow::bail!("write overlaps a pinned restore source or its snapshot");
    }
    let dropped = take_matching(cached, |entry| !entry.in_use && conflicts(entry));
    let removed = dropped.len();
    released.extend(dropped);
    Ok(removed)
}

pub(crate) fn evict_pages_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    base: i64,
    pages: usize,
    released: &mut Vec<CachedPrefix>,
) -> usize {
    if pages == 0 {
        return 0;
    }
    // A conflicting ancestor stays when a live child still reads its pages;
    // the caller's pinned check refuses the write instead.
    let blocked = slots_with_live_subtree(cached);
    let dropped = take_matching(cached, |entry| {
        !entry.in_use
            && !blocked.contains(&entry.slot)
            && entry_conflicts_with_write(entry, base, pages)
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
    let mut cur = base as u64;
    let want = pages as u64;
    let mut intervals: Vec<(u64, u64)> =
        Vec::with_capacity(cached.len().saturating_mul(2).saturating_add(active.len()));
    for entry in cached {
        if entry.stored_pages != 0 {
            let lo = entry.page_base.max(0) as u64;
            let hi = lo.saturating_add(entry.stored_pages as u64);
            if hi > cur {
                intervals.push((lo, hi));
            }
        }
        if entry.snapshot_pages.start < entry.snapshot_pages.end {
            let lo = u64::from(entry.snapshot_pages.start);
            let hi = u64::from(entry.snapshot_pages.end);
            if hi > cur {
                intervals.push((lo, hi));
            }
        }
    }
    for &(other_base, other_pages) in active {
        if other_pages != 0 {
            let lo = other_base.max(0) as u64;
            let hi = lo.saturating_add(other_pages as u64);
            if hi > cur {
                intervals.push((lo, hi));
            }
        }
    }
    if intervals.is_empty() {
        return Some(base);
    }
    intervals.sort_unstable_by_key(|&(lo, _)| lo);
    for (lo, hi) in intervals {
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
    let blocked = slots_with_live_subtree(cached);
    if cached.iter().any(|entry| {
        entry_conflicts_with_write(entry, base, pages) && blocked.contains(&entry.slot)
    }) {
        anyhow::bail!("write overlaps a pinned restore source or its snapshot");
    }
    Ok(evict_pages_releasing(cached, base, pages, released))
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

/// Initial-wave admission can interleave a single-path request that publishes
/// after the text lanes were admitted. Recheck every fresh range immediately
/// before any batch prefill so that publication cannot survive its overwrite.
pub(crate) fn evict_fresh_lane_pages_releasing(
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    lives: &[Live],
    released: &mut Vec<CachedPrefix>,
) -> Result<usize> {
    let mut invalidated = 0usize;
    for lane in lives.iter().filter(|lane| lane.resume.prefix_len == 0) {
        invalidated +=
            evict_fresh_pages_releasing(cached, lane.resume.page_base, lane.pages.len(), released)?;
    }
    Ok(invalidated)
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
pub(crate) fn free_lane_slot(used: &[bool]) -> Option<usize> {
    used.iter().position(|used| !*used)
}

/// The physical slot `handle_batch`'s continuous-admission boundary gives the
/// next job. The lanes are the real live wave (sidecars included), so a hole
/// left by a finished MTP lane is visible without constructing a `Serving`.
pub(crate) fn free_slot_for_lanes(lanes: &[Live], max_batch: usize) -> Option<usize> {
    let used: Vec<bool> = (0..max_batch)
        .map(|slot| lanes.iter().any(|lane| lane.slot == slot as i64))
        .collect();
    free_lane_slot(&used)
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
/// the buffer keeps the declared window; only a boot that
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
mod resident_pages_tests {
    //! The alias check is the hot part of ring allocation; its bitmap/hash
    //! form must answer exactly what the old per-page range walk answered.

    use super::*;
    use crate::serve::tests::{cached_for, test_boot};

    fn fixture(high_page: Option<i32>) -> std::collections::VecDeque<CachedPrefix> {
        let boot = test_boot(0x11, 16);
        let mut cached = std::collections::VecDeque::new();
        for slot in 1..=12 {
            let tokens: Vec<u32> = (0..32).map(|at| (slot as u32) * 100 + at).collect();
            let mut entry = cached_for(&boot, &tokens, slot, 0, 8);
            if slot % 3 == 0 {
                // A legacy entry: a contiguous range, not an id list.
                entry.pages.clear();
                entry.page_base = slot * 50;
                entry.stored_pages = 4;
            } else {
                entry.pages = vec![slot as i32 * 3, slot as i32 * 3 + 1, slot as i32 * 3 + 1];
            }
            if slot == 12 {
                if let Some(page) = high_page {
                    entry.pages = vec![page];
                }
            }
            cached.push_back(entry);
        }
        cached
    }

    fn brute(
        cached: &std::collections::VecDeque<CachedPrefix>,
        alias: &std::ops::Range<u32>,
    ) -> bool {
        cached.iter().any(|entry| {
            if entry.pages.is_empty() {
                range_overlaps_alias(entry.page_base, entry.stored_pages, alias)
            } else {
                entry.pages.iter().any(|page| {
                    u32::try_from(*page).is_ok_and(|page| page >= alias.start && page < alias.end)
                })
            }
        })
    }

    fn aliases() -> Vec<std::ops::Range<u32>> {
        let mut aliases: Vec<_> = (0..40)
            .map(|at| (at as u32 * 7)..(at as u32 * 7 + 11))
            .collect();
        aliases.push(0..0);
        aliases.push(1_000..2_000);
        aliases.push(4_000_000..4_000_100);
        // The fixture's high page falls outside the bitmap and into the sparse
        // set; this alias must ask the sparse branch, not only the bitmap.
        aliases.push(70_000_000..70_000_010);
        aliases
    }

    #[test]
    fn the_resident_page_index_matches_a_page_by_page_walk() {
        for high in [None, Some(70_000_003)] {
            let cached = fixture(high);
            let pages = ResidentPages::build(&cached);
            for alias in aliases() {
                assert_eq!(
                    pages.overlaps_alias(&alias),
                    brute(&cached, &alias),
                    "alias {alias:?} disagreed (high={high:?})"
                );
            }
        }
    }

    fn naive_free_page_base(
        cached: &std::collections::VecDeque<CachedPrefix>,
        active: &[(i64, usize)],
        mut base: i64,
        pages: usize,
        ceiling: Option<u64>,
    ) -> Option<i64> {
        base = base.max(0);
        loop {
            if ceiling.is_some_and(|end| base.saturating_add(pages as i64) > end as i64) {
                return None;
            }
            let mut next: Option<i64> = None;
            for entry in cached {
                if page_ranges_overlap(base, pages, entry.page_base, entry.stored_pages) {
                    next = Some(
                        next.unwrap_or(i64::MIN)
                            .max(entry.page_base.saturating_add(entry.stored_pages as i64)),
                    );
                }
                if range_overlaps_alias(base, pages, &entry.snapshot_pages) {
                    next = Some(
                        next.unwrap_or(i64::MIN)
                            .max(entry.snapshot_pages.end as i64),
                    );
                }
            }
            for &(other_base, other_pages) in active {
                if page_ranges_overlap(base, pages, other_base, other_pages) {
                    next = Some(
                        next.unwrap_or(i64::MIN)
                            .max(other_base.saturating_add(other_pages as i64)),
                    );
                }
            }
            match next {
                Some(next) => base = next.max(base + 1),
                None => return Some(base),
            }
        }
    }

    #[test]
    fn free_page_base_avoiding_matches_naive_oracle_across_aliases_gaps_and_ceilings() {
        let boot = test_boot(0x33, 16);
        let mut cached = std::collections::VecDeque::new();
        let specs = [
            (-5i64, 9usize, 0u32..0u32),
            (0, 6, 10..15),
            (4, 8, 22..26),
            (18, 0, 25..31),
            (40, 12, 55..60),
            (52, 4, 0..0),
            (90, 10, 98..105),
        ];
        for (idx, &(pbase, stored, ref alias)) in specs.iter().enumerate() {
            let tokens = vec![(idx as u32) + 1; 32];
            let mut entry = cached_for(&boot, &tokens, (idx as i64) + 1, pbase, stored);
            entry.pages.clear();
            entry.page_base = pbase;
            entry.stored_pages = stored;
            entry.snapshot_pages = alias.clone();
            cached.push_back(entry);
        }
        let active = [(-2i64, 5usize), (31, 9), (60, 7), (105, 0)];
        for &base in &[-10i64, 0, 1, 5, 11, 14, 15, 21, 30, 39, 50, 88, 104, 120] {
            for &pages in &[0usize, 1, 3, 5, 10, 20, 45] {
                for &ceiling in &[None, Some(0u64), Some(15), Some(68), Some(110), Some(160)] {
                    let got = free_page_base_avoiding(&cached, &active, base, pages, ceiling);
                    let want = naive_free_page_base(&cached, &active, base, pages, ceiling);
                    assert_eq!(
                        got, want,
                        "mismatch for base={base} pages={pages} ceiling={ceiling:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn snapshot_ring_alloc_preserves_early_conflict_refusal_and_eviction_order() {
        let boot = test_boot(0x44, 16);
        let slot_lo = 10i64;
        let slot_hi = 17i64;
        let aliases: Vec<std::ops::Range<u32>> = (0..8u32)
            .map(|i| (100 + i * 20)..(100 + i * 20 + 10))
            .collect();
        let mut cached = std::collections::VecDeque::new();
        for i in 0..8i64 {
            let tokens = vec![(i as u32) + 1; 32];
            let mut e = cached_for(&boot, &tokens, slot_lo + i, i * 16, 4);
            e.pages.clear();
            e.page_base = i * 16;
            e.stored_pages = 4;
            e.in_use = i == 0;
            e.last_used = (8 - i) as u64;
            e.seq = i as u64;
            cached.push_back(e);
        }
        // Existing live lane 0's snapshot alias (100..110) overlaps candidate
        // window (104..112): must return None without mutating cached/reserved.
        let mut next_slot = slot_lo;
        let mut reserved = std::collections::BTreeSet::new();
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let mut ring = SnapshotRing {
            slot_lo,
            slot_hi,
            snapshot_row_lo: slot_lo,
            page_tokens: 16,
            max_batch: 4,
            snapshot_pages: &aliases,
            next_slot: &mut next_slot,
            cached: &mut cached,
            reserved_snapshots: &mut reserved,
            released: &mut released,
            park_victims: &mut victims,
        };
        let refused = ring.alloc_with_windows(vec![(0, 4, slot_lo)], 104, 8);
        assert_eq!(refused, None);
        assert_eq!(ring.cached.len(), 8);
        assert!(ring.reserved_snapshots.is_empty());
        assert!(ring.park_victims.is_empty());

        // Non-conflicting candidate on a full ring must pick the lowest
        // `(last_used, seq, slot)` safe leaf (slot 17 has last_used=1, alias
        // 240..250 disjoint from cached and live windows).
        let picked = ring.alloc_with_windows(vec![(500, 8, slot_lo + 1)], 600, 8);
        assert_eq!(picked, Some(17));
        assert_eq!(ring.park_victims.len(), 1);
        assert_eq!(ring.park_victims[0].slot, 17);
    }
}
