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
        if std::env::var("EMBER_TRACE_HYGIENE").is_ok() {
            serve_err!(
                "[hygiene] strict cleared {cleared} page(s) in the request window (total {})",
                self.pages_cleared_on_reuse
            );
        }
        Ok(())
    }

    /// Clear a contiguous `first..first + pages` span (`strict` only).
    pub(crate) fn strict_clear_span(&mut self, first: i64, pages: usize) -> Result<()> {
        if self.hygiene != KvHygiene::Strict || pages == 0 {
            return Ok(());
        }
        let cleared =
            strict_clear_span_with(&self.s.cuda, self.stream, &self.kv_planes, first, pages)?;
        self.pages_cleared_on_reuse = self.pages_cleared_on_reuse.saturating_add(cleared);
        if std::env::var("EMBER_TRACE_HYGIENE").is_ok() {
            serve_err!(
                "[hygiene] strict cleared {cleared} page(s) in the lane span (total {})",
                self.pages_cleared_on_reuse
            );
        }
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
        if std::env::var("EMBER_TRACE_HYGIENE").is_ok() {
            serve_err!(
                "[hygiene] strict cleared {cleared} reused page(s) at lease grant (total {})",
                self.pages_cleared_on_reuse
            );
        }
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
        for lane in lives.iter_mut() {
            self.release_lane_pages(lane);
            // `abandon_wave` already removed the reservation, so an alias no
            // surviving entry names is unowned now.
            self.strict_release_alias(lane.resume.snapshot_slot);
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
        // A frozen, stop-abandoned rank clears nothing: the device pass fences
        // the serving stream. The entries' leases stay owned by the frozen pool.
        if self.abandoned_launch {
            drop(entries);
            return;
        }
        if self.hygiene != KvHygiene::Strict || self.kv_planes.is_empty() {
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

    /// The device half of `clear_released_entries`.
    pub(crate) fn clear_released_entries_with<D: crate::session::KvClearDevice + ?Sized>(
        &mut self,
        device: &D,
        entries: Vec<CachedPrefix>,
    ) {
        for entry in entries {
            if self.hygiene == KvHygiene::Strict && !self.kv_planes.is_empty() {
                let (cleared, cleared_alias, pool_pages, failed) = match clear_released_entry_with(
                    device,
                    self.stream,
                    &self.kv_planes,
                    &entry,
                    &self.cached,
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
                if std::env::var("EMBER_TRACE_HYGIENE").is_ok() && cleared + cleared_alias > 0 {
                    serve_err!(
                        "[hygiene] strict cleared {} prefix + {} alias page(s) on release (total {})",
                        cleared,
                        cleared_alias,
                        self.pages_cleared_on_reuse
                    );
                }
                continue;
            }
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

pub(crate) fn restore_destination(
    entry: &CachedPrefix,
    prompt_len: usize,
    budget: u32,
    page_tokens: usize,
    backed_pages: Option<u64>,
) -> Option<RestoreWindow> {
    let page_tokens = page_tokens.max(1);
    let span = entry.key.span();
    if span == 0 || prompt_len <= span || !span.is_multiple_of(page_tokens) {
        return None;
    }
    let restored_pages = span / page_tokens;
    if restored_pages == 0 || restored_pages > entry.page_count {
        return None;
    }
    let total_pages = page_count_for(page_tokens, prompt_len, budget);
    if total_pages < restored_pages {
        return None;
    }
    // A pooled entry owns an exact id list, in token order. The window is
    // satisfied by those ids followed by a freshly leased suffix; there is no
    // base arithmetic and no requirement that the ids be consecutive. Every id
    // must still address memory this boot mapped.
    if !entry.pages.is_empty() {
        if entry.pages.len() != restored_pages {
            return None;
        }
        if entry.pages.iter().any(|page| {
            *page < 0 || backed_pages.is_some_and(|backed| u64::from(*page as u32) >= backed)
        }) {
            return None;
        }
        return Some(RestoreWindow {
            page_base: i64::from(entry.pages[0]),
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
    let restored = lane
        .resume
        .prefix_len
        .div_ceil(page_tokens.max(1))
        .min(lane.pages.len());
    &lane.pages[restored..]
}

/// The page ids resident entries own, in a form that answers "does this
/// snapshot-row alias cover any of them?" without rebuilding an entry/page
/// pair list or scanning every page per candidate row.
///
/// Pooled entries contribute their exact ids to a bitmap (the mapped page
/// space is dense and bounded); a bitmap that would be unreasonable for a
/// pathological fixture falls back to a hash set. Legacy entries contribute one
/// contiguous range each and keep their own range test, so a large legacy
/// prefix does not expand into page ids.
struct ResidentPages {
    ranges: Vec<(i64, usize)>,
    bits: Vec<u64>,
    sparse: Option<std::collections::HashSet<u32>>,
}

impl ResidentPages {
    fn build(cached: &std::collections::VecDeque<CachedPrefix>) -> Self {
        const MAX_BITMAP_WORDS: usize = 1 << 20; // 64 Mi pages, 8 MiB of bits
        let mut ranges = Vec::new();
        let mut high: Option<u32> = None;
        for entry in cached {
            if entry.pages.is_empty() {
                if entry.stored_pages != 0 {
                    ranges.push((entry.page_base, entry.stored_pages));
                }
                continue;
            }
            for page in &entry.pages {
                if let Ok(page) = u32::try_from(*page) {
                    high = Some(high.map_or(page, |seen| seen.max(page)));
                } else {
                    ranges.push((i64::from(*page), 1));
                }
            }
        }
        let words = high.map_or(0, |high| high as usize / 64 + 1);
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

    fn overlaps_alias(&self, alias: &std::ops::Range<u32>) -> bool {
        if alias.is_empty() {
            return false;
        }
        if self
            .ranges
            .iter()
            .any(|(base, pages)| range_overlaps_alias(*base, *pages, alias))
        {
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

pub(crate) fn allocate_snapshot_slot_where_releasing(
    slot_lo: i64,
    slot_hi: i64,
    next_slot: &mut i64,
    cached: &mut std::collections::VecDeque<CachedPrefix>,
    reserved: &mut std::collections::BTreeSet<i64>,
    usable: impl FnMut(i64) -> bool,
    released: &mut Vec<CachedPrefix>,
) -> Option<i64> {
    let mut usable = usable;
    if slot_hi >= slot_lo {
        let span = slot_hi - slot_lo + 1;
        let mut merged = false;
        loop {
            let mut slot = (*next_slot).clamp(slot_lo, slot_hi);
            for _ in 0..span {
                if usable(slot)
                    && !reserved.contains(&slot)
                    && !cached.iter().any(|entry| entry.slot == slot)
                {
                    *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
                    reserved.insert(slot);
                    return Some(slot);
                }
                slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
            }
            // A full ring must not take a session's longest prefix while an
            // older turn boundary can be merged into its child. The merge
            // releases one row and keeps every leaf, so a returning session
            // still restores its latest checkpoint. One merge is tried per
            // allocation; when the released row cannot serve this request the
            // leaf fallback below still applies.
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
            merged = true;
        }
    }
    // Reclaim only an unpinned, unreserved cached leaf row that is safe for
    // this request. A parent checkpoint's row is not reclaimable while its
    // descendants name its pages; retiring leaves first is what keeps every
    // surviving chain restorable.
    let protected: std::collections::HashSet<i64> = cached
        .iter()
        .filter_map(CachedPrefix::parent_slot)
        .collect();
    let children = crate::serve::cache::slots_with_children(cached);
    let at = cached
        .iter()
        .enumerate()
        .filter(|(_, entry)| {
            usable(entry.slot)
                && !entry.in_use
                && !protected.contains(&entry.slot)
                && !children.contains(&entry.slot)
                && entry.slot >= slot_lo
                && entry.slot <= slot_hi
                && !reserved.contains(&entry.slot)
        })
        .min_by_key(|(_, entry)| (entry.last_used, entry.seq, entry.slot))
        .map(|(index, _)| index)?;
    let entry = cached.remove(at)?;
    let slot = entry.slot;
    released.push(entry);
    *next_slot = if slot >= slot_hi { slot_lo } else { slot + 1 };
    reserved.insert(slot);
    Some(slot)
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
        mut windows: Vec<(i64, usize, i64)>,
        page_base: i64,
        total: usize,
    ) -> Option<i64> {
        windows.push((page_base, total, 0));
        let row_lo = self.snapshot_row_lo;
        let aliases = self.snapshot_pages;
        // Every live entry's stored prefix is protected, not only a pinned
        // restore source: a snapshot write into a row whose alias covers those
        // pages would destroy an entry no request is currently reading. The
        // occupancy is built once; each candidate row then asks one range
        // question instead of walking every entry page.
        let occupied = ResidentPages::build(self.cached);
        allocate_snapshot_slot_where_releasing(
            self.slot_lo,
            self.slot_hi,
            self.next_slot,
            self.cached,
            self.reserved_snapshots,
            |slot| {
                windows.last_mut().expect("candidate").2 = slot;
                if snapshot_alias_at(row_lo, aliases, slot)
                    .is_some_and(|alias| occupied.overlaps_alias(&alias))
                {
                    return false;
                }
                validate_wave_aliases(&windows, row_lo, aliases).is_ok()
            },
            self.released,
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

    /// A fresh admission's destination: the next safe ring row, or the lane's
    /// scratch row when the boot has no ring. `None` means every ring row is
    /// reserved or pinned, so even reclaiming unpinned entries cannot make
    /// room; the caller answers the typed `snapshot_capacity` refusal instead
    /// of quietly dropping the turn's checkpoint onto a scratch row. An alias
    /// conflict with a reclaimable row is not a full ring: that request still
    /// runs on a scratch row, as requires.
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

/// Whether `[base, base + pages` destroys a cached entry.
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
/// snapshot alias. An id another live entry still names is excluded: clearing
/// it would destroy that entry's bytes.
pub(crate) fn released_entry_pages(
    entry: &CachedPrefix,
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> (Vec<i32>, Vec<i32>) {
    let mut prefix = std::collections::BTreeSet::new();
    if entry.pages.is_empty() {
        let lo = entry.page_base.max(0);
        let hi = entry
            .page_base
            .saturating_add(entry.stored_pages as i64)
            .max(lo);
        for page in lo..hi {
            if let Ok(page) = i32::try_from(page) {
                prefix.insert(page);
            }
        }
    } else {
        prefix.extend(entry.pages.iter().copied());
    }
    let alias: Vec<i32> = entry
        .snapshot_pages
        .clone()
        .map(|page| page as i32)
        .collect();
    let named_elsewhere = |id: i32| {
        let id_u32 = id as u32;
        cached
            .iter()
            .any(|other| other.owns_page(i64::from(id)) || other.snapshot_pages.contains(&id_u32))
    };
    prefix.retain(|id| !named_elsewhere(*id));
    let alias = alias
        .into_iter()
        .filter(|id| !named_elsewhere(*id))
        .collect();
    (prefix.into_iter().collect(), alias)
}

/// The device half of a cache-entry release: clear the prefix and alias ids the
/// entry still owns, after filtering what a surviving entry names.
pub(crate) fn clear_released_entry_with<D: crate::session::KvClearDevice + ?Sized>(
    device: &D,
    stream: u64,
    planes: &[crate::session::KvPlane],
    entry: &CachedPrefix,
    cached: &std::collections::VecDeque<CachedPrefix>,
) -> Result<(u64, u64, Vec<u64>, bool)> {
    let (prefix, alias) = released_entry_pages(entry, cached);
    let mut cleared = 0u64;
    let mut cleared_alias = 0u64;
    let mut failed = false;
    if !prefix.is_empty() {
        match strict_clear_ids_with(device, stream, planes, &prefix) {
            Ok(n) => cleared = cleared.saturating_add(n),
            Err(_) => failed = true,
        }
    }
    if !alias.is_empty() {
        match strict_clear_ids_with(device, stream, planes, &alias) {
            Ok(n) => cleared_alias = n,
            Err(_) => failed = true,
        }
    }
    let ids: Vec<u64> = prefix
        .iter()
        .chain(alias.iter())
        .map(|page| u64::from(*page as u32))
        .collect();
    Ok((cleared, cleared_alias, ids, failed))
}

/// Whether `alias` (a snapshot row's KV mapping) overlaps any live entry's
/// stored prefix. Allocating such a row would let the row's snapshot overwrite
/// KV a hit still reads, so the allocator skips it while the entry lives.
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

/// Whether two `[base, base + pages` KV leases touch. Adjacent ranges are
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
}
