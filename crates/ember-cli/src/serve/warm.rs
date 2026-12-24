//! The opt-in warm-restart park and boot restore; moved out of `serve.rs` unchanged (wave 0).
use super::*;
/// The opt-in warm-restart park and boot restore.
///
/// Park runs only on the SIGINT drain's clean return, after admission stopped
/// and the model stream was fenced. Restore runs after the package, KV pool and
/// ring are mapped and before the front thread can answer `/health`, so a
/// restored entry is resident before the first probe.
impl Serving {
    /// Bytes per page for each mapped KV plane, in plane order.
    pub(crate) fn warm_restart_widths(&self) -> Vec<u64> {
        self.kv_planes
            .iter()
            .map(|plane| plane.page_bytes)
            .collect()
    }

    /// Rebuild the PX1 key a record advertised, using the current boot's
    /// unsalted base namespace and package facts plus the record's own
    /// tokens/render/image identity.
    ///
    /// Request-salted entries (`cache_salt`) are skipped during
    /// [`Self::park_warm_restart`] and rejected by `domain_digest` comparison
    /// here so per-tenant salted KV never crosses the warm-restart disk store.
    pub(crate) fn parked_key(
        &self,
        record: &crate::warm_restart::SessionRecord,
    ) -> Result<PackageIdentity> {
        let boot = self
            .prefix_boot
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("warm restart needs a complete prefix identity"))?;
        let render = RenderIdentity {
            style: record.render_style,
            thinking: record.thinking,
        };
        let mut key = boot.key(record.tokens.clone(), render);
        let mut images = Vec::with_capacity(record.images.len());
        for image in &record.images {
            images.push(crate::prefix_cache::ImageSpan {
                start: usize::try_from(image.start)
                    .context("a parked image start does not fit usize")?,
                len: usize::try_from(image.len)
                    .context("a parked image length does not fit usize")?,
                image: crate::prefix_cache::ImageIdentity {
                    patches: image.patches,
                    digest: image.digest,
                },
            });
        }
        key.prefix.images = images;
        Ok(key.with_known_images())
    }

    /// Admit one decoded record into a fresh page lease and a fresh ring row.
    /// `Ok(None)` means this record was refused (geometry, identity, capacity)
    /// and the boot keeps serving cold for it; `Ok(Some(seq))` is the admitted
    /// entry's boot insertion order, which names it for the parked-rank
    /// renumber; `Err` is a device/I/O failure.
    pub(crate) fn admit_parked(
        &mut self,
        record: crate::warm_restart::SessionRecord,
        staging: Option<&std::cell::RefCell<crate::warm_restart::transfer::ParkTransferStaging>>,
    ) -> Result<Option<u64>> {
        if self.warm_restart.is_none() {
            return Ok(None);
        }
        // The park wrote only rows this boot could restore
        // (`park_warm_restart`), so the record's row carries exactly this
        // boot's restorable arm: a speculation-capable boot parks and
        // restores the speculative-staged row, a dense boot the dense one.
        let arm = StateArm::staged(self.mtp);
        self.admit_session_record(record, arm, &[], staging)
    }

    /// The one restore body used by the warm-restart park: lease the record's
    /// pages, write its planes and row, and publish one cache entry for it.
    ///
    /// The record's tokens are the whole request, so `alloc_slot_for` checks
    /// the row against its own window. `arm` is the arm that staged the
    /// record's row.
    pub(crate) fn admit_session_record(
        &mut self,
        record: crate::warm_restart::SessionRecord,
        arm: StateArm,
        lives: &[Live],
        staging: Option<&std::cell::RefCell<crate::warm_restart::transfer::ParkTransferStaging>>,
    ) -> Result<Option<u64>> {
        if record.page_tokens != self.page_tokens as u32 {
            return Ok(None);
        }
        let widths = self.warm_restart_widths();
        if record.plane_widths != widths {
            return Ok(None);
        }
        let key = self.parked_key(&record)?;
        if key.domain_digest() != record.domain_digest {
            return Ok(None);
        }
        let pages = record.pages();
        if pages == 0 {
            return Ok(None);
        }
        let Some(pool) = self.kv_pool.as_ref().cloned() else {
            return Ok(None);
        };
        let Some(state_pool) = crate::warm_restart::state_pool(&self.s.plan) else {
            return Ok(None);
        };
        let lease = match pool.lease(pages) {
            Ok(lease) => lease,
            Err(_) => return Ok(None),
        };
        let mut ids = Vec::with_capacity(pages);
        for page in lease.pages() {
            ids.push(u32::try_from(*page).context("a leased KV page does not fit u32")?);
        }
        if ids.iter().any(|page| *page > i32::MAX as u32) {
            return Ok(None);
        }
        let Some(page_base) = ids.first().copied().map(i64::from) else {
            return Ok(None);
        };
        // `alloc_slot_for` validates a contiguous page window. A fragmented
        // first-fit lease is legal for an entry (its `pages` list is exact),
        // but this slice cannot prove the alias geometry for it; leave the
        // session on the cold path instead of placing a row from the wrong
        // window.
        if ids
            .windows(2)
            .any(|pair| pair[1] != pair[0].saturating_add(1))
        {
            return Ok(None);
        }
        let Some(slot) = self.alloc_slot_for(lives, &record.tokens, 0, page_base) else {
            return Ok(None);
        };
        // `alloc_slot_for` reserves the row for a live request. A restored
        // entry owns its row immediately, so the reservation must be released
        // on every path: `SnapshotRing::is_full` treats a reserved row as
        // unavailable, and a full restore would otherwise make every later
        // admission answer 503 snapshot_capacity.
        let admitted = (|| -> Result<Option<u64>> {
            // Overflow tier: `alloc_slot_for` may have granted the row a
            // demotion just freed while its copy is still queued on
            // `self.stream` (`demote_for_room`). When `staging` is `Some`,
            // `write_to` enqueues `copy_htod_async` directly on `self.stream`
            // (FIFO-ordered after the demotion copy, with one final fence at
            // the end of `restore_warm_restart`). The unpinned null-stream
            // fallback still fences `self.stream` before and stream `0` after.
            if staging.is_none() && self.overflow.is_some() {
                self.s.cuda.stream_sync(self.stream)?;
            }
            {
                let io = CudaParkIo {
                    cuda: self.s.cuda.as_ref(),
                    readback: &self.s.readback,
                    planes: &self.kv_planes,
                    state_base: state_pool.base,
                    state_bytes: state_pool.bytes,
                    overflow: self.overflow.as_ref(),
                    staging,
                };
                crate::warm_restart::write_to(&io, &record, &ids, slot)?;
                if staging.is_none() {
                    self.s.cuda.stream_sync(0)?;
                }
            }
            let mut lease = lease;
            let mut released = Vec::new();
            let mut victims = Vec::new();
            let evictions_before = self.prefix_hook.metrics().evictions;
            let now_ms = self.cache_now_ms();
            let outcome = insert_prefix_releasing_at_with_victims(
                &mut self.cached,
                self.page_tokens,
                self.prefix_boot
                    .as_ref()
                    .and_then(|boot| boot.capacity_pages),
                now_ms,
                key,
                slot,
                page_base,
                ids.iter().map(|page| *page as i32).collect(),
                Some(&mut lease),
                record.page_count as usize,
                arm,
                &mut self.prefix_seq,
                &mut self.prefix_hook,
                &mut released,
                &mut victims,
            );
            let stored = matches!(outcome, StoreOutcome::Stored);
            if stored {
                // Claim before clearing, like `prefix_store`: a same-slot
                // replacement releases the previous owner, and the new entry
                // must name the alias before the clear decides what is still
                // owned. Clearing first can zero the row this restore wrote.
                if let Some(alias) = self.snapshot_alias(slot) {
                    claim_prefix_snapshot(&mut self.cached, slot, Some(alias));
                }
            }
            self.park_policy_victims(&mut victims);
            self.clear_released_entries_caused(victims, "capacity");
            self.clear_released_entries_caused(released, "warm");
            // A capacity victim is both a prefix eviction (the insert counted
            // it) and a session-cache eviction. The normal store path applies
            // the same delta on stored and refused outcomes, because victims
            // are removed before the outcome is known.
            if self.session_cache {
                self.metrics.session_evictions +=
                    self.prefix_hook.metrics().evictions - evictions_before;
            }
            if !stored {
                return Ok(None);
            }
            // The insert dropped every previous owner of `slot` before it
            // pushed this entry, so the slot names exactly the record just
            // admitted: the same invariant `claim_prefix_snapshot` relies on.
            Ok(self
                .cached
                .iter()
                .find(|entry| entry.slot == slot)
                .map(|entry| entry.seq))
        })();
        self.reserved_snapshots.remove(&slot);
        admitted
    }

    /// Read the store written by the previous SIGINT and re-admit every record
    /// it holds. Any identity refusal is a cold boot; one record's geometry or
    /// capacity refusal skips only that record.
    pub(crate) fn restore_warm_restart(&mut self) {
        let Some(state) = self.warm_restart.as_ref() else {
            return;
        };
        let config = state.config.clone();
        let identity = state.identity;
        if self.world || self.rank != 0 {
            serve_err!("[  NOTE  ] Warm restart. store is single-rank; this rank boots cold");
            return;
        }
        if !self.prefix_cache || !self.session_cache {
            serve_err!("[  NOTE  ] Warm restart. needs the resident session cache; booting cold");
            return;
        }
        if self.kv_pool.is_none() || self.kv_planes.is_empty() {
            serve_err!("[  NOTE  ] Warm restart. no pooled KV mapping; booting cold");
            return;
        }
        if crate::warm_restart::state_pool(&self.s.plan).is_none() {
            serve_err!("[  NOTE  ] Warm restart. no mapped state pool; booting cold");
            return;
        }
        let mut reader = match crate::warm_restart::StoreReader::open(&config.dir, identity) {
            Ok(Some(reader)) => reader,
            Ok(None) => return,
            Err(refusal) => {
                serve_err!(
                    "[  NOTE  ] Warm restart. store refused ({}); booting cold",
                    refusal.code()
                );
                return;
            }
        };
        // Validate every frame before admitting the first one. A corrupt later
        // record must refuse the whole store, not leave an earlier record
        // resident and servable. Streams through one bounded scratch buffer so
        // Pass 1 never allocates per-record plane payloads.
        let validated = match reader.validate_all() {
            Ok(count) => count,
            Err(refusal) => {
                serve_err!(
                    "[  NOTE  ] Warm restart. store refused ({}); booting cold",
                    refusal.code()
                );
                return;
            }
        };
        if validated == 0 {
            serve_out!("[  NOTE  ] Warm restart. store is empty; booting cold");
            return;
        }
        if let Err(refusal) = reader.rewind() {
            serve_err!(
                "[  NOTE  ] Warm restart. store refused ({}); booting cold",
                refusal.code()
            );
            return;
        }
        let park_staging = crate::warm_restart::transfer::ParkTransferStaging::new_for_stream(
            &self.s.cuda,
            self.stream,
            crate::warm_restart::transfer::PARK_STAGING_BYTES,
        )
        .ok()
        .map(std::cell::RefCell::new);
        let mut restored: Vec<(u64, u64)> = Vec::new();
        let mut skipped = 0usize;
        if let Err(refusal) = reader.for_each_record_pipelined(|record| {
            if park_staging
                .as_ref()
                .is_some_and(|cell| cell.borrow().is_faulted())
            {
                skipped += 1;
                return;
            }
            // The parked clock is the only exact recency signal: the file is
            // the park's resident order, and `cached` is not a recency order
            // once an in-place extension has advanced an entry's clock without
            // moving it.
            let parked = record.last_used;
            match self.admit_parked(record, park_staging.as_ref()) {
                // `admit_parked` names the entry it admitted; its `seq` is the
                // handle the renumber below uses.
                Ok(Some(seq)) => restored.push((parked, seq)),
                Ok(None) => skipped += 1,
                Err(error) => {
                    skipped += 1;
                    serve_err!("[  warn  ] Warm restart. could not re-admit record: {error:#}");
                }
            }
        }) {
            // The validating pass read the same bytes; a failure here is an
            // I/O race, not a format refusal. Keep what is already resident
            // and stop reading.
            serve_err!(
                "[  NOTE  ] Warm restart. store became unreadable ({}); {} record(s) restored, the rest boot cold",
                refusal.code(),
                restored.len()
            );
        }
        if let Some(cell) = park_staging {
            let mut staging = cell.into_inner();
            if staging.is_faulted() {
                serve_err!(
                    "[  warn  ] Warm restart. restore DMA could not be drained; stopping restore"
                );
                staging.destroy_cuda(&self.s.cuda);
                return;
            }
            let mut ops = self.s.cuda.as_ref();
            if let Err(error) = staging.finish_writes_with(&mut ops) {
                serve_err!(
                    "[  warn  ] Warm restart. could not finalize restore transfers: {error:#}"
                );
                if staging.is_faulted() {
                    staging.destroy_cuda(&self.s.cuda);
                    return;
                }
                // The stream drained cleanly, so no DMA is live; discard the
                // unconfirmed entries and boot cold cleanly.
                let restored_seqs: std::collections::HashSet<u64> =
                    restored.iter().map(|&(_, seq)| seq).collect();
                self.cached
                    .retain(|entry| !restored_seqs.contains(&entry.seq));
                skipped += restored.len();
                restored.clear();
            }
            staging.destroy_cuda(&self.s.cuda);
        }
        let admitted = restored.len();
        let survivors = apply_parked_recency(&mut self.cached, self.prefix_seq, restored);
        serve_out!(
            "[    OK    ] Warm restart. re-admitted {survivors} session(s) ({admitted} record(s) \
             admitted, {skipped} refused) from {}",
            config.dir.display()
        );
    }

    /// Park every resident idle session on the SIGINT drain. The store bound is
    /// enforced per record; once it is reached the remaining idle sessions are
    /// left to the cold path. This function never fails the stop: a park error
    /// is one warning, and the process still exits through the drain.
    pub(crate) fn park_warm_restart(&mut self) {
        let Some(state) = self.warm_restart.as_ref() else {
            return;
        };
        if self.world || self.rank != 0 {
            return;
        }
        if !self.prefix_cache || !self.session_cache {
            return;
        }
        let config = state.config.clone();
        let identity = state.identity;
        if self.cached.is_empty() {
            serve_out!("[  NOTE  ] Warm restart. no resident session to park");
            return;
        }
        // A stop that could not prove an armed launch complete leaves that
        // launch queued on the serving stream: `abandon_unproven_launch` keeps
        // the record exactly because the driver may still retire it. Fencing
        // here is the unbounded device wait the stop path forbids — the
        // `stream_sync(self.stream)` below would be `cuStreamSynchronize` on
        // that launch and ends only at the stop deadline's `_exit(130)` — and the
        // rows it would capture are not a completed step anyway. Keep the
        // previous store; those sessions boot cold.
        if self.abandoned_launch {
            serve_out!(
                "[  NOTE  ] Warm restart. a stop abandoned an unproven decode launch; \
                 the model stream is not fenced and the previous store is kept"
            );
            return;
        }
        let Some(state_pool) = crate::warm_restart::state_pool(&self.s.plan) else {
            serve_err!("[  NOTE  ] Warm restart. no mapped state pool; nothing parked");
            return;
        };
        if self.kv_planes.is_empty() || self.kv_pool.is_none() {
            serve_err!("[  NOTE  ] Warm restart. no pooled KV mapping; nothing parked");
            return;
        }
        if let Err(error) = self
            .s
            .cuda
            .stream_sync(self.stream)
            .and_then(|()| self.s.cuda.stream_sync(0))
        {
            serve_err!("[  warn  ] Warm restart. could not fence the model stream: {error:#}");
            return;
        }
        let widths = self.warm_restart_widths();
        // The stop deadline `_exit`s at `shutdown::BOUND`; the park stops starting
        // I/O `PARK_MARGIN` before it. The writer enforces the same cutoff
        // inside a record: it aborts at the next chunk boundary and truncates
        // that record, and the store already tolerates a partial set (the
        // records written so far are published, the rest boot cold).
        let cutoff = crate::warm_restart::park_cutoff(shutdown::deadline());
        if crate::warm_restart::park_expired(cutoff) {
            serve_out!(
                "[  NOTE  ] Warm restart. no time is left in the SIGINT stop bound; \
                 leaving the previous store"
            );
            return;
        }
        let mut writer = match crate::warm_restart::StoreWriter::create(
            &config.dir,
            identity,
            config.limit_bytes,
        ) {
            Ok(writer) => writer.with_stop_at(cutoff),
            Err(error) => {
                serve_err!(
                    "[  warn  ] Warm restart. could not open {}: {error:#}",
                    config.dir.display()
                );
                return;
            }
        };
        let park_staging = crate::warm_restart::transfer::ParkTransferStaging::new_for_stream(
            &self.s.cuda,
            self.stream,
            crate::warm_restart::transfer::PARK_STAGING_BYTES,
        )
        .ok()
        .map(std::cell::RefCell::new);
        let io = CudaParkIo {
            cuda: self.s.cuda.as_ref(),
            readback: &self.s.readback,
            planes: &self.kv_planes,
            state_base: state_pool.base,
            state_bytes: state_pool.bytes,
            overflow: self.overflow.as_ref(),
            staging: park_staging.as_ref(),
        };
        let page_tokens = self.page_tokens as u32;
        let expected_arm = StateArm::staged(self.mtp);
        let outcome =
            crate::warm_restart::park_pipelined(&mut writer, cutoff, self.cached.iter(), |entry| {
                if park_staging
                    .as_ref()
                    .is_some_and(|cell| cell.borrow().is_faulted())
                {
                    return None;
                }
                if !entry_parkable_for_warm_restart(entry, expected_arm) {
                    return None;
                }
                let page_ids = if entry.pages.is_empty() {
                    let mut ids = Vec::with_capacity(entry.stored_pages);
                    for offset in 0..entry.stored_pages {
                        let Some(page) = entry.page_base.checked_add(offset as i64) else {
                            ids.clear();
                            break;
                        };
                        match u32::try_from(page) {
                            Ok(page) => ids.push(page),
                            Err(_) => {
                                ids.clear();
                                break;
                            }
                        }
                    }
                    ids
                } else {
                    entry
                        .pages
                        .iter()
                        .filter_map(|page| u32::try_from(*page).ok())
                        .collect()
                };
                if page_ids.len() != entry.stored_pages {
                    return None;
                }
                let images: Vec<crate::warm_restart::ImageRecord> = entry
                    .key
                    .prefix
                    .images
                    .iter()
                    .map(|image| crate::warm_restart::ImageRecord {
                        start: image.start as u64,
                        len: image.len as u64,
                        patches: image.image.patches,
                        digest: image.image.digest,
                    })
                    .collect();
                let spec = crate::warm_restart::SessionSpec {
                    tokens: entry.key.prefix.tokens.to_vec(),
                    page_tokens,
                    render_style: entry.key.prefix.render.style,
                    thinking: entry.key.prefix.render.thinking,
                    images,
                    page_count: u32::try_from(entry.page_count).unwrap_or(u32::MAX),
                    last_used: entry.last_used,
                    domain_digest: entry.key.domain_digest(),
                    page_ids,
                };
                match crate::warm_restart::capture(&io, &spec, &widths, entry.slot) {
                    Ok(record) => Some(record),
                    Err(error) => {
                        serve_err!(
                            "[  warn  ] Warm restart. could not park slot {}: {error:#}",
                            entry.slot
                        );
                        None
                    }
                }
            });
        if let Some(cell) = park_staging {
            cell.into_inner().destroy_cuda(&self.s.cuda);
        }
        let parked = outcome.parked;
        let skipped = outcome.skipped;
        match outcome.stop {
            crate::warm_restart::ParkStopReason::Completed => {}
            crate::warm_restart::ParkStopReason::CutoffBeforeCapture => {
                serve_out!(
                    "[  NOTE  ] Warm restart. SIGINT stop bound reached after {parked} \
                     session(s); the store holds what was written"
                );
            }
            crate::warm_restart::ParkStopReason::StoreFull => {
                serve_out!(
                    "[  NOTE  ] Warm restart. store bound {} B reached after {parked} \
                     session(s)",
                    config.limit_bytes
                );
            }
            crate::warm_restart::ParkStopReason::RecordTooLarge => {
                // The writer refused the frame before writing it. Keep the
                // records already on disk rather than publishing a record
                // the next boot would refuse as corrupt.
                serve_out!(
                    "[  NOTE  ] Warm restart. a session's record is past the 2 GiB \
                     frame bound; stopping after {parked} session(s)"
                );
            }
            crate::warm_restart::ParkStopReason::DeadlineReached => {
                // The writer aborted the record in flight at the cutoff and
                // truncated its bytes; the records before it are complete,
                // so publish them and leave the rest of the sessions cold.
                serve_out!(
                    "[  NOTE  ] Warm restart. SIGINT stop bound reached while writing a \
                     record; publishing the {parked} session(s) already written"
                );
            }
            crate::warm_restart::ParkStopReason::WriteFailed(error) => {
                serve_err!(
                    "[  warn  ] Warm restart. write failed: {error:#}; leaving the previous store"
                );
                // Drop the writer instead of finishing: a partial frame plus a
                // rewritten header would publish a truncated store over the
                // previous valid one.
                return;
            }
        }
        match writer.finish() {
            Ok(report) => serve_out!(
                "[    OK    ] Warm restart. parked {} session(s) ({} B; {skipped} skipped) \
                 under {}",
                report.records,
                report.bytes,
                config.dir.display()
            ),
            Err(error)
                if error
                    .downcast_ref::<crate::warm_restart::NothingParked>()
                    .is_some() =>
            {
                serve_out!(
                    "[  NOTE  ] Warm restart. no session could be parked; leaving the previous store"
                );
            }
            Err(error) => serve_err!(
                "[  warn  ] Warm restart. could not finish {}: {error:#}",
                config.dir.display()
            ),
        }
    }
}

/// Whether `entry` is eligible for SIGINT warm-restart disk parking.
///
/// Excludes active/pinned/poisoned entries, entries staged on a different
/// execution arm (`docs/442 §4.3`), and request-salted (`cache_salt`) entries
/// so tenant-isolated KV never persists to the unsalted warm-restart store.
pub(super) fn entry_parkable_for_warm_restart(
    entry: &CachedPrefix,
    expected_arm: StateArm,
) -> bool {
    !entry.in_use
        && !entry.poisoned
        && entry.shared_readers == 0
        && !entry.row_reuse_inflight
        && entry.key.cache_salt().is_none()
        && entry.arm == expected_arm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::{CacheSalt, RenderIdentity};
    use crate::serve::tests::{replay_serving, test_boot};

    #[test]
    fn warm_restart_skips_salted_entries_on_park_and_rejects_salted_domain_on_restore() {
        let mut serving = replay_serving(false, &[], false);
        let boot = test_boot(0x5A, 16);
        serving.prefix_boot = Some(boot.clone());
        let render = RenderIdentity {
            style: 0,
            thinking: false,
        };
        let tokens: Vec<u32> = (0..32).collect();
        let salt = CacheSalt::from_raw("tenant-secret").expect("salt");

        let make = |key: PackageIdentity| CachedPrefix {
            key,
            slot: 1,
            page_base: 0,
            pages: vec![0, 1],
            lease: None,
            stored_pages: 2,
            page_count: 2,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm: StateArm::Speculative,
            chain: None,
            link: None,
            writer: Some((0, 1)),
        };

        let unsalted = make(boot.key_with_salt(tokens.clone(), render, None));
        let salted = make(boot.key_with_salt(tokens.clone(), render, Some(salt)));

        assert!(entry_parkable_for_warm_restart(
            &unsalted,
            StateArm::Speculative
        ));
        assert!(
            !entry_parkable_for_warm_restart(&salted, StateArm::Speculative),
            "salted entries must be skipped during warm-restart parking"
        );

        let record = crate::warm_restart::SessionRecord {
            tokens,
            page_tokens: 16,
            render_style: 0,
            thinking: false,
            images: Vec::new(),
            page_count: 2,
            last_used: 1,
            domain_digest: salted.key.domain_digest(),
            plane_widths: vec![64],
            planes: vec![vec![0u8; 128]],
            row: vec![0u8; 32],
        };
        let rebuilt = serving.parked_key(&record).expect("unsalted parked key");
        assert_ne!(
            rebuilt.domain_digest(),
            record.domain_digest,
            "admit_parked fails closed on salted domain_digest"
        );
    }
}
