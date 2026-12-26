//! Explicit dead-session reclamation over the parked host tier (`#2655`).
//!
//! Resident `DELETE /v1/sessions/{id}` peels idle unshared tail entries from
//! `Serving::cached`. Parked host images live outside that deque, so they
//! carry their session identity on `HostRecord` and are purged here when the
//! client deletes the session.

use super::*;
use crate::serve::cache::EvictionContext;
use crate::serve::session_reclaim::{session_key_matches_delete_target, SessionKey};
use std::collections::HashSet;

#[inline]
pub(crate) fn session_key_bytes(session: &Option<SessionKey>) -> u64 {
    session
        .as_ref()
        .map_or(0, |(_, name)| (name.len() as u64).saturating_add(16))
}

impl HostRecord {
    /// Host bytes charged to the bound: the payload allocation, which a
    /// recycled buffer may hold above the packed length, plus session metadata.
    pub(super) fn bytes(&self) -> u64 {
        (self.image.footprint() as u64)
            .saturating_add(metadata_bytes(&self.meta))
            .saturating_add(session_key_bytes(&self.session))
    }
}

impl ActivePrepark {
    pub(super) fn bytes(&self) -> u64 {
        (self.cursor.footprint() as u64)
            .saturating_add(metadata_bytes(&self.meta))
            .saturating_add(session_key_bytes(&self.session))
    }
}

impl PendingTicket {
    pub(super) fn cancelled(&self) -> bool {
        matches!(self, Self::Active(active) if active.cancelled)
    }
}

impl Serving {
    /// Cancel every queued/active paced restore owned by the deleting session
    /// so a later upload slice cannot resurrect its KV after DELETE. Queued
    /// tickets roll back immediately; active tickets are marked cancelled and
    /// discarded only when their fenced paced DMA reaches a legal boundary
    /// (never cancelling in-flight DMA). Count logical cancellations once;
    /// their pages are still charged until the ticket is retired.
    pub(crate) fn abort_deleted_session_pending(
        &mut self,
        key: &SessionKey,
        ctx: &EvictionContext<'_>,
    ) -> usize {
        let mut cancelled_entries = 0usize;
        let mut idx = 0usize;
        while idx < self.host_tier.pending.len() {
            let matches = {
                let record = pending_ticket_record(&self.host_tier.pending[idx]);
                record
                    .session
                    .as_ref()
                    .is_some_and(|session| session_key_matches_delete_target(session, key))
                    && !record.meta.is_shared_or_forked()
                    && !ctx.is_pinned(&record.meta)
            };
            if !matches {
                idx += 1;
                continue;
            }
            if matches!(self.host_tier.pending[idx], PendingTicket::Queued(_)) {
                let Some(PendingTicket::Queued(queued)) =
                    self.host_tier.remove_pending_ticket_at(idx)
                else {
                    break;
                };
                self.host_tier.rollback_restore(queued.record);
                if let Some(note) = queued.journal {
                    note.finish(&mut self.cache_events, "session_delete");
                }
                continue;
            }
            if let PendingTicket::Active(active) = &mut self.host_tier.pending[idx] {
                if !active.cancelled {
                    active.cancelled = true;
                    // The Delta cannot publish or roll back, so its parked
                    // base is no longer required. Its resident reader pin,
                    // image and lease stay on the ticket until retirement.
                    let kind = active.record.pages_kind;
                    self.host_tier.index_delta_base_dec(kind);
                    cancelled_entries += 1;
                }
            }
            idx += 1;
        }
        cancelled_entries
    }

    /// Return a ticket that was already taken from the tier: drop the row
    /// reservation, clear and release its lease, and put the image back as a
    /// candidate at its old age.
    pub(super) fn return_taken_pending(&mut self, pending: PendingRestore, outcome: &'static str) {
        let PendingRestore {
            record,
            pinned_parent,
            lease,
            slot,
            journal,
            cancelled,
            ..
        } = pending;
        self.release_pinned_parent(pinned_parent);
        self.discard_tentative_row(slot);
        // A first advance can enqueue copies, fail mid-slice and drain while
        // `uploaded` is still 0 because the cursor commits only fenced bytes.
        // The destination may therefore be dirty even when no slice completed:
        // clear unconditionally, exactly like the synchronous scatter failure
        // path, before the pool may grant these pages to a new owner.
        self.rollback_fresh_lease(lease);
        // A cancelled Full may be the only backing for a different session's
        // Delta. Restore its old position, never publish the cancelled row.
        if cancelled
            && !(record.pages_kind == RecordPages::Full
                && self.host_tier.has_delta_referencing(record.origin))
        {
            self.metrics.session_delete_pages_freed = self
                .metrics
                .session_delete_pages_freed
                .saturating_add(record.image.pages() as u64);
            self.host_tier.inflight_bytes =
                self.host_tier.inflight_bytes.saturating_sub(record.bytes());
            self.host_tier.recycle_record(record);
            self.host_tier.sync_metrics();
        } else {
            self.host_tier.rollback_restore(record);
        }
        if let Some(note) = journal {
            note.finish(
                &mut self.cache_events,
                if cancelled { "session_delete" } else { outcome },
            );
        }
    }

    /// After host purge, keep one restorable resident ancestor per surviving
    /// Delta without a committed Full. Reuse the restore selector: origin alone
    /// cannot prove arm, lease geometry, namespace or exact prefix compatibility.
    pub(crate) fn protect_session_delta_bases(&self, slots: &mut HashSet<i64>) {
        let tier = &self.host_tier;
        let mut protect = |meta: &CachedPrefix, kind: RecordPages| {
            if let RecordPages::Delta {
                base_origin,
                base_span,
                base_pages,
            } = kind
            {
                if !tier.has_parked_full_origin(base_origin) {
                    if let Some(slot) =
                        self.find_compatible_resident_base_slot_fast(meta, base_span, base_pages)
                    {
                        slots.insert(slot);
                    }
                }
            }
        };
        if !tier.delta_base_counts.is_empty() {
            for record in tier
                .records
                .iter()
                .chain(tier.preparked.iter().map(|pre| &pre.record))
                .chain(
                    tier.pending
                        .iter()
                        .filter(|ticket| !ticket.cancelled())
                        .map(pending_ticket_record),
                )
            {
                protect(&record.meta, record.pages_kind);
            }
        }
        if let Some(active) = &tier.active_prepark {
            protect(&active.meta, active.pages_kind);
        }
    }

    /// Re-attach a parked checkpoint's session identity to its restored
    /// resident entry so a later `DELETE /v1/sessions/{id}` finds it.
    pub(super) fn reattach_restored_session(&mut self, record: &HostRecord, slot: i64) {
        let Some(session) = record.session.as_ref() else {
            return;
        };
        self.note_session_slot(Some(session.1.as_ref()), session.0, slot);
    }
}

impl HostTier {
    /// Reclaim every idle host-tier record owned by explicit session `key`.
    ///
    /// Shared/forked heads are preserved (matching the resident-cache delete
    /// rule), and a `Full` base referenced by a remaining `Delta` or an
    /// in-flight restore is kept so sibling restores never orphan. Matching
    /// deltas are removed before bases. Returns the reclaimed entry and page
    /// counts for the caller's `DELETE /v1/sessions/{id}` accounting.
    #[cfg(test)]
    pub(crate) fn purge_session(&mut self, key: &SessionKey) -> (usize, u64) {
        let ctx = EvictionContext::default();
        self.purge_session_with_ctx(key, &ctx)
    }

    /// Reclaim idle session records with the caller's single pinned-anchor snapshot:
    /// a parked record whose endpoint matches a live pinned continuation key
    /// is vetoed (and its delta reference keeps any base alive).
    pub(crate) fn purge_session_with_ctx(
        &mut self,
        key: &SessionKey,
        ctx: &EvictionContext<'_>,
    ) -> (usize, u64) {
        let mut entries = 0usize;
        let mut pages = 0u64;
        let matches = |record: &HostRecord| {
            record
                .session
                .as_ref()
                .is_some_and(|session| session_key_matches_delete_target(session, key))
                && !record.meta.is_shared_or_forked()
                && !ctx.is_pinned(&record.meta)
        };
        // Stable slot handles for committed records, collected once: purge
        // inserts nothing, so removals never reuse a collected slot. Two
        // phases remove deltas across both stores before full bases so a
        // pre-parked base referenced by a committed sibling delta is not
        // stranded after that delta is reclaimed.
        let mut slots = Vec::new();
        self.records.collect_slots(&mut slots);

        // Phase 1: matching deltas (uncommitted pre-parks, then committed).
        let preparked_deltas: Vec<usize> = self
            .preparked
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| {
                (matches(&entry.record) && entry.record.pages_kind != RecordPages::Full)
                    .then_some(idx)
            })
            .collect();
        for idx in preparked_deltas.into_iter().rev() {
            if let Some(record) = self.remove_preparked_at(idx) {
                entries += 1;
                pages = pages.saturating_add(record.image.pages() as u64);
                drop(record);
            }
        }
        for &slot in &slots {
            let Some(record) = self.records.get_slot(slot) else {
                continue;
            };
            if !matches(record) || record.pages_kind == RecordPages::Full {
                continue;
            }
            if let Some(record) = self.remove_record_slot(slot) {
                self.unregister_shared_if_absent(&record);
                entries += 1;
                pages = pages.saturating_add(record.image.pages() as u64);
                drop(record);
            }
        }

        // Phase 2: matching full bases no longer referenced by any remaining
        // delta or in-flight restore.
        let preparked_fulls: Vec<usize> = self
            .preparked
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| {
                (matches(&entry.record)
                    && entry.record.pages_kind == RecordPages::Full
                    && !self.has_delta_referencing(entry.record.origin))
                .then_some(idx)
            })
            .collect();
        for idx in preparked_fulls.into_iter().rev() {
            if let Some(record) = self.remove_preparked_at(idx) {
                entries += 1;
                pages = pages.saturating_add(record.image.pages() as u64);
                drop(record);
            }
        }
        for &slot in &slots {
            let Some(record) = self.records.get_slot(slot) else {
                continue;
            };
            if !matches(record) || record.pages_kind != RecordPages::Full {
                continue;
            }
            if self.has_delta_referencing(record.origin) || self.has_pending_origin(record.origin) {
                continue;
            }
            if let Some(record) = self.remove_record_slot(slot) {
                self.unregister_shared_if_absent(&record);
                entries += 1;
                pages = pages.saturating_add(record.image.pages() as u64);
                drop(record);
            }
        }
        let (vault_entries, vault_pages) = self.purge_vault_session(key, ctx);
        entries += vault_entries;
        pages = pages.saturating_add(vault_pages);
        if entries > 0 {
            self.sync_metrics();
        }
        (entries, pages)
    }

    /// Cancel a shadow pre-park still gathering bytes for `key` (or any seq
    /// owned by the deleting session), and drop a quiescence watch on one of
    /// its resident checkpoints. Returns whether an active prepark was aborted.
    pub(crate) fn abort_session_prepark(
        &mut self,
        key: &SessionKey,
        owned_seqs: Option<&HashSet<u64>>,
        ctx: &EvictionContext<'_>,
    ) -> bool {
        let active_matches = self.active_prepark.as_ref().is_some_and(|active| {
            !ctx.is_pinned(&active.meta)
                && (active
                    .session
                    .as_ref()
                    .is_some_and(|session| session_key_matches_delete_target(session, key))
                    || owned_seqs.is_some_and(|seqs| seqs.contains(&active.seq)))
        });
        if active_matches {
            let _ = self.abort_active_prepark(true);
        }
        if self
            .prepark_watch
            .is_some_and(|watch| owned_seqs.is_some_and(|seqs| seqs.contains(&watch.seq)))
        {
            self.prepark_watch = None;
        }
        active_matches
    }

    #[cfg(test)]
    pub(crate) fn test_insert_session(
        &mut self,
        origin: [u8; 32],
        meta: CachedPrefix,
        image: HostImage,
        session: Option<SessionKey>,
    ) -> u64 {
        let mut record = HostRecord {
            id: 0,
            origin,
            meta,
            image: Arc::new(image),
            pages_kind: RecordPages::Full,
            backing_key: None,
            peer_sourced: false,
            session,
        };
        let bytes = record.bytes();
        let Some(bound) = self.active_bound() else {
            return 0;
        };
        if self.charged_bytes().saturating_add(bytes) > bound {
            return 0;
        }
        self.next_id = self.next_id.saturating_add(1);
        record.id = self.next_id;
        let id = record.id;
        self.push_record_front(record);
        id
    }
}
