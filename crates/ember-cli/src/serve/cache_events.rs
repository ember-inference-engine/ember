//! The default-on residency ledger for one rank: which cache decision a request
//! took, what its store left, and every eviction, host park and host restore it
//! paid for, with the checkpoint identity and the measured duration.
//!
//! Events are owned values. A request's ops are drained at its final record and
//! submitted to the private journal in bounded blocks with the same `request_id`
//! as the summary, so no op is truncated: a block is formatted and handed to the
//! writer, then the next block starts. Maintenance ops (a sweep no request
//! caused) use the same block rule under `cache_maintenance`.
//!
//! Nothing here carries prompt or completion text. Identity is the rank-neutral
//! origin digest the host tier already computes, the slots, the span and the
//! page/byte counts; `request_id` is the public chunk id the client already saw.

use serde::Serialize;

/// Ops per submitted event. A larger request is cut into several events with
/// the same `request_id` and increasing `block`; a maintenance sweep the same
/// way. The model is "flush the owned block, continue", never "drop the tail".
pub(crate) const OPS_PER_EVENT: usize = 256;

/// One device/host residency event. `duration_us` is the rank-local wall of the
/// operation this rank performed: a device clear + lease drop for an eviction,
/// the gather + insert for a park, the fence + scatter + insert for a restore.
/// `outcome` names a failed attempt (`refused`, `rolled_back`, `failed`) instead
/// of hiding it; a failed restore leaves its candidate in place.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ResidencyEvent {
    /// `evict`, `park` or `restore`.
    pub(crate) op: &'static str,
    /// Wall-clock microsecond timestamp at the occurrence, on the same Unix
    /// epoch as the journal envelope. A batch submitted at request end keeps
    /// each op's own time, so it matches a nearby round regardless of when the
    /// request finished.
    pub(crate) at_us: u64,
    /// `capacity`, `budget`, `idle`, `ring`, `lineage`, `release`,
    /// `restore_pressure`, `host_tier`, …
    pub(crate) cause: &'static str,
    pub(crate) outcome: &'static str,
    /// Rank-neutral digest of the checkpoint, when this residency has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) origin: Option<String>,
    pub(crate) slot: i64,
    pub(crate) span: usize,
    pub(crate) pages: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) bytes: Option<u64>,
    pub(crate) duration_us: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) age_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) was_hit: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reply: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) chained: Option<bool>,
}

impl ResidencyEvent {
    /// An eviction of `entry`, captured before its lease is dropped.
    pub(crate) fn evicted(
        entry: &super::CachedPrefix,
        page_bytes: u64,
        page_tokens: usize,
        cause: &'static str,
        outcome: &'static str,
        duration_us: u64,
        now_ms: u64,
    ) -> Self {
        let pages = entry.pages(page_tokens);
        let at_us = now_us();
        Self {
            op: "evict",
            // The start of the clear, not the end: the duration and the time
            // together place the operation beside a round.
            at_us: at_us.saturating_sub(duration_us),
            cause,
            outcome,
            origin: entry.host_origin.map(hex::encode),
            slot: entry.slot,
            span: entry.key.span(),
            pages,
            bytes: Some(pages.saturating_mul(page_bytes)),
            duration_us,
            age_ms: Some(now_ms.saturating_sub(entry.last_active_ms)),
            was_hit: Some(entry.was_hit()),
            reply: Some(entry.is_reply()),
            chained: Some(entry.in_chain()),
        }
    }
}

/// What admission decided for this request, in one sparse block. Restored
/// token/page counts are the same facts the request summary publishes; only the
/// identity, the ticket and the restore duration are cache-specific.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct AdmissionEvent {
    pub(crate) decision: &'static str,
    pub(crate) reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) ticket: Option<u64>,
    pub(crate) prefix_slot: i64,
    pub(crate) snapshot_slot: i64,
    pub(crate) restored_pages: u64,
    pub(crate) reused_row: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) checkpoint_arm: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) origin: Option<String>,
}

/// What this request's completed prefill left in the cache. A hit has no store;
/// a suppressed store names the gate instead of pretending it stored.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct StoreEvent {
    pub(crate) outcome: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<&'static str>,
    pub(crate) slot: i64,
    pub(crate) span: usize,
    pub(crate) pages: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) origin: Option<String>,
    pub(crate) duration_us: u64,
}

/// One request's cache facts: the admission decision, the store result and the
/// residency ops drained for it. `block` numbers the event when the op list
/// crossed [`OPS_PER_EVENT`].
#[derive(Debug, Serialize)]
pub(crate) struct RequestCacheEvent {
    pub(crate) rank: usize,
    pub(crate) request_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) session: Option<String>,
    pub(crate) block: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) admission: Option<AdmissionEvent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) store: Option<StoreEvent>,
    pub(crate) residency: Vec<ResidencyEvent>,
}

/// A sweep with no request owner. `block` follows the same rule as a request.
#[derive(Debug, Serialize)]
pub(crate) struct CacheMaintenanceEvent {
    pub(crate) rank: usize,
    pub(crate) block: u32,
    pub(crate) cause: &'static str,
    pub(crate) ops: Vec<ResidencyEvent>,
}

/// Per-rank ledger. `owner` is the currently recorded admission/finalizer; ops
/// pushed while it is set belong to that request. `enabled` is true only on the
/// journal-owning rank, so a fixture or follower pays no allocation.
#[derive(Debug)]
pub(crate) struct CacheEvents {
    enabled: bool,
    /// A persistent handle to the rank-zero journal. Held here as well as on
    /// `Metrics` because the batch decode `mem::take`s `Metrics`: a
    /// lane cut in that window must still reach the journal.
    journal: Option<std::sync::Arc<super::journal::Journal>>,
    next_owner: u64,
    owner: Option<u64>,
    owned: Vec<(u64, ResidencyEvent)>,
    maintenance: Vec<ResidencyEvent>,
    maintenance_cause: &'static str,
    stores: Vec<(u64, StoreEvent)>,
    /// The last suppressed store's reason and row. A store attempt records it
    /// before this request's cache event reads it.
    pub(crate) last_store_suppressed: Option<(&'static str, i64)>,
    /// The cause the next `clear_released_entries` records (a caller sets it
    /// around a known policy path; `release` is the default).
    pub(crate) release_cause: &'static str,
}

impl Default for CacheEvents {
    fn default() -> Self {
        Self::new(false, None)
    }
}

impl CacheEvents {
    pub(crate) fn new(
        enabled: bool,
        journal: Option<std::sync::Arc<super::journal::Journal>>,
    ) -> Self {
        Self {
            enabled,
            journal,
            next_owner: 0,
            owner: None,
            owned: Vec::new(),
            maintenance: Vec::new(),
            maintenance_cause: "idle",
            stores: Vec::new(),
            last_store_suppressed: None,
            release_cause: "release",
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    /// The persistent journal handle, independent of the `Metrics` take.
    pub(crate) fn journal(&self) -> Option<std::sync::Arc<super::journal::Journal>> {
        self.journal.clone()
    }

    /// Start an admission: every op until [`Self::end_owner`] is attributed to
    /// the returned owner. Owners are monotonic and never reused.
    pub(crate) fn begin_owner(&mut self) -> u64 {
        if !self.enabled {
            return 0;
        }
        self.sweep_stale();
        self.next_owner = self.next_owner.saturating_add(1);
        self.owner = Some(self.next_owner);
        self.next_owner
    }

    /// A request that exits between admission and its final record (a refused
    /// handler, a client gone before publication, a panic-free early return)
    /// leaves its owner's ops behind. Keep the ledger bounded by dropping the
    /// oldest unfinished owner; a finished request drains its own owner first.
    fn sweep_stale(&mut self) {
        const MAX_OWNED_OPS: usize = 4 * OPS_PER_EVENT;
        while self.owned.len() > MAX_OWNED_OPS {
            let Some(oldest) = self.owned.first().map(|(owner, _)| *owner) else {
                break;
            };
            self.forget(oldest);
        }
    }

    pub(crate) fn set_owner(&mut self, owner: u64) {
        self.owner = (owner != 0).then_some(owner);
    }

    pub(crate) fn end_owner(&mut self, owner: u64) {
        if self.owner == Some(owner) {
            self.owner = None;
        }
    }

    pub(super) fn owner(&self) -> Option<u64> {
        self.owner
    }

    /// A promoted or demoted lane was admitted again, not replaced. Keep the
    /// original owner (including the paced restore) and its new admission ops.
    pub(super) fn adopt_admission(&mut self, original: u64, fresh: u64) -> u64 {
        if original == 0 {
            return fresh;
        }
        for (owner, _) in self
            .owned
            .iter_mut()
            .rev()
            .take_while(|(id, _)| *id == fresh)
        {
            *owner = original;
        }
        original
    }

    pub(crate) fn push(&mut self, event: ResidencyEvent) {
        self.push_for(self.owner, event);
    }

    pub(super) fn push_for(&mut self, owner: Option<u64>, event: ResidencyEvent) {
        if !self.enabled {
            return;
        }
        match owner {
            Some(owner) => self.owned.push((owner, event)),
            None => {
                // The block's top-level cause names the last sweep; every op
                // inside carries its own exact cause.
                self.maintenance_cause = event.cause;
                self.maintenance.push(event);
            }
        }
    }

    pub(crate) fn record_store(&mut self, owner: u64, event: StoreEvent) {
        if self.enabled && owner != 0 {
            self.stores.push((owner, event));
        }
    }

    pub(crate) fn take_store(&mut self, owner: u64) -> Option<StoreEvent> {
        let index = self.stores.iter().position(|(id, _)| *id == owner)?;
        Some(self.stores.remove(index).1)
    }

    pub(crate) fn take_owned(&mut self, owner: u64) -> Vec<ResidencyEvent> {
        let Some(first) = self.owned.iter().position(|(id, _)| *id == owner) else {
            return Vec::new();
        };
        let mut ops = Vec::new();
        let tail = self.owned.split_off(first);
        for (id, event) in tail {
            if id == owner {
                ops.push(event);
            } else {
                self.owned.push((id, event));
            }
        }
        ops
    }

    pub(crate) fn take_maintenance(&mut self) -> (Vec<ResidencyEvent>, &'static str) {
        (
            std::mem::take(&mut self.maintenance),
            self.maintenance_cause,
        )
    }

    pub(crate) fn maintenance_len(&self) -> usize {
        self.maintenance.len()
    }

    /// Drop the events of an owner whose request ended without a journal
    /// (a fixture or follower) so a long-lived rank cannot grow without bound.
    pub(crate) fn forget(&mut self, owner: u64) {
        self.owned.retain(|(id, _)| *id != owner);
        self.stores.retain(|(id, _)| *id != owner);
    }
}

/// The Unix-microsecond timestamp every residency event carries. One clock
/// read per event, never per token.
pub(crate) fn now_us() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn arm_token(arm: Option<crate::prefix_cache::StateArm>) -> Option<&'static str> {
    arm.map(|arm| match arm {
        crate::prefix_cache::StateArm::Dense => "dense",
        crate::prefix_cache::StateArm::Speculative => "speculative",
    })
}

impl super::Serving {
    /// Build admission's sparse cache facts for a lane. `None` when the boot
    /// made no cache decision (prefix caching off): the event would say
    /// nothing the request summary does not already say.
    pub(crate) fn cache_admission_event(&self, lane: &super::Live) -> Option<AdmissionEvent> {
        let view = lane.prefix_view?;
        Some(AdmissionEvent {
            decision: view.decision,
            reason: view.reason,
            ticket: lane.prefix_ticket,
            prefix_slot: lane.resume.prefix_slot,
            snapshot_slot: lane.resume.snapshot_slot,
            restored_pages: (lane.resume.prefix_len / self.page_tokens.max(1)) as u64,
            reused_row: lane.resume.prefix_len > 0
                && lane.resume.prefix_slot == lane.resume.snapshot_slot,
            checkpoint_arm: arm_token(lane.checkpoint_arm),
            origin: lane.host_origin.map(hex::encode),
        })
    }

    /// Record one completed prefill's store decision. `owner` is the ledger
    /// owner started at admission; `reason` is the suppression gate when no
    /// entry was published.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cache_record_store(
        &mut self,
        owner: u64,
        stored: bool,
        reason: Option<&'static str>,
        slot: i64,
        span: usize,
        origin: Option<[u8; 32]>,
        duration_us: u64,
    ) {
        if owner == 0 || !self.cache_events.enabled() {
            return;
        }
        let pages = (span / self.page_tokens.max(1)) as u64;
        self.cache_events.record_store(
            owner,
            StoreEvent {
                outcome: if stored { "stored" } else { "suppressed" },
                reason,
                slot,
                span,
                pages,
                origin: origin.map(hex::encode),
                duration_us,
            },
        );
    }

    /// Submit one request's cache facts, in blocks that preserve every op. The
    /// `request_id` is exactly the summary's, so a reader joins the two events
    /// by id and block zero is the same turn.
    pub(crate) fn record_cache_event(
        &mut self,
        request_id: &str,
        session: Option<String>,
        admission: Option<AdmissionEvent>,
        owner: u64,
    ) {
        if owner == 0 || !self.cache_events.enabled() {
            return;
        }
        let ops = self.cache_events.take_owned(owner);
        let store = self.cache_events.take_store(owner);
        // A boot self-test request is internal traffic: its summary is already
        // suppressed, and its cache metadata must not enter the journal.
        if self
            .self_test
            .as_ref()
            .is_some_and(|state| state.window_active())
        {
            self.cache_events.forget(owner);
            return;
        }
        let Some(journal) = self.cache_events.journal() else {
            // The ledger says enabled, so a missing handle is a boot bug, not
            // a reason to lose a cut lane: keep the ops for the next seam.
            return;
        };
        if admission.is_none() && store.is_none() && ops.is_empty() {
            self.cache_events.forget(owner);
            return;
        }
        let mut admission = admission;
        let mut store = store;
        let mut session = session;
        let mut ops = ops.into_iter().peekable();
        let mut block = 0u32;
        loop {
            let residency: Vec<ResidencyEvent> = ops.by_ref().take(OPS_PER_EVENT).collect();
            let done = ops.peek().is_none();
            let event = RequestCacheEvent {
                rank: self.rank,
                request_id: request_id.to_owned(),
                // The id joins every block; the session and admission/store
                // facts belong only to block zero, moved rather than cloned.
                session: if block == 0 { session.take() } else { None },
                block,
                admission: admission.take(),
                store: store.take(),
                residency,
            };
            journal.submit("cache", event);
            block = block.saturating_add(1);
            if done {
                break;
            }
        }
        self.cache_events.forget(owner);
        self.flush_cache_maintenance();
    }

    /// Shorthand for the batch finalizer: the lane carries its own id, session
    /// and admission facts.
    pub(crate) fn record_lane_cache_event(&mut self, lane: &mut super::Live) {
        let admission = self.cache_admission_event(lane);
        let session = lane.session.take();
        self.record_cache_event(
            lane.chunk.id.as_str(),
            session,
            admission,
            lane.per_request.cache_owner,
        );
    }

    /// Submit maintenance ops that no request owned. The sweep's cause is the
    /// one the last policy path set; no request id is invented.
    pub(crate) fn flush_cache_maintenance(&mut self) {
        if self.cache_events.maintenance_len() == 0 {
            return;
        }
        // The ledger, unlike Metrics, stays installed during a batch decode.
        let Some(journal) = self.cache_events.journal() else {
            return;
        };
        let (ops, cause) = self.cache_events.take_maintenance();
        let mut rest = ops.into_iter();
        let mut block = 0u32;
        loop {
            let ops: Vec<_> = rest.by_ref().take(OPS_PER_EVENT).collect();
            journal.submit(
                "cache_maintenance",
                CacheMaintenanceEvent {
                    rank: self.rank,
                    block,
                    cause,
                    ops,
                },
            );
            block = block.saturating_add(1);
            if rest.len() == 0 {
                break;
            }
        }
    }
}

/// The single-path admission's sparse facts, for a request that has no `Live`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn admission_facts(
    view: Option<super::PrefixDecisionView>,
    ticket: Option<u64>,
    prefix_slot: i64,
    snapshot_slot: i64,
    restored_tokens: usize,
    checkpoint_arm: Option<crate::prefix_cache::StateArm>,
    origin: Option<[u8; 32]>,
    page_tokens: usize,
) -> Option<AdmissionEvent> {
    let view = view?;
    Some(AdmissionEvent {
        decision: view.decision,
        reason: view.reason,
        ticket,
        prefix_slot,
        snapshot_slot,
        restored_pages: (restored_tokens / page_tokens.max(1)) as u64,
        reused_row: restored_tokens > 0 && prefix_slot == snapshot_slot,
        checkpoint_arm: arm_token(checkpoint_arm),
        origin: origin.map(hex::encode),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(cause: &'static str) -> ResidencyEvent {
        ResidencyEvent {
            op: "evict",
            at_us: 1_000,
            cause,
            outcome: "cleared",
            origin: None,
            slot: 1,
            span: 32,
            pages: 2,
            bytes: Some(512),
            duration_us: 25,
            age_ms: Some(3),
            was_hit: Some(false),
            reply: Some(false),
            chained: Some(true),
        }
    }

    #[test]
    fn owners_keep_their_ops_apart_and_take_moves_them() {
        let mut events = CacheEvents::new(true, None);
        let a = events.begin_owner();
        events.push(op("capacity"));
        events.end_owner(a);
        let b = events.begin_owner();
        events.push(op("idle"));
        events.end_owner(b);
        assert_ne!(a, b);
        let taken = events.take_owned(a);
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].cause, "capacity");
        assert!(events.take_owned(a).is_empty(), "take is not a read");
        assert_eq!(events.take_owned(b)[0].cause, "idle");
    }

    #[test]
    fn a_disabled_ledger_allocates_no_owner_and_keeps_nothing() {
        let mut events = CacheEvents::new(false, None);
        let owner = events.begin_owner();
        assert_eq!(owner, 0);
        events.push(op("capacity"));
        events.record_store(
            0,
            StoreEvent {
                outcome: "stored",
                reason: None,
                slot: 2,
                span: 64,
                pages: 4,
                origin: None,
                duration_us: 1,
            },
        );
        assert_eq!(events.maintenance_len(), 0);
        assert!(events.take_owned(0).is_empty());
    }

    #[test]
    fn a_store_reason_is_taken_once_by_its_owner() {
        let mut events = CacheEvents::new(true, None);
        let owner = events.begin_owner();
        events.record_store(
            owner,
            StoreEvent {
                outcome: "suppressed",
                reason: Some("equal_span"),
                slot: 4,
                span: 128,
                pages: 8,
                origin: None,
                duration_us: 12,
            },
        );
        let store = events.take_store(owner).expect("the owner's store");
        assert_eq!(store.reason, Some("equal_span"));
        assert!(events.take_store(owner).is_none());
    }

    #[test]
    fn an_unfinished_owner_is_swept_before_the_ledger_grows_without_bound() {
        let mut events = CacheEvents::new(true, None);
        let mut owners = Vec::new();
        for _ in 0..(4 * OPS_PER_EVENT / OPS_PER_EVENT + 2) {
            let owner = events.begin_owner();
            for _ in 0..OPS_PER_EVENT {
                events.push(op("idle"));
            }
            events.end_owner(owner);
            owners.push(owner);
        }
        // The newest owner is retained; the ledger is bounded by the sweep
        // (the last admission may push one block before the next sweep).
        assert!(events.owned.len() <= 5 * OPS_PER_EVENT);
        assert!(!events.take_owned(*owners.last().unwrap()).is_empty());
    }

    #[test]
    fn take_owned_preserves_interleaved_fifo_order_and_remaining_events() {
        let mut events = CacheEvents::new(true, None);
        let a = events.begin_owner();
        events.end_owner(a);
        let b = events.begin_owner();
        events.end_owner(b);
        let c = events.begin_owner();
        events.end_owner(c);

        for round in 0..10i64 {
            for (owner, base) in [(a, 100), (b, 200), (c, 300)] {
                let mut ev = op("capacity");
                ev.slot = base + round;
                events.push_for(Some(owner), ev);
            }
        }
        // Missing owner is a no-op.
        assert!(events.take_owned(999).is_empty());
        let taken_b: Vec<i64> = events.take_owned(b).into_iter().map(|e| e.slot).collect();
        assert_eq!(taken_b, (200..210).collect::<Vec<_>>());
        assert!(events.take_owned(b).is_empty());

        let taken_a: Vec<i64> = events.take_owned(a).into_iter().map(|e| e.slot).collect();
        assert_eq!(taken_a, (100..110).collect::<Vec<_>>());

        let taken_c: Vec<i64> = events.take_owned(c).into_iter().map(|e| e.slot).collect();
        assert_eq!(taken_c, (300..310).collect::<Vec<_>>());
        assert!(events.owned.is_empty());
    }
}
