//! Freeze one scoped chat lookup before rank fanout. Requests retain only the
//! selected messages and tools, never the entire store or rank-local pin state.

use super::*;
use crate::rank_group::continuation_clock::WorldContinuationClock;
use std::sync::atomic::AtomicU64;
use std::sync::{OnceLock, Weak};

pub(crate) const READ_HEADER: &str = "X-Ember-Continuation-Read";

#[derive(Clone)]
pub(crate) enum Dispatch {
    Pending(String),
    Held(Arc<Read>),
}

#[derive(Default, Debug)]
pub(crate) struct Reads {
    authority: OnceLock<Weak<ContinuationStore>>,
    next: AtomicU64,
    live: Mutex<HashMap<u64, Weak<Read>, crate::serve::SlotBuildHasher>>,
}

#[derive(Clone)]
pub(super) struct Prefix {
    pub(super) messages: Arc<MessageNode>,
    pub(super) tools: Option<Arc<[Value]>>,
    pub(super) salt: Option<String>,
    pub(super) token_count: u64,
    pub(super) routing: Arc<ContinuationRouting>,
}

pub(crate) struct Read {
    ticket: u64,
    clock: Arc<WorldContinuationClock>,
    scope: String,
    key: String,
    // A miss is frozen too: creation after dispatch must not change a 404.
    prefix: Option<Prefix>,
}

pub(crate) fn scope_from_headers(headers: &[(String, String)]) -> String {
    let field = |name: &str| {
        headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.trim())
    };
    super::super::files::scope_from_values(field("x-api-key"), field("authorization"))
}

impl std::fmt::Debug for Read {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Read")
            .field("ticket", &self.ticket)
            .finish_non_exhaustive()
    }
}

impl Reads {
    /// Hold the dispatch while a rank job or worker is queued independently
    /// of the client socket. No registry lock survives the handoff.
    pub(crate) fn acquire(&self, headers: &str) -> Option<Arc<Read>> {
        let ticket = crate::serve::header_value(headers, READ_HEADER)?
            .parse::<u64>()
            .ok()?;
        self.live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&ticket)?
            .upgrade()
    }

    /// Read-only DP-EP routing lookup against rank 0's authority store.
    /// Never mutates store LRU order or purges expired entries.
    pub(crate) fn lookup_routing(
        &self,
        key: &str,
        headers: &[(String, String)],
        now_ms: u64,
    ) -> Option<Arc<ContinuationRouting>> {
        let scope = scope_from_headers(headers);
        self.authority
            .get()
            .and_then(Weak::upgrade)
            .and_then(|store| store.lookup_routing(key, &scope, now_ms))
    }
}

impl Drop for Read {
    fn drop(&mut self) {
        self.clock
            .reads
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.ticket);
    }
}

impl ContinuationStore {
    pub(crate) fn register_authority(self: &Arc<Self>) {
        if let Some(clock) = &self.world_clock {
            assert!(
                clock.reads.authority.set(Arc::downgrade(self)).is_ok(),
                "duplicate rank zero continuation store"
            );
        }
    }

    fn lookup_prefix(&self, key: &str, scope: &str, now_ms: u64) -> Option<Prefix> {
        let inner = self.lock();
        let rec = inner.resolve_scoped(key, scope, now_ms)?;
        Some(Prefix {
            messages: Arc::clone(&rec.messages),
            tools: rec.tools.as_ref().map(|t| Arc::clone(&t.values)),
            salt: rec.cache_salt_raw.clone(),
            token_count: rec.token_count as u64,
            routing: Arc::clone(&rec.routing),
        })
    }

    /// Read-only lookup of precomputed DP-EP routing metadata for `key`.
    /// Never mutates `crud_seq` or purges expired records so multi-rank CRUD
    /// determinism stays exact.
    pub(crate) fn lookup_routing(
        &self,
        key: &str,
        scope: &str,
        now_ms: u64,
    ) -> Option<Arc<ContinuationRouting>> {
        let inner = self.lock();
        let rec = inner.resolve_scoped(key, scope, now_ms)?;
        Some(Arc::clone(&rec.routing))
    }

    pub(super) fn chat_prefix(
        &self,
        key: &str,
        scope: &str,
        now_ms: u64,
        headers: &str,
    ) -> Option<Prefix> {
        if let Some(clock) = &self.world_clock {
            if let Some(ticket) = crate::serve::header_value(headers, READ_HEADER) {
                let ticket = ticket.parse::<u64>().ok()?;
                // Release the map lock before dropping a possibly last Arc.
                let read = clock
                    .reads
                    .live
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get(&ticket)?
                    .upgrade()?;
                if read.scope != scope || read.key != key {
                    return None;
                }
                return read.prefix.clone();
            }
        }
        self.lookup_prefix(key, scope, now_ms)
    }
}

impl Dispatch {
    /// Return the frozen continuation routing metadata if already snapped, or
    /// perform a read-only lookup against rank 0's authority store when pending.
    ///
    /// A frozen `Held` miss (`prefix: None`) stays `None` and never re-queries
    /// the authority store.
    pub(crate) fn routing_or_lookup(
        &self,
        clock: &WorldContinuationClock,
        headers: &[(String, String)],
        now_ms: u64,
    ) -> (bool, Option<Arc<ContinuationRouting>>) {
        match self {
            Self::Held(read) => (
                true,
                read.prefix
                    .as_ref()
                    .map(|prefix| Arc::clone(&prefix.routing)),
            ),
            Self::Pending(key) => (false, clock.reads.lookup_routing(key, headers, now_ms)),
        }
    }

    /// The proxy already decoded the top-level key while computing affinity.
    /// Use the same first-header scope as rank admission, never its routing hash.
    pub(crate) fn freeze(
        &mut self,
        clock: &Arc<WorldContinuationClock>,
        headers: &[(String, String)],
        now_ms: u64,
    ) -> u64 {
        let key = match self {
            Self::Held(read) => return read.ticket,
            Self::Pending(key) => std::mem::take(key),
        };
        let scope = scope_from_headers(headers);
        let prefix = clock
            .reads
            .authority
            .get()
            .and_then(Weak::upgrade)
            .and_then(|store| store.lookup_prefix(&key, &scope, now_ms));
        let ticket = clock.reads.next.fetch_add(1, Ordering::Relaxed);
        let read = Arc::new(Read {
            ticket,
            clock: Arc::clone(clock),
            scope,
            key,
            prefix,
        });
        clock
            .reads
            .live
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(ticket, Arc::downgrade(&read));
        *self = Self::Held(read);
        ticket
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatched_hits_and_misses_survive_rebinding_until_last_transport_drop() {
        let clock = Arc::new(WorldContinuationClock::new());
        let leader = Arc::new(ContinuationStore::new(Some(Arc::clone(&clock))));
        leader.register_authority();
        let peer = ContinuationStore::new(Some(Arc::clone(&clock)));
        let headers = vec![
            ("X-API-Key".into(), "first".into()),
            ("x-api-key".into(), "second".into()),
        ];
        let scope = crate::serve::files::scope("Authorization: Bearer first\r\n");
        let create = |text: &str| {
            leader
                .create_or_append(
                    &json!({"name":"root","messages":[{"role":"user","content":text}],
                "tools":[{"name":text}],"cache_salt":text}),
                    None,
                    &scope,
                    "",
                    1000,
                    |_, _, _, _, _| PinBasis::default(),
                )
                .unwrap();
        };
        let mut miss = Dispatch::Pending("root".into());
        let missing = format!("{READ_HEADER}: {}\r\n", miss.freeze(&clock, &headers, 1000));
        create("before");
        let mut hit = Dispatch::Pending("root".into());
        let ticket = hit.freeze(&clock, &headers, 1000);
        let held = format!("{READ_HEADER}: {ticket}\r\n");
        let mut retry = hit.clone();
        drop(hit);
        leader.delete("root", &scope, 1000).unwrap();
        create("after");
        assert_eq!(retry.freeze(&clock, &headers, 1000), ticket);
        let delta =
            || json!({"continuation_id":"root","messages":[{"role":"user","content":"suffix"}]});
        for rank in [leader.as_ref(), &peer] {
            let mut req = delta();
            assert!(rank
                .expand_chat_request(&mut req, &scope, &held, 2000)
                .unwrap());
            assert_eq!(req["messages"][0]["content"], "before");
            assert_eq!(req["messages"][1]["content"], "suffix");
            assert_eq!(req["tools"][0]["name"], "before");
            assert_eq!(req["cache_salt"], "before");
            assert_eq!(
                rank.expand_chat_request(&mut delta(), &scope, &missing, 2000)
                    .unwrap_err()
                    .status,
                404
            );
            assert_eq!(
                rank.expand_chat_request(&mut delta(), "different", &held, 2000)
                    .unwrap_err()
                    .status,
                404
            );
        }
        use crate::serve::PendingPermit;
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let mut queued = PendingPermit::acquire(&COUNT, 1).unwrap();
        queued.continuation = clock.reads.acquire(&held);
        let worker = queued.continuation.clone();
        drop(retry);
        drop(miss);
        let dispatched = queued.into_read().unwrap();
        assert_eq!(COUNT.load(Ordering::SeqCst), 0);
        let other = PendingPermit::acquire(&COUNT, 1).unwrap();
        let requeued = PendingPermit::retry(dispatched);
        let batch = requeued.into_read().unwrap();
        assert_eq!(COUNT.load(Ordering::SeqCst), 1);
        drop(other);
        let mut late = delta();
        peer.expand_chat_request(&mut late, &scope, &held, 2000)
            .unwrap();
        assert_eq!(late["messages"][0]["content"], "before");
        drop(worker);
        let mut inline = delta();
        leader
            .expand_chat_request(&mut inline, &scope, &held, 2000)
            .unwrap();
        assert_eq!(inline["messages"][0]["content"], "before");
        drop(batch);
        assert!(clock.reads.live.lock().unwrap().is_empty());
        assert_eq!(
            leader
                .expand_chat_request(&mut delta(), &scope, &held, 2000)
                .unwrap_err()
                .status,
            404
        );
        let mut next = delta();
        leader
            .expand_chat_request(&mut next, &scope, "", 2000)
            .unwrap();
        assert_eq!(next["messages"][0]["content"], "after");
    }
}
