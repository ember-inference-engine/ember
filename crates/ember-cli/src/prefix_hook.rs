//! The prefix-reuse **hook**: the runtime-facing state machine of `docs/68`.
//!
//! `prefix_cache` owns the rules (identity, wholeness, endpoint, the row and page
//! audits, the ring and the generations). This module owns the *lifecycle* a
//! runtime drives: a request asks once (`admit`), the runtime reports what it
//! actually did (`hit` or `miss`), and entries leave the cache by an explicit
//! `evict` while an abandoned grant leaves by `release`.
//!
//! It is pure and deterministic: every transition is driven by a caller event and
//! the pool's own tick, never by wall-clock time, and an event that violates the
//! contract is **refused with a fault, not ignored**. A hit ticket naming an entry
//! that was evicted or released in the meantime is the canonical case: the
//! runtime must not restore it, and this module says so.
//!
//! The serving patch in `docs/receipts/prefix-integration/` is the only caller
//! until the integration window lands; until then every entry point is exercised
//! by this module's tests (`docs/68` §11 has the clause → code → test map).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};

use crate::contract_stage::Resume;
use crate::prefix_cache::{
    audit_pages, audit_row, Capabilities, ContinuationMode, Endpoint, Geometry, Path, Pool,
    PrefixIdentity, Prompt, Refusal, Request, RowAliasing, RowRoleError, SoundTable, StoreOutcome,
};

/// A request's handle on its admission decision. Monotonic, never reused.
pub type Ticket = u64;
/// A stored entry's handle. Monotonic, never reused, so an id cannot alias a
/// later entry that happens to reuse the row.
pub type EntryId = u64;

/// Closed tickets retained as tombstones. A ticket registry that only appends
/// is a production memory leak in a long-lived server (one node per request);
/// the tombstone window keeps the recent "ticket already closed" fault without
/// letting the map grow without bound. Open tickets are never pruned.
const TICKET_TOMBSTONES: usize = 4096;

/// Closed entry tombstones retained. Mirrors `TICKET_TOMBSTONES`: an entry id is
/// useful to a caller only while the ticket that named it is still in the
/// registry, so the entry registry uses the same window. Live entries and every
/// entry a retained ticket names are never candidates (a hit ticket may be
/// reported after any number of later stores); a very high number of open
/// tickets therefore bounds the registry by admission, exactly as it does for
/// tickets.
const ENTRY_TOMBSTONES: usize = 4096;

/// Whole pages a confirmed restored span covers at a page width: the same
/// `ceil` accounting `Entry::pages` uses, but computed from the hit's confirmed
/// span rather than the prompt's requested length.
fn pages_for_span(tokens: usize, page_tokens: u32) -> u64 {
    (tokens as u64).div_ceil(page_tokens.max(1) as u64)
}

/// Which decision a ticket carries. A hit ticket may only be reported as a hit;
/// a fresh ticket may only be reported as a miss (I4 is structural here).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TicketKind {
    Hit,
    Fresh,
}

/// A ticket's lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TicketState {
    /// The admission decision is out; the runtime has not reported back.
    Open,
    /// The restore ran (`hit`).
    Hit,
    /// The full prefill ran and the store was considered (`miss`).
    Missed,
    /// The runtime abandoned the grant (`release`); nothing was executed.
    Released,
}

/// An entry's lifecycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryState {
    /// In the table and restorable.
    Live,
    /// Gone from the table (`evict`, or the ring reused its row).
    Evicted,
    /// The table dropped it without the runtime saying so (a snapshot write
    /// invalidated it). Treated exactly like `Evicted` for every hook event.
    Invalidated,
}

/// The grant an admission hands the runtime.
///
/// `Debug + Clone` only: it carries `contract_stage::Resume`, which derives
/// neither `PartialEq` nor `Eq` (a program-owned type). Tests compare its fields.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct Grant {
    pub ticket: Ticket,
    pub kind: TicketKind,
    /// `Some` on a hit: exactly what `contract_stage::ladder` stages.
    pub resume: Option<Resume>,
    /// Tokens the cached state holds (0 on a fresh grant).
    pub prefix_len: usize,
    /// The row this request's own snapshots write.
    pub snapshot_slot: i64,
    /// The request-row generation this request claims.
    pub generation: i64,
    /// The live state row for this request's path (`docs/68` §9.3).
    pub state_slot: i64,
    /// `Some` on a hit: the entry the restore reads.
    pub entry: Option<EntryId>,
    /// Why this grant is fresh rather than a hit (a miss's reason, for metrics).
    /// `None` on a hit. A refusal is a full prefill, not an error — only
    /// `ContextLimit` and `NoSuchLane` come back as [`Admission::Refused`],
    /// because those are the caller's to answer.
    pub refusal: Option<Refusal>,
}

/// The answer to `admit`. A refusal is a full prefill, never an error.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum Admission {
    Granted(Grant),
    Refused(Refusal),
}

/// What `hit` confirms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HitRecord {
    pub ticket: Ticket,
    pub prefix_len: usize,
    pub entry: EntryId,
}

/// What `miss` left behind. `stored` is `Some` only for `StoreOutcome::Stored`;
/// every other outcome is the reason the store was suppressed (H5), which a
/// runtime can publish as `prefix_store_suppressed{reason}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissRecord {
    pub ticket: Ticket,
    pub outcome: StoreOutcome,
    pub entry: Option<EntryId>,
    /// The span the entry advertises, when one was stored.
    pub span: usize,
}

/// A stable, read-only snapshot of the hook's decisions and lifecycle.
///
/// Counters move only when the corresponding transition **succeeds**: `hits`
/// counts confirmed restores, not hit admission decisions; `misses` counts
/// completed prefills, not fresh admissions; and an abandoned grant is counted
/// in `releases`, never as a hit or miss. Taking a snapshot clones the values —
/// it never borrows or exposes the hook's mutable state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixMetrics {
    /// Restores confirmed by `hit`. A hit ticket that is released or faults is
    /// not counted here.
    pub hits: u64,
    /// Completed prefills reported by `miss`, whatever the store outcome.
    pub misses: u64,
    /// Every admission that did not grant a hit, by stable [`Refusal`] or
    /// policy label: cache bypasses that still receive a fresh ticket
    /// (`identity`, `mtp`, `image_identity`, `batch_restore`, `stale_row`,
    /// `aliased_pages`, the PX3 policy codes) and the caller's own refusals
    /// (`context_limit`, `no_such_lane`).
    pub refusals: BTreeMap<&'static str, u64>,
    /// Administrative bypasses ([`crate::prefix_policy::Decision::Bypass`])
    /// among `refusals`. The table-backed [`PrefixHook`] never sets it (it has
    /// no policy); the serving adapter does.
    pub bypasses: u64,
    /// Tokens in confirmed restored spans. An admission alone never adds here.
    pub reused_tokens: u64,
    /// Whole pages those confirmed spans cover at the entry's own page width,
    /// `ceil(tokens / page_tokens)`.
    pub reused_pages: u64,
    /// Entries the table actually accepted (`StoreOutcome::Stored`). A
    /// suppressed store is a completed miss but not a store.
    pub stores: u64,
    /// Successful explicit `evict` transitions and capacity victims. Row/page
    /// ownership invalidation (a reused snapshot row, a write into stored bytes)
    /// is **not** an eviction and is counted in `invalidations` instead
    /// (docs/88); `live_entries` still reflects it.
    pub evictions: u64,
    /// Entries removed because their **stored bytes were overwritten** — the
    /// same snapshot row reused, a fresh/restore/snapshot write into their
    /// stored prefix, or ring reclaim. These are not policy choices and are not
    /// in `evictions`; they are published so ownership churn cannot hide behind
    /// a hit-rate or live-entry gauge.
    pub invalidations: u64,
    /// `--reply-continue` decode-end leaves removed, by the path that took
    /// them (`superseded`, `reply_row`, `capacity`, `budget`, `idle` also move
    /// `evictions`; `ring` and `lease` also move `invalidations`). Counted
    /// beside those totals, never instead of them, so the exact-checkpoint
    /// share of `evictions` is `evictions` minus the evicting reasons here.
    pub reply_evictions: BTreeMap<&'static str, u64>,
    /// Chain rows that left the cache under pressure, by kind
    /// (`reply_leaf`, `exact_boundary`, `shared_head`): the stored-never-used
    /// account's denominator (docs/1049-reply-continue.md §3). A merge counts
    /// the interior it released; an ownership invalidation that merely
    /// overwrites bytes does not reach here.
    pub row_evictions: BTreeMap<&'static str, u64>,
    /// Of those, the rows no restore ever admitted from (`was_hit` false):
    /// the stored-never-used numerator, published as
    /// `ember_prefix_rows_evicted_unused_total{kind}`.
    pub row_evictions_unused: BTreeMap<&'static str, u64>,
    /// Every reply leaf whose row and pages were released, whatever the path:
    /// the named reasons above plus any path that names none (an
    /// invalidated parent's subtree, a replaced lineage).
    pub reply_released: u64,
    /// Open grants abandoned by `release`, without executing a hit or miss.
    pub releases: u64,
    /// Every event refused with a [`HookFault`]. Faults never close a ticket
    /// and never count as a hit, miss, store or release. The one fault that
    /// also invalidates an entry (`hit` re-audit) still moves `live_entries`.
    pub hook_faults: u64,
    /// Entries currently restorable (hook state `EntryState::Live`).
    pub live_entries: u64,
    /// Tickets issued and not yet closed by `hit`, `miss` or `release`.
    pub open_tickets: u64,
    /// Pages this layer has pinned or leased, when it owns that state. It does
    /// not: `None` is the clearly named unavailable gauge, never a fake zero.
    /// The serving integration's page-lease gauge is authoritative.
    pub pinned_pages: Option<u64>,
}

/// A caller event that violates the contract. Every one leaves the hook's state
/// unchanged: a refused event is not a partial transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HookFault {
    /// No ticket was ever issued with this id.
    UnknownTicket(Ticket),
    /// No entry with this id is known: it was never stored, or its tombstone
    /// aged out of the bounded entry registry (`ENTRY_TOMBSTONES`).
    UnknownEntry(EntryId),
    /// The ticket was already closed by another event.
    TicketClosed { ticket: Ticket, state: TicketState },
    /// The event does not belong to this ticket's kind (`hit` on a fresh ticket,
    /// `miss` on a hit ticket). This is how I4 is enforced structurally: there is
    /// no path from a hit ticket to a store.
    NotThatKind {
        ticket: Ticket,
        kind: TicketKind,
        event: &'static str,
    },
    /// The ticket is open, but the entry it names is no longer restorable.
    EntryNotLive { entry: EntryId, state: EntryState },
    /// The entry left the cache before this event.
    EntryAlreadyGone { entry: EntryId, state: EntryState },
    /// The table granted a hit off an entry this hook did not issue. Only a bug
    /// can produce it (the hook is the only writer), so it is loud rather than
    /// dropped.
    UnregisteredEntry { slot: i64, span: usize },
}

impl Admission {
    /// The refusal a caller has to answer, if any (tests and metrics).
    #[allow(dead_code)]
    pub fn into_refusal(self) -> Option<Refusal> {
        match self {
            Admission::Refused(r) => Some(r),
            Admission::Granted(_) => None,
        }
    }
}

impl std::fmt::Display for HookFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HookFault::UnknownTicket(t) => write!(f, "no ticket {t}"),
            HookFault::UnknownEntry(e) => write!(f, "no entry {e}"),
            HookFault::TicketClosed { ticket, state } => {
                write!(f, "ticket {ticket} is already {state:?}")
            }
            HookFault::NotThatKind {
                ticket,
                kind,
                event,
            } => {
                write!(
                    f,
                    "ticket {ticket} is a {kind:?} ticket; {event} does not apply"
                )
            }
            HookFault::EntryNotLive { entry, state } => {
                write!(f, "entry {entry} is {state:?}, so it cannot be restored")
            }
            HookFault::EntryAlreadyGone { entry, state } => {
                write!(f, "entry {entry} is already {state:?}")
            }
            HookFault::UnregisteredEntry { slot, span } => write!(
                f,
                "the table granted a hit off row {slot} span {span}, which this hook never issued"
            ),
        }
    }
}

impl std::error::Error for HookFault {}

#[derive(Debug)]
struct TicketSlot {
    kind: TicketKind,
    state: TicketState,
    /// The entry a hit ticket reads (and the entry a miss ticket creates).
    entry: Option<EntryId>,
    /// The admitted prompt, kept so `miss` can store against the same identity.
    prompt: Prompt,
    /// The continuation mode the ticket admitted under, stamped on the entry a
    /// miss stores (`Request::mode`).
    mode: ContinuationMode,
    /// What the grant said, so the events report against it.
    prefix_len: usize,
    snapshot_slot: i64,
    generation: i64,
}

#[derive(Debug)]
struct EntrySlot {
    state: EntryState,
    slot: i64,
    span: usize,
    /// The exact identity the table stored: ring reuse by a *different* prompt
    /// of the same length leaves `(slot, span)` unchanged, so the lifecycle has
    /// to compare what the row actually holds, not just how long it is.
    identity: PrefixIdentity,
    /// The row generation and the pool tick of the snapshot, re-audited at
    /// `hit`: the pool is re-read on every event (H7), never remembered.
    generation: i64,
    tick: u64,
}

/// The runtime's cache hook (`docs/68` §9-§11).
///
/// One instance per boot. It owns the [`SoundTable`] and a monotonic ticket and
/// entry registry; the pool (`&dyn Pool`) is passed to the events that need it
/// rather than stored, so the hook never holds device state.
#[derive(Debug)]
#[allow(dead_code)]
pub struct PrefixHook {
    table: SoundTable,
    caps: Capabilities,
    tickets: HashMap<Ticket, TicketSlot>,
    /// Closed ticket ids in a min-heap so tombstone eviction pops the oldest
    /// closed ticket in O(log N) with O(1) push on monotonic closes.
    closed_tickets: BinaryHeap<Reverse<Ticket>>,
    entries: HashMap<EntryId, EntrySlot>,
    /// Live entry ids in ascending id order so `admit` and `reconcile` visit
    /// only live entries rather than scanning up to `ENTRY_TOMBSTONES` dead rows.
    live_entries: BTreeSet<EntryId>,
    /// Retained ticket reference counts per entry id.
    entry_refs: HashMap<EntryId, usize>,
    /// Dead (`Evicted` / `Invalidated`) entries with zero retained ticket
    /// referents, ordered by ascending id for O(log N) tombstone pruning.
    unreferenced_dead: BTreeSet<EntryId>,
    next_ticket: Ticket,
    next_entry: EntryId,
    /// Incremental counters and gauges. Every mutation goes through the same
    /// state transitions the events perform; `metrics` returns only a clone.
    counters: PrefixMetrics,
}

#[allow(dead_code)]
impl PrefixHook {
    /// A hook over a boot's geometry (H0). Fails exactly when the geometry
    /// cannot be served — an overlapping or too-small ring.
    pub fn new(geometry: &Geometry, aliasing: RowAliasing) -> Result<Self, RowRoleError> {
        Ok(Self {
            table: SoundTable::from_geometry(geometry, aliasing)?,
            caps: Capabilities::default(),
            tickets: HashMap::new(),
            closed_tickets: BinaryHeap::new(),
            entries: HashMap::new(),
            live_entries: BTreeSet::new(),
            entry_refs: HashMap::new(),
            unreferenced_dead: BTreeSet::new(),
            next_ticket: 1,
            next_entry: 1,
            counters: PrefixMetrics::default(),
        })
    }

    /// A read-only snapshot of the hook's decision and lifecycle counters.
    ///
    /// The counters are maintained at the transition sites, so a snapshot is a
    /// clone of the current values, not a re-derivation from mutable state.
    pub fn metrics(&self) -> PrefixMetrics {
        self.counters.clone()
    }

    /// The capabilities the store consults. Defaults to none proven.
    pub fn with_capabilities(mut self, caps: Capabilities) -> Self {
        self.caps = caps;
        self
    }

    /// The underlying table (tests and metrics; not a second mutation path).
    pub fn table(&self) -> &SoundTable {
        &self.table
    }

    /// A ticket's state, for metrics and tests.
    pub fn ticket_state(&self, ticket: Ticket) -> Option<TicketState> {
        self.tickets.get(&ticket).map(|t| t.state)
    }

    /// An entry's state, for metrics and tests.
    pub fn entry_state(&self, entry: EntryId) -> Option<EntryState> {
        self.entries.get(&entry).map(|e| e.state)
    }

    /// The most recent entry a ticket created or read.
    pub fn ticket_entry(&self, ticket: Ticket) -> Option<EntryId> {
        self.tickets.get(&ticket).and_then(|t| t.entry)
    }

    /// **Event: `admit`.** Ask the cache what this request may reuse, issuing the
    /// ticket the later events report against. A refusal is a legal answer and
    /// issues no ticket.
    pub fn admit(
        &mut self,
        prompt: &Prompt,
        budget: u32,
        path: Path,
        req: Request,
        pool: &dyn Pool,
    ) -> Result<Admission, HookFault> {
        let result = self.admit_event(prompt, budget, path, req, pool);
        self.account_fault(result)
    }

    fn admit_event(
        &mut self,
        prompt: &Prompt,
        budget: u32,
        path: Path,
        req: Request,
        pool: &dyn Pool,
    ) -> Result<Admission, HookFault> {
        match self
            .table
            .admit(prompt, budget, path, req, &self.caps, pool)
        {
            // A hit-time cache refusal is a *miss*: the runtime prefills and the
            // hook still owes it a row and a generation. Only the two refusals the
            // caller must answer itself stop the request here.
            Err(refusal @ (Refusal::ContextLimit | Refusal::NoSuchLane { .. })) => {
                self.note_refusal(refusal);
                Ok(Admission::Refused(refusal))
            }
            Err(reason) => {
                // `alloc_slot` can drop the entry that owns the row it hands
                // out, so reconcile after it: the live-entry gauge must match
                // the hook's state at the end of every event.
                let snapshot_slot = self.table.alloc_slot();
                let generation = self.table.next_generation();
                self.reconcile();
                let ticket = self.issue(
                    TicketKind::Fresh,
                    prompt,
                    req,
                    None,
                    0,
                    snapshot_slot,
                    generation,
                );
                self.note_refusal(reason);
                Ok(Admission::Granted(Grant {
                    ticket,
                    kind: TicketKind::Fresh,
                    resume: None,
                    prefix_len: 0,
                    snapshot_slot,
                    generation,
                    state_slot: path.state_slot(),
                    entry: None,
                    refusal: Some(reason),
                }))
            }
            Ok(hit) => {
                self.reconcile();
                let entry = match hit.prefix_len {
                    0 => None,
                    len => {
                        let found = self.live_entries.iter().copied().find(|id| {
                            let e = &self.entries[id];
                            e.slot == hit.prefix_slot && e.span == len
                        });
                        match found {
                            Some(id) => Some(id),
                            None => {
                                return Err(HookFault::UnregisteredEntry {
                                    slot: hit.prefix_slot,
                                    span: len,
                                })
                            }
                        }
                    }
                };
                let ticket = self.issue(
                    if entry.is_some() {
                        TicketKind::Hit
                    } else {
                        TicketKind::Fresh
                    },
                    prompt,
                    req,
                    entry,
                    hit.prefix_len,
                    hit.snapshot_slot,
                    hit.generation,
                );
                let state_slot = hit.state_slot;
                let refusal = None;
                let grant = Grant {
                    ticket,
                    kind: if entry.is_some() {
                        TicketKind::Hit
                    } else {
                        TicketKind::Fresh
                    },
                    resume: entry.map(|_| hit.resume()),
                    prefix_len: hit.prefix_len,
                    snapshot_slot: hit.snapshot_slot,
                    generation: hit.generation,
                    state_slot,
                    entry,
                    refusal,
                };
                Ok(Admission::Granted(grant))
            }
        }
    }

    /// **Event: `hit`.** The runtime restored the entry and prefilled only the
    /// suffix. Refused if the ticket is not an open hit ticket or its entry is no
    /// longer live (evicted, invalidated or released in the meantime).
    pub fn hit(&mut self, ticket: Ticket, pool: &dyn Pool) -> Result<HitRecord, HookFault> {
        let result = self.hit_event(ticket, pool);
        self.account_fault(result)
    }

    fn hit_event(&mut self, ticket: Ticket, pool: &dyn Pool) -> Result<HitRecord, HookFault> {
        let slot = self.open_ticket(ticket, TicketKind::Hit, "hit")?;
        let entry = slot.entry.ok_or(HookFault::NotThatKind {
            ticket,
            kind: TicketKind::Fresh,
            event: "hit",
        })?;
        // The entry must still be restorable *and* the row must still hold it:
        // the pool is re-read here, not remembered from admission.
        let live = self.entries.get(&entry).map(|e| e.state);
        match live {
            Some(EntryState::Live) => {}
            Some(state) => return Err(HookFault::EntryNotLive { entry, state }),
            None => return Err(HookFault::UnknownEntry(entry)),
        }
        // The pool is re-read here too: a row whose contents moved since
        // admission is not a restore, and the caller hears about it. Comparing
        // `(slot, span)` alone let a different same-length prompt that reused
        // the row confirm the old entry; compare the stored identity, then the
        // row's `(consumed, generation)` and the pages under it against the
        // pool the runtime passes.
        let (slot, span, identity, generation, tick) = {
            let e = &self.entries[&entry];
            (e.slot, e.span, e.identity.clone(), e.generation, e.tick)
        };
        let still_stored = self
            .table
            .entries()
            .iter()
            .any(|e| e.slot == slot && e.identity == identity);
        let pool_agrees = audit_row(pool, slot, span, generation).is_ok()
            && audit_pages(pool, span, identity.page_tokens, tick).is_ok();
        if !still_stored || !pool_agrees {
            self.mark_entry_dead(entry, EntryState::Invalidated);
            self.counters.live_entries -= 1;
            self.counters.invalidations += 1;
            return Err(HookFault::EntryNotLive {
                entry,
                state: EntryState::Invalidated,
            });
        }
        let prefix_len = self.tickets[&ticket].prefix_len;
        self.tickets.get_mut(&ticket).expect("checked").state = TicketState::Hit;
        self.closed_tickets.push(Reverse(ticket));
        self.counters.hits += 1;
        self.counters.open_tickets -= 1;
        self.counters.reused_tokens += prefix_len as u64;
        self.counters.reused_pages += pages_for_span(prefix_len, identity.page_tokens);
        Ok(HitRecord {
            ticket,
            prefix_len,
            entry,
        })
    }

    /// **Event: `miss`.** The runtime prefilled the whole prompt and reports what
    /// its ladder left. The store runs here, against the admitted identity, and
    /// its outcome is reported verbatim (`StoreOutcome`); only a `Stored` outcome
    /// creates an entry id. A hit ticket cannot reach this (I4, structurally).
    pub fn miss(
        &mut self,
        ticket: Ticket,
        endpoint: Endpoint,
        pool: &dyn Pool,
    ) -> Result<MissRecord, HookFault> {
        let result = self.miss_event(ticket, endpoint, pool);
        self.account_fault(result)
    }

    fn miss_event(
        &mut self,
        ticket: Ticket,
        endpoint: Endpoint,
        pool: &dyn Pool,
    ) -> Result<MissRecord, HookFault> {
        let slot = self.open_ticket(ticket, TicketKind::Fresh, "miss")?;
        let prompt = slot.prompt.clone();
        let mode = slot.mode;
        let generation = slot.generation;
        let snapshot_slot = slot.snapshot_slot;
        let outcome = self.table.record(
            &prompt,
            snapshot_slot,
            generation,
            endpoint,
            Request {
                resumed: false,
                mode,
            },
            // The hook predates the arm split and its tickets carry only the
            // mode, so this model derives the arm the mode implies. The
            // serving adapter that production uses names the staged arm
            // explicitly (`Serving::prefix_store` -> `StateArm`); when this
            // hook is wired, the arm becomes a `Request` field (docs/442 §4.3).
            crate::prefix_cache::StateArm::staged(mode == ContinuationMode::Mtp),
            &self.caps,
            pool,
        );
        let entry = if outcome == StoreOutcome::Stored {
            // `record` pushed the entry it accepted; register that exact one, so
            // the lifecycle holds the identity and tick the store audited.
            let stored = self
                .table
                .entries()
                .front()
                .filter(|e| e.slot == snapshot_slot)
                .unwrap_or_else(|| {
                    self.table
                        .entries()
                        .iter()
                        .find(|e| e.slot == snapshot_slot)
                        .expect("Stored names a table entry")
                })
                .clone();
            Some(self.register(&stored))
        } else {
            None
        };
        let prev_entry = {
            let t = self.tickets.get_mut(&ticket).expect("checked");
            let prev = t.entry;
            t.state = TicketState::Missed;
            t.entry = entry.or(t.entry);
            prev
        };
        let next_entry = entry.or(prev_entry);
        if prev_entry != next_entry {
            if let Some(old) = prev_entry {
                self.dec_entry_ref(old);
            }
            if let Some(new) = next_entry {
                self.inc_entry_ref(new);
            }
        }
        self.closed_tickets.push(Reverse(ticket));
        self.counters.misses += 1;
        self.counters.open_tickets -= 1;
        if outcome == StoreOutcome::Stored {
            self.counters.stores += 1;
        }
        self.reconcile();
        Ok(MissRecord {
            ticket,
            outcome,
            entry,
            span: entry.map_or(0, |id| self.entries[&id].span),
        })
    }

    /// **Event: `evict`.** The runtime says the entry must not be restored again
    /// (an explicit cache drop, a shutdown, a row handed back). It removes the
    /// entry from the table so a later `admit` cannot grant it, and refuses an
    /// entry that already left.
    pub fn evict(&mut self, entry: EntryId) -> Result<(), HookFault> {
        let result = self.evict_event(entry);
        self.account_fault(result)
    }

    fn evict_event(&mut self, entry: EntryId) -> Result<(), HookFault> {
        let Some(slot) = self.entries.get(&entry).map(|e| e.slot) else {
            return Err(HookFault::UnknownEntry(entry));
        };
        let state = self.entries[&entry].state;
        match state {
            EntryState::Live => {
                self.table.forget(slot);
                self.mark_entry_dead(entry, EntryState::Evicted);
                self.counters.evictions += 1;
                self.counters.live_entries -= 1;
                self.prune_dead_entries();
                Ok(())
            }
            state => Err(HookFault::EntryAlreadyGone { entry, state }),
        }
    }

    /// **Event: `release`.** The runtime abandons an open grant without executing
    /// it (a client left, a request was refused after admission). Releasing a
    /// closed ticket is a fault; the entry it named is unaffected.
    pub fn release(&mut self, ticket: Ticket) -> Result<(), HookFault> {
        let result = self.release_event(ticket);
        self.account_fault(result)
    }

    fn release_event(&mut self, ticket: Ticket) -> Result<(), HookFault> {
        match self.tickets.get_mut(&ticket) {
            None => Err(HookFault::UnknownTicket(ticket)),
            Some(t) if t.state != TicketState::Open => Err(HookFault::TicketClosed {
                ticket,
                state: t.state,
            }),
            Some(t) => {
                t.state = TicketState::Released;
                self.closed_tickets.push(Reverse(ticket));
                self.counters.releases += 1;
                self.counters.open_tickets -= 1;
                Ok(())
            }
        }
    }

    // ---- internals -----------------------------------------------------

    /// Count an event's fault exactly once, at the single return point. The
    /// event's own state changes (a hit that invalidates its entry) happen in
    /// the event body; this only observes the error.
    fn account_fault<T>(&mut self, result: Result<T, HookFault>) -> Result<T, HookFault> {
        if result.is_err() {
            self.counters.hook_faults += 1;
        }
        result
    }

    /// Tickets currently retained in the registry (open plus bounded
    /// tombstones). A long-lived server must stay near `TICKET_TOMBSTONES`
    /// after its in-flight requests close.
    pub fn tracked_tickets(&self) -> usize {
        self.tickets.len()
    }

    /// Entries currently retained in the registry (live plus bounded
    /// tombstones). A long-lived server must stay near `ENTRY_TOMBSTONES` (plus
    /// its live entries) after its stores are evicted. A pruned id is reported
    /// as `HookFault::UnknownEntry`.
    pub fn tracked_entries(&self) -> usize {
        self.entries.len()
    }

    fn note_refusal(&mut self, reason: Refusal) {
        *self.counters.refusals.entry(reason.code()).or_default() += 1;
    }

    fn inc_entry_ref(&mut self, id: EntryId) {
        *self.entry_refs.entry(id).or_default() += 1;
        self.unreferenced_dead.remove(&id);
    }

    fn dec_entry_ref(&mut self, id: EntryId) {
        let zero = match self.entry_refs.get_mut(&id) {
            Some(count) if *count > 1 => {
                *count -= 1;
                false
            }
            Some(_) => {
                self.entry_refs.remove(&id);
                true
            }
            None => true,
        };
        if zero
            && self
                .entries
                .get(&id)
                .is_some_and(|slot| slot.state != EntryState::Live)
        {
            self.unreferenced_dead.insert(id);
        }
    }

    fn mark_entry_dead(&mut self, id: EntryId, state: EntryState) {
        debug_assert!(state != EntryState::Live);
        if let Some(slot) = self.entries.get_mut(&id) {
            slot.state = state;
        }
        self.live_entries.remove(&id);
        if !self.entry_refs.contains_key(&id) {
            self.unreferenced_dead.insert(id);
        }
    }

    fn prune_closed_tickets(&mut self) {
        while self.tickets.len() > TICKET_TOMBSTONES {
            let Some(Reverse(ticket)) = self.closed_tickets.pop() else {
                break;
            };
            if let Some(removed) = self.tickets.remove(&ticket) {
                if let Some(eid) = removed.entry {
                    self.dec_entry_ref(eid);
                }
            }
        }
    }

    fn prune_dead_entries(&mut self) {
        while self.entries.len() > ENTRY_TOMBSTONES {
            let Some(id) = self.unreferenced_dead.pop_first() else {
                break;
            };
            self.entries.remove(&id);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn issue(
        &mut self,
        kind: TicketKind,
        prompt: &Prompt,
        req: Request,
        entry: Option<EntryId>,
        prefix_len: usize,
        snapshot_slot: i64,
        generation: i64,
    ) -> Ticket {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        if let Some(eid) = entry {
            self.inc_entry_ref(eid);
        }
        self.tickets.insert(
            ticket,
            TicketSlot {
                kind,
                state: TicketState::Open,
                entry,
                prompt: prompt.clone(),
                mode: req.mode,
                prefix_len,
                snapshot_slot,
                generation,
            },
        );
        self.counters.open_tickets += 1;
        self.prune_closed_tickets();
        // The ticket prune may have dropped the last referent for a dead
        // entry. Prune with the same rules here, or the entry window stays
        // above `ENTRY_TOMBSTONES` until an unrelated register/evict/reconcile.
        self.prune_dead_entries();
        ticket
    }

    fn register(&mut self, stored: &crate::prefix_cache::Entry) -> EntryId {
        let id = self.next_entry;
        self.next_entry += 1;
        self.entries.insert(
            id,
            EntrySlot {
                state: EntryState::Live,
                slot: stored.slot,
                span: stored.identity.tokens.len(),
                identity: stored.identity.clone(),
                generation: stored.generation,
                tick: stored.tick,
            },
        );
        self.live_entries.insert(id);
        self.counters.live_entries += 1;
        self.prune_dead_entries();
        id
    }

    /// Mark every entry the table no longer lists (the ring reused its row, or a
    /// snapshot write invalidated it) as `Invalidated`, so a stale ticket faults
    /// instead of restoring it.
    ///
    /// Admission calls this on every request, so only the currently live entries
    /// are inspected against a slot-indexed view of the live table rather than
    /// scanning up to `ENTRY_TOMBSTONES` dead rows.
    fn reconcile(&mut self) {
        if self.live_entries.is_empty() {
            self.prune_dead_entries();
            return;
        }
        let mut live: HashMap<i64, Vec<(i64, &PrefixIdentity)>> =
            HashMap::with_capacity(self.table.entries().len());
        for entry in self.table.entries() {
            live.entry(entry.slot)
                .or_default()
                .push((entry.generation, &entry.identity));
        }
        let mut to_invalidate = Vec::new();
        for &id in &self.live_entries {
            let slot = &self.entries[&id];
            if !live.get(&slot.slot).is_some_and(|candidates| {
                candidates.iter().any(|(generation, identity)| {
                    *generation == slot.generation && **identity == slot.identity
                })
            }) {
                to_invalidate.push(id);
            }
        }
        let invalidated = to_invalidate.len() as u64;
        for id in to_invalidate {
            self.mark_entry_dead(id, EntryState::Invalidated);
        }
        self.counters.live_entries -= invalidated;
        self.counters.invalidations += invalidated;
        self.prune_dead_entries();
    }

    fn open_ticket(
        &self,
        ticket: Ticket,
        kind: TicketKind,
        event: &'static str,
    ) -> Result<&TicketSlot, HookFault> {
        match self.tickets.get(&ticket) {
            None => Err(HookFault::UnknownTicket(ticket)),
            Some(t) if t.state != TicketState::Open => Err(HookFault::TicketClosed {
                ticket,
                state: t.state,
            }),
            Some(t) if t.kind != kind => Err(HookFault::NotThatKind {
                ticket,
                kind: t.kind,
                event,
            }),
            Some(t) => Ok(t),
        }
    }
}

// ---------------------------------------------------------------------------
// Serving adapter (PX5).
//
// `PrefixHook` above owns a `SoundTable`: it is the right lifecycle when the
// table is the cache. The serving runtime keeps its own entry store (it must
// own the physical page lease, the reserved snapshot rows and the live-lane
// page ranges that the pure table does not model), so this adapter exposes the
// *same* ticket lifecycle over events the runtime really emits. It is not a
// second cache: it holds no entries and never grants a hit by itself. The only
// caller is `serve.rs`, and every counter moves at the transition the runtime
// actually performed:
//
// * `grant_hit` / `grant_fresh` at admission (no counter moves: admission is
//   not a hit, and a fresh grant is not a miss);
// * `hit` only after the restore and the request completed;
// * `miss` only after the full prefill completed (whether the store took it or
//   not);
// * `release` when the grant was abandoned by a failure, a cancellation or a
//   refusal that arrived after admission;
// * `evict` only for a policy eviction (capacity), never for row/page
//   ownership invalidation (docs/88).
// ---------------------------------------------------------------------------

/// The serving adapter's per-ticket state. No entry or prompt is retained: the
/// runtime owns the entry, and a closed ticket cannot be reused.
#[derive(Debug, Clone, Copy)]
struct ServingTicket {
    kind: TicketKind,
    state: TicketState,
}

const SERVING_RING_MASK: usize = TICKET_TOMBSTONES - 1;
const _: () = assert!(TICKET_TOMBSTONES.is_power_of_two());

// 1-byte compact encoding for `ServingPrefixHook` ring slots:
const SERVING_SLOT_EMPTY: u8 = 0;
const SERVING_SLOT_OPEN_HIT: u8 = 1;
const SERVING_SLOT_OPEN_FRESH: u8 = 2;
const SERVING_SLOT_CLOSED_HIT: u8 = 3;
const SERVING_SLOT_CLOSED_MISSED: u8 = 4;
const SERVING_SLOT_CLOSED_RELEASED_HIT: u8 = 5;
const SERVING_SLOT_CLOSED_RELEASED_FRESH: u8 = 6;

#[inline(always)]
fn encode_serving_open(kind: TicketKind) -> u8 {
    match kind {
        TicketKind::Hit => SERVING_SLOT_OPEN_HIT,
        TicketKind::Fresh => SERVING_SLOT_OPEN_FRESH,
    }
}

#[inline(always)]
fn decode_serving_slot(code: u8) -> ServingTicket {
    match code {
        SERVING_SLOT_OPEN_HIT => ServingTicket {
            kind: TicketKind::Hit,
            state: TicketState::Open,
        },
        SERVING_SLOT_OPEN_FRESH => ServingTicket {
            kind: TicketKind::Fresh,
            state: TicketState::Open,
        },
        SERVING_SLOT_CLOSED_HIT => ServingTicket {
            kind: TicketKind::Hit,
            state: TicketState::Hit,
        },
        SERVING_SLOT_CLOSED_MISSED => ServingTicket {
            kind: TicketKind::Fresh,
            state: TicketState::Missed,
        },
        SERVING_SLOT_CLOSED_RELEASED_HIT => ServingTicket {
            kind: TicketKind::Hit,
            state: TicketState::Released,
        },
        SERVING_SLOT_CLOSED_RELEASED_FRESH => ServingTicket {
            kind: TicketKind::Fresh,
            state: TicketState::Released,
        },
        _ => unreachable!("invalid serving ticket slot code {code}"),
    }
}

#[inline(always)]
fn serving_closed_state(code: u8) -> TicketState {
    match code {
        SERVING_SLOT_CLOSED_HIT => TicketState::Hit,
        SERVING_SLOT_CLOSED_MISSED => TicketState::Missed,
        SERVING_SLOT_CLOSED_RELEASED_HIT | SERVING_SLOT_CLOSED_RELEASED_FRESH => {
            TicketState::Released
        }
        _ => unreachable!("expected closed serving ticket slot code, got {code}"),
    }
}

/// The PX2 ticket lifecycle for a runtime that owns its own entry store.
///
/// Semantics are those of [`PrefixHook`], minus the table: admission issues one
/// ticket, exactly one of `hit`/`miss`/`release` closes it, counters move only
/// on a successful transition, and a refused event moves only `hook_faults`.
///
/// Uses a 4 KiB L1d-resident direct-indexed ring covering the most recent
/// `TICKET_TOMBSTONES` (4096) monotonic ticket ids so steady-state `issue` /
/// `hit` / `miss` / `release` execute in O(1) without SipHash or `BinaryHeap`
/// traffic, spilling transparently to `overflow` only when an individual ticket
/// stays open across >= 4096 subsequent admissions.
#[derive(Debug)]
pub struct ServingPrefixHook {
    ring_states: Box<[u8; TICKET_TOMBSTONES]>,
    ring_base: Ticket,
    oldest_closed_hint: Ticket,
    tracked_count: usize,
    overflow: HashMap<Ticket, ServingTicket>,
    overflow_closed: BinaryHeap<Reverse<Ticket>>,
    next_ticket: Ticket,
    counters: PrefixMetrics,
}

impl Default for ServingPrefixHook {
    fn default() -> Self {
        Self {
            ring_states: Box::new([SERVING_SLOT_EMPTY; TICKET_TOMBSTONES]),
            ring_base: 1,
            oldest_closed_hint: 1,
            tracked_count: 0,
            overflow: HashMap::new(),
            overflow_closed: BinaryHeap::new(),
            next_ticket: 1,
            counters: PrefixMetrics::default(),
        }
    }
}

/// The state a boot self-test restores on one rank's prefix adapter.
#[derive(Debug, Clone)]
pub struct ServingPrefixHookSnapshot {
    ring_states: Box<[u8; TICKET_TOMBSTONES]>,
    ring_base: Ticket,
    oldest_closed_hint: Ticket,
    tracked_count: usize,
    overflow: HashMap<Ticket, ServingTicket>,
    next_ticket: Ticket,
    counters: PrefixMetrics,
}

impl ServingPrefixHook {
    pub fn new() -> Self {
        Self::default()
    }

    /// The admission issued a hit ticket. The runtime has *not* restored yet;
    /// [`Self::hit`] is the confirmation.
    pub fn grant_hit(&mut self) -> Ticket {
        self.issue(TicketKind::Hit)
    }

    /// The admission issued a fresh ticket: the request will prefill in full.
    pub fn grant_fresh(&mut self) -> Ticket {
        self.issue(TicketKind::Fresh)
    }

    /// Confirm a restore that completed. `prefix_len` is the restored span and
    /// `page_tokens` its page width, so the reused gauges are the confirmed
    /// span, never the admitted request length.
    pub fn hit(
        &mut self,
        ticket: Ticket,
        prefix_len: usize,
        page_tokens: u32,
    ) -> Result<(), HookFault> {
        debug_assert!(prefix_len > 0, "a hit ticket restores a non-empty span");
        self.close(ticket, TicketKind::Hit, TicketState::Hit, "hit")?;
        self.counters.hits += 1;
        self.counters.reused_tokens += prefix_len as u64;
        self.counters.reused_pages += pages_for_span(prefix_len, page_tokens);
        Ok(())
    }

    /// Confirm a completed full prefill. `stored` is true only when the entry
    /// was really inserted; a suppressed store is still a completed miss.
    pub fn miss(&mut self, ticket: Ticket, stored: bool) -> Result<(), HookFault> {
        self.close(ticket, TicketKind::Fresh, TicketState::Missed, "miss")?;
        self.counters.misses += 1;
        if stored {
            self.counters.stores += 1;
        }
        Ok(())
    }

    /// Abandon an open grant: the runtime executed neither a hit nor a miss.
    /// Either ticket kind may be released; a closed or unknown ticket is a
    /// fault and changes nothing.
    pub fn release(&mut self, ticket: Ticket) -> Result<(), HookFault> {
        let result = if ticket >= self.ring_base && ticket < self.next_ticket {
            let idx = (ticket as usize) & SERVING_RING_MASK;
            match self.ring_states[idx] {
                SERVING_SLOT_EMPTY => Err(HookFault::UnknownTicket(ticket)),
                SERVING_SLOT_OPEN_HIT => {
                    self.ring_states[idx] = SERVING_SLOT_CLOSED_RELEASED_HIT;
                    if ticket < self.oldest_closed_hint {
                        self.oldest_closed_hint = ticket;
                    }
                    self.counters.releases += 1;
                    self.counters.open_tickets -= 1;
                    Ok(())
                }
                SERVING_SLOT_OPEN_FRESH => {
                    self.ring_states[idx] = SERVING_SLOT_CLOSED_RELEASED_FRESH;
                    if ticket < self.oldest_closed_hint {
                        self.oldest_closed_hint = ticket;
                    }
                    self.counters.releases += 1;
                    self.counters.open_tickets -= 1;
                    Ok(())
                }
                closed => Err(HookFault::TicketClosed {
                    ticket,
                    state: serving_closed_state(closed),
                }),
            }
        } else if !self.overflow.is_empty() {
            match self.overflow.get_mut(&ticket) {
                None => Err(HookFault::UnknownTicket(ticket)),
                Some(slot) if slot.state != TicketState::Open => Err(HookFault::TicketClosed {
                    ticket,
                    state: slot.state,
                }),
                Some(slot) => {
                    slot.state = TicketState::Released;
                    self.overflow_closed.push(Reverse(ticket));
                    self.counters.releases += 1;
                    self.counters.open_tickets -= 1;
                    Ok(())
                }
            }
        } else {
            Err(HookFault::UnknownTicket(ticket))
        };
        if result.is_err() {
            self.counters.hook_faults += 1;
        }
        result
    }

    /// A policy eviction (capacity) removed one entry. Row/page ownership
    /// invalidation must not call this (docs/88).
    pub fn evicted(&mut self) {
        self.counters.evictions += 1;
    }

    /// A reply leaf left the cache by `reason` (see
    /// [`PrefixMetrics::reply_evictions`]). The caller also counts the
    /// eviction or invalidation itself.
    pub fn reply_evicted(&mut self, reason: &'static str) {
        *self.counters.reply_evictions.entry(reason).or_default() += 1;
    }

    /// A chain row left the cache under pressure: `kind` is the
    /// `CachedPrefix::row_kind` label (`reply_leaf`, `exact_boundary`,
    /// `shared_head`) and `ever_hit` whether a restore admitted from it since
    /// its store. The row-eviction account behind
    /// `ember_prefix_rows_evicted_total{kind}` and
    /// `ember_prefix_rows_evicted_unused_total{kind}`.
    pub fn row_released(&mut self, kind: &'static str, ever_hit: bool) {
        *self.counters.row_evictions.entry(kind).or_default() += 1;
        if !ever_hit {
            *self.counters.row_evictions_unused.entry(kind).or_default() += 1;
        }
    }
    /// `entries` reply leaves had their rows and pages released.
    pub fn reply_released(&mut self, entries: u64) {
        self.counters.reply_released = self.counters.reply_released.saturating_add(entries);
    }

    /// `entries` lived entries were invalidated because their stored bytes or
    /// snapshot state were overwritten. This is ownership, not policy: it never
    /// moves `evictions`, but it is never silent either.
    pub fn invalidated(&mut self, entries: u64) {
        self.counters.invalidations = self.counters.invalidations.saturating_add(entries);
    }

    /// An admission was refused with `code` (`prefix_cache::Refusal` or a PX3
    /// refusal code).
    pub fn note_refusal(&mut self, code: &'static str) {
        *self.counters.refusals.entry(code).or_default() += 1;
    }

    /// An admission was administratively bypassed with `code` (PX3
    /// [`crate::prefix_policy::BypassReason`]).
    pub fn note_bypass(&mut self, code: &'static str) {
        self.counters.bypasses += 1;
        *self.counters.refusals.entry(code).or_default() += 1;
    }

    /// A read-only snapshot of the counters this adapter really moved.
    pub fn metrics(&self) -> PrefixMetrics {
        self.counters.clone()
    }

    /// A snapshot of the whole adapter state a boot self-test restores.
    ///
    /// The ticket registry is included: closed tickets are retained as bounded
    /// tombstones and `ember_prefix_tickets_tracked` renders that count, so
    /// restoring only the counters would leave the window visible.
    pub fn snapshot(&self) -> ServingPrefixHookSnapshot {
        ServingPrefixHookSnapshot {
            ring_states: self.ring_states.clone(),
            ring_base: self.ring_base,
            oldest_closed_hint: self.oldest_closed_hint,
            tracked_count: self.tracked_count,
            overflow: self.overflow.clone(),
            next_ticket: self.next_ticket,
            counters: self.counters.clone(),
        }
    }

    /// Restore a [`Self::snapshot`].
    pub fn restore(&mut self, snapshot: ServingPrefixHookSnapshot) {
        self.overflow_closed = snapshot
            .overflow
            .iter()
            .filter(|(_, slot)| slot.state != TicketState::Open)
            .map(|(ticket, _)| Reverse(*ticket))
            .collect();
        self.ring_states = snapshot.ring_states;
        self.ring_base = snapshot.ring_base;
        self.oldest_closed_hint = snapshot.oldest_closed_hint;
        self.tracked_count = snapshot.tracked_count;
        self.overflow = snapshot.overflow;
        self.next_ticket = snapshot.next_ticket;
        self.counters = snapshot.counters;
    }

    /// Open tickets: admission decisions the runtime has not closed yet. An
    /// idle server must be zero.
    pub fn open_tickets(&self) -> u64 {
        self.counters.open_tickets
    }

    /// Tickets retained in the registry (open plus bounded tombstones).
    pub fn tracked_tickets(&self) -> usize {
        self.tracked_count
    }

    #[inline]
    fn issue(&mut self, kind: TicketKind) -> Ticket {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        let new_code = encode_serving_open(kind);
        let idx = (ticket as usize) & SERVING_RING_MASK;
        self.counters.open_tickets += 1;

        if ticket >= self.ring_base + TICKET_TOMBSTONES as u64 {
            let old_ticket = self.ring_base;
            let old_code = self.ring_states[idx];
            self.ring_base = old_ticket + 1;
            if self.oldest_closed_hint < self.ring_base {
                self.oldest_closed_hint = self.ring_base;
            }
            // Steady-state O(1) fast path: overwrite the globally oldest closed
            // tombstone directly in L1d without touching `overflow` or heaps.
            if old_code >= SERVING_SLOT_CLOSED_HIT
                && self.overflow_closed.is_empty()
                && self.tracked_count >= TICKET_TOMBSTONES
            {
                self.ring_states[idx] = new_code;
                if self.tracked_count > TICKET_TOMBSTONES {
                    self.prune_excess_closed();
                }
                return ticket;
            }
            self.issue_ring_wrap_cold(idx, old_ticket, old_code, new_code);
            return ticket;
        }

        self.ring_states[idx] = new_code;
        self.tracked_count += 1;
        if self.tracked_count > TICKET_TOMBSTONES {
            self.prune_excess_closed();
        }
        ticket
    }

    #[cold]
    #[inline(never)]
    fn issue_ring_wrap_cold(&mut self, idx: usize, old_ticket: Ticket, old_code: u8, new_code: u8) {
        if old_code != SERVING_SLOT_EMPTY {
            self.overflow
                .insert(old_ticket, decode_serving_slot(old_code));
            if old_code >= SERVING_SLOT_CLOSED_HIT {
                self.overflow_closed.push(Reverse(old_ticket));
            }
        }
        self.ring_states[idx] = new_code;
        self.tracked_count += 1;
        if self.tracked_count > TICKET_TOMBSTONES {
            self.prune_excess_closed();
        }
    }

    #[cold]
    #[inline(never)]
    fn prune_excess_closed(&mut self) {
        while self.tracked_count > TICKET_TOMBSTONES {
            if let Some(Reverse(oldest)) = self.overflow_closed.pop() {
                let removed = self.overflow.remove(&oldest);
                debug_assert!(removed.is_some());
                self.tracked_count -= 1;
                continue;
            }
            let limit = self.next_ticket;
            let mut cur = self.oldest_closed_hint.max(self.ring_base);
            let mut found = false;
            while cur < limit {
                let sidx = (cur as usize) & SERVING_RING_MASK;
                if self.ring_states[sidx] >= SERVING_SLOT_CLOSED_HIT {
                    self.ring_states[sidx] = SERVING_SLOT_EMPTY;
                    self.tracked_count -= 1;
                    self.oldest_closed_hint = cur + 1;
                    found = true;
                    break;
                }
                cur += 1;
            }
            if !found {
                self.oldest_closed_hint = limit;
                break;
            }
        }
    }

    /// Close one open ticket, with the same fault vocabulary as [`PrefixHook`]
    /// and the same rule: a refused event changes nothing but `hook_faults`.
    #[inline]
    fn close(
        &mut self,
        ticket: Ticket,
        kind: TicketKind,
        state: TicketState,
        event: &'static str,
    ) -> Result<(), HookFault> {
        let result = if ticket >= self.ring_base && ticket < self.next_ticket {
            let idx = (ticket as usize) & SERVING_RING_MASK;
            let expected_open = encode_serving_open(kind);
            let code = self.ring_states[idx];
            if code == expected_open {
                self.ring_states[idx] = match state {
                    TicketState::Hit => SERVING_SLOT_CLOSED_HIT,
                    TicketState::Missed => SERVING_SLOT_CLOSED_MISSED,
                    TicketState::Released => match kind {
                        TicketKind::Hit => SERVING_SLOT_CLOSED_RELEASED_HIT,
                        TicketKind::Fresh => SERVING_SLOT_CLOSED_RELEASED_FRESH,
                    },
                    TicketState::Open => unreachable!("close never transitions to Open"),
                };
                if ticket < self.oldest_closed_hint {
                    self.oldest_closed_hint = ticket;
                }
                self.counters.open_tickets -= 1;
                Ok(())
            } else {
                match code {
                    SERVING_SLOT_EMPTY => Err(HookFault::UnknownTicket(ticket)),
                    SERVING_SLOT_OPEN_HIT => Err(HookFault::NotThatKind {
                        ticket,
                        kind: TicketKind::Hit,
                        event,
                    }),
                    SERVING_SLOT_OPEN_FRESH => Err(HookFault::NotThatKind {
                        ticket,
                        kind: TicketKind::Fresh,
                        event,
                    }),
                    closed => Err(HookFault::TicketClosed {
                        ticket,
                        state: serving_closed_state(closed),
                    }),
                }
            }
        } else if !self.overflow.is_empty() {
            self.close_overflow_cold(ticket, kind, state, event)
        } else {
            Err(HookFault::UnknownTicket(ticket))
        };
        if result.is_err() {
            self.counters.hook_faults += 1;
        }
        result
    }

    #[cold]
    #[inline(never)]
    fn close_overflow_cold(
        &mut self,
        ticket: Ticket,
        kind: TicketKind,
        state: TicketState,
        event: &'static str,
    ) -> Result<(), HookFault> {
        match self.overflow.get_mut(&ticket) {
            None => Err(HookFault::UnknownTicket(ticket)),
            Some(slot) if slot.state != TicketState::Open => Err(HookFault::TicketClosed {
                ticket,
                state: slot.state,
            }),
            Some(slot) if slot.kind != kind => Err(HookFault::NotThatKind {
                ticket,
                kind: slot.kind,
                event,
            }),
            Some(slot) => {
                slot.state = state;
                self.overflow_closed.push(Reverse(ticket));
                self.counters.open_tickets -= 1;
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::{Geometry, Ledger, RenderIdentity, RowAliasing, Sim};

    const PAGE: u32 = 128;
    const RENDER: RenderIdentity = RenderIdentity {
        style: 0,
        thinking: false,
    };

    fn geometry(snapshots: i64, max_batch: usize) -> Geometry {
        Geometry::new(PAGE, snapshots, max_batch, 64, Some(128)).expect("a servable geometry")
    }

    fn hook() -> (PrefixHook, Ledger) {
        let g = geometry(6, 1);
        (
            PrefixHook::new(&g, RowAliasing::PerSlot).expect("hook"),
            Ledger::new(PAGE, Some(128)),
        )
    }

    fn prompt(n: usize, seed: u32) -> Prompt {
        Prompt {
            tokens: (0..n)
                .map(|i| seed.wrapping_add((i as u32 * 7) % 977))
                .collect(),
            render: RENDER,
            images: Vec::new(),
            images_unknown: false,
            page_tokens: PAGE,
        }
    }

    fn text(n: usize, seed: u32) -> Prompt {
        prompt(n, seed)
    }

    /// `Geometry::span` at the test's page size.
    fn span(len: usize) -> usize {
        len.saturating_sub(1) / PAGE as usize * PAGE as usize
    }

    /// One fresh request end to end: admit, prefill the window, snapshot at the
    /// span, report the miss. Returns the grant and the store record.
    fn fresh_cycle(
        hook: &mut PrefixHook,
        pool: &mut Ledger,
        p: &Prompt,
        budget: u32,
    ) -> (Grant, MissRecord) {
        pool.begin_request();
        let grant = match hook
            .admit(p, budget, Path::Single, Request::default(), pool)
            .expect("admit")
        {
            Admission::Granted(g) => g,
            Admission::Refused(r) => panic!("a cold cache must grant a fresh ticket: {r:?}"),
        };
        assert_eq!(grant.kind, TicketKind::Fresh);
        // The runtime prefills the whole window, then snapshots at the span.
        let pages = (p.tokens.len() as u64 + budget as u64).div_ceil(PAGE as u64);
        pool.wrote_pages(0, pages.saturating_sub(1));
        let span = span(p.tokens.len());
        pool.snapshot(grant.snapshot_slot, span as i64, grant.generation);
        let rec = hook
            .miss(grant.ticket, Endpoint::Split { consumed: span }, pool)
            .expect("miss");
        assert_eq!(
            rec.outcome,
            StoreOutcome::Stored,
            "the split endpoint is a checkpoint"
        );
        (grant, rec)
    }

    // ---- H3/H4: admit issues the ticket the runtime reports against --------

    #[test]
    fn admit_refuses_a_cold_cache_without_a_ticket_and_grants_a_fresh_one() {
        let (mut h, mut pool) = hook();
        let p = text(300, 1);
        match h
            .admit(&p, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => {
                assert_eq!(g.kind, TicketKind::Fresh);
                assert_eq!(g.prefix_len, 0);
                assert!(g.resume.is_none());
                assert!(g.entry.is_none());
                assert_eq!(g.state_slot, 1, "the single path's live row");
                assert_eq!(g.ticket, 1);
            }
            other => panic!("{other:?}"),
        }
        let _ = pool.begin_request();
    }

    #[test]
    fn a_cache_refusal_is_a_fresh_grant_and_only_the_callers_refusals_stop() {
        let (mut h, mut pool) = hook();
        pool.begin_request();
        let p = text(300, 2);
        let fresh = |h: &mut PrefixHook, pool: &Ledger, req, path, p: &Prompt| match h
            .admit(p, 16, path, req, pool)
            .expect("admit")
        {
            Admission::Granted(g) => {
                assert_eq!(g.kind, TicketKind::Fresh);
                assert!(g.entry.is_none());
                assert!(g.resume.is_none());
                g.refusal
            }
            Admission::Refused(r) => panic!("a miss is not a refusal: {r:?}"),
        };
        // These are legal misses: each still gets a ticket, a row and a reason.
        assert_eq!(
            fresh(
                &mut h,
                &pool,
                Request {
                    resumed: false,
                    mode: ContinuationMode::Mtp
                },
                Path::Single,
                &p
            ),
            Some(Refusal::Identity)
        );
        let mut img = p.clone();
        img.images_unknown = true;
        assert_eq!(
            fresh(&mut h, &pool, Request::default(), Path::Single, &img),
            Some(Refusal::ImageIdentity)
        );
        assert_eq!(
            fresh(
                &mut h,
                &pool,
                Request::default(),
                Path::Batch { lane: 0 },
                &p
            ),
            Some(Refusal::BatchRestoreUnsupported)
        );
        // The two the caller must answer stop here, with no ticket.
        let before = h.next_ticket;
        assert_eq!(
            h.admit(&p, 1, Path::Batch { lane: 9 }, Request::default(), &pool)
                .unwrap()
                .into_refusal(),
            Some(Refusal::NoSuchLane {
                lane: 9,
                max_batch: 1
            })
        );
        assert_eq!(h.next_ticket, before, "no ticket for a caller refusal");
        // A window past the backed pages is the other one — but it is a *hit-time*
        // decision: the model checks identity first, so a cold cache is a miss,
        // and the window bound fires on the candidate it found.
        let stored = text(300, 3);
        fresh_cycle(&mut h, &mut pool, &stored, 16);
        let before = h.next_ticket;
        let longer = text(320, 3);
        let big_budget = 128 * 128; // 16,384 tokens: 131 pages against 128 backed
        assert_eq!(
            h.admit(&longer, big_budget, Path::Single, Request::default(), &pool)
                .unwrap()
                .into_refusal(),
            Some(Refusal::ContextLimit)
        );
        assert_eq!(h.next_ticket, before, "no ticket for a caller refusal");
    }

    #[test]
    fn a_fresh_ticket_is_reported_as_a_hit_and_refused() {
        let (mut h, mut pool) = hook();
        let p = text(300, 3);
        let (g, _) = fresh_cycle(&mut h, &mut pool, &p, 16);
        assert_eq!(h.ticket_state(g.ticket), Some(TicketState::Missed));
        assert_eq!(
            h.hit(g.ticket, &pool),
            Err(HookFault::TicketClosed {
                ticket: g.ticket,
                state: TicketState::Missed
            })
        );
    }

    // ---- H4/H5: the hit path, and the hit-rate rules ----------------------

    #[test]
    fn a_continuation_hits_the_stored_entry_and_confirms() {
        let (mut h, mut pool) = hook();
        let p = text(300, 4);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let entry = rec.entry.expect("stored");

        // A second, longer request: the restore-path admission.
        let longer = text(320, 4);
        pool.begin_request();
        // A hit prefill starts at the span, not page 0.
        let span = span(p.tokens.len());
        pool.wrote_pages(span as u64 / PAGE as u64, 2);
        let grant = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(grant.kind, TicketKind::Hit);
        assert_eq!(grant.entry, Some(entry));
        assert_eq!(grant.prefix_len, span);
        assert!(grant.resume.is_some(), "the restore stages a Resume");
        let rec = h.hit(grant.ticket, &pool).expect("hit confirms");
        assert_eq!(rec.entry, entry);
        assert_eq!(h.ticket_state(grant.ticket), Some(TicketState::Hit));
        // A hit ticket can never report a miss: I4 is structural.
        assert_eq!(
            h.miss(grant.ticket, Endpoint::Split { consumed: span }, &pool),
            Err(HookFault::TicketClosed {
                ticket: grant.ticket,
                state: TicketState::Hit
            })
        );
    }

    #[test]
    fn a_ticket_reports_once_and_unknown_tickets_are_refused() {
        let (mut h, mut pool) = hook();
        let p = text(300, 5);
        let (g, _) = fresh_cycle(&mut h, &mut pool, &p, 16);
        assert!(matches!(
            h.miss(g.ticket, Endpoint::Split { consumed: 256 }, &pool),
            Err(HookFault::TicketClosed { .. })
        ));
        assert_eq!(h.hit(999, &pool), Err(HookFault::UnknownTicket(999)));
        assert_eq!(
            h.miss(999, Endpoint::Split { consumed: 256 }, &pool),
            Err(HookFault::UnknownTicket(999))
        );
        assert_eq!(h.release(999), Err(HookFault::UnknownTicket(999)));
    }

    // ---- H5: the store's outcome is reported, not guessed ----------------

    #[test]
    fn a_closing_endpoint_reports_not_stored() {
        let (mut h, mut pool) = hook();
        let p = text(300, 6);
        pool.begin_request();
        let g = match h
            .admit(&p, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        pool.wrote_pages(0, 2);
        let rec = h
            .miss(g.ticket, Endpoint::Closing { consumed: 300 }, &pool)
            .expect("miss is legal");
        assert_eq!(rec.outcome, StoreOutcome::NotSplit);
        assert_eq!(rec.entry, None);
        assert!(h.table().entries().is_empty());
        let m = h.metrics();
        assert_eq!(m.misses, 1, "the prefill completed");
        assert_eq!(m.stores, 0, "a suppressed store is not a store");
        assert_eq!(m.live_entries, 0);
        assert_eq!(m.open_tickets, 0);
    }

    #[test]
    fn a_span_the_row_does_not_hold_reports_a_row_mismatch() {
        let (mut h, mut pool) = hook();
        let p = text(300, 7);
        pool.begin_request();
        let g = match h
            .admit(&p, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        pool.wrote_pages(0, 2);
        // The row holds the prompt's end, not the advertised span.
        pool.snapshot(g.snapshot_slot, 300, g.generation);
        let rec = h
            .miss(g.ticket, Endpoint::Split { consumed: 256 }, &pool)
            .expect("miss is legal");
        assert_eq!(rec.outcome, StoreOutcome::RowMismatch);
        assert_eq!(rec.entry, None);
    }

    // ---- H2: the partial tail page the store can advertise ----------------

    #[test]
    fn a_partial_tail_page_stores_its_own_span_and_is_restorable() {
        let g = geometry(6, 1);
        let mut h = PrefixHook::new(&g, RowAliasing::PerSlot)
            .unwrap()
            .with_capabilities(Capabilities {
                partial_pages: true,
                ..Capabilities::default()
            });
        let mut pool = Ledger::new(PAGE, Some(128));
        let p = text(300, 15);
        pool.begin_request();
        let grant = match h
            .admit(&p, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        pool.wrote_pages(0, 2);
        // The split lands inside a page: 200 is not a multiple of 128.
        pool.snapshot(grant.snapshot_slot, 200, grant.generation);
        let rec = h
            .miss(grant.ticket, Endpoint::Split { consumed: 200 }, &pool)
            .expect("miss");
        assert_eq!(rec.outcome, StoreOutcome::Stored);
        assert_eq!(rec.span, 200, "the partial span, not a page-rounded one");
        assert_eq!(h.ticket_entry(grant.ticket), rec.entry);

        // A confirmed hit on the 200-token span reuses two whole pages:
        // ceil(200 / 128), not a floor division.
        let longer = text(320, 15);
        pool.begin_request();
        pool.wrote_pages(2, 2);
        let hit = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(hit.kind, TicketKind::Hit);
        assert_eq!(hit.prefix_len, 200);
        let confirmed = h.hit(hit.ticket, &pool).expect("hit confirms");
        assert_eq!(confirmed.prefix_len, 200);
        let m = h.metrics();
        assert_eq!(m.reused_tokens, 200);
        assert_eq!(m.reused_pages, 2, "ceil(200/128), not a floor division");

        // Without the capability the same endpoint is not a checkpoint.
        let mut strict = PrefixHook::new(&g, RowAliasing::PerSlot).unwrap();
        let mut pool2 = Ledger::new(PAGE, Some(128));
        pool2.begin_request();
        let grant = match strict
            .admit(&p, 16, Path::Single, Request::default(), &pool2)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        pool2.wrote_pages(0, 2);
        pool2.snapshot(grant.snapshot_slot, 200, grant.generation);
        let rec = strict
            .miss(grant.ticket, Endpoint::Split { consumed: 200 }, &pool2)
            .expect("miss");
        assert_eq!(rec.outcome, StoreOutcome::NotAWholeSpan);
        assert_eq!(rec.entry, None);
    }

    // ---- `evict`: an evicted entry is refused, never ignored --------------

    #[test]
    fn a_hit_ticket_whose_entry_was_evicted_is_refused() {
        let (mut h, mut pool) = hook();
        let p = text(300, 8);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let entry = rec.entry.expect("stored");

        // An open hit ticket is out…
        let longer = text(320, 8);
        pool.begin_request();
        let span = span(p.tokens.len());
        pool.wrote_pages(span as u64 / PAGE as u64, 2);
        let grant = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(grant.kind, TicketKind::Hit);
        // …and the runtime then reports the entry gone (a shutdown, a cache drop).
        h.evict(entry).expect("evict a live entry");
        assert_eq!(h.entry_state(entry), Some(EntryState::Evicted));
        assert_eq!(
            h.hit(grant.ticket, &pool),
            Err(HookFault::EntryNotLive {
                entry,
                state: EntryState::Evicted
            })
        );
        // The ticket stayed open: the refusal did not consume it.
        assert_eq!(h.ticket_state(grant.ticket), Some(TicketState::Open));
        // The table forgot it, so a later admission cannot grant it again.
        pool.begin_request();
        let again = match h
            .admit(&text(400, 8), 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(again.kind, TicketKind::Fresh);
        // Evicting twice is a fault, not a silent success.
        assert_eq!(
            h.evict(entry),
            Err(HookFault::EntryAlreadyGone {
                entry,
                state: EntryState::Evicted
            })
        );
        assert_eq!(h.evict(999), Err(HookFault::UnknownEntry(999)));
    }

    #[test]
    fn ring_reuse_invalidates_the_entry_a_ticket_names() {
        // Two-ring table: a third request reuses the row the first stored in.
        let g = Geometry::new(PAGE, 4, 1, 64, Some(128)).unwrap();
        let mut h = PrefixHook::new(&g, RowAliasing::PerSlot).unwrap();
        let mut pool = Ledger::new(PAGE, Some(128));
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &text(300, 9), 16);
        let entry = rec.entry.expect("stored");
        let row = h.entries[&entry].slot;

        // A different prompt (miss) whose own snapshot lands in the same row.
        pool.begin_request();
        let other = text(200, 10);
        let grant = match h
            .admit(&other, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        if grant.snapshot_slot == row {
            // The ring landed on the live entry's row: the table dropped it.
            h.evict(entry).unwrap_or(());
            assert_ne!(h.entry_state(entry), Some(EntryState::Live));
        }
        // Whatever happened, a live entry's state must agree with the table.
        for (id, e) in &h.entries {
            let in_table = h
                .table()
                .entries()
                .iter()
                .any(|t| t.slot == e.slot && t.identity == e.identity);
            assert_eq!(
                e.state == EntryState::Live,
                in_table,
                "entry {id} state disagrees with the table"
            );
        }
    }

    #[test]
    fn a_same_span_row_reuse_invalidates_the_older_entry() {
        // Two snapshot rows (2..=3): the third allocation reuses row 2. The
        // replacement prompt has the *same stored span* but different tokens,
        // which the old `(slot, span)` test could not tell apart.
        let g = Geometry::new(PAGE, 3, 1, 64, Some(128)).unwrap();
        let mut h = PrefixHook::new(&g, RowAliasing::PerSlot).unwrap();
        let mut pool = Ledger::new(PAGE, Some(128));
        let a = text(300, 20);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &a, 16);
        let entry = rec.entry.expect("stored");
        let row = h.entries[&entry].slot;
        assert_eq!(row, 2);

        // Open a hit ticket for A, so the row is named by an open ticket when
        // another request overwrites it.
        let longer = text(320, 20);
        pool.begin_request();
        let span_a = span(a.tokens.len());
        pool.wrote_pages(span_a as u64 / PAGE as u64, 2);
        let hit = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(hit.kind, TicketKind::Hit);
        assert_eq!(hit.entry, Some(entry));

        // A different prompt of the same length: its own snapshot reuses row 2.
        let b = text(300, 21);
        let (gb, _) = fresh_cycle(&mut h, &mut pool, &b, 16);
        assert_eq!(gb.snapshot_slot, row, "the ring must reuse A's row");
        assert_eq!(
            h.entry_state(entry),
            Some(EntryState::Invalidated),
            "same span, different tokens: the old entry is gone"
        );
        assert_eq!(
            h.hit(hit.ticket, &pool),
            Err(HookFault::EntryNotLive {
                entry,
                state: EntryState::Invalidated
            })
        );
        let m = h.metrics();
        assert_eq!(
            m.live_entries, 1,
            "only B is restorable after the row reuse"
        );
        assert_eq!(m.evictions, 0, "row reuse is invalidation, not an eviction");
        assert_eq!(m.hook_faults, 1);
        assert_eq!(m.hits, 0);
    }

    #[test]
    fn a_snapshot_row_moved_after_admission_refuses_the_hit() {
        // The table still lists the entry; the pool says the row now holds a
        // different generation. `hit` re-reads the pool rather than trusting the
        // admission-time snapshot, and must refuse.
        let (mut h, mut pool) = hook();
        let a = text(300, 30);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &a, 16);
        let entry = rec.entry.expect("stored");
        let row = h.entries[&entry].slot;

        let longer = text(320, 30);
        pool.begin_request();
        let span_a = span(a.tokens.len());
        pool.wrote_pages(span_a as u64 / PAGE as u64, 2);
        let hit = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(hit.kind, TicketKind::Hit);

        // A later snapshot into that row (another request), after admission.
        pool.snapshot(row, span_a as i64, hit.generation + 100);
        assert_eq!(
            h.hit(hit.ticket, &pool),
            Err(HookFault::EntryNotLive {
                entry,
                state: EntryState::Invalidated
            })
        );
        let m = h.metrics();
        assert_eq!(
            m.live_entries, 0,
            "the hook no longer considers the entry live"
        );
        assert_eq!(m.evictions, 0, "a moved row invalidates, it does not evict");
        assert_eq!(m.hook_faults, 1);
        assert_eq!(m.hits, 0);
        assert_eq!(m.open_tickets, 1, "the fault did not close the ticket");
    }

    #[test]
    fn metrics_invalidate_once_when_two_hit_tickets_race_the_same_entry() {
        let (mut h, mut pool) = hook();
        let a = text(300, 31);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &a, 16);
        let entry = rec.entry.expect("stored");
        let row = h.entries[&entry].slot;
        let span_a = span(a.tokens.len());

        let mut tickets = Vec::new();
        for _ in 0..2 {
            let longer = text(320, 31);
            pool.begin_request();
            pool.wrote_pages(span_a as u64 / PAGE as u64, 2);
            let hit = match h
                .admit(&longer, 16, Path::Single, Request::default(), &pool)
                .unwrap()
            {
                Admission::Granted(g) => g,
                other => panic!("{other:?}"),
            };
            assert_eq!(hit.kind, TicketKind::Hit);
            assert_eq!(hit.entry, Some(entry));
            tickets.push(hit.ticket);
        }
        assert_eq!(h.metrics().open_tickets, 2);

        // Both tickets named one entry. The first failed re-audit invalidates
        // it; the second must fault at the state gate without decrementing the
        // live gauge again.
        pool.snapshot(row, span_a as i64, h.entries[&entry].generation + 100);
        for ticket in [tickets[0], tickets[1]] {
            assert_eq!(
                h.hit(ticket, &pool),
                Err(HookFault::EntryNotLive {
                    entry,
                    state: EntryState::Invalidated
                })
            );
        }
        let m = h.metrics();
        assert_eq!(m.live_entries, 0);
        assert_eq!(m.hook_faults, 2);
        assert_eq!(m.hits, 0);
        assert_eq!(m.reused_tokens, 0);
        assert_eq!(m.open_tickets, 2);

        for ticket in tickets {
            h.release(ticket).expect("release an abandoned hit ticket");
        }
        let after = h.metrics();
        assert_eq!(after.releases, 2);
        assert_eq!(after.open_tickets, 0);
    }

    // ---- `release`: an abandoned grant --------------------------------

    #[test]
    fn a_released_ticket_refuses_further_events_and_leaves_the_entry_live() {
        let (mut h, mut pool) = hook();
        let p = text(300, 11);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let entry = rec.entry.expect("stored");

        let longer = text(320, 11);
        pool.begin_request();
        let span = span(p.tokens.len());
        pool.wrote_pages(span as u64 / PAGE as u64, 2);
        let grant = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        h.release(grant.ticket).expect("release an open ticket");
        assert_eq!(h.ticket_state(grant.ticket), Some(TicketState::Released));
        assert_eq!(
            h.hit(grant.ticket, &pool),
            Err(HookFault::TicketClosed {
                ticket: grant.ticket,
                state: TicketState::Released
            })
        );
        assert_eq!(
            h.release(grant.ticket),
            Err(HookFault::TicketClosed {
                ticket: grant.ticket,
                state: TicketState::Released
            })
        );
        // The entry itself is untouched: releasing a grant is not evicting.
        assert_eq!(h.entry_state(entry), Some(EntryState::Live));
        assert_eq!(h.table().entries().len(), 1);
    }

    // ---- the transition table, invalid events on every edge ---------------

    #[test]
    fn every_invalid_transition_is_refused_and_none_mutates() {
        let (mut h, mut pool) = hook();
        pool.begin_request();
        // A fresh ticket in the open state.
        let p = text(300, 12);
        let fresh = match h
            .admit(&p, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        // hit on a fresh ticket: kind mismatch, no state change.
        assert_eq!(
            h.hit(fresh.ticket, &pool),
            Err(HookFault::NotThatKind {
                ticket: fresh.ticket,
                kind: TicketKind::Fresh,
                event: "hit"
            })
        );
        assert_eq!(h.ticket_state(fresh.ticket), Some(TicketState::Open));
        // miss on an unknown ticket.
        assert_eq!(
            h.miss(404, Endpoint::Unwritten, &pool),
            Err(HookFault::UnknownTicket(404))
        );
        // evict/release of things that do not exist.
        assert_eq!(h.evict(404), Err(HookFault::UnknownEntry(404)));
        assert_eq!(h.release(404), Err(HookFault::UnknownTicket(404)));
        // The fresh ticket still closes exactly once, as a miss.
        pool.wrote_pages(0, 2);
        let span = span(p.tokens.len());
        pool.snapshot(fresh.snapshot_slot, span as i64, fresh.generation);
        assert!(h
            .miss(fresh.ticket, Endpoint::Split { consumed: span }, &pool)
            .is_ok());
        assert!(matches!(
            h.miss(fresh.ticket, Endpoint::Split { consumed: span }, &pool),
            Err(HookFault::TicketClosed { .. })
        ));
    }

    #[test]
    fn the_hook_is_deterministic_across_pool_ticks() {
        // The same event sequence with the same pool state produces the same
        // outcomes: nothing depends on wall-clock time.
        fn run() -> (Vec<Option<TicketState>>, Vec<Option<EntryState>>) {
            let (mut h, mut pool) = hook();
            let p = text(300, 13);
            fresh_cycle(&mut h, &mut pool, &p, 16);
            let states = (1..=2).map(|t| h.ticket_state(t)).collect();
            let entries = (1..=2).map(|e| h.entry_state(e)).collect();
            (states, entries)
        }
        assert_eq!(run(), run());
    }

    // The hook's own `Sim` double type stays used: one test drives it directly so
    // the two pool implementations are interchangeable at the seam.
    #[test]
    fn the_sim_double_drives_the_same_events() {
        let g = Geometry::new(PAGE, 6, 1, 64, Some(64)).unwrap();
        let mut h = PrefixHook::new(&g, RowAliasing::PerSlot).unwrap();
        let mut sim = Sim::new(PAGE, Some(64));
        let p = text(300, 14);
        let grant = match h
            .admit(&p, 16, Path::Single, Request::default(), &sim)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        sim.prefill(0, 3);
        sim.snapshot(grant.snapshot_slot, 256, grant.generation);
        let rec = h
            .miss(grant.ticket, Endpoint::Split { consumed: 256 }, &sim)
            .expect("miss");
        assert_eq!(rec.outcome, StoreOutcome::Stored);
        assert_eq!(rec.span, 256);

        // The hit path re-reads the pool exactly as it does for `Ledger`: the
        // Sim's row and page ticks satisfy the same audit.
        let longer = text(320, 14);
        let hit = match h
            .admit(&longer, 16, Path::Single, Request::default(), &sim)
            .expect("admit")
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(hit.kind, TicketKind::Hit);
        let confirmed = h.hit(hit.ticket, &sim).expect("the Sim double confirms");
        assert_eq!(confirmed.prefix_len, 256);
    }

    // ---- metrics: only confirmed transitions move a counter ----------------

    #[test]
    fn metrics_count_hits_only_after_the_restore_confirms() {
        let (mut h, mut pool) = hook();
        let p = text(300, 40);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let entry = rec.entry.expect("stored");

        let after_miss = h.metrics();
        assert_eq!(after_miss.hits, 0);
        assert_eq!(after_miss.misses, 1);
        assert_eq!(after_miss.stores, 1);
        assert_eq!(after_miss.refusals.get("identity"), Some(&1));
        assert_eq!(after_miss.reused_tokens, 0);
        assert_eq!(after_miss.reused_pages, 0);
        assert_eq!(after_miss.open_tickets, 0);
        assert_eq!(after_miss.live_entries, 1);
        assert_eq!(after_miss.evictions, 0);
        assert_eq!(after_miss.releases, 0);
        assert_eq!(after_miss.hook_faults, 0);
        assert_eq!(after_miss.pinned_pages, None);

        // A hit admission is a decision, not a confirmed restore.
        let longer = text(320, 40);
        pool.begin_request();
        let span = span(p.tokens.len());
        pool.wrote_pages(span as u64 / PAGE as u64, 2);
        let grant = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(grant.kind, TicketKind::Hit);
        assert_eq!(grant.entry, Some(entry));
        let admitted = h.metrics();
        assert_eq!(admitted.hits, 0, "admission alone must not count a hit");
        assert_eq!(admitted.reused_tokens, 0);
        assert_eq!(admitted.reused_pages, 0);
        assert_eq!(admitted.open_tickets, 1);
        assert_eq!(admitted.live_entries, 1);

        let hit = h.hit(grant.ticket, &pool).expect("hit confirms");
        assert_eq!(hit.prefix_len, span);
        let confirmed = h.metrics();
        assert_eq!(confirmed.hits, 1);
        assert_eq!(confirmed.misses, 1);
        assert_eq!(confirmed.stores, 1);
        assert_eq!(confirmed.reused_tokens, span as u64);
        assert_eq!(confirmed.reused_pages, 2);
        assert_eq!(confirmed.open_tickets, 0);
        assert_eq!(confirmed.live_entries, 1);
        assert_eq!(confirmed.refusals.get("identity"), Some(&1));
    }

    #[test]
    fn metrics_drop_live_entries_when_a_fresh_admission_reuses_the_row() {
        // Three-row ring (2..=3): A stores in row 2, an intervening hit moves
        // the ring cursor to row 3, and B's fresh admission lands back on row 2.
        let g = Geometry::new(PAGE, 3, 1, 64, Some(128)).unwrap();
        let mut h = PrefixHook::new(&g, RowAliasing::PerSlot).unwrap();
        let mut pool = Ledger::new(PAGE, Some(128));
        let a = text(300, 60);
        let (_, rec_a) = fresh_cycle(&mut h, &mut pool, &a, 16);
        let entry_a = rec_a.entry.expect("A stored");
        let row_a = h.entries[&entry_a].slot;
        assert_eq!(h.metrics().live_entries, 1);

        let longer = text(320, 60);
        pool.begin_request();
        let span_a = span(a.tokens.len());
        pool.wrote_pages(span_a as u64 / PAGE as u64, 2);
        let hit = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(hit.kind, TicketKind::Hit);
        h.release(hit.ticket).expect("release the intervening hit");
        assert_eq!(h.metrics().live_entries, 1);

        // The fresh admission's alloc_slot takes A's row. The same event must
        // reconcile A, before any miss can run.
        pool.begin_request();
        let b = text(300, 61);
        let fresh = match h
            .admit(&b, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(fresh.kind, TicketKind::Fresh);
        assert_eq!(fresh.snapshot_slot, row_a, "the ring must reuse A's row");
        assert_eq!(h.entry_state(entry_a), Some(EntryState::Invalidated));
        let admitted = h.metrics();
        assert_eq!(admitted.live_entries, 0, "A is gone before B's miss");
        assert_eq!(admitted.open_tickets, 1);
        assert_eq!(admitted.evictions, 0);

        h.release(fresh.ticket).expect("release B without a miss");
        let after = h.metrics();
        assert_eq!(after.live_entries, 0, "the gauge stays at the table truth");
        assert_eq!(after.open_tickets, 0);
        assert_eq!(after.releases, 2);
        assert_eq!(after.misses, 1);
    }

    #[test]
    fn metrics_subtract_every_entry_reconcile_invalidates() {
        let (mut h, mut pool) = hook();
        let (_, a) = fresh_cycle(&mut h, &mut pool, &text(300, 70), 16);
        let (_, b) = fresh_cycle(&mut h, &mut pool, &text(300, 71), 16);
        let entry_a = a.entry.expect("A stored");
        let entry_b = b.entry.expect("B stored");
        assert_eq!(h.metrics().live_entries, 2);
        let slot_a = h.entries[&entry_a].slot;
        let slot_b = h.entries[&entry_b].slot;

        // Two rows vanish before the next event: reconcile must subtract both,
        // not just one.
        h.table.forget(slot_a);
        h.table.forget(slot_b);
        h.reconcile();
        let m = h.metrics();
        assert_eq!(m.live_entries, 0);
        assert_eq!(m.evictions, 0, "invalidation is not an eviction");
        assert_eq!(h.entry_state(entry_a), Some(EntryState::Invalidated));
        assert_eq!(h.entry_state(entry_b), Some(EntryState::Invalidated));
    }

    #[test]
    fn metrics_report_refusals_by_reason_and_caller_refusals_take_no_ticket() {
        let (mut h, mut pool) = hook();
        pool.begin_request();
        let p = text(300, 41);

        // Cache bypasses still receive a fresh ticket and are counted by reason.
        let mode = match h
            .admit(
                &p,
                16,
                Path::Single,
                Request {
                    resumed: false,
                    mode: ContinuationMode::Mtp,
                },
                &pool,
            )
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(mode.refusal, Some(Refusal::Identity));
        assert_eq!(h.metrics().refusals.get("identity"), Some(&1));
        assert_eq!(h.metrics().open_tickets, 1);
        h.release(mode.ticket).expect("release the mode ticket");
        assert_eq!(h.metrics().releases, 1);

        let mut img = p.clone();
        img.images_unknown = true;
        let image = match h
            .admit(&img, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(image.refusal, Some(Refusal::ImageIdentity));
        assert_eq!(h.metrics().refusals.get("image_identity"), Some(&1));
        h.release(image.ticket).expect("release the image ticket");

        let batch = match h
            .admit(&p, 16, Path::Batch { lane: 0 }, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(batch.refusal, Some(Refusal::BatchRestoreUnsupported));
        assert_eq!(h.metrics().refusals.get("batch_restore"), Some(&1));
        h.release(batch.ticket).expect("release the batch ticket");

        // The caller's own refusals issue no ticket at all.
        let before = h.metrics().open_tickets;
        assert_eq!(
            h.admit(&p, 1, Path::Batch { lane: 9 }, Request::default(), &pool)
                .unwrap()
                .into_refusal(),
            Some(Refusal::NoSuchLane {
                lane: 9,
                max_batch: 1
            })
        );
        let after = h.metrics();
        assert_eq!(after.refusals.get("no_such_lane"), Some(&1));
        assert_eq!(
            after.open_tickets, before,
            "a caller refusal issues no ticket"
        );
        assert_eq!(after.hook_faults, 0);
        assert_eq!(after.hits, 0);
        assert_eq!(after.misses, 0);
        assert_eq!(after.stores, 0);

        // A hit-time caller refusal is the same: no ticket, no miss.
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        assert!(rec.entry.is_some());
        let before = h.metrics().open_tickets;
        let big_budget = 128 * 128; // 131 pages against 128 backed
        assert_eq!(
            h.admit(
                &text(320, 41),
                big_budget,
                Path::Single,
                Request::default(),
                &pool
            )
            .unwrap()
            .into_refusal(),
            Some(Refusal::ContextLimit)
        );
        let after = h.metrics();
        assert_eq!(after.refusals.get("context_limit"), Some(&1));
        assert_eq!(after.open_tickets, before);
        assert_eq!(after.hook_faults, 0);
    }

    #[test]
    fn metrics_label_stale_row_and_aliased_pages_refusals() {
        // A row that no longer holds the advertised span at the generation.
        let (mut h, mut pool) = hook();
        let p = text(300, 72);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let entry = rec.entry.expect("stored");
        let row = h.entries[&entry].slot;
        let span = span(p.tokens.len());
        pool.snapshot(row, span as i64, h.entries[&entry].generation + 100);
        pool.begin_request();
        let stale = match h
            .admit(&text(320, 72), 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(stale.kind, TicketKind::Fresh);
        assert_eq!(stale.refusal, Some(Refusal::StaleRow { slot: row }));
        assert_eq!(h.metrics().refusals.get("stale_row"), Some(&1));
        assert_eq!(h.metrics().open_tickets, 1);
        h.release(stale.ticket)
            .expect("release the stale-row ticket");

        // A page under the stored span rewritten after the snapshot.
        let (mut h, mut pool) = hook();
        let p = text(300, 73);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        assert!(rec.entry.is_some());
        pool.begin_request();
        pool.wrote_pages(0, 1);
        let aliased = match h
            .admit(&text(320, 73), 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(aliased.kind, TicketKind::Fresh);
        assert_eq!(aliased.refusal, Some(Refusal::AliasedPages));
        assert_eq!(h.metrics().refusals.get("aliased_pages"), Some(&1));
        assert_eq!(h.metrics().open_tickets, 1);
    }

    #[test]
    fn metrics_count_releases_but_never_a_hit_or_miss() {
        let (mut h, mut pool) = hook();
        let p = text(300, 42);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let entry = rec.entry.expect("stored");

        let longer = text(320, 42);
        pool.begin_request();
        let span = span(p.tokens.len());
        pool.wrote_pages(span as u64 / PAGE as u64, 2);
        let hit_grant = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(hit_grant.kind, TicketKind::Hit);
        let before = h.metrics();
        assert_eq!(before.open_tickets, 1);

        h.release(hit_grant.ticket)
            .expect("release an admitted hit");
        let after = h.metrics();
        assert_eq!(after.releases, 1);
        assert_eq!(after.hits, 0, "an abandoned hit admission is not a hit");
        assert_eq!(after.misses, 1);
        assert_eq!(after.stores, 1);
        assert_eq!(after.reused_tokens, 0);
        assert_eq!(after.reused_pages, 0);
        assert_eq!(after.open_tickets, 0);
        assert_eq!(after.live_entries, 1);
        assert_eq!(after.evictions, 0);
        // The earlier snapshot is a clone, not a view into mutable state.
        assert_eq!(before.open_tickets, 1);
        assert_eq!(before.releases, 0);
        assert_eq!(h.entry_state(entry), Some(EntryState::Live));

        // A fresh grant released without a miss is a release, not a miss.
        pool.begin_request();
        let fresh = match h
            .admit(&text(300, 43), 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(fresh.kind, TicketKind::Fresh);
        assert_eq!(fresh.refusal, Some(Refusal::Identity));
        h.release(fresh.ticket).expect("release a fresh grant");
        let final_metrics = h.metrics();
        assert_eq!(final_metrics.releases, 2);
        assert_eq!(final_metrics.misses, 1);
        assert_eq!(final_metrics.stores, 1);
        assert_eq!(final_metrics.hits, 0);
        assert_eq!(final_metrics.open_tickets, 0);
    }

    #[test]
    fn metrics_count_eviction_and_fault_without_a_hit() {
        let (mut h, mut pool) = hook();
        let p = text(300, 44);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let entry = rec.entry.expect("stored");

        let longer = text(320, 44);
        pool.begin_request();
        let span = span(p.tokens.len());
        pool.wrote_pages(span as u64 / PAGE as u64, 2);
        let grant = match h
            .admit(&longer, 16, Path::Single, Request::default(), &pool)
            .unwrap()
        {
            Admission::Granted(g) => g,
            other => panic!("{other:?}"),
        };
        assert_eq!(grant.kind, TicketKind::Hit);

        h.evict(entry).expect("evict a live entry");
        let evicted = h.metrics();
        assert_eq!(evicted.evictions, 1);
        assert_eq!(evicted.live_entries, 0);
        assert_eq!(evicted.open_tickets, 1);
        assert_eq!(evicted.hook_faults, 0);
        assert_eq!(evicted.hits, 0);

        assert_eq!(
            h.hit(grant.ticket, &pool),
            Err(HookFault::EntryNotLive {
                entry,
                state: EntryState::Evicted
            })
        );
        let faulted = h.metrics();
        assert_eq!(faulted.hook_faults, 1);
        assert_eq!(faulted.hits, 0);
        assert_eq!(faulted.reused_tokens, 0);
        assert_eq!(faulted.reused_pages, 0);
        assert_eq!(faulted.open_tickets, 1);
        assert_eq!(faulted.evictions, 1);
        assert_eq!(faulted.live_entries, 0);

        // A second eviction is a fault, not a second eviction.
        assert_eq!(
            h.evict(entry),
            Err(HookFault::EntryAlreadyGone {
                entry,
                state: EntryState::Evicted
            })
        );
        let double = h.metrics();
        assert_eq!(double.hook_faults, 2);
        assert_eq!(double.evictions, 1);

        h.release(grant.ticket).expect("release the open ticket");
        let released = h.metrics();
        assert_eq!(released.releases, 1);
        assert_eq!(released.open_tickets, 0);
        assert_eq!(released.misses, 1);
        assert_eq!(released.stores, 1);
    }

    #[test]
    fn metrics_count_double_events_as_faults_without_completion() {
        let (mut h, mut pool) = hook();
        let p = text(300, 45);
        let (grant, _) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let before = h.metrics();
        assert_eq!(before.misses, 1);
        assert_eq!(before.stores, 1);
        assert_eq!(before.open_tickets, 0);

        let span = span(p.tokens.len());
        assert!(matches!(
            h.miss(grant.ticket, Endpoint::Split { consumed: span }, &pool),
            Err(HookFault::TicketClosed { .. })
        ));
        let one = h.metrics();
        assert_eq!(one.hook_faults, 1);
        assert_eq!(one.misses, before.misses);
        assert_eq!(one.stores, before.stores);
        assert_eq!(one.open_tickets, 0);
        assert!(matches!(
            h.hit(grant.ticket, &pool),
            Err(HookFault::TicketClosed { .. })
        ));
        assert_eq!(h.metrics().hook_faults, 2);
        assert_eq!(h.metrics().hits, 0);
        assert!(matches!(
            h.release(grant.ticket),
            Err(HookFault::TicketClosed { .. })
        ));
        let done = h.metrics();
        assert_eq!(done.hook_faults, 3);
        assert_eq!(done.releases, 0);
        assert_eq!(done.hits, 0);
        assert_eq!(done.misses, 1);
    }

    #[test]
    fn metrics_reuse_the_confirmed_span_not_the_requested_length() {
        let (mut h, mut pool) = hook();
        let p = text(300, 46);
        let (_, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
        let entry = rec.entry.expect("stored");
        let span = span(p.tokens.len());

        for requested in [400, 500] {
            let longer = text(requested, 46);
            pool.begin_request();
            pool.wrote_pages(span as u64 / PAGE as u64, 2);
            let grant = match h
                .admit(&longer, 16, Path::Single, Request::default(), &pool)
                .unwrap()
            {
                Admission::Granted(g) => g,
                other => panic!("{other:?}"),
            };
            assert_eq!(grant.kind, TicketKind::Hit);
            assert_eq!(grant.prefix_len, span);
            let hit = h.hit(grant.ticket, &pool).expect("hit confirms");
            assert_eq!(hit.entry, entry);
        }

        let m = h.metrics();
        assert_eq!(m.hits, 2);
        assert_eq!(m.reused_tokens, 2 * span as u64);
        assert_eq!(m.reused_pages, 4);
        assert_eq!(m.misses, 1);
        assert_eq!(m.stores, 1);
        assert_eq!(m.open_tickets, 0);
        assert_ne!(m.reused_tokens, 400 + 500);
    }
    /// The serving adapter moves a counter only when the runtime confirmed the
    /// transition. Admission alone is not a hit, a fresh grant is not a miss,
    /// and an abandoned grant is a release.
    #[test]
    fn the_serving_adapter_counts_only_confirmed_transitions() {
        let mut hook = ServingPrefixHook::new();
        let hit_ticket = hook.grant_hit();
        assert_eq!(hook.metrics().hits, 0, "admission is not a hit");
        assert_eq!(hook.open_tickets(), 1);
        hook.hit(hit_ticket, 300, 128).expect("confirmed restore");
        let m = hook.metrics();
        assert_eq!(m.hits, 1);
        assert_eq!(m.reused_tokens, 300);
        assert_eq!(m.reused_pages, 3);
        assert_eq!(m.open_tickets, 0);

        let fresh = hook.grant_fresh();
        assert_eq!(hook.metrics().misses, 0, "a grant is not a miss");
        hook.miss(fresh, true).expect("completed prefill");
        let m = hook.metrics();
        assert_eq!(m.misses, 1);
        assert_eq!(m.stores, 1);

        let abandoned = hook.grant_hit();
        hook.release(abandoned).expect("abandoned grant");
        let m = hook.metrics();
        assert_eq!(m.releases, 1);
        assert_eq!(m.hits, 1, "the release did not become a hit");
        assert_eq!(m.misses, 1);
        assert_eq!(m.open_tickets, 0);
    }

    /// A closed or kind-mismatched event is a fault and leaves every counter
    /// except `hook_faults` unchanged; `bypasses` is separate from `refusals`.
    #[test]
    fn the_serving_adapter_refuses_invalid_events_and_labels_bypasses() {
        let mut hook = ServingPrefixHook::new();
        let fresh = hook.grant_fresh();
        assert!(
            hook.hit(fresh, 128, 128).is_err(),
            "a fresh ticket cannot hit"
        );
        assert_eq!(hook.metrics().hook_faults, 1);
        hook.miss(fresh, false)
            .expect("the fresh ticket is still open");
        assert!(
            hook.miss(fresh, false).is_err(),
            "a closed ticket cannot miss"
        );
        assert_eq!(hook.metrics().hook_faults, 2);
        assert_eq!(hook.metrics().open_tickets, 0);

        hook.note_bypass("mtp");
        hook.note_refusal("image_identity");
        let m = hook.metrics();
        assert_eq!(m.bypasses, 1);
        assert_eq!(m.refusals.get("mtp"), Some(&1));
        assert_eq!(m.refusals.get("image_identity"), Some(&1));
    }

    /// A long-lived server closes one ticket per request. If the registry kept
    /// every closed ticket, the process would grow by one node per request for
    /// its whole life. The newest tombstone window stays readable as
    /// `TicketClosed`; older ids are `UnknownTicket`, which is still a counted
    /// fault and never a successful transition.
    #[test]
    fn closed_serving_tickets_are_pruned_to_a_bounded_registry() {
        let mut hook = ServingPrefixHook::new();
        let mut newest = 0;
        for _ in 0..(TICKET_TOMBSTONES + 1_000) {
            let ticket = hook.grant_fresh();
            hook.miss(ticket, false).expect("completed miss");
            newest = ticket;
        }
        assert_eq!(hook.open_tickets(), 0);
        assert!(
            hook.tracked_tickets() <= TICKET_TOMBSTONES,
            "closed tickets accumulated: {} tracked",
            hook.tracked_tickets()
        );
        assert_eq!(
            hook.metrics().misses,
            (TICKET_TOMBSTONES + 1_000) as u64,
            "pruning must not move the transition counters"
        );
        assert_eq!(hook.metrics().hook_faults, 0);
        assert!(matches!(
            hook.release(newest),
            Err(HookFault::TicketClosed { .. })
        ));
        assert_eq!(
            hook.release(1),
            Err(HookFault::UnknownTicket(1)),
            "an evicted tombstone is unknown, still a fault"
        );
        assert_eq!(hook.metrics().hook_faults, 2);
    }

    /// The ticket registry has a 4,096-node tombstone window; the entry
    /// registry now matches it. A server that stores and evicts one prefix per
    /// request must not retain one `EntrySlot` (with its full token vector) per
    /// request forever. This is the bounded-memory regression: 5,000 and 10,000
    /// cycles stay inside the declared window and debug-visible state saturates
    /// instead of growing linearly.
    #[test]
    fn entry_tombstones_are_pruned_to_a_bounded_registry() {
        let (mut h, mut pool) = hook();
        let mut entries_at_5k = 0;
        let mut bytes_at_5k = 0;
        for cycle in 0..10_000u32 {
            // The same prompt every cycle keeps token magnitudes constant, so
            // the debug-byte comparison measures retention, not decimal width.
            let p = text(300, 1);
            let (_grant, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
            let entry = rec.entry.expect("the split endpoint stored");
            h.evict(entry).expect("evict the entry it just stored");
            if cycle + 1 == 5_000 {
                entries_at_5k = h.tracked_entries();
                bytes_at_5k = format!("{h:?}").len();
                assert_eq!(h.metrics().live_entries, 0);
                assert!(
                    entries_at_5k <= ENTRY_TOMBSTONES,
                    "5,000 cycles retained {entries_at_5k} entries"
                );
            }
        }
        let last_entry = h.next_entry - 1;
        assert_eq!(h.metrics().live_entries, 0, "every cycle evicted its entry");
        assert!(h.table().entries().is_empty(), "the table itself is empty");
        assert!(h.tracked_tickets() <= TICKET_TOMBSTONES);
        assert!(
            h.tracked_entries() <= ENTRY_TOMBSTONES,
            "the entry registry grew past its tombstone window: {} at 10,000 cycles",
            h.tracked_entries()
        );
        assert_eq!(
            h.tracked_entries(),
            entries_at_5k,
            "retention must saturate, not grow linearly between 5,000 and 10,000 cycles"
        );
        let bytes_at_10k = format!("{h:?}").len();
        assert!(
            bytes_at_10k <= bytes_at_5k + 65_536,
            "debug state grew {} -> {} bytes between 5,000 and 10,000 cycles",
            bytes_at_5k,
            bytes_at_10k
        );
        assert_eq!(
            h.entry_state(1),
            None,
            "entry 1's tombstone aged out of the bounded registry"
        );
        assert_eq!(
            h.entry_state(last_entry),
            Some(EntryState::Evicted),
            "the newest tombstone is still readable"
        );
        assert_eq!(
            h.ticket_entry(10_000),
            Some(last_entry),
            "a retained closed ticket still names a retained entry"
        );
        assert_eq!(
            h.entry_state(h.ticket_entry(10_000).expect("retained ticket")),
            Some(EntryState::Evicted),
            "ticket_entry and entry_state agree for the tombstone window"
        );
        assert_eq!(
            h.evict(1),
            Err(HookFault::UnknownEntry(1)),
            "a pruned id is unknown, still a fault"
        );
        assert_eq!(
            h.evict(last_entry),
            Err(HookFault::EntryAlreadyGone {
                entry: last_entry,
                state: EntryState::Evicted,
            })
        );
        assert_eq!(h.metrics().evictions, 10_000);
        assert_eq!(h.metrics().hook_faults, 2);
    }

    /// Run the legal issue/release-boundary sequence for `pairs` store +
    /// open-hit-ticket pairs. Every entry is evicted while its open hit ticket
    /// still names it, every hit ticket is released, and one cold admit then
    /// prunes the ticket window. `first_entry_state` is the expected state of
    /// entry 1 after that terminal `issue`.
    fn issue_prune_sequence(pairs: u32, first_entry_state: Option<EntryState>) {
        let g = geometry(9_000, 1);
        let mut h = PrefixHook::new(&g, RowAliasing::PerSlot).expect("hook");
        let mut pool = Ledger::new(PAGE, Some(128));

        let mut hit_tickets = Vec::new();
        let mut entries = Vec::new();
        for i in 0..pairs {
            let p = text(300, i);
            let (_grant, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
            let entry = rec.entry.expect("stored");
            entries.push(entry);
            // An open hit ticket names the entry, as an in-flight restore
            // would; it protects the entry from the entry prune.
            let continuation = text(320, i);
            pool.begin_request();
            let grant = match h
                .admit(&continuation, 16, Path::Single, Request::default(), &pool)
                .expect("admit")
            {
                Admission::Granted(grant) => grant,
                Admission::Refused(reason) => panic!("continuation refused: {reason:?}"),
            };
            assert_eq!(grant.kind, TicketKind::Hit, "cycle {i}");
            assert_eq!(grant.entry, Some(entry));
            hit_tickets.push(grant.ticket);
        }
        assert_eq!(h.metrics().live_entries, pairs as u64);
        assert_eq!(h.table().metrics().entries, pairs as u64);
        assert_eq!(h.tracked_tickets(), pairs as usize);
        assert_eq!(h.tracked_entries(), pairs as usize);

        // Evict every entry while its open ticket still names it. The open
        // ticket protects the tombstone, so the entry registry cannot drop
        // anything yet; the table and live gauge empty out.
        for entry in &entries {
            h.evict(*entry).expect("evict a live entry");
        }
        assert_eq!(h.metrics().live_entries, 0);
        assert_eq!(h.table().metrics().entries, 0);
        assert_eq!(h.tracked_entries(), pairs as usize);

        // Close the tickets. They are retained tombstones and still name
        // their entries, so no entry is orphaned until `issue` prunes them.
        for ticket in &hit_tickets {
            h.release(*ticket).expect("release the open hit ticket");
        }
        assert_eq!(h.metrics().open_tickets, 0);
        assert_eq!(h.tracked_tickets(), pairs as usize);
        assert_eq!(h.tracked_entries(), pairs as usize);

        // One cold admission prunes the ticket tombstones to the 4,096
        // cap. The entries those tickets were the last referent for must
        // leave in the same `issue`, leaving exactly the entry window.
        let cold = text(300, 99_999);
        pool.begin_request();
        let cold_grant = match h
            .admit(&cold, 16, Path::Single, Request::default(), &pool)
            .expect("cold admit")
        {
            Admission::Granted(grant) => grant,
            Admission::Refused(reason) => panic!("cold admission refused: {reason:?}"),
        };
        h.release(cold_grant.ticket)
            .expect("release the cold ticket");

        assert_eq!(h.tracked_tickets(), TICKET_TOMBSTONES);
        assert_eq!(
            h.tracked_entries(),
            ENTRY_TOMBSTONES,
            "{pairs} pairs left {} dead entries after the ticket prune",
            h.tracked_entries()
        );
        assert_eq!(h.metrics().live_entries, 0);
        assert_eq!(h.table().metrics().entries, 0);
        assert_eq!(h.metrics().open_tickets, 0);

        // Oldest/newest semantics: the oldest entry only leaves when the
        // prune actually ran; the newest tombstone is always retained.
        assert_eq!(h.entry_state(1), first_entry_state);
        assert_eq!(
            h.entry_state(pairs as u64),
            Some(EntryState::Evicted),
            "the newest entry tombstone must survive the window"
        );
        let first_fault = h.evict(1);
        match first_entry_state {
            Some(EntryState::Evicted) => assert_eq!(
                first_fault,
                Err(HookFault::EntryAlreadyGone {
                    entry: 1,
                    state: EntryState::Evicted,
                })
            ),
            None => assert_eq!(first_fault, Err(HookFault::UnknownEntry(1))),
            state => panic!("unexpected first entry state {state:?}"),
        }

        // Retention-only: no transition counter moved, and the only fault
        // is the deliberate oldest-entry probe above.
        let m = h.metrics();
        assert_eq!(m.stores, pairs as u64);
        assert_eq!(m.misses, pairs as u64);
        assert_eq!(m.evictions, pairs as u64);
        assert_eq!(m.releases, pairs as u64 + 1);
        assert_eq!(m.hits, 0, "no hit was confirmed");
        assert_eq!(m.invalidations, 0);
        assert_eq!(m.hook_faults, 1, "only the evict(1) probe faulted");
        assert_eq!(m.live_entries, 0);
        assert_eq!(m.open_tickets, 0);
        assert_eq!(m.reused_tokens, 0);
        assert_eq!(m.reused_pages, 0);
        assert_eq!(
            m.refusals.len(),
            1,
            "only the cold-cache identity miss is labelled"
        );
        assert_eq!(m.refusals.get("identity"), Some(&(pairs as u64 + 1)));
    }

    /// The exact 4,097 legal sequence: the smallest overshoot of the entry
    /// window, with every dead entry protected by an open hit ticket until the
    /// terminal issue prunes the ticket window. Before the issue-time entry
    /// prune this ended idle with 4,097 dead `EntrySlot`s.
    #[test]
    fn ticket_pruning_in_issue_prunes_the_entries_it_orphans() {
        issue_prune_sequence(ENTRY_TOMBSTONES as u32 + 1, None);
    }

    /// Exactly 4,096 entries is the boundary: the terminal issue prunes one
    /// ticket tombstone but must not prune any entry, including the oldest.
    #[test]
    fn ticket_pruning_in_issue_keeps_the_entry_window_boundary() {
        issue_prune_sequence(ENTRY_TOMBSTONES as u32, Some(EntryState::Evicted));
    }

    /// A larger overshoot (4,200) must land on the same idle bound.
    #[test]
    fn ticket_pruning_in_issue_prunes_a_larger_overshoot() {
        issue_prune_sequence(4_200, None);
    }

    /// The issue-time prune uses the same reference rules as the other paths:
    /// a live entry and an entry named by a still-open hit ticket survive even
    /// when the prune runs, and only orphaned dead entries leave.
    #[test]
    fn issue_pruning_keeps_live_and_open_ticket_entries() {
        let g = geometry(9_000, 1);
        let mut h = PrefixHook::new(&g, RowAliasing::PerSlot).expect("hook");
        let mut pool = Ledger::new(PAGE, Some(128));
        let pairs = ENTRY_TOMBSTONES as u32 + 1;
        let mut hit_tickets = Vec::new();
        for i in 0..pairs {
            let p = text(300, i);
            let (_grant, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
            let entry = rec.entry.expect("stored");
            let continuation = text(320, i);
            pool.begin_request();
            let grant = match h
                .admit(&continuation, 16, Path::Single, Request::default(), &pool)
                .expect("admit")
            {
                Admission::Granted(grant) => grant,
                Admission::Refused(reason) => panic!("continuation refused: {reason:?}"),
            };
            assert_eq!(grant.kind, TicketKind::Hit);
            assert_eq!(grant.entry, Some(entry));
            hit_tickets.push(grant.ticket);
        }
        for i in 0..pairs {
            h.evict(i as EntryId + 1).expect("evict each live entry");
        }
        assert_eq!(h.tracked_entries(), pairs as usize);

        // A live entry created after the entries are dead: its store ticket is
        // closed but still retained, and the entry itself is never a candidate.
        let live_prompt = text(300, 99_999);
        let (_grant, live_rec) = fresh_cycle(&mut h, &mut pool, &live_prompt, 16);
        let live_entry = live_rec.entry.expect("stored");
        assert_eq!(h.entry_state(live_entry), Some(EntryState::Live));
        assert_eq!(h.tracked_entries(), pairs as usize + 1);

        // Release the two oldest hit tickets. Their entries become orphaned,
        // but the tickets are still retained (and still name them) until the
        // terminal issue prunes the ticket window.
        h.release(hit_tickets[0]).expect("release oldest");
        h.release(hit_tickets[1]).expect("release next");
        let kept_open = hit_tickets[100];
        let kept_entry = h.ticket_entry(kept_open).expect("open ticket names entry");
        assert_eq!(kept_entry, 101);

        let cold = text(300, 88_888);
        pool.begin_request();
        let cold_grant = match h
            .admit(&cold, 16, Path::Single, Request::default(), &pool)
            .expect("cold admit")
        {
            Admission::Granted(grant) => grant,
            Admission::Refused(reason) => panic!("cold admission refused: {reason:?}"),
        };
        h.release(cold_grant.ticket).expect("release cold");

        assert_eq!(h.tracked_tickets(), TICKET_TOMBSTONES);
        assert_eq!(h.tracked_entries(), ENTRY_TOMBSTONES);
        assert_eq!(h.entry_state(1), None, "the orphaned oldest entries left");
        assert_eq!(h.entry_state(2), None);
        assert_eq!(
            h.entry_state(live_entry),
            Some(EntryState::Live),
            "the live entry was not a prune candidate"
        );
        assert_eq!(h.metrics().live_entries, 1);
        assert_eq!(h.table().metrics().entries, 1);
        assert_eq!(
            h.entry_state(kept_entry),
            Some(EntryState::Evicted),
            "the entry an open hit ticket names was protected"
        );
        assert_eq!(
            h.hit(kept_open, &pool),
            Err(HookFault::EntryNotLive {
                entry: kept_entry,
                state: EntryState::Evicted,
            }),
            "the open ticket resolves its entry, never UnknownEntry"
        );
        assert_eq!(
            h.metrics().open_tickets,
            pairs as u64 - 2,
            "a refused hit stays open alongside the other unreleased grants"
        );
        assert_eq!(h.metrics().stores, pairs as u64 + 1);
        assert_eq!(h.metrics().misses, pairs as u64 + 1);
        assert_eq!(h.metrics().evictions, pairs as u64);
        assert_eq!(h.metrics().hits, 0);
        assert_eq!(h.metrics().hook_faults, 1, "only the refused hit faulted");
        assert_eq!(
            h.metrics().refusals.get("identity"),
            Some(&(pairs as u64 + 2)),
            "every cold store plus the final cold admit is an identity miss"
        );
        assert_eq!(h.tracked_entries(), ENTRY_TOMBSTONES);
        assert_eq!(h.entry_state(live_entry), Some(EntryState::Live));

        let mut released = 2 + 1;
        for ticket in &hit_tickets {
            if h.ticket_state(*ticket) == Some(TicketState::Open) {
                h.release(*ticket).expect("release the remaining grant");
                released += 1;
            }
        }
        assert_eq!(h.metrics().open_tickets, 0);
        assert_eq!(h.metrics().releases, released);
        assert_eq!(released, pairs as u64 + 1);
        assert_eq!(
            h.tracked_entries(),
            ENTRY_TOMBSTONES,
            "release only closes tickets; it does not run another prune"
        );
        assert_eq!(h.entry_state(live_entry), Some(EntryState::Live));
    }

    /// An entry a still-open hit ticket names must survive entry pruning even
    /// after the table invalidated it: `hit` must report the lifecycle fault
    /// (`EntryNotLive`), never `UnknownEntry` because the registry forgot it.
    #[test]
    fn an_open_hit_ticket_keeps_its_entry_across_entry_pruning() {
        let (mut h, mut pool) = hook();
        let base = text(300, 7);
        let (_grant, rec) = fresh_cycle(&mut h, &mut pool, &base, 16);
        let entry = rec.entry.expect("stored");
        let continuation = text(320, 7);
        pool.begin_request();
        let grant = match h
            .admit(&continuation, 16, Path::Single, Request::default(), &pool)
            .expect("admit")
        {
            Admission::Granted(grant) => grant,
            Admission::Refused(reason) => panic!("continuation refused: {reason:?}"),
        };
        assert_eq!(grant.kind, TicketKind::Hit);
        assert_eq!(grant.entry, Some(entry));
        // Churn far past the entry window. The open hit ticket is never pruned,
        // so the entry it names must stay resolvable even after the table's ring
        // reuses its row.
        for cycle in 0..(ENTRY_TOMBSTONES as u32 + 8) {
            let p = text(300, 10_000 + cycle);
            let (_grant, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
            h.evict(rec.entry.expect("stored")).expect("evict");
        }
        assert!(
            h.tracked_entries() <= ENTRY_TOMBSTONES,
            "{} entries after churn",
            h.tracked_entries()
        );
        assert_eq!(
            h.entry_state(entry),
            Some(EntryState::Invalidated),
            "ring reuse invalidated the open ticket's entry, but did not forget it"
        );
        assert_eq!(h.ticket_entry(grant.ticket), Some(entry));
        assert_eq!(
            h.hit(grant.ticket, &pool),
            Err(HookFault::EntryNotLive {
                entry,
                state: EntryState::Invalidated,
            }),
            "an open ticket resolves its entry and reports the lifecycle state"
        );
    }

    /// Pruning is retention-only: a live entry is never removed, a continuation
    /// still restores it, and a foreign prompt of the same length never becomes
    /// a hit because older tombstones left the registry.
    #[test]
    fn pruning_keeps_live_entries_and_exact_prefix_identity() {
        let (mut h, mut pool) = hook();
        for cycle in 0..(ENTRY_TOMBSTONES as u32 + 8) {
            let p = text(300, 20_000 + cycle);
            let (_grant, rec) = fresh_cycle(&mut h, &mut pool, &p, 16);
            h.evict(rec.entry.expect("stored")).expect("evict");
        }
        assert_eq!(h.metrics().live_entries, 0);
        let stored = text(300, 42);
        let (_grant, rec) = fresh_cycle(&mut h, &mut pool, &stored, 16);
        let entry = rec.entry.expect("stored");
        assert_eq!(h.metrics().live_entries, 1);
        assert_eq!(h.entry_state(entry), Some(EntryState::Live));
        assert!(
            h.tracked_entries() <= ENTRY_TOMBSTONES + 1,
            "one live entry plus the tombstone window, got {}",
            h.tracked_entries()
        );

        // The same token bytes with a longer tail restore the stored span.
        let continuation = text(320, 42);
        pool.begin_request();
        let grant = match h
            .admit(&continuation, 16, Path::Single, Request::default(), &pool)
            .expect("admit")
        {
            Admission::Granted(grant) => grant,
            Admission::Refused(reason) => panic!("continuation refused: {reason:?}"),
        };
        assert_eq!(grant.kind, TicketKind::Hit);
        assert_eq!(grant.entry, Some(entry));
        assert_eq!(h.hit(grant.ticket, &pool).expect("hit").prefix_len, 256);

        // A prompt that diverges inside the stored span is a fresh grant with
        // the identity refusal, never a hit and never an entry restore.
        let mut foreign = text(320, 42);
        foreign.tokens[200] ^= 0xffff;
        pool.begin_request();
        let foreign_grant = match h
            .admit(&foreign, 16, Path::Single, Request::default(), &pool)
            .expect("admit")
        {
            Admission::Granted(grant) => grant,
            Admission::Refused(reason) => panic!("foreign admission refused: {reason:?}"),
        };
        assert_eq!(foreign_grant.kind, TicketKind::Fresh);
        assert_eq!(foreign_grant.entry, None, "no entry may be restored");
        assert_eq!(
            foreign_grant.refusal,
            Some(Refusal::Identity),
            "the same-length foreign prefix must miss on identity"
        );
    }

    #[test]
    fn serving_hook_prunes_oldest_closed_and_preserves_pinned_open_across_restore() {
        let mut sh = ServingPrefixHook::new();
        let pinned: Vec<Ticket> = (0..64).map(|_| sh.grant_fresh()).collect();
        let mut closed = Vec::new();
        for i in 0..(TICKET_TOMBSTONES + 200) {
            let t = sh.grant_fresh();
            if i % 5 == 0 {
                sh.release(t).unwrap();
            } else {
                sh.miss(t, i % 3 == 0).unwrap();
            }
            closed.push(t);
        }
        assert_eq!(sh.tracked_tickets(), TICKET_TOMBSTONES);
        // Oldest 264 closed tickets were evicted; newest remain closed.
        for &t in &closed[..264] {
            assert_eq!(sh.miss(t, false), Err(HookFault::UnknownTicket(t)));
        }
        let surviving_closed = *closed.last().unwrap();
        assert!(matches!(
            sh.miss(surviving_closed, false),
            Err(HookFault::TicketClosed { .. })
        ));
        // Snapshot + restore preserves both pinned open tickets and closed-ticket pruning.
        let snap = sh.snapshot();
        let mut restored = ServingPrefixHook::new();
        restored.restore(snap);
        for &t in &pinned {
            restored
                .miss(t, false)
                .expect("pinned open ticket survives restore");
        }
        let extra = restored.grant_fresh();
        restored.miss(extra, false).unwrap();
        assert_eq!(restored.tracked_tickets(), TICKET_TOMBSTONES);
        assert_eq!(restored.open_tickets(), 0);
    }

    #[test]
    fn serving_hook_ring_matches_hashmap_reference_under_out_of_order_and_overflow_stress() {
        #[derive(Default)]
        struct RefHook {
            tickets: HashMap<Ticket, ServingTicket>,
            closed: BinaryHeap<Reverse<Ticket>>,
            next: Ticket,
            open: u64,
        }
        impl RefHook {
            fn new() -> Self {
                Self {
                    next: 1,
                    ..Self::default()
                }
            }
            fn issue(&mut self, kind: TicketKind) -> Ticket {
                let t = self.next;
                self.next += 1;
                self.tickets.insert(
                    t,
                    ServingTicket {
                        kind,
                        state: TicketState::Open,
                    },
                );
                self.open += 1;
                while self.tickets.len() > TICKET_TOMBSTONES {
                    let Some(Reverse(old)) = self.closed.pop() else {
                        break;
                    };
                    self.tickets.remove(&old);
                }
                t
            }
            fn close(
                &mut self,
                t: Ticket,
                kind: TicketKind,
                state: TicketState,
                ev: &'static str,
            ) -> Result<(), HookFault> {
                match self.tickets.get_mut(&t) {
                    None => Err(HookFault::UnknownTicket(t)),
                    Some(s) if s.state != TicketState::Open => Err(HookFault::TicketClosed {
                        ticket: t,
                        state: s.state,
                    }),
                    Some(s) if s.kind != kind => Err(HookFault::NotThatKind {
                        ticket: t,
                        kind: s.kind,
                        event: ev,
                    }),
                    Some(s) => {
                        s.state = state;
                        self.closed.push(Reverse(t));
                        self.open -= 1;
                        Ok(())
                    }
                }
            }
            fn release(&mut self, t: Ticket) -> Result<(), HookFault> {
                match self.tickets.get_mut(&t) {
                    None => Err(HookFault::UnknownTicket(t)),
                    Some(s) if s.state != TicketState::Open => Err(HookFault::TicketClosed {
                        ticket: t,
                        state: s.state,
                    }),
                    Some(s) => {
                        s.state = TicketState::Released;
                        self.closed.push(Reverse(t));
                        self.open -= 1;
                        Ok(())
                    }
                }
            }
        }

        let mut fast = ServingPrefixHook::new();
        let mut r = RefHook::new();
        let mut live: Vec<Ticket> = Vec::new();
        let mut pinned: Vec<Ticket> = Vec::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_rand = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Pin 32 long-lived tickets that stay open across > 2x TICKET_TOMBSTONES
        // issues to stress the ring -> overflow -> overflow_closed path.
        for i in 0..32 {
            let t = if i % 2 == 0 {
                let a = fast.grant_hit();
                let b = r.issue(TicketKind::Hit);
                assert_eq!(a, b);
                a
            } else {
                let a = fast.grant_fresh();
                let b = r.issue(TicketKind::Fresh);
                assert_eq!(a, b);
                a
            };
            pinned.push(t);
        }

        for step in 0..12_000usize {
            let roll = next_rand() % 100;
            if roll < 52 || live.is_empty() {
                let kind = if next_rand() & 1 == 0 {
                    TicketKind::Hit
                } else {
                    TicketKind::Fresh
                };
                let a = match kind {
                    TicketKind::Hit => fast.grant_hit(),
                    TicketKind::Fresh => fast.grant_fresh(),
                };
                let b = r.issue(kind);
                assert_eq!(a, b);
                live.push(a);
            } else {
                let idx = (next_rand() as usize) % live.len();
                let t = live.swap_remove(idx);
                let action = next_rand() % 3;
                let (ra, rb) = match action {
                    0 => (
                        fast.hit(t, 512, 128),
                        r.close(t, TicketKind::Hit, TicketState::Hit, "hit"),
                    ),
                    1 => (
                        fast.miss(t, true),
                        r.close(t, TicketKind::Fresh, TicketState::Missed, "miss"),
                    ),
                    _ => (fast.release(t), r.release(t)),
                };
                assert_eq!(ra, rb, "step={step} close t={t} action={action}");
                if ra.is_err() {
                    // Wrong-kind fault keeps ticket open; put it back to close later.
                    live.push(t);
                }
            }
            if step == 6_000 {
                // Close half of the overflow-resident pinned tickets out of order.
                for &t in &pinned[..16] {
                    let ra = fast.release(t);
                    let rb = r.release(t);
                    assert_eq!(ra, rb);
                }
                // Snapshot + restore mid-stream!
                let snap = fast.snapshot();
                fast = ServingPrefixHook::new();
                fast.restore(snap);
            }
            if step % 97 == 0 {
                // Probe an old/pruned or recently closed ticket for exact fault parity.
                let probe = (next_rand() % (r.next + 4)) as Ticket;
                assert_eq!(
                    fast.release(probe),
                    r.release(probe),
                    "probe={probe} step={step}"
                );
                live.retain(|&x| x != probe);
                pinned.retain(|&x| x != probe);
            }
            assert_eq!(fast.tracked_tickets(), r.tickets.len(), "step={step}");
            assert_eq!(fast.open_tickets(), r.open, "step={step}");
        }
        // Drain remaining pinned & live tickets cleanly.
        for t in pinned.into_iter().chain(live.into_iter()) {
            assert_eq!(fast.release(t), r.release(t));
        }
        assert_eq!(fast.open_tickets(), 0);
        assert_eq!(fast.tracked_tickets(), r.tickets.len());
    }

    #[test]
    #[ignore = "CPU microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_serving_prefix_hook_lifecycle() {
        use std::hint::black_box;
        use std::time::Instant;

        fn run_bench<F: FnMut() -> u64>(label: &str, iters: usize, mut f: F) {
            let mut sink = 0u64;
            for _ in 0..(iters / 10).max(16) {
                sink ^= black_box(f());
            }
            let mut runs = [0.0f64; 5];
            for r in &mut runs {
                let t0 = Instant::now();
                for _ in 0..iters {
                    sink ^= black_box(f());
                }
                *r = t0.elapsed().as_nanos() as f64 / iters as f64;
            }
            runs.sort_by(f64::total_cmp);
            eprintln!(
                "BENCH {:48} median={:8.2} ns  runs=[{:.1}, {:.1}, {:.1}, {:.1}, {:.1}] (sink={sink})",
                label, runs[2], runs[0], runs[1], runs[2], runs[3], runs[4]
            );
        }

        // 1. Steady-state serving lifecycle at full 4096 tombstone window (monotonic close)
        let mut hook = ServingPrefixHook::new();
        for _ in 0..(TICKET_TOMBSTONES + 128) {
            let t = hook.grant_hit();
            hook.hit(t, 2048, 128).unwrap();
        }
        run_bench(
            "prefix_hook steady grant_hit+hit (4096 full)",
            50_000,
            || {
                let t = hook.grant_hit();
                hook.hit(t, 4096, 128).unwrap();
                t
            },
        );

        // 2. Concurrent C256 window (256 in-flight open tickets, out-of-order closes)
        let mut hook256 = ServingPrefixHook::new();
        for _ in 0..(TICKET_TOMBSTONES + 128) {
            let t = hook256.grant_fresh();
            hook256.miss(t, true).unwrap();
        }
        let mut inflight = [0u64; 256];
        for slot in &mut inflight {
            *slot = hook256.grant_hit();
        }
        let mut cursor = 0usize;
        run_bench("prefix_hook C256 out-of-order grant+close", 50_000, || {
            let idx = (cursor * 17) & 255;
            let old = inflight[idx];
            if cursor & 3 == 0 {
                hook256.release(old).unwrap();
            } else {
                hook256.hit(old, 1024, 128).unwrap();
            }
            let next = hook256.grant_hit();
            inflight[idx] = next;
            cursor += 1;
            next
        });
    }
}
