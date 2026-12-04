//! A budgeted host tier for prefix checkpoints a pressure eviction would
//! otherwise drop.
//!
//! The device cache is the hot tier. When one of its proven eviction paths
//! takes an idle checkpoint, [`Serving::park_policy_victims`] may copy that
//! checkpoint's **logical** placement into this rank's host memory before the
//! device bytes are cleared: every plane's pages in token order followed by the
//! whole continuation row. A chained checkpoint has its ancestors' pages
//! flattened into the same image, so the image is standalone: the parent
//! entries may retire afterwards without making the parked endpoint
//! unreadable.
//!
//! The image holds no physical page ids, no lease, no row id and no device
//! address. It carries a stripped [`CachedPrefix`] (key, arm, span, reply bit
//! and clocks, with every device ownership field cleared) and a rank-neutral
//! origin digest. [`Serving::host_candidates`] exposes those stripped entries
//! to admission, which applies exactly the resident key/arm checks; a selected
//! image is rehydrated into a *fresh* fragmented page lease and a fresh
//! snapshot row through the rank-local
//! [`HostTransfer`](crate::session::host_transfer), then published as a
//! standalone chain head. The admission vote is the caller's: this module
//! never runs a rank collective.
//!
//! A restore is resumable, not one blocking copy. [`Serving::host_restore_begin`]
//! reserves the image, lease, page ids and row once; the scheduler feeds
//! [`Serving::host_restore_advance`] at most one staging-derived slice between
//! real decode rounds, and each slice is fenced before it returns so a victim
//! park may reuse the one pinned window. [`Serving::host_restore_finish`]
//! publishes only a complete, fenced ticket after the caller's all-rank vote;
//! abort and teardown return the same resources. The one
//! `[ host-tier ] restore ...` line carries the per-rank stage split and slice
//! counts; nothing is logged per piece.
//!
//! The store is bounded by host memory the process may actually use: half of
//! `MemAvailable` capped by cgroup v2 headroom, capped again at 64 GiB across
//! the world and divided by the world degree. Nothing is probed or allocated
//! until the first eviction reaches the tier. Oldest images are dropped first;
//! the transfer staging window, an in-flight record and the freed payloads kept
//! for later parks are charged to the same bound, and those spares are freed
//! before any image.

use super::*;
use crate::session::host_transfer::{HostImage, HostTransfer, UploadCursor};
use crate::session::KvPlane;
use anyhow::{Context, Result};
use sha2::Sha256;
use std::collections::{BTreeSet, VecDeque};
use std::time::Instant;

/// Upper bound on the tier across the whole world, before the per-rank
/// division. A fixed number, never the machine's reported RAM: a 1 TiB host
/// must not promise a terabyte of parked images.
const WORLD_HOST_TIER_CAP_BYTES: u64 = 64 << 30;

/// One staging window a rank keeps for every park and return. It is never
/// larger than an eighth of the rank's budget.
const STAGING_TARGET_BYTES: u64 = 64 << 20;
const MIN_USEFUL_TIER_BYTES: u64 = 8 << 20;

/// Freed image payloads a rank keeps for later parks, so a park writes into
/// memory that is already faulted in and a commit or drop does not unmap a
/// whole image on the scheduler thread.
const MAX_SPARE_BUFFERS: usize = 8;
/// 256 MiB holds two full ~96 MB long-context images per rank; spares are
/// charged to the tier's bound like records and freed first under pressure.
const MAX_SPARE_BYTES: u64 = 256 << 20;

/// Whether a spare of `capacity` bytes may carry a `need`-byte image: large
/// enough, and at most a quarter larger, so a small image never pins a much
/// larger allocation.
fn spare_fits(capacity: usize, need: usize) -> bool {
    capacity >= need && capacity - need <= need / 4
}

/// Whether `desc` is a non-reply, strictly longer checkpoint on the exact same
/// domain, arm and token prefix as `anc` (so `desc` supersedes `anc` for any
/// linear continuation of this conversation).
fn is_strict_lineage_descendant(desc: &CachedPrefix, anc: &CachedPrefix) -> bool {
    let anc_span = anc.key.span();
    let desc_span = desc.key.span();
    if anc_span == 0
        || desc_span <= anc_span
        || desc.is_reply()
        || desc.arm != anc.arm
        || desc.key.domain_digest() != anc.key.domain_digest()
    {
        return false;
    }
    if let (Some(anc_chain), Some(desc_chain)) = (anc.chain.as_ref(), desc.chain.as_ref()) {
        let anc_blocks = anc_chain.hashes();
        if !anc_blocks.is_empty()
            && desc_chain.hashes().get(anc_blocks.len() - 1) != anc_blocks.last()
        {
            return false;
        }
    }
    desc.key.prefix.tokens.len() >= anc_span
        && desc.key.prefix.tokens[..anc_span] == anc.key.prefix.tokens[..anc_span]
}

/// Host bytes one record's metadata occupies besides its image payload.
/// Counted in the budget so a long prompt's token list is not free.
fn metadata_bytes(meta: &CachedPrefix) -> u64 {
    let tokens = meta.key.prefix.tokens.len() as u64 * 4;
    let images = meta.key.prefix.images.len() as u64
        * std::mem::size_of::<crate::prefix_cache::ImageSpan>() as u64;
    let chain = meta.chain.as_ref().map_or(0, |chain| {
        (std::mem::size_of::<crate::session_cache::BlockChain>()
            + std::mem::size_of_val(chain.hashes())) as u64
    });
    let namespace = meta
        .key
        .namespace
        .as_ref()
        .map_or(0, |namespace| namespace.as_str().len() as u64);
    (std::mem::size_of::<CachedPrefix>() as u64)
        .saturating_add(tokens)
        .saturating_add(images)
        .saturating_add(chain)
        .saturating_add(namespace)
        .saturating_add(256)
}

impl Serving {
    /// After a fatal DMA drain, no page may reach another owner: freeze the
    /// pool before the failed placement's lease is dropped. A clean error
    /// leaves the pool alone; its pages return normally.
    fn freeze_pool_after_fault(&self) {
        if !crate::serve::shutdown::faulted() {
            return;
        }
        if let Some(pool) = self.kv_pool.as_ref() {
            pool.freeze();
        }
    }

    /// A tentative row may be released for reuse only on a clean failure. A
    /// fault stop freezes page ids but not the row ring; keeping the
    /// reservation prevents an already-running admission from writing a row
    /// whose upload was abandoned.
    fn discard_tentative_row(&mut self, slot: i64) {
        if !crate::serve::shutdown::faulted() {
            self.reserved_snapshots.remove(&slot);
        }
    }
}

/// One parked checkpoint image.
struct HostRecord {
    id: u64,
    origin: [u8; 32],
    /// The resident entry's metadata with every device ownership field
    /// cleared. `slot`, `pages`, `lease`, `snapshot_pages` and `page_base` are
    /// never device facts here: a restore publishes a new entry with new ones.
    meta: CachedPrefix,
    /// The packed rank-local payload. Every record has one: a record is only
    /// created after a complete gather, and a shape that stops matching this
    /// boot is removed rather than kept as a half-record.
    image: HostImage,
}

impl HostRecord {
    /// The packed image length, as reported to journals and receipts.
    fn image_bytes(&self) -> u64 {
        self.image.bytes() as u64
    }

    /// Host bytes charged to the bound: the payload allocation, which a
    /// recycled buffer may hold above the packed length, plus metadata.
    fn bytes(&self) -> u64 {
        (self.image.footprint() as u64).saturating_add(metadata_bytes(&self.meta))
    }
}

/// The admission that requested a restore can be off the scheduler stack by
/// the time it finishes. Carry its journal attribution with the upload.
struct RestoreJournal {
    owner: Option<u64>,
    started: Instant,
    event: cache_events::ResidencyEvent,
}

impl RestoreJournal {
    fn begin(record: &HostRecord, events: &cache_events::CacheEvents) -> Self {
        Self {
            owner: events.owner(),
            started: Instant::now(),
            event: cache_events::ResidencyEvent {
                op: "restore",
                at_us: cache_events::now_us(),
                cause: "host_tier",
                outcome: "failed",
                origin: Some(origin_hex(record.origin)),
                slot: record.meta.slot,
                span: record.meta.key.span(),
                pages: record.image.pages() as u64,
                bytes: Some(record.image_bytes()),
                duration_us: 0,
                age_ms: None,
                was_hit: None,
                reply: None,
                chained: None,
            },
        }
    }

    fn finish(mut self, events: &mut cache_events::CacheEvents, outcome: &'static str) {
        self.event.outcome = outcome;
        self.event.duration_us = elapsed_us(self.started, Instant::now());
        events.push_for(self.owner, self.event);
    }
}

/// One bounded step of a resumable host-to-device restore. The scheduler
/// advances at most one step between real decode rounds; the upload itself is
/// not restarted and every returned step has fenced its H2D copies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestoreStep {
    /// No restore is in flight; the caller has nothing to advance.
    Idle,
    /// Bytes of the image uploaded so far, the image's payload bytes, and
    /// whether every byte has been transferred and fenced. `done` never means
    /// published: the all-rank vote and [`Serving::host_restore_finish`] still
    /// own the destination.
    Progress {
        uploaded: u64,
        total: u64,
        done: bool,
    },
    /// This step failed; the lease, row reservation and host record have been
    /// rolled back (the record is a candidate again). The destination may hold
    /// a partial image, so it was never published.
    Failed,
}

/// The largest slice one decode round may feed. It is derived from the rank's
/// one pinned staging window, never a serving switch: a 64 MiB window feeds an
/// eighth of itself (8 MiB) per round, and a tiny window still moves bytes.
const MAX_UPLOAD_QUANTUM_BYTES: usize = 16 << 20;

/// The per-round upload budget for one pinned staging window. The window is
/// split into two H2D slots; a quarter of one slot is one slice, so a slice
/// leaves the other slot and the D2H settle halves untouched between calls.
fn upload_quantum_bytes(pinned_bytes: usize) -> usize {
    (pinned_bytes / 8).clamp(1, MAX_UPLOAD_QUANTUM_BYTES)
}

/// Per-rank stage timings for one completed restore, in microseconds. Reported
/// as the fields of its one `[ host-tier ] restore ...` line: a receipt can
/// split preparation, lease/pressure, the pre-upload fence, the upload plan,
/// active upload, inter-round wait and publication without any per-piece
/// logging. `lookup_us + lease_us + prepare_fence_us + plan_us + scatter_us +
/// inter_round_us + publish_us` covers `total_us` up to bookkeeping between
/// the stages; `evict_us` and `drain_us` are parts of `lease_us` and
/// `scatter_us`, never extra time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RestoreTiming {
    /// Lookup, geometry/key/capacity validation and taking the record.
    lookup_us: u64,
    /// Pool lease, including the one real-pressure retire-and-retry.
    lease_us: u64,
    /// Time inside `evict_idle_prefixes_until` (parking idle victims and
    /// clearing them) on the pressure retry. Part of `lease_us`; 0 when the
    /// first lease succeeded.
    evict_us: u64,
    /// Strict clear, row reservation and the producer-stream fence before the
    /// first H2D byte.
    prepare_fence_us: u64,
    /// The `upload_begin` call: the cursor's copy plan plus the image's shape
    /// and digest validation, which rehashes the whole payload.
    plan_us: u64,
    /// Time inside bounded `upload_advance` calls, including each slice's
    /// H2D fence.
    scatter_us: u64,
    /// Time the ticket waited for decode rounds between its fenced slices.
    inter_round_us: u64,
    /// Publication tail: terminal drain/fence, insert, park victims, clears
    /// and commit.
    publish_us: u64,
    /// Number of nonempty bounded slices fed on a real decode round. A
    /// terminal catch-up after the peers drained is counted in `drain_us`,
    /// never here, so `worst_slice_us` stays a per-round number.
    slices: u64,
    /// Physical H2D copy pieces across paced slices.
    pieces: u64,
    /// Distinct real decode rounds on which this ticket moved bytes.
    peer_rounds: u64,
    worst_slice_us: u64,
    worst_slice_bytes: u64,
    /// Time and bytes spent completing after no more peer rounds were
    /// available, or in the synchronous restore. Always part of `scatter_us`.
    drain_us: u64,
    drain_bytes: u64,
    total_us: u64,
    /// A synchronous restore that ran while this rank's paced ticket was
    /// pending.
    busy: bool,
}

impl RestoreTiming {
    fn note_slice(&mut self, bytes: usize, pieces: usize, duration_us: u64) {
        self.slices = self.slices.saturating_add(1);
        self.pieces = self.pieces.saturating_add(pieces as u64);
        self.scatter_us = self.scatter_us.saturating_add(duration_us);
        if duration_us > self.worst_slice_us {
            self.worst_slice_us = duration_us;
        }
        if bytes as u64 > self.worst_slice_bytes {
            self.worst_slice_bytes = bytes as u64;
        }
    }

    fn note_drain(&mut self, bytes: usize, duration_us: u64) {
        self.drain_us = self.drain_us.saturating_add(duration_us);
        self.drain_bytes = self.drain_bytes.saturating_add(bytes as u64);
        self.scatter_us = self.scatter_us.saturating_add(duration_us);
    }

    fn note_wait(&mut self, waited_us: u64) {
        self.inter_round_us = self.inter_round_us.saturating_add(waited_us);
    }
}

/// One restore reservation and its resumable upload. Paced tickets are held in
/// FIFO order by [`HostTier::pending`], keyed by joining `lane_slot`; a
/// synchronous [`Serving::host_restore`] owns its ticket on its own stack until
/// it publishes or returns it. Either way the source image, the fresh device
/// lease, its page ids and the reserved snapshot row are exclusive to the
/// ticket, so no other admission, park or publication can name them while the
/// upload is paced across decode rounds.
struct PendingRestore {
    id: u64,
    /// Physical lane slot of the joining lane owning this paced ticket, or `-1`
    /// for a stack-local synchronous restore.
    lane_slot: i64,
    record: HostRecord,
    lease: ember_core::PageLease,
    ids_i32: Vec<i32>,
    slot: i64,
    origin: [u8; 32],
    /// The image's exact payload bytes, as the receipt's existing `bytes=`.
    bytes: u64,
    endpoint: usize,
    arm: StateArm,
    reply: bool,
    page_count: usize,
    cursor: UploadCursor,
    uploaded: u64,
    total: u64,
    timing: RestoreTiming,
    /// First and last real decode-round token on which this ticket moved
    /// bytes. `None` means the synchronous wrapper drove it, never a paced
    /// round.
    first_round: Option<u64>,
    last_round: Option<u64>,
    started: Instant,
    journal: Option<RestoreJournal>,
    /// The end of the last fenced work; the gap to the next call is the
    /// inter-round wait this ticket paid.
    last_touch: Instant,
}

impl PendingRestore {
    /// Upload at most `budget` more bytes of this ticket's image and fence
    /// them before returning. `paced` slices are credited to `round`; any
    /// other nonempty step is a drain. An error leaves the cursor terminal:
    /// the caller must return the ticket.
    fn advance(
        &mut self,
        transfer: &mut HostTransfer,
        cuda: &ember_cuda::Cuda,
        budget: usize,
        round: u64,
        paced: bool,
    ) -> Result<RestoreStep> {
        self.timing
            .note_wait(elapsed_us(self.last_touch, Instant::now()));
        let slice_start = Instant::now();
        let slice = transfer.upload_advance(cuda, &mut self.cursor, &self.record.image, budget)?;
        let slice_us = elapsed_us(slice_start, Instant::now());
        self.uploaded = u64::try_from(self.cursor.uploaded_bytes()).unwrap_or(u64::MAX);
        if paced {
            self.timing.note_slice(slice.bytes, slice.pieces, slice_us);
            if slice.bytes > 0 && self.last_round != Some(round) {
                self.last_round = Some(round);
                self.first_round.get_or_insert(round);
                self.timing.peer_rounds = self.timing.peer_rounds.saturating_add(1);
            }
        } else if slice.bytes > 0 {
            self.timing.note_drain(slice.bytes, slice_us);
        }
        self.last_touch = Instant::now();
        Ok(RestoreStep::Progress {
            uploaded: self.uploaded,
            total: self.total,
            done: slice.done,
        })
    }
}

/// A validated parked image waiting in [`HostTier::pending`] behind an earlier
/// active upload. Its `HostRecord` is already removed from `records` and
/// charged in `inflight_bytes` (so no eviction can drop it), while device KV
/// page leasing, snapshot-row reservation and upload planning wait until the
/// ticket reaches the head of the upload queue.
struct QueuedRestore {
    id: u64,
    lane_slot: i64,
    record: HostRecord,
    total: u64,
    lookup_us: u64,
    started: Instant,
    queued_at: Instant,
    journal: Option<RestoreJournal>,
}

/// One entry in [`HostTier::pending`].
enum PendingTicket {
    Queued(QueuedRestore),
    Active(Box<PendingRestore>),
}

impl PendingTicket {
    fn lane_slot(&self) -> i64 {
        match self {
            Self::Queued(queued) => queued.lane_slot,
            Self::Active(active) => active.lane_slot,
        }
    }

    fn progress(&self) -> (u64, u64) {
        match self {
            Self::Queued(queued) => (0, queued.total),
            Self::Active(active) => (active.uploaded, active.total),
        }
    }

    fn is_done(&self) -> bool {
        match self {
            Self::Queued(_) => false,
            Self::Active(active) => active.cursor.is_done(),
        }
    }

    fn is_active_incomplete(&self) -> bool {
        matches!(self, Self::Active(active) if !active.cursor.is_done())
    }

    fn record_bytes(&self) -> u64 {
        match self {
            Self::Queued(queued) => queued.record.bytes(),
            Self::Active(active) => active.record.bytes(),
        }
    }
}

fn elapsed_us(from: Instant, to: Instant) -> u64 {
    u64::try_from(to.saturating_duration_since(from).as_micros()).unwrap_or(u64::MAX)
}

/// The receipt fields of one committed restore. One human-readable line; no
/// per-piece or per-slice log. `round` is the last real decode-round token the
/// ticket moved bytes on, `first_round` the first, and `peer_rounds` counts
/// distinct such rounds. `drain_*` names any terminal catch-up after the
/// peers drained so it cannot be mistaken for a paced slice. `done=1` stays
/// the last field.
fn restore_stage_fields(
    timing: &RestoreTiming,
    first_round: u64,
    last_round: u64,
    uploaded: u64,
    total: u64,
) -> String {
    format!(
        "lookup_us={} lease_us={} prepare_fence_us={} scatter_us={} \
         inter_round_us={} publish_us={} slices={} pieces={} peer_rounds={} \
         worst_slice_us={} worst_slice_bytes={} drain_us={} drain_bytes={} \
         total_us={} round={} first_round={} uploaded={} total={} evict_us={} \
         plan_us={} busy={} done=1",
        timing.lookup_us,
        timing.lease_us,
        timing.prepare_fence_us,
        timing.scatter_us,
        timing.inter_round_us,
        timing.publish_us,
        timing.slices,
        timing.pieces,
        timing.peer_rounds,
        timing.worst_slice_us,
        timing.worst_slice_bytes,
        timing.drain_us,
        timing.drain_bytes,
        timing.total_us,
        last_round,
        first_round,
        uploaded,
        total,
        timing.evict_us,
        timing.plan_us,
        u8::from(timing.busy),
    )
}

/// The process's usable host memory: `MemAvailable` capped by the cgroup v2
/// hierarchy's reclaimable headroom (which already counts the inactive page
/// cache), less the snapshot-overflow host rows a rank registered but has not
/// pinned yet ([`usable_after_pending`]). `None` when unreadable or under a
/// cgroup v1 limit, which is invisible in `MemAvailable`: a cgroup OOM kill
/// is not a recoverable allocation failure, so callers fail closed, exactly
/// as the warm lock does.
pub(crate) fn usable_host_bytes() -> Option<u64> {
    let host = ember_core::engram::resident::HostMemory::read();
    let reading = match host.cgroup {
        ember_core::engram::resident::CgroupHeadroom::Unlimited => host.available,
        ember_core::engram::resident::CgroupHeadroom::Limited(headroom) => {
            host.available.map(|available| available.min(headroom))
        }
        ember_core::engram::resident::CgroupHeadroom::Unknown => None,
    };
    usable_after_pending(reading, super::snapshot_overflow::pending_host_pin_bytes())
}

/// A usable-memory `reading` less the `pending` bytes of overflow host rows
/// whose pin waits on the Engram warm (`EMBER_ENGRAM_PLACEMENT=cards`). The
/// memory still reads free until the pin lands, so a host session tier that
/// sized itself first would budget the same bytes twice. The boot's own
/// sizing read ([`super::snapshot_overflow::boot_host_overflow_rows`]) runs
/// before any rank registers its rows, so it sees `pending == 0`. Saturates
/// at zero; no reading stays no reading.
pub(crate) fn usable_after_pending(reading: Option<u64>, pending: u64) -> Option<u64> {
    reading.map(|reading| reading.saturating_sub(pending))
}

/// The rank's host tier. [`HostTier::new`] is empty and disabled on a cold
/// boot; the first pressure eviction probes memory and allocates the transfer
/// staging.
pub(crate) struct HostTier {
    records: VecDeque<HostRecord>,
    /// Maintained sum of `HostRecord::bytes()` across `records` so `record_bytes`
    /// and `charged_bytes` are O(1) instead of scanning every eviction step.
    records_bytes: u64,
    /// Payloads of dropped images kept for later parks, at most
    /// [`MAX_SPARE_BUFFERS`] and [`MAX_SPARE_BYTES`]. Their capacity is host
    /// memory, so it is charged to the bound like a record.
    spares: Vec<Vec<u8>>,
    /// Maintained sum of the spares' capacities.
    spares_bytes: u64,
    transfer: Option<HostTransfer>,
    /// Per-rank byte bound, resolved once from host memory and the world
    /// degree. `None` means no useful budget or a failed probe.
    bound: Option<u64>,
    probed: bool,
    /// A record removed for a tentative restore still occupies host memory;
    /// charge it until the restore commits or rolls back.
    inflight_bytes: u64,
    /// The next record id. Ids only order records within this boot.
    next_id: u64,
    /// Bytes copied into the host store so far and bytes written back to a
    /// fresh device placement.
    parked: u64,
    restored: u64,
    dropped: u64,
    /// Whether this boot has the same-process rank world a step-0 admission
    /// plan can vote with. An external `--rank`/`--peer` child has no shared
    /// plan, so it must never publish a host hit.
    vote_scope: bool,
    /// Resumable restores queued on this rank in FIFO admission order, keyed by
    /// joining lane slot. At most one ticket is actively uploading at a time;
    /// later arrivals stay `Queued` (holding only their host record in
    /// `inflight_bytes`) until earlier uploads finish, so no admission is
    /// forced cold by a busy ticket and queued lanes never hoard KV pages.
    pending: VecDeque<PendingTicket>,
    /// Lane slots whose deferred ticket failed (during lazy activation or an
    /// upload slice) and whose sentinel lane has not yet been demoted or
    /// aborted by the world plan. Per-slot so one lane's failure never blocks
    /// or poisons sibling tickets.
    failed_lanes: BTreeSet<i64>,
}

impl HostTier {
    pub(crate) fn new(vote_scope: bool) -> Self {
        Self {
            records: VecDeque::new(),
            records_bytes: 0,
            spares: Vec::new(),
            spares_bytes: 0,
            transfer: None,
            bound: None,
            probed: false,
            inflight_bytes: 0,
            next_id: 0,
            parked: 0,
            restored: 0,
            dropped: 0,
            vote_scope,
            pending: VecDeque::new(),
            failed_lanes: BTreeSet::new(),
        }
    }

    /// Whether any paced restore ticket is queued, uploading, or awaiting its
    /// publication vote on this rank.
    fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Whether `lane_slot` currently owns a queued or active paced ticket.
    fn has_lane(&self, lane_slot: i64) -> bool {
        self.pending
            .iter()
            .any(|ticket| ticket.lane_slot() == lane_slot)
    }

    /// Whether an active ticket still has bytes to upload.
    fn has_active_incomplete(&self) -> bool {
        self.pending.iter().any(PendingTicket::is_active_incomplete)
    }

    /// Whether `lane_slot`'s deferred ticket failed and awaits world demotion.
    fn has_failed_lane(&self, lane_slot: i64) -> bool {
        self.failed_lanes.contains(&lane_slot)
    }

    /// Bytes uploaded so far and the image's payload bytes for `lane_slot`,
    /// without touching the transfer or the record.
    fn pending_progress_for(&self, lane_slot: i64) -> Option<(u64, u64)> {
        self.pending
            .iter()
            .find(|ticket| ticket.lane_slot() == lane_slot)
            .map(PendingTicket::progress)
    }

    /// The largest slice one round may feed, from the pooled staging window.
    /// Zero means this boot has no transfer engine and cannot restore.
    fn upload_quantum(&self) -> usize {
        self.transfer.as_ref().map_or(0, |transfer| {
            upload_quantum_bytes(transfer.bounded_pinned_bytes())
        })
    }

    pub(super) fn release_staging(&mut self, stopping: bool) {
        // Every bounded slice is fenced before it returns, so no H2D copy can
        // still read the staging between scheduler calls. Pending tickets at
        // teardown therefore only own host/device bookkeeping: dropping their
        // leases and images is safe. The Serving's pool and page cache are
        // being dropped too, so a partially written lease is never granted to a
        // new owner.
        while let Some(ticket) = self.pending.pop_front() {
            self.inflight_bytes = self.inflight_bytes.saturating_sub(ticket.record_bytes());
            match ticket {
                PendingTicket::Queued(queued) => drop(queued.record),
                PendingTicket::Active(pending) => {
                    drop(pending.lease);
                    drop(pending.record);
                }
            }
        }
        self.failed_lanes.clear();
        self.spares.clear();
        self.spares_bytes = 0;
        let Some(transfer) = self.transfer.take() else {
            return;
        };
        if stopping {
            // cuMemFreeHost is unbounded. Process exit reclaims the
            // pinned window along with the other stopped CUDA owners.
            std::mem::forget(transfer);
        }
    }
}

impl HostTier {
    fn record_bytes(&self) -> u64 {
        debug_assert_eq!(
            self.records_bytes,
            self.records.iter().map(HostRecord::bytes).sum::<u64>()
        );
        self.records_bytes
    }

    fn push_record_front(&mut self, record: HostRecord) {
        self.records_bytes = self.records_bytes.saturating_add(record.bytes());
        self.records.push_front(record);
    }

    fn pop_record_back(&mut self) -> Option<HostRecord> {
        let record = self.records.pop_back()?;
        self.records_bytes = self.records_bytes.saturating_sub(record.bytes());
        Some(record)
    }

    fn remove_record_at(&mut self, index: usize) -> Option<HostRecord> {
        let record = self.records.remove(index)?;
        self.records_bytes = self.records_bytes.saturating_sub(record.bytes());
        Some(record)
    }

    fn insert_record_at(&mut self, index: usize, record: HostRecord) {
        self.records_bytes = self.records_bytes.saturating_add(record.bytes());
        self.records.insert(index, record);
    }

    fn charged_bytes(&self) -> u64 {
        let staging = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.bounded_pinned_bytes() as u64);
        self.record_bytes()
            .saturating_add(self.spares_bytes)
            .saturating_add(staging)
            .saturating_add(self.inflight_bytes)
    }

    /// Keep a dropped image's payload for a later park when it fits the spare
    /// limits and the tier's bound; otherwise free it.
    fn recycle_payload(&mut self, payload: Vec<u8>) {
        let capacity = payload.capacity() as u64;
        let keep = capacity > 0
            && self.spares.len() < MAX_SPARE_BUFFERS
            && self.spares_bytes.saturating_add(capacity) <= MAX_SPARE_BYTES
            && self
                .bound
                .is_some_and(|bound| self.charged_bytes().saturating_add(capacity) <= bound);
        if keep {
            self.spares_bytes = self.spares_bytes.saturating_add(capacity);
            self.spares.push(payload);
        }
    }

    /// Drop a record that is no longer charged, keeping its payload as a spare
    /// when it fits.
    fn recycle_record(&mut self, record: HostRecord) {
        self.recycle_payload(record.image.into_payload());
    }

    /// Take the smallest spare that may carry a `need`-byte image under
    /// [`spare_fits`]. The returned buffer is no longer charged.
    fn take_spare(&mut self, need: usize) -> Option<Vec<u8>> {
        let index = self
            .spares
            .iter()
            .enumerate()
            .filter(|(_, spare)| spare_fits(spare.capacity(), need))
            .min_by_key(|(_, spare)| spare.capacity())
            .map(|(index, _)| index)?;
        let spare = self.spares.swap_remove(index);
        self.spares_bytes = self.spares_bytes.saturating_sub(spare.capacity() as u64);
        Some(spare)
    }

    /// Free the largest spare. Returns whether one was freed.
    fn free_spare(&mut self) -> bool {
        let Some(index) = self
            .spares
            .iter()
            .enumerate()
            .max_by_key(|(_, spare)| spare.capacity())
            .map(|(index, _)| index)
        else {
            return false;
        };
        let spare = self.spares.swap_remove(index);
        self.spares_bytes = self.spares_bytes.saturating_sub(spare.capacity() as u64);
        true
    }

    /// Resolve the per-rank bound from the process's usable host memory. One
    /// read, on the first pressure event; [`usable_host_bytes`] halved for
    /// serving, capped at 64 GiB across the world, and divided evenly among
    /// ranks.
    fn resolve_bound(&mut self, degree: usize) -> Option<u64> {
        if self.probed {
            return self.bound;
        }
        self.probed = true;
        let total = usable_host_bytes()
            .map(|available| available / 2)
            .map(|reserved| reserved.min(WORLD_HOST_TIER_CAP_BYTES))?;
        let per_rank = total / degree.max(1) as u64;
        self.bound = (per_rank >= MIN_USEFUL_TIER_BYTES).then_some(per_rank);
        self.bound
    }

    /// A CPU fixture: a real image with a real shape, inserted under a known
    /// bound. The host tier's tests use it to exercise budget and candidate
    /// bookkeeping without a device.
    #[cfg(test)]
    pub(crate) fn test_with_bound(bound: u64) -> Self {
        Self::with_bound(bound)
    }

    #[cfg(test)]
    pub(crate) fn test_failed_lane(&self, lane_slot: i64) -> bool {
        self.failed_lanes.contains(&lane_slot)
    }

    #[cfg(test)]
    pub(crate) fn test_failed_any(&self) -> bool {
        !self.failed_lanes.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn test_pending_count(&self) -> usize {
        self.pending.len()
    }

    #[cfg(test)]
    pub(crate) fn test_insert(
        &mut self,
        origin: [u8; 32],
        meta: CachedPrefix,
        image: HostImage,
    ) -> u64 {
        let mut record = HostRecord {
            id: 0,
            origin,
            meta,
            image,
        };
        let bytes = record.bytes();
        let Some(bound) = self.bound else {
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

    #[cfg(test)]
    fn with_bound(bound: u64) -> Self {
        let mut tier = Self::new(true);
        tier.bound = Some(bound);
        tier.probed = true;
        tier
    }

    fn staging_bytes(&self) -> usize {
        let Some(bound) = self.bound else {
            return 0;
        };
        usize::try_from((bound / 8).min(STAGING_TARGET_BYTES)).unwrap_or(0)
    }

    /// Build the one transfer arena on first use. A CPU replay or a boot with
    /// no mapped cache planes has nothing to transfer and stays disabled.
    fn ensure_transfer(
        &mut self,
        degree: usize,
        cuda: &ember_cuda::Cuda,
        planes: &[KvPlane],
        page_tokens: usize,
        row_bytes: usize,
    ) -> Result<bool> {
        if self.transfer.is_some() {
            return Ok(true);
        }
        if planes.is_empty() || row_bytes == 0 || page_tokens == 0 {
            return Ok(false);
        }
        let Some(bound) = self.resolve_bound(degree) else {
            return Ok(false);
        };
        let staging = self.staging_bytes().max(8);
        if staging as u64 >= bound {
            return Ok(false);
        }
        let page_tokens = u32::try_from(page_tokens)
            .context("the host tier's page token width does not fit u32")?;
        self.transfer = Some(HostTransfer::new(
            cuda,
            planes,
            page_tokens,
            row_bytes,
            staging,
        )?);
        Ok(true)
    }

    /// Make room for a park of `payload` image bytes plus `meta` metadata
    /// bytes and pick the allocation its gather writes into. `None` refuses
    /// the park. `Some(spare)` means the coming record fits: `spare` is a
    /// recycled payload under [`spare_fits`], or `None` for a fresh exact
    /// allocation. The coming record is charged at the buffer's capacity
    /// before it is gathered, so the transient copy of a re-park is not free;
    /// the buffer itself stays uncharged until [`HostTier::insert_record`].
    /// Spares are freed before any record, then the oldest records; an
    /// evicted record whose payload fits becomes the park's buffer instead of
    /// being unmapped.
    fn ensure_room(&mut self, payload: u64, meta: u64) -> Option<Option<Vec<u8>>> {
        let bound = self.bound?;
        let staging = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.bounded_pinned_bytes() as u64);
        let fixed = self.inflight_bytes.saturating_add(staging);
        // A single image that can never fit even in an empty store is refused
        // before it evicts anything: one impossible park must not erase the
        // candidates that could have been served.
        if fixed.saturating_add(payload).saturating_add(meta) > bound {
            return None;
        }
        let charge = move |buffer: &Option<Vec<u8>>| {
            buffer
                .as_ref()
                .map_or(payload, |buffer| buffer.capacity() as u64)
                .saturating_add(meta)
        };
        let need = usize::try_from(payload).ok();
        let mut buffer = need.and_then(|need| self.take_spare(need));
        if fixed.saturating_add(charge(&buffer)) > bound {
            // The spare's slack does not fit even an empty store; the exact
            // image does.
            buffer = None;
        }
        while self.charged_bytes().saturating_add(charge(&buffer)) > bound {
            if self.free_spare() {
                continue;
            }
            // Oldest first. The same-origin image is one of these records; if
            // it is the oldest it is dropped here, which is exactly the bounded
            // replacement this park is about to make.
            let dropped = self.pop_record_back()?;
            self.dropped += 1;
            let freed = dropped.image.into_payload();
            let reuse = buffer.is_none()
                && need.is_some_and(|need| spare_fits(freed.capacity(), need))
                && fixed
                    .saturating_add(freed.capacity() as u64)
                    .saturating_add(meta)
                    <= bound;
            if reuse {
                buffer = Some(freed);
            }
        }
        Some(buffer)
    }

    /// Insert a finished image, replacing the same origin and pruning any older
    /// non-forked strict linear ancestors it supersedes (recycling their
    /// payloads into `spares`). Spares and then the oldest records are freed
    /// until the charged bytes fit the bound.
    fn insert_record(&mut self, mut record: HostRecord) {
        let Some(bound) = self.bound else {
            return;
        };
        let replace = self
            .records
            .iter()
            .position(|existing| existing.origin == record.origin);
        let replaced = replace.and_then(|index| self.remove_record_at(index));
        if replaced.is_some() {
            self.dropped += 1;
        }
        // A newer exact checkpoint on a private linear conversation supersedes
        // its older parked ancestors: drop them first so their host RAM and
        // warm payload buffers return immediately instead of crowding out
        // other active conversations. Shared heads and fork points
        // (`shared_or_forked`) are never pruned.
        let mut pruned: Vec<HostRecord> = Vec::new();
        if !record.meta.is_reply() && record.meta.key.span() > 0 {
            let mut idx = 0usize;
            while idx < self.records.len() {
                let supersede = !self.records[idx].meta.is_shared_or_forked()
                    && is_strict_lineage_descendant(&record.meta, &self.records[idx].meta);
                if supersede {
                    if let Some(old) = self.remove_record_at(idx) {
                        self.dropped += 1;
                        pruned.push(old);
                    }
                } else {
                    idx += 1;
                }
            }
        }
        while self.charged_bytes().saturating_add(record.bytes()) > bound {
            if self.free_spare() {
                continue;
            }
            let Some(oldest) = self.pop_record_back() else {
                self.dropped += 1;
                for record in replaced
                    .into_iter()
                    .chain(pruned)
                    .chain(std::iter::once(record))
                {
                    self.recycle_record(record);
                }
                return;
            };
            self.dropped += 1;
            // Freeing it is the room this insert needs; a spare would not be.
            drop(oldest);
        }
        self.next_id = self.next_id.saturating_add(1);
        record.id = self.next_id;
        self.parked += 1;
        self.push_record_front(record);
        for old in replaced.into_iter().chain(pruned) {
            self.recycle_record(old);
        }
    }

    /// If `origin` is already parked in `records`, promote it to MRU and
    /// return `true` so an unchanged re-eviction skips the D2H gather.
    fn touch_origin(&mut self, origin: [u8; 32]) -> bool {
        let Some(pos) = self
            .records
            .iter()
            .position(|existing| existing.origin == origin)
        else {
            return false;
        };
        if pos > 0 {
            if let Some(record) = self.remove_record_at(pos) {
                self.push_record_front(record);
            }
        }
        true
    }

    /// Whether a non-reply strictly longer descendant on `entry`'s exact
    /// lineage is already parked (or in-flight for restore) in this host tier.
    fn has_parked_descendant(&self, entry: &CachedPrefix) -> bool {
        self.records
            .iter()
            .any(|record| is_strict_lineage_descendant(&record.meta, entry))
            || self.pending.iter().any(|ticket| {
                let meta = match ticket {
                    PendingTicket::Queued(queued) => &queued.record.meta,
                    PendingTicket::Active(active) => &active.record.meta,
                };
                is_strict_lineage_descendant(meta, entry)
            })
    }

    fn take_for_restore(&mut self, index: usize) -> Option<HostRecord> {
        let record = self.remove_record_at(index)?;
        self.inflight_bytes = self.inflight_bytes.saturating_add(record.bytes());
        Some(record)
    }

    /// Put a candidate back after a failed restore. Nested pressure while the
    /// restore was pending may have added newer records in front of it, so its
    /// age is restored by the monotonic record id, never by the index it held
    /// before those inserts.
    fn rollback_restore(&mut self, record: HostRecord) {
        self.inflight_bytes = self.inflight_bytes.saturating_sub(record.bytes());
        let at = self
            .records
            .iter()
            .position(|existing| existing.id < record.id)
            .unwrap_or(self.records.len());
        self.insert_record_at(at, record);
    }

    /// Complete a restore: retain the clean host copy at MRU whenever it fits
    /// within the tier bound without evicting another parked record (so a
    /// later unchanged re-eviction is a zero-DMA `touch_origin` hit and
    /// publication still avoids `munmap`); otherwise recycle its payload into
    /// `spares`.
    fn commit_restore(&mut self, mut record: HostRecord) {
        self.inflight_bytes = self.inflight_bytes.saturating_sub(record.bytes());
        self.restored += 1;
        let Some(bound) = self.bound else {
            self.recycle_record(record);
            return;
        };
        if self
            .records
            .iter()
            .any(|existing| existing.origin == record.origin)
        {
            self.recycle_record(record);
            return;
        }
        let need = record.bytes();
        if self
            .charged_bytes()
            .saturating_sub(self.spares_bytes)
            .saturating_add(need)
            > bound
        {
            self.recycle_record(record);
            return;
        }
        while self.charged_bytes().saturating_add(need) > bound {
            if !self.free_spare() {
                self.recycle_record(record);
                return;
            }
        }
        self.next_id = self.next_id.saturating_add(1);
        record.id = self.next_id;
        self.push_record_front(record);
    }

    /// The records admission may consider, newest first. Both state arms are
    /// offered: the row is byte-opaque and the full admission's key/arm policy
    /// decides whether this checkpoint may serve the request.
    fn candidates(&self) -> impl Iterator<Item = (u64, &CachedPrefix)> {
        self.records.iter().map(|record| (record.id, &record.meta))
    }
}

/// The plan's declared state-pool row stride (`shape[1]`), the bytes one
/// continuation row occupies. A package without that buffer cannot host-park.
pub(crate) fn state_row_stride(plan: &ember_core::LoadPlan) -> Option<usize> {
    plan.buffers
        .iter()
        .find(|buffer| buffer.name == "state_pool")
        .and_then(|buffer| buffer.shape.get(1).copied())
        .filter(|stride| *stride > 0)
        .and_then(|stride| usize::try_from(stride).ok())
}

/// The device address of one state row, package pool or overflow virtual row.
/// This is the same translation the state-transfer rows use; the host tier
/// never replays a physical row id as a lease tag.
fn state_row_va(
    plan: &ember_core::LoadPlan,
    overflow: Option<&SnapshotOverflow>,
    slot: i64,
    row_bytes: usize,
) -> Result<u64> {
    if let Some(tier) = overflow.filter(|tier| tier.is_virtual(slot)) {
        return tier
            .row_va(slot)
            .with_context(|| format!("virtual state row {slot} has no host-transfer address"));
    }
    let pool = crate::warm_restart::state_pool(plan)
        .context("the host tier needs the package's mapped state pool")?;
    let slot = u64::try_from(slot).map_err(|_| anyhow::anyhow!("negative state row {slot}"))?;
    let row_bytes = u64::try_from(row_bytes).context("the state row stride does not fit u64")?;
    let offset = slot
        .checked_mul(row_bytes)
        .context("the state row address overflows")?;
    let end = offset
        .checked_add(row_bytes)
        .context("the state row size overflows")?;
    if end > pool.bytes {
        anyhow::bail!(
            "state row {slot} ends at {end} B, past the state pool's {} B",
            pool.bytes
        );
    }
    pool.base
        .checked_add(offset)
        .context("the state row address overflows")
}

/// The rank-neutral identity of one checkpoint publication.
///
/// It deliberately never names a physical page, a lease tag, a row id or a
/// rank-local LRU clock: two ranks that hold the same checkpoint must produce
/// the same digest, and two publications of the same token span must not. The
/// tuple is (package/domain, exact token ids including the row's partial tail,
/// the writer lane and admission generation that produced the snapshot, the
/// arm and reply flag, and the ordered plane widths and row stride).
#[allow(clippy::too_many_arguments)]
fn host_origin_with_widths(
    domain: [u8; 32],
    tokens: &[u32],
    writer: (i64, i64),
    arm: StateArm,
    reply: bool,
    page_tokens: usize,
    plane_widths: impl ExactSizeIterator<Item = u64>,
    row_bytes: usize,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"ember-host-image-origin-v1");
    hasher.update(domain);
    hasher.update((tokens.len() as u64).to_le_bytes());
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `u32` has no padding bytes and on little-endian targets its
        // memory layout is identical to `token.to_le_bytes()`.
        let token_bytes = unsafe {
            std::slice::from_raw_parts(tokens.as_ptr().cast::<u8>(), std::mem::size_of_val(tokens))
        };
        hasher.update(token_bytes);
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut buf = [0u8; 4096];
        for chunk in tokens.chunks(buf.len() / 4) {
            let mut offset = 0;
            for token in chunk {
                buf[offset..offset + 4].copy_from_slice(&token.to_le_bytes());
                offset += 4;
            }
            hasher.update(&buf[..offset]);
        }
    }
    hasher.update(writer.0.to_le_bytes());
    hasher.update(writer.1.to_le_bytes());
    hasher.update([match arm {
        StateArm::Dense => 0,
        StateArm::Speculative => 1,
    }]);
    hasher.update([u8::from(reply)]);
    hasher.update((page_tokens as u64).to_le_bytes());
    hasher.update((plane_widths.len() as u64).to_le_bytes());
    for width in plane_widths {
        hasher.update(width.to_le_bytes());
    }
    hasher.update((row_bytes as u64).to_le_bytes());
    let mut origin = [0u8; 32];
    origin.copy_from_slice(&hasher.finalize());
    origin
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn host_origin(
    domain: [u8; 32],
    tokens: &[u32],
    writer: (i64, i64),
    arm: StateArm,
    reply: bool,
    page_tokens: usize,
    plane_widths: &[u64],
    row_bytes: usize,
) -> [u8; 32] {
    host_origin_with_widths(
        domain,
        tokens,
        writer,
        arm,
        reply,
        page_tokens,
        plane_widths.iter().copied(),
        row_bytes,
    )
}

fn origin_hex(origin: [u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for (idx, byte) in origin.iter().copied().enumerate() {
        out[idx * 2] = HEX[(byte >> 4) as usize];
        out[idx * 2 + 1] = HEX[(byte & 0x0f) as usize];
    }
    // SAFETY: every byte comes from the ASCII slice `HEX`.
    String::from(unsafe { std::str::from_utf8_unchecked(&out) })
}

/// A stripped copy of a resident entry for the host index. The device
/// ownership fields are cleared: they describe the *source* placement, which
/// is about to be returned to the pool.
fn stripped_meta(entry: &CachedPrefix, origin: [u8; 32]) -> CachedPrefix {
    let stored_alloc = entry.link.map_or(0, |link| link.stored_alloc);
    let stored_turns = entry.link.map_or(0, |link| link.stored_turns);
    let shared_or_forked = entry.is_shared_or_forked();
    let reply = entry.is_reply();
    CachedPrefix {
        key: entry.key.clone(),
        // No device slot: a restore publishes its own fresh row.
        slot: 0,
        page_base: 0,
        pages: Vec::new(),
        lease: None,
        stored_pages: entry.stored_pages,
        page_count: entry.page_count,
        snapshot_pages: 0..0,
        in_use: false,
        shared_readers: 0,
        row_reuse_inflight: false,
        poisoned: false,
        host_origin: Some(origin),
        seq: entry.seq,
        last_used: entry.last_used,
        last_active_ms: entry.last_active_ms,
        arm: entry.arm,
        chain: entry.chain.clone(),
        // The image is a standalone endpoint. A later child or extension may
        // still descend from this restored head.
        link: Some(ChainLink {
            parent: None,
            reply,
            stored_alloc,
            stored_turns,
            had_child: false,
            shared_or_forked,
        }),
        writer: entry.writer,
    }
}

/// Whether a resident checkpoint may be copied out before its device bytes are
/// released. The arm is the boot's restorable arm (the same predicate the warm
/// restart store uses), the row must be a real package or overflow row, and
/// no reader may still name the entry.
fn park_eligible(entry: &CachedPrefix, _mtp: bool, ring: bool, overflow_virtual: bool) -> bool {
    if entry.in_use
        || entry.shared_readers > 0
        || entry.poisoned
        || entry.row_reuse_inflight
        || entry.writer.is_none()
        || entry.key.span() == 0
    {
        return false;
    }
    ring || overflow_virtual
}

impl Serving {
    /// The host images admission may select. Newest first; a record whose
    /// shape no longer matches this boot is never offered.
    pub(crate) fn host_candidates(&self) -> impl Iterator<Item = (u64, &CachedPrefix)> {
        self.host_tier.candidates()
    }

    /// The payload bytes of one parked image, without touching its bytes.
    /// `None` when the record is no longer a candidate.
    pub(crate) fn host_candidate_bytes(&self, id: u64) -> Option<u64> {
        self.host_tier
            .records
            .iter()
            .find(|record| record.id == id)
            .map(HostRecord::image_bytes)
    }

    /// Resolve the tier's storage and transfer geometry for this boot. The
    /// first pressure event pays one host-memory read and one pinned staging
    /// allocation; every later park reuses them.
    fn host_tier_ready(&mut self) -> bool {
        if self.s.session.is_none()
            || !self.prefix_cache
            || !self.session_cache
            || self.kv_pool.is_none()
            || self.kv_planes.is_empty()
            || self.abandoned_launch
            || !self.host_tier.vote_scope
        {
            return false;
        }
        let Some(row_bytes) = state_row_stride(&self.s.plan) else {
            return false;
        };
        let degree = crate::rank_group::installed().map_or(1, |world| world.degree());
        let page_tokens = self.page_tokens;
        let Serving {
            host_tier,
            s,
            kv_planes,
            ..
        } = self;
        if let Err(error) =
            host_tier.ensure_transfer(degree, &s.cuda, kv_planes, page_tokens, row_bytes)
        {
            serve_err!("[  warn  ] Host tier. transfer staging unavailable: {error:#}");
            return false;
        }
        host_tier.transfer.is_some()
    }

    /// The logical page ids a checkpoint image must copy: its composed list in
    /// token order (the whole advertised span, not only the child's tail), or
    /// the legacy contiguous base window.
    fn checkpoint_pages(entry: &CachedPrefix) -> Result<Vec<u32>> {
        if !entry.pages.is_empty() {
            if entry.pages.len() != entry.stored_pages {
                anyhow::bail!(
                    "checkpoint names {} page id(s) for {} stored page(s)",
                    entry.pages.len(),
                    entry.stored_pages
                );
            }
            return entry
                .pages
                .iter()
                .map(|page| u32::try_from(*page).context("a checkpoint page id is negative"))
                .collect();
        }
        let mut pages = Vec::with_capacity(entry.stored_pages);
        for offset in 0..entry.stored_pages {
            let page = entry
                .page_base
                .checked_add(offset as i64)
                .context("a legacy checkpoint page id overflows")?;
            pages.push(u32::try_from(page).context("a legacy checkpoint page id is negative")?);
        }
        Ok(pages)
    }

    /// Park every entry in `victims` that is a legal host image, before the
    /// caller drops the leases and strict-clears the device bytes. The vector
    /// is left intact: the caller's release path still owns the entries.
    ///
    /// This is only called from proven policy-eviction paths. Same-slot
    /// invalidations never reach it: their row has already been overwritten.
    pub(crate) fn park_policy_victims(&mut self, victims: &mut [CachedPrefix]) {
        if victims.is_empty() || !self.host_tier_ready() {
            return;
        }
        // A pending restore shares the one pinned window with this park. The
        // interleaving is safe: every bounded slice waits its H2D copies
        // before returning, so this gather cannot overlap an upload DMA. It
        // also cannot evict the pending record's bytes, which are charged as
        // in-flight and absent from `records`.
        for entry in victims.iter() {
            if let Err(error) = self.park_one_victim(entry) {
                serve_err!("[  warn  ] Host tier. could not park a checkpoint: {error:#}");
            }
        }
    }

    fn park_one_victim(&mut self, entry: &CachedPrefix) -> Result<()> {
        let park_started = self.cache_events.enabled().then(std::time::Instant::now);
        let park_at_us = park_started.map(|_| crate::serve::cache_events::now_us());
        let Some(row_bytes) = state_row_stride(&self.s.plan) else {
            return Ok(());
        };
        let ring = self.snapshot_row_in_ring(entry.slot);
        let virtual_row = self.overflow_virtual(entry.slot);
        if !park_eligible(entry, self.mtp, ring, virtual_row) {
            return Ok(());
        }
        let slot = entry.slot;
        let Some(boot) = self.prefix_boot.as_ref() else {
            return Ok(());
        };
        if boot.unknown_reason().is_some() {
            return Ok(());
        }
        // The resident key names this rank's mapped weights; the world stamp
        // below deliberately omits them. Validate the local identity against
        // the local boot key, never against the world digest.
        let render = entry.key.prefix.render;
        let local_domain = boot.key(Vec::new(), render).domain_digest();
        if entry.key.domain_digest() != local_domain {
            return Ok(());
        }
        let world_domain = boot.world_domain_digest(render);
        let endpoint = entry.key.span();
        let origin = match entry.host_origin {
            // A re-park keeps the publication identity the image was admitted
            // under, even though this entry's new local sequence differs.
            Some(origin) => origin,
            None => host_origin_with_widths(
                world_domain,
                &entry.key.prefix.tokens,
                entry.writer.expect("park eligibility requires a writer"),
                entry.arm,
                entry.is_reply(),
                self.page_tokens,
                self.kv_planes.iter().map(|plane| plane.page_bytes),
                row_bytes,
            ),
        };
        // Clean-copy dedupe: an unchanged restored entry whose exact
        // publication is still retained in host RAM needs no second D2H gather.
        if self.host_tier.touch_origin(origin) {
            return Ok(());
        }
        // Chain co-eviction suppression: when a non-forked linear ancestor is
        // evicted after its strictly longer exact descendant is already parked
        // in host RAM, copying the ancestor's flattened prefix + state row is
        // redundant O(depth^2) amplification. Shared heads and fork points
        // (`shared_or_forked`) always park, and if the descendant was refused
        // or dropped from host RAM this ancestor still parks as fallback.
        if entry.in_chain()
            && !entry.is_shared_or_forked()
            && self.host_tier.has_parked_descendant(entry)
        {
            return Ok(());
        }
        let pages = Self::checkpoint_pages(entry)?;
        let meta = stripped_meta(entry, origin);
        let row_va = state_row_va(&self.s.plan, self.overflow.as_ref(), slot, row_bytes)?;

        let payload = self
            .host_tier
            .transfer
            .as_ref()
            .context("the host tier transfer was not prepared")?
            .payload_bytes(pages.len())?;
        // The room covers the buffer the gather writes into: a recycled spare
        // within the slack rule, or a fresh exact payload.
        let Some(spare) = self.host_tier.ensure_room(payload, metadata_bytes(&meta)) else {
            return Ok(());
        };
        let source_stream = self.stream;
        let image = {
            let Serving { host_tier, s, .. } = self;
            let transfer = host_tier
                .transfer
                .as_mut()
                .context("the host tier transfer was not prepared")?;
            match transfer.gather(&s.cuda, &pages, row_va, Some(source_stream), spare) {
                Ok(image) => image,
                Err(error) => {
                    self.freeze_pool_after_fault();
                    return Err(error).context("parking a checkpoint image");
                }
            }
        };
        let bytes = image.bytes() as u64;
        debug_assert_eq!(
            image.pages(),
            endpoint / self.page_tokens.max(1),
            "the parked image holds exactly the checkpoint's whole pages"
        );
        let record = HostRecord {
            id: 0,
            origin,
            meta,
            image,
        };
        self.host_tier.insert_record(record);
        if let Some(started) = park_started {
            let pages = entry.pages(self.page_tokens);
            let now_ms = self.cache_now_ms();
            self.cache_events
                .push(crate::serve::cache_events::ResidencyEvent {
                    op: "park",
                    at_us: park_at_us.unwrap_or(0),
                    cause: "policy_eviction",
                    outcome: "stored",
                    origin: Some(origin_hex(origin)),
                    slot: entry.slot,
                    span: endpoint,
                    pages,
                    bytes: Some(bytes),
                    duration_us: u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
                    age_ms: Some(now_ms.saturating_sub(entry.last_active_ms)),
                    was_hit: Some(entry.was_hit()),
                    reply: Some(entry.is_reply()),
                    chained: Some(entry.in_chain()),
                });
        }
        serve_out!(
            "[ host-tier ] park rank={} endpoint={} bytes={} origin={}",
            self.rank,
            endpoint,
            bytes,
            origin_hex(origin)
        );
        Ok(())
    }

    /// Reserve one host image for joining `lane_slot` in the rank's FIFO paced
    /// restore queue, moving no data.
    ///
    /// When no active upload is in progress, the whole prologue runs once now
    /// (see [`Serving::activate_taken_record`]) and the ticket starts `Active`.
    /// When another ticket is already uploading, this call validates the image,
    /// takes the `HostRecord` into `inflight_bytes` (so no eviction can drop
    /// it) and enqueues it as `Queued`: its KV lease, snapshot row and upload
    /// cursor are acquired lazily when earlier uploads finish, so a refill
    /// burst neither stalls the boundary nor hoards KV pages while queued.
    /// Refuses only if `lane_slot` already owns a pending or un-demoted failed
    /// ticket, or if validation / immediate activation fails.
    pub(crate) fn host_restore_begin(&mut self, id: u64, lane_slot: i64, lives: &[Live]) -> bool {
        if self.host_tier.has_lane(lane_slot) || self.host_tier.has_failed_lane(lane_slot) {
            return false;
        }
        let started = Instant::now();
        let Some(index) = self
            .host_tier
            .records
            .iter()
            .position(|record| record.id == id)
        else {
            return false;
        };
        let note = self
            .cache_events
            .enabled()
            .then(|| RestoreJournal::begin(&self.host_tier.records[index], &self.cache_events));
        let Some((record, row_bytes, lookup_us)) =
            self.validate_and_take_host_record(id, Some(lane_slot), index, started)
        else {
            if let Some(note) = note {
                note.finish(&mut self.cache_events, "failed");
            }
            return false;
        };
        if !self.host_tier.has_active_incomplete() {
            let Some(ticket) = self.activate_taken_record(
                id, lane_slot, record, row_bytes, lookup_us, 0, started, note, lives,
            ) else {
                return false;
            };
            self.host_tier
                .pending
                .push_back(PendingTicket::Active(Box::new(ticket)));
        } else {
            let total = record.image_bytes();
            self.host_tier
                .pending
                .push_back(PendingTicket::Queued(QueuedRestore {
                    id,
                    lane_slot,
                    record,
                    total,
                    lookup_us,
                    started,
                    queued_at: Instant::now(),
                    journal: note,
                }));
        }
        true
    }

    /// Look the record up, open its journal note and prepare a stack-local
    /// ticket for [`Serving::host_restore`]. A refused preparation closes the
    /// note as `failed`.
    fn reserve_sync_host_restore(&mut self, id: u64, lives: &[Live]) -> Option<PendingRestore> {
        let started = Instant::now();
        let index = self
            .host_tier
            .records
            .iter()
            .position(|record| record.id == id)?;
        let note = self
            .cache_events
            .enabled()
            .then(|| RestoreJournal::begin(&self.host_tier.records[index], &self.cache_events));
        let Some((record, row_bytes, lookup_us)) =
            self.validate_and_take_host_record(id, None, index, started)
        else {
            if let Some(note) = note {
                note.finish(&mut self.cache_events, "failed");
            }
            return None;
        };
        self.activate_taken_record(
            id, -1, record, row_bytes, lookup_us, 0, started, note, lives,
        )
    }

    /// Validate boot readiness, geometry, key and capacity for the record at
    /// `index`, dropping permanently mismatched records and taking a valid
    /// record out of `records` into `inflight_bytes`.
    fn validate_and_take_host_record(
        &mut self,
        id: u64,
        lane_slot: Option<i64>,
        index: usize,
        started: Instant,
    ) -> Option<(HostRecord, usize, u64)> {
        if lane_slot.is_some_and(|slot| self.host_tier.has_failed_lane(slot))
            || !self.host_tier_ready()
        {
            return None;
        }
        let row_bytes = state_row_stride(&self.s.plan)?;
        // Every shape/key fact is checked against this boot before a device
        // byte moves. A mismatch is permanent: the image cannot become
        // restorable later, so it is never offered again.
        let valid = {
            let record = &self.host_tier.records[index];
            let image = &record.image;
            let page_tokens = self.page_tokens.max(1);
            let widths_match = image.plane_widths().len() == self.kv_planes.len()
                && image
                    .plane_widths()
                    .iter()
                    .zip(&self.kv_planes)
                    .all(|(width, plane)| *width == plane.page_bytes);
            image.page_tokens() as usize == page_tokens
                && image.row_bytes() == row_bytes
                && widths_match
                && image.pages() == record.meta.key.span() / page_tokens
                && record.meta.page_count >= image.pages()
                && self.prefix_boot.as_ref().is_some_and(|boot| {
                    boot.unknown_reason().is_none()
                        && boot
                            .key(Vec::new(), record.meta.key.prefix.render)
                            .domain_digest()
                            == record.meta.key.domain_digest()
                })
        };
        if !valid {
            let dropped = self.host_tier.remove_record_at(index);
            self.host_tier.dropped += 1;
            if let Some(record) = dropped {
                self.host_tier.recycle_record(record);
            }
            serve_err!(
                "[  warn  ] Host tier. parked image {} does not match this boot's geometry or key",
                id
            );
            return None;
        }
        let pages = self.host_tier.records[index].image.pages();
        if self
            .prefix_boot
            .as_ref()
            .and_then(|boot| boot.capacity_pages)
            .is_some_and(|capacity| pages as u64 > capacity)
        {
            let dropped = self.host_tier.remove_record_at(index);
            self.host_tier.dropped += 1;
            if let Some(record) = dropped {
                self.host_tier.recycle_record(record);
            }
            return None;
        }
        // Take the image before any allocation path that may park other
        // victims: its bytes are now charged as in-flight and cannot be
        // evicted underneath the restore.
        let record = self.host_tier.take_for_restore(index)?;
        let lookup_us = elapsed_us(started, Instant::now());
        Some((record, row_bytes, lookup_us))
    }

    /// Activate an already-taken host record: lease fresh KV pages (with the
    /// one real-pressure retire-and-retry), strict-clear, reserve a snapshot
    /// row, fence the serving stream, resolve the row VA and build the upload
    /// cursor. On failure, rolls back every acquired resource, returns the
    /// record to `records`, and closes `journal` as `failed`.
    #[allow(clippy::too_many_arguments)]
    fn activate_taken_record(
        &mut self,
        id: u64,
        lane_slot: i64,
        record: HostRecord,
        row_bytes: usize,
        lookup_us: u64,
        queue_wait_us: u64,
        started: Instant,
        journal: Option<RestoreJournal>,
        lives: &[Live],
    ) -> Option<PendingRestore> {
        let pages = record.image.pages();
        let origin = record.origin;
        let bytes = record.image_bytes();
        let reply = record.meta.is_reply();
        let arm = record.meta.arm;
        let page_count = record.meta.page_count;
        let endpoint = record.meta.key.span();
        let Some(pool) = self.kv_pool.as_ref().cloned() else {
            self.host_tier.rollback_restore(record);
            if let Some(note) = journal {
                note.finish(&mut self.cache_events, "failed");
            }
            return None;
        };
        let lease_start = Instant::now();
        let mut evict_us = 0;
        let mut lease = match pool.lease(pages) {
            Ok(lease) => lease,
            Err(_) => {
                // Real pool pressure: retire idle prefixes (parking each one
                // first), then retry exactly once.
                let evict_start = Instant::now();
                self.evict_idle_prefixes_until(pages);
                evict_us = elapsed_us(evict_start, Instant::now());
                match pool.lease(pages) {
                    Ok(lease) => lease,
                    Err(_) => {
                        self.host_tier.rollback_restore(record);
                        if let Some(note) = journal {
                            note.finish(&mut self.cache_events, "failed");
                        }
                        return None;
                    }
                }
            }
        };
        let ids_u32: Vec<u32> = match lease
            .pages()
            .iter()
            .map(|page| u32::try_from(*page).context("a fresh KV page does not fit u32"))
            .collect::<Result<_>>()
        {
            Ok(ids) => ids,
            Err(error) => {
                serve_err!("[  warn  ] Host tier. restore refused a fresh lease: {error:#}");
                self.host_tier.rollback_restore(record);
                if let Some(note) = journal {
                    note.finish(&mut self.cache_events, "failed");
                }
                return None;
            }
        };
        let ids_i32: Vec<i32> = ids_u32.iter().map(|page| *page as i32).collect();
        let lease_us = elapsed_us(lease_start, Instant::now());
        let page_base = ids_i32.first().copied().map_or(0, i64::from);
        let fence_start = Instant::now();
        // A fresh lease may hold the previous owner's bytes. Strict says
        // clear them before any write; the clear fences the serving stream.
        self.clear_lease_pages(&mut lease);
        let Some(slot) = self.alloc_slot_for(lives, &record.meta.key.prefix.tokens, 0, page_base)
        else {
            self.rollback_fresh_lease(lease, &ids_i32);
            self.host_tier.rollback_restore(record);
            if let Some(note) = journal {
                note.finish(&mut self.cache_events, "failed");
            }
            return None;
        };
        // `alloc_slot_for` may have queued a demotion D2D on the serving
        // stream, and a reclaim might have cleared released rows. The H2D
        // engine has its own stream: fence the producer before it overwrites
        // the row. A failed fence keeps the image and discards the placement.
        if let Err(error) = self.s.cuda.stream_sync(self.stream) {
            self.freeze_pool_after_fault();
            self.discard_tentative_row(slot);
            self.rollback_fresh_lease(lease, &ids_i32);
            self.host_tier.rollback_restore(record);
            if let Some(note) = journal {
                note.finish(&mut self.cache_events, "failed");
            }
            serve_err!("[  warn  ] Host tier. could not fence before an upload: {error:#}");
            return None;
        }
        let row_va = match state_row_va(&self.s.plan, self.overflow.as_ref(), slot, row_bytes) {
            Ok(va) => va,
            Err(error) => {
                self.freeze_pool_after_fault();
                self.discard_tentative_row(slot);
                self.rollback_fresh_lease(lease, &ids_i32);
                self.host_tier.rollback_restore(record);
                if let Some(note) = journal {
                    note.finish(&mut self.cache_events, "failed");
                }
                serve_err!("[  warn  ] Host tier. no destination row: {error:#}");
                return None;
            }
        };
        let prepare_fence_us = elapsed_us(fence_start, Instant::now());
        // Validate the image shape and digest exactly once here. The cursor is
        // owned by the ticket, so every later round resumes the same plan
        // instead of re-planning or re-copying the image.
        let plan_start = Instant::now();
        let cursor = {
            let upload = match self.host_tier.transfer.as_ref() {
                Some(transfer) => transfer.upload_begin(&ids_u32, row_va, &record.image),
                None => Err(anyhow::anyhow!("the host tier transfer was not prepared")),
            };
            match upload {
                Ok(cursor) => cursor,
                Err(error) => {
                    // No H2D byte was enqueued; the strict clear above already
                    // made the lease clean, so dropping it is enough.
                    self.discard_tentative_row(slot);
                    drop(lease);
                    self.host_tier.rollback_restore(record);
                    if let Some(note) = journal {
                        note.finish(&mut self.cache_events, "failed");
                    }
                    serve_err!(
                        "[  warn  ] Host tier. parked image {id} cannot be planned ({error:#})"
                    );
                    return None;
                }
            }
        };
        let plan_us = elapsed_us(plan_start, Instant::now());
        let total = u64::try_from(cursor.total_bytes()).unwrap_or(u64::MAX);
        Some(PendingRestore {
            id,
            lane_slot,
            record,
            lease,
            ids_i32,
            slot,
            origin,
            bytes,
            endpoint,
            arm,
            reply,
            page_count,
            cursor,
            uploaded: 0,
            total,
            timing: RestoreTiming {
                lookup_us,
                lease_us,
                evict_us,
                prepare_fence_us,
                plan_us,
                inter_round_us: queue_wait_us,
                ..RestoreTiming::default()
            },
            first_round: None,
            last_round: None,
            started,
            journal,
            last_touch: Instant::now(),
        })
    }

    /// Lazily activate a queued ticket when it reaches the head of the upload
    /// queue. Attributes any pressure eviction to the ticket's original journal
    /// owner and rolls back cleanly on failure.
    fn activate_queued_restore(
        &mut self,
        queued: QueuedRestore,
        lives: &[Live],
    ) -> Option<PendingRestore> {
        let wait_us = elapsed_us(queued.queued_at, Instant::now());
        let Some(row_bytes) = state_row_stride(&self.s.plan) else {
            self.host_tier.rollback_restore(queued.record);
            if let Some(note) = queued.journal {
                note.finish(&mut self.cache_events, "failed");
            }
            return None;
        };
        if !self.host_tier_ready() {
            self.host_tier.rollback_restore(queued.record);
            if let Some(note) = queued.journal {
                note.finish(&mut self.cache_events, "failed");
            }
            return None;
        }
        let owner = queued.journal.as_ref().and_then(|note| note.owner);
        if let Some(owner) = owner {
            let previous = self.cache_events.owner();
            self.cache_events.set_owner(owner);
            let active = self.activate_taken_record(
                queued.id,
                queued.lane_slot,
                queued.record,
                row_bytes,
                queued.lookup_us,
                wait_us,
                queued.started,
                queued.journal,
                lives,
            );
            self.cache_events.set_owner(previous.unwrap_or(0));
            active
        } else {
            self.activate_taken_record(
                queued.id,
                queued.lane_slot,
                queued.record,
                row_bytes,
                queued.lookup_us,
                wait_us,
                queued.started,
                queued.journal,
                lives,
            )
        }
    }

    /// Upload at most `budget_bytes` across the FIFO queue of pending paced
    /// restores, fencing every slice before returning. `round` is the
    /// scheduler's monotonic real decode-round token; pass `u64::MAX` for an
    /// uncredited drain step.
    ///
    /// Tickets advance strictly in FIFO order, skipping already-`Ready` tickets
    /// awaiting their all-rank promotion vote. If a ticket completes its final
    /// tail with budget remaining in the round's quantum, at most one queued
    /// successor activates and consumes the remainder so short tails do not
    /// underutilize the per-round pacing budget. A failure removes only the
    /// failing lane's ticket and records its `lane_slot` in `failed_lanes`,
    /// leaving sibling tickets untouched.
    pub(crate) fn host_restore_advance(
        &mut self,
        budget_bytes: usize,
        round: u64,
        lives: &[Live],
    ) -> RestoreStep {
        let mut remaining = budget_bytes.max(1);
        // A slice at or below the staging-derived quantum is the paced arm. A
        // larger budget (or the sentinel round) completes after the peers
        // drained; its time goes to `drain_us`, so it can never inflate the
        // per-round worst-slice evidence.
        let quantum = self.host_tier.upload_quantum().max(1);
        let paced = round != u64::MAX && remaining <= quantum;
        let mut activations = 0usize;
        let mut last_step: Option<RestoreStep> = None;

        loop {
            let Some(idx) = self.host_tier.pending.iter().position(|t| !t.is_done()) else {
                if let Some(step) = last_step {
                    return step;
                }
                // A redundant tick after every pending ticket is already fenced
                // keeps ready tickets ready; the transfer cursor refuses a
                // second advance past the end by design.
                if let Some(done) = self.host_tier.pending.front() {
                    let (uploaded, total) = done.progress();
                    return RestoreStep::Progress {
                        uploaded,
                        total,
                        done: true,
                    };
                }
                return RestoreStep::Idle;
            };

            if matches!(self.host_tier.pending[idx], PendingTicket::Queued(_)) {
                if activations >= 1 {
                    return last_step.unwrap_or(RestoreStep::Idle);
                }
                let Some(PendingTicket::Queued(queued)) = self.host_tier.pending.remove(idx) else {
                    unreachable!("checked Queued above");
                };
                activations += 1;
                let lane_slot = queued.lane_slot;
                match self.activate_queued_restore(queued, lives) {
                    Some(active) => {
                        self.host_tier
                            .pending
                            .insert(idx, PendingTicket::Active(Box::new(active)));
                    }
                    None => {
                        self.host_tier.failed_lanes.insert(lane_slot);
                        return last_step.unwrap_or(RestoreStep::Failed);
                    }
                }
            }

            let before_uploaded = self.host_tier.pending[idx].progress().0;
            let outcome = {
                let Serving { host_tier, s, .. } = self;
                let PendingTicket::Active(pending) = &mut host_tier.pending[idx] else {
                    unreachable!("activated above");
                };
                match host_tier.transfer.as_mut() {
                    // The session is read only with a prepared transfer: a CPU
                    // replay has neither and must fail closed, not dereference.
                    Some(transfer) => pending.advance(transfer, &s.cuda, remaining, round, paced),
                    None => Err(anyhow::anyhow!("the host tier transfer was not prepared")),
                }
                .map_err(|error| {
                    (
                        pending.id,
                        pending.lane_slot,
                        pending.uploaded,
                        pending.total,
                        error,
                    )
                })
            };
            match outcome {
                Ok(step) => {
                    let after_uploaded = self.host_tier.pending[idx].progress().0;
                    let moved = usize::try_from(after_uploaded.saturating_sub(before_uploaded))
                        .unwrap_or(usize::MAX);
                    last_step = Some(step);
                    remaining = remaining.saturating_sub(moved);
                    let done = matches!(step, RestoreStep::Progress { done: true, .. });
                    if !done || remaining == 0 {
                        return step;
                    }
                }
                Err((id, lane_slot, uploaded, total, error)) => {
                    self.freeze_pool_after_fault();
                    // The destination may hold a partial image: clear it and
                    // return every resource. The host record stays a candidate.
                    if let Some(PendingTicket::Active(pending)) = self.host_tier.pending.remove(idx)
                    {
                        self.return_taken_pending(*pending, "failed");
                        self.host_tier.failed_lanes.insert(lane_slot);
                    }
                    serve_err!(
                        "[  warn  ] Host tier. upload of image {id} failed after \
                         {uploaded}/{total} B ({error:#}); candidate kept"
                    );
                    return last_step.unwrap_or(RestoreStep::Failed);
                }
            }
        }
    }

    /// Publish the fully uploaded pending restore belonging to `lane_slot`. The
    /// terminal fence is waited here; only a fenced, complete image reaches the
    /// destination entry. An incomplete, queued, or failed ticket is rolled
    /// back and never published.
    pub(crate) fn host_restore_finish_for(&mut self, lane_slot: i64) -> bool {
        let Some(idx) = self
            .host_tier
            .pending
            .iter()
            .position(|ticket| ticket.lane_slot() == lane_slot)
        else {
            return false;
        };
        match self.host_tier.pending.remove(idx) {
            Some(PendingTicket::Active(pending)) => self.publish_noted_restore(*pending),
            Some(PendingTicket::Queued(queued)) => {
                self.host_tier.rollback_restore(queued.record);
                if let Some(note) = queued.journal {
                    note.finish(&mut self.cache_events, "failed");
                }
                false
            }
            None => false,
        }
    }

    /// Publish a taken ticket and close its journal note.
    fn publish_noted_restore(&mut self, mut pending: PendingRestore) -> bool {
        let note = pending.journal.take();
        if let Some(note) = note {
            // Publication can evict or park other entries. Charge that work
            // to the request which reserved the ticket, not the active peer.
            let previous = self.cache_events.owner();
            self.cache_events.set_owner(note.owner.unwrap_or(0));
            let restored = self.publish_host_restore(pending);
            self.cache_events.set_owner(previous.unwrap_or(0));
            note.finish(
                &mut self.cache_events,
                if restored { "restored" } else { "failed" },
            );
            restored
        } else {
            self.publish_host_restore(pending)
        }
    }

    fn publish_host_restore(&mut self, mut pending: PendingRestore) -> bool {
        if !pending.cursor.is_done() {
            self.return_taken_pending(pending, "failed");
            return false;
        }
        let finish_start = Instant::now();
        pending
            .timing
            .note_wait(elapsed_us(pending.last_touch, finish_start));
        let fence_start = Instant::now();
        let fenced = {
            let Serving { host_tier, s, .. } = self;
            match host_tier.transfer.as_mut() {
                Some(transfer) => transfer.upload_finish(&s.cuda, &mut pending.cursor),
                None => Err(anyhow::anyhow!("the host tier transfer was not prepared")),
            }
        };
        if let Err(error) = fenced {
            self.freeze_pool_after_fault();
            self.return_taken_pending(pending, "failed");
            serve_err!("[  warn  ] Host tier. terminal upload fence failed: {error:#}");
            return false;
        }
        pending.timing.scatter_us = pending
            .timing
            .scatter_us
            .saturating_add(elapsed_us(fence_start, Instant::now()));
        let publish_start = Instant::now();
        let started = pending.started;
        let first_round = pending.first_round.unwrap_or(0);
        let last_round = pending.last_round.unwrap_or(0);
        let uploaded = pending.uploaded;
        let total = pending.total;
        let PendingRestore {
            record,
            mut lease,
            ids_i32,
            slot,
            origin,
            bytes,
            endpoint,
            arm,
            reply,
            page_count,
            cursor,
            mut timing,
            ..
        } = pending;
        drop(cursor);
        let key = record.meta.key.clone();
        debug_assert_eq!(key.span(), endpoint);
        let page_base = ids_i32.first().copied().map_or(0, i64::from);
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
            ids_i32.clone(),
            Some(&mut lease),
            page_count,
            arm,
            &mut self.prefix_seq,
            &mut self.prefix_hook,
            &mut released,
            &mut victims,
        );
        let stored = matches!(outcome, StoreOutcome::Stored);
        if stored {
            // Claim the row before any clear can reason about it, exactly like
            // the warm-store restore: the new entry owns this alias now.
            let alias = self.snapshot_alias(slot);
            claim_prefix_snapshot(&mut self.cached, slot, alias);
            if let Some(entry) = self.cached.iter_mut().find(|entry| entry.slot == slot) {
                entry.host_origin = Some(origin);
                entry.link = Some(ChainLink {
                    parent: None,
                    reply,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked: record.meta.is_shared_or_forked(),
                });
                // Preserve the source publication's writer: it is the
                // attested stamp a later park hashes, not this rank's fresh
                // reader lease.
                entry.writer = record.meta.writer;
            }
        }
        self.park_policy_victims(&mut victims);
        self.clear_released_entries_caused(victims, "capacity");
        self.clear_released_entries_caused(released, "restore_pressure");
        if !stored {
            self.freeze_pool_after_fault();
            self.discard_tentative_row(slot);
            self.rollback_fresh_lease(lease, &ids_i32);
            self.host_tier.rollback_restore(record);
            return false;
        }
        if self.session_cache {
            self.metrics.session_evictions +=
                self.prefix_hook.metrics().evictions - evictions_before;
        }
        self.reserved_snapshots.remove(&slot);
        self.host_tier.commit_restore(record);
        timing.publish_us = elapsed_us(publish_start, Instant::now());
        timing.total_us = elapsed_us(started, Instant::now());
        serve_out!(
            "[ host-tier ] restore rank={} endpoint={} bytes={} origin={} {}",
            self.rank,
            endpoint,
            bytes,
            origin_hex(origin),
            restore_stage_fields(&timing, first_round, last_round, uploaded, total),
        );
        true
    }

    /// Cancel the pending restore belonging to `lane_slot` without publishing
    /// it. The record becomes a candidate again; a partially written lease is
    /// cleared before the pool may grant it to a new owner. Sibling lanes'
    /// tickets remain untouched.
    pub(crate) fn host_restore_abort_for(&mut self, lane_slot: i64) {
        self.host_tier.failed_lanes.remove(&lane_slot);
        if let Some(idx) = self
            .host_tier
            .pending
            .iter()
            .position(|ticket| ticket.lane_slot() == lane_slot)
        {
            match self.host_tier.pending.remove(idx) {
                Some(PendingTicket::Active(pending)) => {
                    self.return_taken_pending(*pending, "rolled_back");
                }
                Some(PendingTicket::Queued(queued)) => {
                    self.host_tier.rollback_restore(queued.record);
                    if let Some(note) = queued.journal {
                        note.finish(&mut self.cache_events, "rolled_back");
                    }
                }
                None => {}
            }
        }
    }

    /// Cancel every pending restore on this rank (wave abort / teardown).
    pub(crate) fn host_restore_abort_all(&mut self) {
        self.host_tier.failed_lanes.clear();
        while let Some(ticket) = self.host_tier.pending.pop_front() {
            match ticket {
                PendingTicket::Active(pending) => {
                    self.return_taken_pending(*pending, "rolled_back");
                }
                PendingTicket::Queued(queued) => {
                    self.host_tier.rollback_restore(queued.record);
                    if let Some(note) = queued.journal {
                        note.finish(&mut self.cache_events, "rolled_back");
                    }
                }
            }
        }
    }

    /// Bytes uploaded so far and the image's payload bytes for `lane_slot`.
    /// O(queue length); `None` means no ticket exists for `lane_slot` (never
    /// reserved or failed and rolled back).
    pub(crate) fn host_restore_pending_for(&self, lane_slot: i64) -> Option<(u64, u64)> {
        self.host_tier.pending_progress_for(lane_slot)
    }

    /// Whether any paced restore is queued, uploading, or awaiting publication.
    pub(crate) fn host_restore_has_pending(&self) -> bool {
        self.host_tier.has_pending()
    }

    /// The per-round upload budget derived from the pooled staging window.
    pub(crate) fn host_restore_quantum(&self) -> usize {
        self.host_tier.upload_quantum()
    }

    /// Build a seeded [`PendingRestore`] for a CPU serving test without a
    /// device driver: takes the record, leases its fresh pool pages and
    /// reserves its tentative snapshot row.
    #[cfg(test)]
    fn test_build_pending_host_restore(
        &mut self,
        id: u64,
        lane_slot: i64,
        slot: i64,
        ready: bool,
    ) -> PendingRestore {
        let index = self
            .host_tier
            .records
            .iter()
            .position(|record| record.id == id)
            .expect("seeded host record");
        let record = self
            .host_tier
            .take_for_restore(index)
            .expect("record taken for restore");
        let page_count = record.meta.stored_pages;
        let lease = self
            .kv_pool
            .as_ref()
            .expect("pooled serving for host restore")
            .lease(page_count)
            .expect("fresh pool lease for pending host restore");
        let ids_i32: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
        self.reserved_snapshots.insert(slot);
        let total = record.image.bytes() as u64;
        let cursor = UploadCursor::test_cursor(&record.image, ready);
        let now = Instant::now();
        PendingRestore {
            id: record.id,
            lane_slot,
            origin: record.origin,
            bytes: total,
            endpoint: record.meta.key.span(),
            arm: record.meta.arm,
            reply: record.meta.link.as_ref().is_some_and(|link| link.reply),
            page_count,
            cursor,
            uploaded: if ready { total } else { 0 },
            total,
            timing: RestoreTiming::default(),
            first_round: None,
            last_round: None,
            started: now,
            journal: self
                .cache_events
                .enabled()
                .then(|| RestoreJournal::begin(&record, &self.cache_events)),
            last_touch: now,
            record,
            lease,
            ids_i32,
            slot,
        }
    }

    /// Seed an active pending restore ticket for `lane_slot` in a CPU serving
    /// test without a device driver.
    #[cfg(test)]
    pub(crate) fn test_seed_pending_host_restore(
        &mut self,
        id: u64,
        lane_slot: i64,
        slot: i64,
        ready: bool,
    ) {
        let ticket = self.test_build_pending_host_restore(id, lane_slot, slot, ready);
        self.host_tier
            .pending
            .push_back(PendingTicket::Active(Box::new(ticket)));
    }

    /// Seed a queued (not yet activated) paced restore ticket for `lane_slot`
    /// in a CPU serving test without a device driver.
    #[cfg(test)]
    pub(crate) fn test_seed_queued_host_restore(&mut self, id: u64, lane_slot: i64) {
        let index = self
            .host_tier
            .records
            .iter()
            .position(|record| record.id == id)
            .expect("seeded host record");
        let record = self
            .host_tier
            .take_for_restore(index)
            .expect("record taken for restore");
        let total = record.image_bytes();
        let now = Instant::now();
        self.host_tier
            .pending
            .push_back(PendingTicket::Queued(QueuedRestore {
                id: record.id,
                lane_slot,
                total,
                lookup_us: 0,
                started: now,
                queued_at: now,
                journal: self
                    .cache_events
                    .enabled()
                    .then(|| RestoreJournal::begin(&record, &self.cache_events)),
                record,
            }));
    }

    #[cfg(test)]
    pub(crate) fn test_drive_sync_restore_ticket(
        &mut self,
        id: u64,
        slot: i64,
        ready: bool,
    ) -> bool {
        let busy = self.host_tier.has_pending();
        let mut ticket = self.test_build_pending_host_restore(id, -1, slot, ready);
        ticket.timing.busy = busy;
        self.drive_sync_ticket(ticket)
    }

    /// Return a ticket that was already taken from the tier: drop the row
    /// reservation, clear and release its lease, and put the image back as a
    /// candidate at its old age.
    fn return_taken_pending(&mut self, pending: PendingRestore, outcome: &'static str) {
        let PendingRestore {
            record,
            lease,
            ids_i32,
            slot,
            journal,
            ..
        } = pending;
        self.discard_tentative_row(slot);
        // A first advance can enqueue copies, fail mid-slice and drain while
        // `uploaded` is still 0 because the cursor commits only fenced bytes.
        // The destination may therefore be dirty even when no slice completed:
        // clear unconditionally, exactly like the synchronous scatter failure
        // path, before the pool may grant these pages to a new owner.
        self.rollback_fresh_lease(lease, &ids_i32);
        self.host_tier.rollback_restore(record);
        if let Some(note) = journal {
            note.finish(&mut self.cache_events, outcome);
        }
    }

    /// Restore one image in this call, for callers that cannot pace the upload
    /// (non-join admissions, small images within one paced quantum, and CPU
    /// replays). The ticket is prepared exactly like a paced one but owned
    /// here, never stored in [`HostTier::pending`], so it may run while this
    /// rank's paced tickets wait between their slices: each paced slice fenced
    /// before it returned, so the shared pinned staging is free, and the
    /// tickets name disjoint records, leases and rows. A failure returns the
    /// ticket and never inserts into `failed_lanes`.
    pub(crate) fn host_restore(&mut self, id: u64, lives: &[Live]) -> bool {
        let busy = self.host_tier.has_pending();
        let Some(mut ticket) = self.reserve_sync_host_restore(id, lives) else {
            return false;
        };
        ticket.timing.busy = busy;
        self.drive_sync_ticket(ticket)
    }

    fn drive_sync_ticket(&mut self, mut ticket: PendingRestore) -> bool {
        while !ticket.cursor.is_done() {
            let step = {
                let Serving { host_tier, s, .. } = self;
                match host_tier.transfer.as_mut() {
                    Some(transfer) => {
                        ticket.advance(transfer, &s.cuda, usize::MAX, u64::MAX, false)
                    }
                    None => Err(anyhow::anyhow!("the host tier transfer was not prepared")),
                }
            };
            if let Err(error) = step {
                self.freeze_pool_after_fault();
                let (id, uploaded, total) = (ticket.id, ticket.uploaded, ticket.total);
                // The destination may hold a partial image: clear it and
                // return every resource. The host record stays a candidate.
                self.return_taken_pending(ticket, "failed");
                serve_err!(
                    "[  warn  ] Host tier. upload of image {id} failed after \
                     {uploaded}/{total} B ({error:#}); candidate kept"
                );
                return false;
            }
        }
        self.publish_noted_restore(ticket)
    }

    /// Clear the device bytes a failed restore wrote into a fresh lease, then
    /// return the lease. The clear is one fence, so the pages are clean before
    /// any later owner can be granted them.
    fn rollback_fresh_lease(&mut self, lease: ember_core::PageLease, ids: &[i32]) {
        if self.hygiene == KvHygiene::Strict && !self.kv_planes.is_empty() && !ids.is_empty() {
            if let Err(error) =
                strict_clear_ids_with(&self.s.cuda, self.stream, &self.kv_planes, ids)
            {
                serve_err!(
                    "[  warn  ] Host tier. could not clear a failed restore's pages: {error:#}"
                );
            } else {
                self.pages_cleared_on_reuse =
                    self.pages_cleared_on_reuse.saturating_add(ids.len() as u64);
            }
        }
        drop(lease);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_cache::{PrefixIdentity, RenderIdentity};

    fn fake_meta(tokens: Vec<u32>, arm: StateArm, reply: bool) -> CachedPrefix {
        let key = PackageIdentity::new(PrefixIdentity {
            tokens,
            render: RenderIdentity {
                style: 0,
                thinking: false,
            },
            images: Vec::new(),
            page_tokens: 128,
        });
        CachedPrefix {
            key,
            slot: 0,
            page_base: 0,
            pages: Vec::new(),
            lease: None,
            stored_pages: 0,
            page_count: 0,
            snapshot_pages: 0..0,
            in_use: false,
            shared_readers: 0,
            row_reuse_inflight: false,
            poisoned: false,
            host_origin: None,
            seq: 1,
            last_used: 1,
            last_active_ms: 0,
            arm,
            chain: None,
            link: Some(ChainLink {
                parent: None,
                reply,
                stored_alloc: 0,
                stored_turns: 0,
                had_child: false,
                shared_or_forked: false,
            }),
            writer: Some((1, 1)),
        }
    }

    fn test_image(pages: usize) -> HostImage {
        // One plane of one byte/page and a one-byte row: the payload is the
        // page count plus the row, with a real shape and sealed digest.
        HostImage::test_payload(vec![0x5a; pages + 1], vec![1], 1, 1)
            .expect("a test image with valid geometry")
    }

    fn fake_record(origin: [u8; 32], meta: CachedPrefix, pages: usize) -> HostRecord {
        HostRecord {
            id: 0,
            origin,
            meta,
            image: test_image(pages),
        }
    }

    fn origins(tier: &HostTier) -> Vec<[u8; 32]> {
        tier.records.iter().map(|record| record.origin).collect()
    }

    #[test]
    fn the_origin_names_the_writer_tokens_arm_and_layout_but_no_device_id() {
        let domain = [7u8; 32];
        let tokens = vec![1, 2, 3, 128];
        let widths = vec![100u64, 200];
        let base = |writer, tokens: &[u32], arm, reply, widths: &[u64], row| {
            host_origin(domain, tokens, writer, arm, reply, 128, widths, row)
        };
        let a = base((3, 9), &tokens, StateArm::Dense, false, &widths, 4096);
        assert_eq!(
            a,
            base((3, 9), &tokens, StateArm::Dense, false, &widths, 4096),
            "the same publication produces the same origin"
        );
        assert_ne!(
            a,
            base((4, 9), &tokens, StateArm::Dense, false, &widths, 4096)
        );
        assert_ne!(
            a,
            base((3, 10), &tokens, StateArm::Dense, false, &widths, 4096)
        );
        assert_ne!(
            a,
            base((3, 9), &tokens[..3], StateArm::Dense, false, &widths, 4096)
        );
        assert_ne!(
            a,
            base((3, 9), &tokens, StateArm::Speculative, false, &widths, 4096)
        );
        assert_ne!(
            a,
            base((3, 9), &tokens, StateArm::Dense, true, &widths, 4096)
        );
        assert_ne!(
            a,
            base((3, 9), &tokens, StateArm::Dense, false, &[100, 201], 4096)
        );
        assert_ne!(
            a,
            base((3, 9), &tokens, StateArm::Dense, false, &widths, 8192)
        );
    }

    #[test]
    fn the_world_stamp_omits_rank_weights_but_the_local_key_keeps_them() {
        fn boot(weights: u8) -> PrefixBoot {
            PrefixBoot {
                content_id: Some(ContentDigest::new([0x11; 32])),
                content_origin: Some(ContentOrigin::Declared),
                weights: Some(ContentDigest::new([weights; 32])),
                tokenizer: Some(ContentDigest::new([0x33; 32])),
                namespace: "test-namespace".to_string(),
                mode: crate::prefix_cache::ContinuationMode::Ordinary,
                context: ContextGeometry {
                    context_tokens: 4096,
                    page_tokens: 16,
                },
                adapter: AdapterIdentity::Base,
                engram: EngramIdentity::Legacy,
                capacity_pages: Some(64),
                page_bytes: 65_536,
            }
        }
        let local_boot = boot(0x22);
        let other_rank = boot(0x44);
        let render = RenderIdentity {
            style: 0,
            thinking: false,
        };
        let tokens = vec![1, 2, 3];
        let local = local_boot.key(tokens.clone(), render).domain_digest();
        let peer = other_rank.key(tokens.clone(), render).domain_digest();
        assert_ne!(local, peer, "the resident key names this rank's weights");
        assert_eq!(
            local_boot.world_domain_digest(render),
            other_rank.world_domain_digest(render),
            "the host stamp must be rank-neutral"
        );
        let stamp = host_origin(
            local_boot.world_domain_digest(render),
            &tokens,
            (1, 1),
            StateArm::Dense,
            false,
            16,
            &[64],
            128,
        );
        assert_eq!(
            stamp,
            host_origin(
                other_rank.world_domain_digest(render),
                &tokens,
                (1, 1),
                StateArm::Dense,
                false,
                16,
                &[64],
                128,
            ),
            "two ranks of one world agree on the parked image's origin"
        );
    }

    #[test]
    fn the_budget_drops_the_oldest_image_first() {
        let first = fake_record(
            [0u8; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            3_000,
        );
        let per = first.bytes();
        let bound = per * 2 + per / 2;
        let capacity = (bound / per) as usize;
        assert!(capacity >= 2);
        let mut tier = HostTier::with_bound(bound);
        for step in 0..(capacity as u8 + 2) {
            tier.insert_record(fake_record(
                [step; 32],
                fake_meta(Vec::new(), StateArm::Dense, false),
                3_000,
            ));
            assert!(
                tier.charged_bytes() <= bound,
                "step {step} holds {} B against a {bound} B bound",
                tier.charged_bytes()
            );
        }
        assert_eq!(tier.records.len(), capacity, "newest images survive");
        assert_eq!(origins(&tier)[0], [(capacity as u8 + 1); 32]);
        assert!(
            !origins(&tier).contains(&[0u8; 32]),
            "the first image is the one the newest record evicted"
        );
    }

    #[test]
    fn an_oversize_image_evicts_nothing() {
        let per = fake_record(
            [9u8; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            100,
        )
        .bytes();
        let mut tier = HostTier::with_bound(per * 4);
        tier.insert_record(fake_record(
            [1; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            100,
        ));
        let kept = tier.records.len();
        assert!(tier.ensure_room(per * 5, 0).is_none());
        assert_eq!(
            tier.records.len(),
            kept,
            "an impossible image evicts nothing"
        );
    }

    #[test]
    fn an_inflight_restore_is_charged_and_rolls_back_by_age() {
        let per = fake_record(
            [0u8; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            500,
        )
        .bytes();
        let mut tier = HostTier::with_bound(per * 4);
        for step in 0..2u8 {
            tier.insert_record(fake_record(
                [step; 32],
                fake_meta(Vec::new(), StateArm::Dense, false),
                500,
            ));
        }
        let charged_before = tier.charged_bytes();
        let record = tier.take_for_restore(1).expect("a record to restore");
        let record_id = record.id;
        assert!(tier.inflight_bytes > 0);
        assert_eq!(
            tier.charged_bytes(),
            charged_before,
            "the tentative image stays charged"
        );
        // A nested park inserts a newer record while the restore is in flight.
        tier.insert_record(fake_record(
            [7; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            500,
        ));
        tier.rollback_restore(record);
        assert_eq!(tier.inflight_bytes, 0);
        let ids: Vec<u64> = tier.records.iter().map(|record| record.id).collect();
        let at = ids
            .iter()
            .position(|candidate| *candidate == record_id)
            .unwrap();
        assert!(
            ids[..at].iter().all(|newer| *newer > record_id),
            "the rolled-back record keeps its age behind nested inserts"
        );
    }

    /// A test image whose payload allocation holds `capacity` bytes, and the
    /// allocation's address.
    fn image_with_capacity(pages: usize, capacity: usize) -> (HostImage, *const u8) {
        let mut payload = Vec::with_capacity(capacity);
        payload.resize(pages + 1, 0x5a);
        let ptr = payload.as_ptr();
        let image = HostImage::test_payload(payload, vec![1], 1, 1)
            .expect("a test image with valid geometry");
        (image, ptr)
    }

    fn spare_capacities(tier: &HostTier) -> Vec<usize> {
        let mut capacities: Vec<usize> = tier.spares.iter().map(Vec::capacity).collect();
        capacities.sort_unstable();
        capacities
    }

    #[test]
    fn a_spare_is_the_smallest_within_a_quarter_of_the_need() {
        assert!(spare_fits(100, 100));
        assert!(spare_fits(125, 100));
        assert!(!spare_fits(126, 100), "more than a quarter of slack");
        assert!(!spare_fits(99, 100), "too small");

        let mut tier = HostTier::with_bound(64 << 20);
        for capacity in [200, 126, 120, 100] {
            tier.recycle_payload(Vec::with_capacity(capacity));
        }
        assert_eq!(tier.spares_bytes, 546);
        let first = tier.take_spare(100).expect("an exact spare");
        assert_eq!(first.capacity(), 100, "the smallest fitting spare first");
        let second = tier.take_spare(100).expect("a spare within the slack");
        assert_eq!(second.capacity(), 120);
        assert!(
            tier.take_spare(100).is_none(),
            "126 and 200 exceed a quarter of slack"
        );
        assert_eq!(spare_capacities(&tier), vec![126, 200]);
        assert_eq!(tier.spares_bytes, 326, "a taken spare is no longer charged");
    }

    #[test]
    fn spares_are_bounded_by_count_bytes_and_the_tier_bound() {
        let mut tier = HostTier::with_bound(MAX_SPARE_BYTES * 4);
        for _ in 0..MAX_SPARE_BUFFERS + 2 {
            tier.recycle_payload(Vec::with_capacity(1024));
        }
        assert_eq!(tier.spares.len(), MAX_SPARE_BUFFERS);
        tier.release_staging(false);
        assert!(tier.spares.is_empty(), "teardown frees every spare");
        assert_eq!(tier.spares_bytes, 0);

        // A spare past MAX_SPARE_BYTES is freed.
        tier.spares_bytes = MAX_SPARE_BYTES;
        tier.recycle_payload(Vec::with_capacity(1));
        assert!(tier.spares.is_empty());
        tier.spares_bytes = 0;

        let mut small = HostTier::with_bound(1000);
        small.recycle_payload(Vec::with_capacity(1001));
        assert!(small.spares.is_empty(), "a spare never exceeds the bound");
        small.recycle_payload(Vec::with_capacity(1000));
        assert_eq!(small.charged_bytes(), 1000);
    }

    #[test]
    fn records_are_charged_by_footprint_and_spares_are_charged() {
        let (image, _) = image_with_capacity(100, 4096);
        let record = HostRecord {
            id: 0,
            origin: [1; 32],
            meta: fake_meta(Vec::new(), StateArm::Dense, false),
            image,
        };
        assert_eq!(record.image_bytes(), 101, "reports keep the packed length");
        assert_eq!(record.bytes(), 4096 + metadata_bytes(&record.meta));
        let mut tier = HostTier::with_bound(64 << 20);
        let record_bytes = record.bytes();
        tier.insert_record(record);
        tier.recycle_payload(Vec::with_capacity(777));
        assert_eq!(tier.charged_bytes(), record_bytes + 777);
    }

    #[test]
    fn room_frees_spares_before_records() {
        let per = fake_record(
            [0u8; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            1000,
        )
        .bytes();
        let meta = metadata_bytes(&fake_meta(Vec::new(), StateArm::Dense, false));
        let mut tier = HostTier::with_bound(per * 4);
        for step in 0..2u8 {
            tier.insert_record(fake_record(
                [step; 32],
                fake_meta(Vec::new(), StateArm::Dense, false),
                1000,
            ));
        }
        // Two spares too large for the coming image fill the bound.
        tier.recycle_payload(Vec::with_capacity(per as usize));
        tier.recycle_payload(Vec::with_capacity(per as usize - 1));
        assert_eq!(tier.spares.len(), 2);
        let buffer = tier
            .ensure_room(500, meta)
            .expect("room by freeing a spare");
        assert!(buffer.is_none(), "no spare fits a 500 B image");
        assert_eq!(tier.records.len(), 2, "no record was evicted");
        assert_eq!(
            spare_capacities(&tier),
            vec![per as usize - 1],
            "the largest spare is freed first, and only as much as needed"
        );
        assert!(tier.charged_bytes() + 500 + meta <= per * 4);
    }

    #[test]
    fn room_takes_a_fitting_spare_or_an_evicted_payload() {
        let meta = metadata_bytes(&fake_meta(Vec::new(), StateArm::Dense, false));
        let mut tier = HostTier::with_bound(64 << 20);
        let spare: Vec<u8> = Vec::with_capacity(1100);
        let spare_ptr = spare.as_ptr();
        tier.recycle_payload(spare);
        let buffer = tier
            .ensure_room(1000, meta)
            .expect("room")
            .expect("the fitting spare");
        assert_eq!(buffer.as_ptr(), spare_ptr);
        assert_eq!(tier.spares_bytes, 0);

        // A full tier: the evicted oldest record's payload carries the park.
        let (oldest, oldest_ptr) = image_with_capacity(1000, 1001);
        let per = HostRecord {
            id: 0,
            origin: [0; 32],
            meta: fake_meta(Vec::new(), StateArm::Dense, false),
            image: test_image(1000),
        }
        .bytes();
        let mut tier = HostTier::with_bound(per * 2);
        tier.insert_record(HostRecord {
            id: 0,
            origin: [1; 32],
            meta: fake_meta(Vec::new(), StateArm::Dense, false),
            image: oldest,
        });
        tier.insert_record(fake_record(
            [2; 32],
            fake_meta(Vec::new(), StateArm::Dense, false),
            1000,
        ));
        assert_eq!(tier.records.len(), 2);
        let buffer = tier
            .ensure_room(1001, meta)
            .expect("room by evicting the oldest")
            .expect("the evicted payload");
        assert_eq!(buffer.as_ptr(), oldest_ptr, "the oldest payload is reused");
        assert_eq!(origins(&tier), vec![[2; 32]]);
        assert_eq!(tier.dropped, 1);
        assert!(tier.charged_bytes() + buffer.capacity() as u64 + meta <= per * 2);
    }

    #[test]
    fn commit_retains_clean_copy_when_room_fits_and_recycles_on_pressure_replace_or_drop() {
        let mut tier = HostTier::with_bound(64 << 20);
        let (image, ptr) = image_with_capacity(500, 501);
        tier.insert_record(HostRecord {
            id: 0,
            origin: [1; 32],
            meta: fake_meta(vec![10, 20, 30], StateArm::Dense, false),
            image,
        });
        let record = tier.take_for_restore(0).expect("a record to restore");
        let rec_bytes = record.bytes();
        tier.commit_restore(record);
        assert_eq!(tier.inflight_bytes, 0);
        assert_eq!(tier.restored, 1);
        assert_eq!(
            tier.records.len(),
            1,
            "clean host copy retained at MRU when room fits"
        );
        assert_eq!(tier.spares.len(), 0);
        assert_eq!(tier.charged_bytes(), rec_bytes);
        assert!(
            tier.touch_origin([1; 32]),
            "unchanged re-eviction hits retained origin in O(1)"
        );

        // When the tier bound has no room beyond other records, commit_restore
        // never evicts another parked record: it recycles the payload instead.
        let mut tight = HostTier::with_bound(rec_bytes + 501);
        let (img_a, ptr_a) = image_with_capacity(500, 501);
        tight.insert_record(HostRecord {
            id: 0,
            origin: [11; 32],
            meta: fake_meta(vec![1, 2, 3], StateArm::Dense, false),
            image: img_a,
        });
        let taken = tight.take_for_restore(0).expect("record a");
        // Fill remaining capacity while `taken` is in flight.
        let (img_b, _) = image_with_capacity(500, 501);
        // Simulate another record filling the bound after `taken` leaves inflight.
        tight.bound = Some(rec_bytes + 501);
        tight.inflight_bytes = 0;
        tight.insert_record(HostRecord {
            id: 0,
            origin: [12; 32],
            meta: fake_meta(vec![4, 5, 6], StateArm::Dense, false),
            image: img_b,
        });
        tight.inflight_bytes = taken.bytes();
        tight.commit_restore(taken);
        assert_eq!(tight.inflight_bytes, 0);
        assert_eq!(
            origins(&tight),
            vec![[12; 32]],
            "commit never evicts another parked record"
        );
        assert_eq!(tight.spares.len(), 1);
        assert_eq!(tight.spares[0].as_ptr(), ptr_a);
        let _ = ptr;

        // Replacing the same origin keeps the replaced payload as a spare.
        let (image, replaced_ptr) = image_with_capacity(500, 501);
        tier.insert_record(HostRecord {
            id: 0,
            origin: [2; 32],
            meta: fake_meta(vec![100, 200], StateArm::Dense, false),
            image,
        });
        tier.insert_record(fake_record(
            [2; 32],
            fake_meta(vec![100, 200], StateArm::Dense, false),
            500,
        ));
        assert_eq!(tier.records.len(), 2);
        assert!(tier
            .spares
            .iter()
            .any(|spare| spare.as_ptr() == replaced_ptr));

        // A validation drop removes the record and recycles its payload.
        while let Some(dropped) = tier.remove_record_at(0) {
            tier.recycle_record(dropped);
        }
        assert!(tier.records.is_empty());
        assert_eq!(tier.spares.len(), 3);
        assert_eq!(tier.charged_bytes(), tier.spares_bytes);
    }

    #[test]
    fn clean_copy_dedupe_and_linear_ancestor_suppression_preserve_shared_heads() {
        let mut tier = HostTier::with_bound(64 << 20);
        // Linear conversation: C0 (span 2) -> C1 (span 4) -> C2 (span 6).
        let c0_meta = fake_meta(vec![1, 2], StateArm::Dense, false);
        let c1_meta = fake_meta(vec![1, 2, 3, 4], StateArm::Dense, false);
        let c2_meta = fake_meta(vec![1, 2, 3, 4, 5, 6], StateArm::Dense, false);
        let unrelated_meta = fake_meta(vec![9, 9], StateArm::Dense, false);
        let other_arm_meta = fake_meta(vec![1, 2, 3, 4], StateArm::Speculative, false);
        let reply_meta = fake_meta(vec![1, 2, 3, 4, 5, 6, 7], StateArm::Dense, true);

        // A reply leaf must not suppress an exact ancestor.
        tier.insert_record(fake_record([0xaa; 32], reply_meta, 50));
        assert!(!tier.has_parked_descendant(&c2_meta));

        // Park C1 first (e.g. from an earlier turn), then park C2: C2 prunes
        // non-forked linear ancestor C1 and recycles C1's payload into spares.
        let (c1_img, c1_ptr) = image_with_capacity(200, 201);
        tier.insert_record(HostRecord {
            id: 0,
            origin: [1; 32],
            meta: fake_meta(vec![1, 2, 3, 4], StateArm::Dense, false),
            image: c1_img,
        });
        assert!(tier.has_parked_descendant(&c0_meta));
        assert!(!tier.has_parked_descendant(&unrelated_meta));
        assert!(!tier.has_parked_descendant(&other_arm_meta));

        tier.insert_record(fake_record(
            [2; 32],
            fake_meta(vec![1, 2, 3, 4, 5, 6], StateArm::Dense, false),
            300,
        ));
        assert!(
            !origins(&tier).contains(&[1; 32]),
            "superseded non-forked linear ancestor C1 was pruned on C2 insert"
        );
        assert!(
            tier.spares.iter().any(|s| s.as_ptr() == c1_ptr),
            "pruned ancestor payload was recycled into spares"
        );
        assert!(tier.has_parked_descendant(&c1_meta));
        assert!(tier.has_parked_descendant(&c0_meta));

        // A shared/forked system-prompt head H (span 2) is NEVER pruned by a
        // descendant insert, and touch_origin promotes it to MRU.
        let mut head_meta = fake_meta(vec![1, 2], StateArm::Dense, false);
        head_meta.link.as_mut().unwrap().shared_or_forked = true;
        tier.insert_record(fake_record([3; 32], head_meta, 100));
        let c3_meta = fake_meta(vec![1, 2, 3, 4, 5, 6, 7, 8], StateArm::Dense, false);
        tier.insert_record(fake_record([4; 32], c3_meta, 400));
        assert!(
            origins(&tier).contains(&[3; 32]),
            "shared/forked head survives descendant insert"
        );
        assert!(
            !origins(&tier).contains(&[2; 32]),
            "unshared C2 was superseded by C3"
        );
        assert!(tier.touch_origin([3; 32]));
        assert_eq!(origins(&tier)[0], [3; 32], "touch_origin promotes to MRU");
    }

    #[test]
    fn candidates_expose_both_arms_newest_first() {
        let mut tier = HostTier::with_bound(64 << 20);
        tier.insert_record(fake_record(
            [1; 32],
            fake_meta(vec![1], StateArm::Dense, false),
            1,
        ));
        tier.insert_record(fake_record(
            [2; 32],
            fake_meta(vec![2], StateArm::Speculative, false),
            1,
        ));
        let entries: Vec<(u64, &CachedPrefix)> = tier.candidates().collect();
        assert_eq!(
            entries.len(),
            2,
            "both state arms are byte-opaque candidates"
        );
        assert_eq!(entries[0].1.key.prefix.tokens, vec![2]);
    }

    #[test]
    fn the_upload_quantum_is_a_bounded_fraction_of_the_pinned_window() {
        assert_eq!(upload_quantum_bytes(0), 1);
        assert_eq!(upload_quantum_bytes(8), 1);
        assert_eq!(upload_quantum_bytes(64 << 20), 8 << 20);
        assert_eq!(upload_quantum_bytes(256 << 20), MAX_UPLOAD_QUANTUM_BYTES);
        assert!(
            upload_quantum_bytes(256 << 20) <= MAX_UPLOAD_QUANTUM_BYTES,
            "a slice stays bounded even with the largest staging window"
        );
    }

    #[test]
    fn paced_and_drain_slices_are_attributed_separately() {
        let mut timing = RestoreTiming::default();
        timing.note_slice(1024, 2, 30);
        timing.note_slice(2048, 3, 50);
        timing.note_slice(512, 1, 20);
        timing.note_drain(4096, 400);
        assert_eq!(timing.slices, 3, "only paced slices count");
        assert_eq!(timing.pieces, 6);
        assert_eq!(timing.scatter_us, 500, "all active copy time is reported");
        assert_eq!(timing.worst_slice_us, 50);
        assert_eq!(timing.worst_slice_bytes, 2048);
        assert_eq!(timing.drain_us, 400);
        assert_eq!(timing.drain_bytes, 4096);
        timing.note_wait(700);
        assert_eq!(timing.inter_round_us, 700);
    }

    #[test]
    fn the_restore_line_names_every_stage_and_the_round_span() {
        let timing = RestoreTiming {
            lookup_us: 11,
            lease_us: 22,
            evict_us: 21,
            prepare_fence_us: 33,
            plan_us: 34,
            scatter_us: 44,
            inter_round_us: 55,
            publish_us: 66,
            slices: 7,
            pieces: 8,
            peer_rounds: 9,
            worst_slice_us: 101,
            worst_slice_bytes: 202,
            drain_us: 303,
            drain_bytes: 404,
            total_us: 505,
            busy: true,
        };
        let line = restore_stage_fields(&timing, 70, 90, 1234, 1234);
        for field in [
            "lookup_us=11",
            "lease_us=22",
            "prepare_fence_us=33",
            "scatter_us=44",
            "inter_round_us=55",
            "publish_us=66",
            "slices=7",
            "pieces=8",
            "peer_rounds=9",
            "worst_slice_us=101",
            "worst_slice_bytes=202",
            "drain_us=303",
            "drain_bytes=404",
            "total_us=505",
            "round=90",
            "first_round=70",
            "uploaded=1234",
            "total=1234",
            "done=1",
        ] {
            assert!(line.contains(field), "the receipt lost {field}: {line}");
        }
        assert!(
            line.ends_with(" total=1234 evict_us=21 plan_us=34 busy=1 done=1"),
            "{line}"
        );
        let idle = restore_stage_fields(&RestoreTiming::default(), 0, 0, 0, 0);
        assert!(
            idle.ends_with(" evict_us=0 plan_us=0 busy=0 done=1"),
            "{idle}"
        );
        // Every field is one `key=value` token.
        assert!(line.split(' ').all(|field| field
            .split_once('=')
            .is_some_and(|(key, value)| !key.is_empty() && !value.is_empty())));
    }

    #[test]
    fn a_parked_image_needs_a_restorable_writer_and_row() {
        let mut entry = fake_meta(vec![1; 256], StateArm::Dense, false);
        entry.stored_pages = 2;
        entry.page_count = 2;
        entry.link = Some(ChainLink {
            parent: Some(9),
            reply: false,
            stored_alloc: 0,
            stored_turns: 0,
            had_child: false,
            shared_or_forked: false,
        });
        assert!(park_eligible(&entry, false, true, false));
        assert!(
            park_eligible(&entry, true, true, false),
            "the arm is admission's decision, not the park's"
        );

        let mut no_writer = fake_meta(vec![1; 256], StateArm::Dense, false);
        no_writer.stored_pages = 2;
        no_writer.writer = None;
        assert!(!park_eligible(&no_writer, false, true, false));

        let mut pinned = fake_meta(vec![1; 256], StateArm::Dense, false);
        pinned.stored_pages = 2;
        pinned.in_use = true;
        assert!(!park_eligible(&pinned, false, true, false));

        let mut no_row = fake_meta(vec![1; 256], StateArm::Dense, false);
        no_row.stored_pages = 2;
        assert!(!park_eligible(&no_row, false, false, false));
    }

    #[test]
    fn fast_host_origin_and_hex_match_reference() {
        let domain = [0x5au8; 32];
        let tokens: Vec<u32> = (0..4096u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let widths = [65_536u64, 32_768u64];
        let fast = host_origin(
            domain,
            &tokens,
            (3, 19),
            StateArm::Speculative,
            true,
            128,
            &widths,
            8192,
        );
        // Byte-for-byte reference using per-token `to_le_bytes()` updates.
        let mut ref_hasher = Sha256::new();
        ref_hasher.update(b"ember-host-image-origin-v1");
        ref_hasher.update(domain);
        ref_hasher.update((tokens.len() as u64).to_le_bytes());
        for token in &tokens {
            ref_hasher.update(token.to_le_bytes());
        }
        ref_hasher.update(3i64.to_le_bytes());
        ref_hasher.update(19i64.to_le_bytes());
        ref_hasher.update([1u8]);
        ref_hasher.update([1u8]);
        ref_hasher.update(128u64.to_le_bytes());
        ref_hasher.update(2u64.to_le_bytes());
        for width in &widths {
            ref_hasher.update(width.to_le_bytes());
        }
        ref_hasher.update(8192u64.to_le_bytes());
        let mut expected = [0u8; 32];
        expected.copy_from_slice(&ref_hasher.finalize());
        assert_eq!(fast, expected);

        let mut expected_hex = String::with_capacity(64);
        for byte in fast {
            expected_hex.push_str(&format!("{byte:02x}"));
        }
        assert_eq!(origin_hex(fast), expected_hex);
    }
}
