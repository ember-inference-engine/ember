//! A budgeted host tier for prefix checkpoints a pressure eviction would
//! otherwise drop (david/ember#998, #2008 Phase 2).
//!
//! The device cache is the hot tier. When one of its proven eviction paths
//! takes an idle checkpoint, [`Serving::park_policy_victims`] may copy that
//! checkpoint's **logical** placement into this rank's host memory before the
//! device bytes are cleared: every plane's pages in token order followed by the
//! whole continuation row. When a high-value resident ancestor (shared/forked
//! head, reused parent, or already-parked full base) survives on GPU, the
//! checkpoint parks as a **delta-chain** image storing only the tail pages past
//! that ancestor (bounded to delta depth `<= 1`), deduplicating shared system
//! prompts and codebases in host DRAM, PCIe D2H/H2D bandwidth, and GPU VRAM.
//! Otherwise the image is standalone (`RecordPages::Full`), carrying all pages
//! from token 0.
//!
//! The image holds no physical page ids, no lease, no row id and no device
//! address. It carries a stripped [`CachedPrefix`] (key, arm, span, reply bit
//! and clocks, with every device ownership field cleared), a rank-neutral
//! origin digest (isolating named user-group namespaces), and a versioned
//! `(world_domain, deployment_config, user_group)` [`BackingStoreKey`].
//! [`Serving::host_candidates`] exposes every currently restorable image to
//! admission (hiding delta records while their base is off-GPU so the base
//! restores first); a selected image is rehydrated into a *fresh* fragmented
//! page lease and a fresh snapshot row through the rank-local
//! [`HostTransfer`](crate::session::host_transfer), then published attached to
//! any compatible resident ancestor (`parent: Some(ancestor_slot)`) or as a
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
//! `MemAvailable` capped by cgroup v2 headroom, capped again at 256 GiB across
//! the world and divided by the world degree. Nothing is probed or allocated
//! until the first eviction reaches the tier. Oldest unreferenced images
//! (including parked deltas) are dropped before any `Full` base referenced by
//! parked deltas; the transfer staging window, an in-flight record and the
//! freed payloads kept for later parks are charged to the same bound, and those
//! spares are freed before any image.

use super::*;
mod policy;
mod record_index;
mod restore_rate;
mod shadow;
mod shared;
use crate::session::host_transfer::{
    GatherCursor, GatherSourceFence, HostImage, HostTransfer, HostTransferHandles, RowSource,
    UploadCursor,
};
use crate::session::KvPlane;
use anyhow::{Context, Result};
use policy::*;
use record_index::*;
use shared::*;
use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Minimum steady-state wall-clock interval (30 s) between routine
/// `[ host-tier ] shared ...` log lines when no new peer rejection or
/// empty<->non-empty transition occurs. Transitions and new rejections always
/// log immediately regardless of this floor.
const SHARED_LOG_MIN_INTERVAL: Duration = Duration::from_secs(30);

#[inline]
fn pending_ticket_record(ticket: &PendingTicket) -> &HostRecord {
    match ticket {
        PendingTicket::Queued(queued) => &queued.record,
        PendingTicket::Active(active) => &active.record,
    }
}

/// Shared producer-stream fence state across one [`Serving::park_policy_victims`]
/// burst. Nothing inside victim parking enqueues onto `Serving::stream`, so one
/// `cuEventRecord` + `cuStreamWaitEvent` orders every device read in the burst
/// and at most one `cuEventSynchronize` establishes host visibility for every
/// host-overflow continuation row in the burst.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParkBurstFence {
    Pending,
    RecordedOnGpu,
    HostSynced,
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
    /// The immutable packed rank-local payload shared via `Arc` so DP-EP peer
    /// ranks can restore returning checkpoints zero-copy without duplicating
    /// host DRAM while single-owner eviction still recycles the backing `Vec`.
    image: Arc<HostImage>,
    /// Whether `image` holds every page `0..total_pages` (`Full`) or only the
    /// tail pages past a surviving base ancestor (`Delta`).
    pages_kind: RecordPages,
    /// Versioned `(world_domain, deployment_config, user_group)` metadata key
    /// stamped on real parks (`None` only in minimal synthetic CPU fixtures).
    backing_key: Option<BackingStoreKey>,
    /// True when this record is a transient zero-copy clone taken from the
    /// DP-EP [`SharedHostTier`] for an in-flight peer restore (not owned by
    /// this rank's local `records` deque).
    peer_sourced: bool,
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

    /// Reclaim the underlying heap payload for spare recycling when this
    /// record holds the sole `Arc` reference to its [`HostImage`].
    fn try_into_payload(self) -> Option<Vec<u8>> {
        Arc::try_unwrap(self.image)
            .ok()
            .map(HostImage::into_payload)
    }

    fn expected_image_pages(&self, page_tokens: usize) -> Option<usize> {
        let total_pages = self.meta.key.span() / page_tokens.max(1);
        self.pages_kind.expected_image_pages(total_pages)
    }

    fn base_origin(&self) -> Option<[u8; 32]> {
        self.pages_kind.base_origin()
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

/// The largest slice one synchronous inter-round boundary step may feed. It is
/// derived from the rank's one pinned staging window, never a serving switch:
/// a 64 MiB window feeds an eighth of itself (8 MiB) between rounds, and a
/// tiny window still moves bytes.
const MAX_UPLOAD_QUANTUM_BYTES: usize = 16 << 20;

/// The largest slice one shadow-overlapped decode round may feed onto
/// `HostTransfer::write_stream` while compute executes on `self.stream`.
/// Matches one full 32 MiB H2D staging half of the 64 MiB staging window
/// (`write_chunk = pinned_bytes / 2`) so every shadow slice packs into one
/// half with zero blocking `cuEventSynchronize` calls during `upload_enqueue`
/// while cutting a 145 MiB (160k-token) restore from 19 rounds to 5 rounds.
const MAX_SHADOW_UPLOAD_QUANTUM_BYTES: usize = 32 << 20;

/// The per-round upload budget for one pinned staging window on a synchronous
/// inter-round boundary step. The window is split into two H2D slots; a quarter
/// of one slot is one slice, so a slice leaves the other slot and the D2H
/// settle halves untouched between calls.
fn upload_quantum_bytes(pinned_bytes: usize) -> usize {
    (pinned_bytes / 8).clamp(1, MAX_UPLOAD_QUANTUM_BYTES)
}

/// The per-round upload budget when overlapped on `HostTransfer::write_stream`
/// inside a running GPU decode wave. Sized to one full H2D staging half
/// (`pinned_bytes / 2`, capped at [`MAX_SHADOW_UPLOAD_QUANTUM_BYTES`]) so
/// `upload_enqueue` never wraps halves or blocks on `cuEventSynchronize` while
/// the GPU executes compute, and `finish_host_return_shadow` drains the single
/// in-flight half immediately after decode sync.
fn shadow_upload_quantum_bytes(pinned_bytes: usize) -> usize {
    (pinned_bytes / 2).clamp(1, MAX_SHADOW_UPLOAD_QUANTUM_BYTES)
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
    /// The `upload_begin` call: the cursor's copy plan plus shape, payload-
    /// length and destination-range validation (digest verification streams
    /// during `upload_advance`).
    plan_us: u64,
    /// Time inside bounded `upload_advance` calls, including each slice's
    /// H2D fence.
    scatter_us: u64,
    /// Time the ticket waited for decode rounds between its fenced slices.
    inter_round_us: u64,
    /// Time behind earlier tickets before lazy activation; part of inter_round_us.
    queue_wait_us: u64,
    /// Offsets from this rank's reservation start, not additive stage durations.
    activate_us: u64,
    first_fenced_us: u64,
    local_ready_us: u64,
    /// From the last successful slice to entering publication after the vote.
    ready_wait_us: u64,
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
    /// Resident ancestor slot pinned via [`CachedPrefix::claim_reader`] while a
    /// `RecordPages::Delta` restore uploads its tail pages; unconditionally
    /// released on publication or rollback so the pin can never leak.
    pinned_parent: Option<i64>,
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
    /// Called only after a successful H2D fence, including the shadow and
    /// synchronous paths. Enqueue alone is not progress usable by a reader.
    fn record_fence(&mut self, at: Instant) {
        let uploaded = u64::try_from(self.cursor.uploaded_bytes()).unwrap_or(u64::MAX);
        if self.uploaded == 0 && uploaded != 0 {
            self.timing.first_fenced_us = elapsed_us(self.started, at);
        }
        self.uploaded = uploaded;
        self.last_touch = at;
    }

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
        let fenced_at = Instant::now();
        let slice_us = elapsed_us(slice_start, fenced_at);
        self.record_fence(fenced_at);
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
    fn id(&self) -> u64 {
        match self {
            Self::Queued(queued) => queued.id,
            Self::Active(active) => active.id,
        }
    }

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
         total_us={} round={} first_round={} queue_wait_us={} activate_us={} \
         first_fenced_us={} local_ready_us={} ready_wait_us={} uploaded={} total={} evict_us={} \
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
        timing.queue_wait_us,
        timing.activate_us,
        timing.first_fenced_us,
        timing.local_ready_us,
        timing.ready_wait_us,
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

/// One paced host-tier H2D slice enqueued onto `HostTransfer::write_stream`
/// inside an active GPU decode shadow, awaiting its terminal fence right after
/// the serving stream completes.
struct ShadowUpload {
    ticket_id: u64,
    /// Decode round token (`u64::MAX` for uncredited non-decode drain slices).
    round: u64,
    /// Sub-phase within `round` (`0` = split Phase 1 proposal, `1` = verify /
    /// single-phase decode; ignored when `round == u64::MAX`).
    phase: u8,
    enqueue_us: u64,
    enqueue_err: Option<anyhow::Error>,
}

/// Completed shadow-preparked checkpoint waiting in [`HostTier::preparked`]
/// for O(1) promotion when its resident entry is actually evicted.
struct PreparkedEntry {
    /// Monotonic [`CachedPrefix::seq`] of the resident entry this image was
    /// gathered from, enabling O(1) orphan pruning and candidate skip checks
    /// without re-hashing prompt tokens.
    seq: u64,
    record: HostRecord,
}

/// Quiescence tracker proving an idle resident checkpoint remained untouched
/// at the exact same `(origin, slot, seq)` across [`PREPARK_QUIESCE_ROUNDS`]
/// distinct decode-round sync boundaries before shadow D2H starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PreparkWatch {
    origin: [u8; 32],
    slot: i64,
    seq: u64,
    last_round: u64,
    synced_rounds: u8,
    pages_sig: u64,
}

/// One in-progress multi-slice shadow D2H pre-park of an idle resident
/// checkpoint, stepped one bounded slice per decode round while
/// [`HostTier::pending`] is idle.
struct ActivePrepark {
    origin: [u8; 32],
    slot: i64,
    seq: u64,
    meta: CachedPrefix,
    pages_kind: RecordPages,
    backing_key: Option<BackingStoreKey>,
    cursor: GatherCursor,
}

impl ActivePrepark {
    fn bytes(&self) -> u64 {
        (self.cursor.footprint() as u64).saturating_add(metadata_bytes(&self.meta))
    }
}

/// One shadow-overlapped D2H pre-park slice submitted onto
/// `HostTransfer::read_stream` inside an active GPU decode wave, always
/// drained right after the serving stream completes.
struct ShadowPrepark {
    round: u64,
    phase: u8,
    has_device_dma: bool,
    enqueue_err: Option<anyhow::Error>,
}

/// The rank's host tier. [`HostTier::new`] is empty and disabled on a cold
/// boot; the first pressure eviction probes memory and allocates the transfer
/// staging.
pub(crate) struct HostTier {
    records: HostRecordStore,
    /// Maintained sum of `HostRecord::bytes()` across `records` so `record_bytes`
    /// and `charged_bytes` are O(1) instead of scanning every eviction step.
    records_bytes: u64,
    /// Completed shadow-preparked images kept ready for O(1) promotion inside
    /// [`Serving::park_one_victim`]. Strictly invisible to
    /// [`HostTier::candidates`] so world admission votes are unchanged; freed
    /// before any real `records` entry under memory pressure.
    preparked: VecDeque<PreparkedEntry>,
    /// Maintained sum of `HostRecord::bytes()` across `preparked`.
    preparked_bytes: u64,
    /// Monotonic generation bumped on every `preparked` mutation so
    /// `prune_orphaned_preparked` skips steady decode steps in O(1).
    preparked_gen: u64,
    /// Optional `seq -> cached slot` hints for O(1) liveness checks inside
    /// `prune_orphaned_preparked_with_index`.
    preparked_slot_hints: FastU64Map<i64>,
    /// Last `(cached.ring_id(), cached.structural_epoch(), preparked_gen,
    /// preparked.len())` verified orphan-free.
    last_pruned_cached: Option<(u64, u64, u64, usize)>,
    /// Reusable scratch buffers for `select_prepark_candidate`, eliminating
    /// per-decode-step `HashMap`/`Vec`/`BinaryHeap` allocations under KV pressure.
    prepark_scratch: RefCell<PreparkScratch>,
    /// In-progress multi-slice shadow D2H pre-park.
    active_prepark: Option<ActivePrepark>,
    /// Maintained `ActivePrepark::bytes()` charged to `bound`.
    active_prepark_bytes: u64,
    /// Quiescence observer for the next idle victim candidate before creating
    /// `active_prepark`.
    prepark_watch: Option<PreparkWatch>,
    /// Payloads of dropped images kept for later parks, at most
    /// [`MAX_SPARE_BUFFERS`] and [`MAX_SPARE_BYTES`]. Their capacity is host
    /// memory, so it is charged to the bound like a record.
    spares: Vec<Vec<u8>>,
    /// Maintained sum of the spares' capacities.
    spares_bytes: u64,
    transfer: Option<HostTransfer>,
    precreated_handles: Option<HostTransferHandles>,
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
    /// Count of `park_one_victim` promotions satisfied in O(1) from `preparked`.
    prepark_hits: u64,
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
    /// Active shadow-overlapped H2D slice enqueued inside a speculative decode
    /// wave; always taken and fenced before the wave returns.
    shadow_inflight: Option<ShadowUpload>,
    /// Active shadow-overlapped D2H pre-park slice enqueued inside a decode
    /// wave; strictly mutually exclusive with `shadow_inflight` and always
    /// drained before the wave returns.
    shadow_prepark_inflight: Option<ShadowPrepark>,
    /// `(round, last_phase, remaining_budget)` recorded when a credited
    /// shadow-overlapped slice settled on `round`, letting a later sub-phase
    /// (`phase > last_phase`, e.g. split verify after proposal) overlap a
    /// second slice and letting post-sync `advance_host_return` skip work
    /// already completed in the shadow.
    shadow_round: Option<(u64, u8, usize)>,
    /// Remaining uncredited post-step budget (`Some(0)` when an uncredited
    /// shadow H2D slice already covered the synchronous quantum on this step).
    uncredited_shadow_remaining: Option<usize>,
    /// Last `(round, phase)` on which a credited shadow pre-park slice settled.
    shadow_prepark_round: Option<(u64, u8)>,
    /// Process-unique monotonic instance ID registered as the owner of local
    /// records in `shared` (independent of raw rank index so rebooted or
    /// fixture tiers sharing a rank index never withdraw each other on drop).
    owner_id: u64,
    /// Optional cross-rank DP-EP shared host-tier directory (strictly attached
    /// only in same-process DP-EP worlds with `AttentionParallel::Dp`,
    /// `degree > 1`).
    shared: Option<Arc<SharedHostTier>>,
    /// Last `SharedHostTier::generation()` mirrored into `shared_candidates`.
    shared_synced_gen: u64,
    /// Rank-local rebound view of live peer-rank entries from `shared`.
    shared_candidates: Vec<PeerCandidate>,
    /// Distinct peer entries rejected by backing-key / geometry validation
    /// during `sync_shared_host_tier_with_row_bytes`.
    peer_rejected: u64,
    /// Count of completed restores satisfied zero-copy from a peer rank's entry
    /// in `shared`.
    peer_restored: u64,
    /// Count of redundant D2H victim parks skipped because a peer rank already
    /// held or was actively parking a safe matching copy in `shared`.
    peer_dedupe_skips: u64,
    /// O(1) pending restore counts per origin `(total, local_non_peer, full)`.
    pending_origin_counts: Digest32Map<(u32, u32, u32)>,
    /// O(1) exact refcount of `Delta` records in `records` + `preparked` +
    /// `pending` referencing each `base_origin`.
    delta_base_counts: Digest32Map<u32>,
    /// Count of `RecordPages::Delta` entries currently in `records` so
    /// `prune_orphaned_deltas` exits in O(1) when zero deltas exist.
    delta_record_count: usize,
    /// Zero-copy compressed `BlockChain` radix index over `records`.
    local_endpoints: BlockChainRadixIndex,
    /// O(1) `PeerCandidate::id -> shared_candidates index` map.
    peer_id_to_idx: FastU64Map<usize>,
    /// Zero-copy compressed `BlockChain` radix index over `shared_candidates`.
    peer_endpoints: BlockChainRadixIndex,
    /// Distinct `shared_id`s already rejected under `shared_validation_sig` so
    /// a permanently mismatched peer entry is never recounted on later syncs.
    shared_rejected_ids: FastU64Set,
    /// Validation context `(boot_sig, page_tokens, row_bytes, plane_widths_sig)`
    /// for which `shared_candidates` and `shared_rejected_ids` were verified.
    shared_validation_sig: Option<SharedValidationSig>,
    /// Timestamp of the last `[ host-tier ] shared ...` summary log line.
    last_shared_log: Option<Instant>,
    /// Active H2D DMA byte-rate EWMA and restore profitability gate.
    active_rate: restore_rate::ActiveRestoreRate,
    /// Rank-local multi-hit frequency table for offload-aware GDSF eviction.
    pub(crate) prefix_hits: crate::serve::cache::PrefixHitCounts,
    /// CPU-test override simulating a synchronously peer-drained graph launch
    /// (`Cuda::last_launch_peer_drained() == true`) without a live CUDA driver.
    #[cfg(test)]
    pub(super) force_peer_drained_for_test: bool,
    /// CPU-test override simulating an in-progress shadow pre-park on `slot`
    /// without a live CUDA `GatherCursor`.
    #[cfg(test)]
    pub(super) test_active_prepark_slot: Option<i64>,
}

impl Drop for HostTier {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.as_ref() {
            shared.unregister_owner(self.owner_id);
        }
    }
}

impl HostTier {
    pub(crate) fn new(vote_scope: bool) -> Self {
        Self {
            records: HostRecordStore::new(),
            records_bytes: 0,
            preparked: VecDeque::new(),
            preparked_bytes: 0,
            preparked_gen: 0,
            preparked_slot_hints: FastU64Map::default(),
            last_pruned_cached: None,
            prepark_scratch: RefCell::new(PreparkScratch::default()),
            active_prepark: None,
            active_prepark_bytes: 0,
            prepark_watch: None,
            spares: Vec::new(),
            spares_bytes: 0,
            transfer: None,
            precreated_handles: None,
            bound: None,
            probed: false,
            inflight_bytes: 0,
            next_id: 0,
            parked: 0,
            restored: 0,
            dropped: 0,
            prepark_hits: 0,
            vote_scope,
            pending: VecDeque::new(),
            failed_lanes: BTreeSet::new(),
            shadow_inflight: None,
            shadow_prepark_inflight: None,
            shadow_round: None,
            uncredited_shadow_remaining: None,
            shadow_prepark_round: None,
            owner_id: alloc_owner_id(),
            shared: None,
            shared_synced_gen: u64::MAX,
            shared_candidates: Vec::new(),
            peer_rejected: 0,
            peer_restored: 0,
            peer_dedupe_skips: 0,
            pending_origin_counts: Digest32Map::default(),
            delta_base_counts: Digest32Map::default(),
            delta_record_count: 0,
            local_endpoints: BlockChainRadixIndex::new(),
            peer_id_to_idx: FastU64Map::default(),
            peer_endpoints: BlockChainRadixIndex::new(),
            shared_rejected_ids: FastU64Set::default(),
            shared_validation_sig: None,
            last_shared_log: None,
            active_rate: restore_rate::ActiveRestoreRate::new(),
            prefix_hits: crate::serve::cache::PrefixHitCounts::default(),
            #[cfg(test)]
            force_peer_drained_for_test: false,
            #[cfg(test)]
            test_active_prepark_slot: None,
        }
    }

    pub(crate) fn with_precreated_handles(mut self, handles: Option<HostTransferHandles>) -> Self {
        self.precreated_handles = handles;
        self
    }

    /// Stack-copied `CachedPrefix::seq` values of completed shadow-preparked
    /// images (`<= MAX_PREPARKED_RECORDS`), for zero-allocation GDSF eviction.
    pub(crate) fn preparked_seqs(&self) -> ([u64; MAX_PREPARKED_RECORDS], usize) {
        let mut seqs = [0u64; MAX_PREPARKED_RECORDS];
        let mut len = 0usize;
        for entry in self.preparked.iter().take(MAX_PREPARKED_RECORDS) {
            seqs[len] = entry.seq;
            len += 1;
        }
        (seqs, len)
    }

    /// Record one reuse hit on resident prefix `seq` for GDSF frequency scoring.
    pub(crate) fn record_prefix_hit(&mut self, seq: u64) {
        self.prefix_hits.record_hit(seq);
    }

    /// Drop retired `seq` counters after eviction.
    pub(crate) fn prune_prefix_hits(&mut self, removed: &[CachedPrefix]) {
        self.prefix_hits.prune_entries(removed);
    }

    /// Snapshot of DP-EP cross-rank shared host-tier observability counters.
    pub(crate) fn shared_stats(&self) -> SharedHostTierStats {
        SharedHostTierStats {
            synced_peers: self.shared_candidates.len(),
            rejected_peers: self.peer_rejected,
            peer_restored: self.peer_restored,
            peer_dedupe_skips: self.peer_dedupe_skips,
            aborted_inflight_claims: self
                .shared
                .as_ref()
                .map_or(0, |shared| shared.aborted_claims()),
        }
    }

    /// Attach a shared DP-EP cross-rank directory for this tier's unique
    /// `owner_id` and publish any already-parked local records carrying a
    /// canonical `BackingStoreKey`.
    fn attach_shared(&mut self, shared: Arc<SharedHostTier>) {
        if self.shared.is_some() {
            return;
        }
        self.shared_synced_gen = u64::MAX;
        for record in &self.records {
            if !record.peer_sourced {
                shared.publish(self.owner_id, record);
            }
        }
        self.shared = Some(shared);
    }

    /// Unregister `(backing_key, origin)` for `self.owner_id` from the shared
    /// DP-EP directory when this tier no longer holds any local or pending copy
    /// of that origin. Idempotent across replacement and eviction paths.
    fn unregister_shared_if_absent(&self, record: &HostRecord) {
        if record.peer_sourced {
            return;
        }
        let Some(shared) = self.shared.as_ref() else {
            return;
        };
        let still_owned =
            self.has_local_origin(record.origin) || self.has_pending_local_origin(record.origin);
        if !still_owned {
            shared.unregister(self.owner_id, record.backing_key, record.origin);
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

    /// The largest slice one synchronous boundary step may feed, from the
    /// pooled staging window. Zero means this boot has no transfer engine and
    /// cannot restore.
    fn upload_quantum(&self) -> usize {
        self.transfer.as_ref().map_or(0, |transfer| {
            upload_quantum_bytes(transfer.bounded_pinned_bytes())
        })
    }

    /// The largest slice one shadow-overlapped decode round may feed onto
    /// `write_stream`, matching one full H2D staging half up to
    /// [`MAX_SHADOW_UPLOAD_QUANTUM_BYTES`]. Zero means this boot has no
    /// transfer engine and cannot restore.
    fn shadow_upload_quantum(&self) -> usize {
        self.transfer.as_ref().map_or(0, |transfer| {
            shadow_upload_quantum_bytes(transfer.bounded_pinned_bytes())
        })
    }

    pub(super) fn release_staging(&mut self, stopping: bool) {
        // Every bounded slice is fenced before it returns, so no H2D copy can
        // still read the staging between scheduler calls. Pending tickets at
        // teardown therefore only own host/device bookkeeping: dropping their
        // leases and images is safe. The Serving's pool and page cache are
        // being dropped too, so a partially written lease is never granted to a
        // new owner.
        while let Some(ticket) = self.pop_pending_ticket_front() {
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
        self.shadow_inflight = None;
        self.shadow_prepark_inflight = None;
        self.shadow_round = None;
        self.uncredited_shadow_remaining = None;
        self.shadow_prepark_round = None;
        self.prepark_watch = None;
        self.active_prepark = None;
        self.active_prepark_bytes = 0;
        while let Some(entry) = self.preparked.pop_front() {
            self.index_delta_base_dec(entry.record.pages_kind);
        }
        self.preparked_bytes = 0;
        self.preparked_gen = self.preparked_gen.wrapping_add(1);
        self.preparked_slot_hints.clear();
        self.last_pruned_cached = None;
        self.spares.clear();
        self.spares_bytes = 0;
        self.shared_candidates.clear();
        self.peer_id_to_idx.clear();
        self.peer_endpoints.clear();
        self.shared_rejected_ids.clear();
        self.shared_validation_sig = None;
        self.shared_synced_gen = u64::MAX;
        if let Some(shared) = self.shared.as_ref() {
            shared.unregister_owner(self.owner_id);
        }
        self.precreated_handles = None;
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

    fn preparked_bytes_checked(&self) -> u64 {
        debug_assert_eq!(
            self.preparked_bytes,
            self.preparked
                .iter()
                .map(|entry| entry.record.bytes())
                .sum::<u64>()
        );
        self.preparked_bytes
    }

    #[inline]
    fn index_delta_base_inc(&mut self, pages_kind: RecordPages) {
        if let Some(base) = pages_kind.base_origin() {
            *self.delta_base_counts.entry(base).or_insert(0) += 1;
        }
    }

    #[inline]
    fn index_delta_base_dec(&mut self, pages_kind: RecordPages) {
        if let Some(base) = pages_kind.base_origin() {
            let remove = if let Some(count) = self.delta_base_counts.get_mut(&base) {
                *count = count.saturating_sub(1);
                *count == 0
            } else {
                false
            };
            if remove {
                self.delta_base_counts.remove(&base);
            }
        }
    }

    fn index_record_added(&mut self, record: &HostRecord) {
        if record.pages_kind != RecordPages::Full {
            self.delta_record_count += 1;
            self.index_delta_base_inc(record.pages_kind);
        }
        self.local_endpoints.insert(record.id, &record.meta);
    }

    fn index_record_removed(&mut self, record: &HostRecord) {
        if record.pages_kind != RecordPages::Full {
            self.delta_record_count = self.delta_record_count.saturating_sub(1);
            self.index_delta_base_dec(record.pages_kind);
        }
        self.local_endpoints.remove(record.id, &record.meta);
    }

    fn index_pending_added(&mut self, ticket: &PendingTicket) {
        let rec = pending_ticket_record(ticket);
        let entry = self
            .pending_origin_counts
            .entry(rec.origin)
            .or_insert((0, 0, 0));
        entry.0 += 1;
        if !rec.peer_sourced {
            entry.1 += 1;
        }
        if rec.pages_kind == RecordPages::Full {
            entry.2 += 1;
        } else {
            self.index_delta_base_inc(rec.pages_kind);
        }
    }

    fn index_pending_removed(&mut self, ticket: &PendingTicket) {
        let rec = pending_ticket_record(ticket);
        let remove = if let Some(entry) = self.pending_origin_counts.get_mut(&rec.origin) {
            entry.0 = entry.0.saturating_sub(1);
            if !rec.peer_sourced {
                entry.1 = entry.1.saturating_sub(1);
            }
            if rec.pages_kind == RecordPages::Full {
                entry.2 = entry.2.saturating_sub(1);
            }
            entry.0 == 0
        } else {
            false
        };
        if remove {
            self.pending_origin_counts.remove(&rec.origin);
        }
        if rec.pages_kind != RecordPages::Full {
            self.index_delta_base_dec(rec.pages_kind);
        }
    }

    fn push_pending_ticket(&mut self, ticket: PendingTicket) {
        self.index_pending_added(&ticket);
        self.pending.push_back(ticket);
    }

    fn insert_pending_ticket_at(&mut self, index: usize, ticket: PendingTicket) {
        self.index_pending_added(&ticket);
        self.pending.insert(index, ticket);
    }

    fn remove_pending_ticket_at(&mut self, index: usize) -> Option<PendingTicket> {
        let ticket = self.pending.remove(index)?;
        self.index_pending_removed(&ticket);
        Some(ticket)
    }

    fn pop_pending_ticket_front(&mut self) -> Option<PendingTicket> {
        let ticket = self.pending.pop_front()?;
        self.index_pending_removed(&ticket);
        Some(ticket)
    }

    fn rebuild_peer_index(&mut self) {
        self.peer_id_to_idx.clear();
        self.peer_endpoints.clear();
        self.peer_id_to_idx.reserve(self.shared_candidates.len());
        for (idx, peer) in self.shared_candidates.iter().enumerate() {
            self.peer_id_to_idx.insert(peer.id, idx);
            self.peer_endpoints.insert(peer.id, &peer.meta);
        }
    }

    /// Remove a peer candidate in O(1) via `swap_remove`. Incremental sync
    /// maintains `shared_candidates` in event order rather than MRU-descending
    /// order; equal-span tie-breaking among equally valid peers follows this
    /// order consistently between `select_best_host_candidate` and
    /// `host_candidates`.
    fn remove_shared_candidate_at(&mut self, idx: usize) {
        if idx < self.shared_candidates.len() {
            let removed = self.shared_candidates.swap_remove(idx);
            self.peer_id_to_idx.remove(&removed.id);
            self.peer_endpoints.remove(removed.id, &removed.meta);
            if idx < self.shared_candidates.len() {
                let moved_id = self.shared_candidates[idx].id;
                self.peer_id_to_idx.insert(moved_id, idx);
            }
        }
    }

    fn remove_peer_by_shared_id(&mut self, shared_id: u64) {
        let id = PEER_CANDIDATE_ID_BIT | shared_id;
        if let Some(idx) = self.peer_id_to_idx.get(&id).copied() {
            self.remove_shared_candidate_at(idx);
        }
        self.shared_rejected_ids.remove(&shared_id);
    }

    /// Append a peer candidate in O(1) (event order; see
    /// [`Self::remove_shared_candidate_at`]).
    fn insert_peer_candidate(&mut self, cand: PeerCandidate) {
        let idx = self.shared_candidates.len();
        self.peer_id_to_idx.insert(cand.id, idx);
        self.peer_endpoints.insert(cand.id, &cand.meta);
        self.shared_candidates.push(cand);
    }

    #[inline]
    fn record_slot_by_id(&self, id: u64) -> Option<u32> {
        self.records.slot_by_id(id)
    }

    #[inline]
    fn peer_index_by_id(&self, id: u64) -> Option<usize> {
        let idx = *self.peer_id_to_idx.get(&id)?;
        debug_assert!(self.shared_candidates.get(idx).is_some_and(|p| p.id == id));
        Some(idx)
    }

    #[inline]
    fn has_local_origin(&self, origin: [u8; 32]) -> bool {
        self.records.has_origin(origin)
    }

    fn push_record_front(&mut self, record: HostRecord) {
        if !record.peer_sourced {
            if let Some(shared) = self.shared.as_ref() {
                shared.publish(self.owner_id, &record);
            }
        }
        self.records_bytes = self.records_bytes.saturating_add(record.bytes());
        self.index_record_added(&record);
        self.records.push_front(record);
    }

    fn pop_record_back(&mut self) -> Option<HostRecord> {
        let record = self.records.pop_back()?;
        self.records_bytes = self.records_bytes.saturating_sub(record.bytes());
        self.index_record_removed(&record);
        Some(record)
    }

    /// Pop the oldest evictable record while preserving any `Full` base still
    /// referenced by parked/pre-parked/pending `Delta` records (and any
    /// `protected_base` anchored by an incoming park). Unreferenced records —
    /// including depth-1 `Delta`s — always evict oldest-first before a
    /// referenced shared-head `Full` base, preventing one pressure eviction
    /// from cascading orphans across all dependent deltas.
    fn pop_evictable_record(&mut self, protected_base: Option<[u8; 32]>) -> Option<HostRecord> {
        if let Some(slot) = self.records.find_from_back(|record| {
            let origin = record.origin;
            protected_base != Some(origin) && !self.has_delta_referencing(origin)
        }) {
            return self.remove_record_slot(slot);
        }
        if let Some(protected) = protected_base {
            if let Some(slot) = self
                .records
                .find_from_back(|record| record.origin != protected)
            {
                return self.remove_record_slot(slot);
            }
        }
        self.pop_record_back()
    }

    fn remove_record_slot(&mut self, slot: u32) -> Option<HostRecord> {
        let record = self.records.remove_slot(slot)?;
        self.records_bytes = self.records_bytes.saturating_sub(record.bytes());
        self.index_record_removed(&record);
        Some(record)
    }

    #[cfg(test)]
    fn remove_record_at(&mut self, index: usize) -> Option<HostRecord> {
        let slot = self.records.slot_at_nth(index)?;
        self.remove_record_slot(slot)
    }

    fn push_preparked(&mut self, entry: PreparkedEntry) {
        self.preparked_bytes = self.preparked_bytes.saturating_add(entry.record.bytes());
        self.index_delta_base_inc(entry.record.pages_kind);
        self.preparked.push_back(entry);
        self.preparked_gen = self.preparked_gen.wrapping_add(1);
        self.last_pruned_cached = None;
    }

    fn push_preparked_with_slot(&mut self, seq: u64, slot: i64, record: HostRecord) {
        self.preparked_slot_hints.insert(seq, slot);
        self.push_preparked(PreparkedEntry { seq, record });
    }

    fn take_preparked(&mut self, origin: [u8; 32]) -> Option<HostRecord> {
        let pos = self
            .preparked
            .iter()
            .position(|entry| entry.record.origin == origin)?;
        let entry = self.preparked.remove(pos)?;
        self.preparked_bytes = self.preparked_bytes.saturating_sub(entry.record.bytes());
        self.index_delta_base_dec(entry.record.pages_kind);
        self.preparked_slot_hints.remove(&entry.seq);
        self.preparked_gen = self.preparked_gen.wrapping_add(1);
        self.last_pruned_cached = None;
        Some(entry.record)
    }

    fn remove_preparked_at(&mut self, index: usize) -> Option<HostRecord> {
        let entry = self.preparked.remove(index)?;
        self.preparked_bytes = self.preparked_bytes.saturating_sub(entry.record.bytes());
        self.index_delta_base_dec(entry.record.pages_kind);
        self.preparked_slot_hints.remove(&entry.seq);
        self.preparked_gen = self.preparked_gen.wrapping_add(1);
        self.last_pruned_cached = None;
        Some(entry.record)
    }

    fn has_preparked_seq(&self, seq: u64) -> bool {
        self.preparked.iter().any(|entry| entry.seq == seq)
    }

    fn has_preparked_origin(&self, origin: [u8; 32]) -> bool {
        self.preparked
            .iter()
            .any(|entry| entry.record.origin == origin)
    }

    /// Free the lowest-priority (most distant victim, back of deque) pre-parked
    /// image and return its payload buffer, preferring entries not referenced
    /// as a delta base. Never increments `dropped`.
    fn free_one_preparked(&mut self, protected_base: Option<[u8; 32]>) -> Option<Vec<u8>> {
        let idx = (0..self.preparked.len())
            .rev()
            .find(|&idx| {
                let origin = self.preparked[idx].record.origin;
                protected_base != Some(origin) && !self.has_delta_referencing(origin)
            })
            .or_else(|| {
                protected_base.and_then(|protected| {
                    (0..self.preparked.len())
                        .rev()
                        .find(|&idx| self.preparked[idx].record.origin != protected)
                })
            })
            .or_else(|| self.preparked.len().checked_sub(1))?;
        let record = self.remove_preparked_at(idx)?;
        record.try_into_payload()
    }

    fn set_active_prepark(&mut self, active: ActivePrepark) {
        self.active_prepark_bytes = active.bytes();
        self.active_prepark = Some(active);
    }

    /// Abort any in-progress shadow pre-park, releasing `active_prepark_bytes`.
    /// When `recycle` is true, hands its payload allocation to `recycle_payload`
    /// and returns `None`; otherwise returns the payload directly to the caller.
    fn abort_active_prepark(&mut self, recycle: bool) -> Option<Vec<u8>> {
        let active = self.active_prepark.take()?;
        self.active_prepark_bytes = 0;
        let payload = active.cursor.into_payload();
        if recycle {
            if let Some(payload) = payload {
                self.recycle_payload(payload);
            }
            None
        } else {
            payload
        }
    }

    /// Drop any pre-parked image whose resident entry has already left `cached`
    /// without passing through `park_one_victim` (e.g., same-slot invalidation
    /// or poison), recycling its payload into `spares`.
    ///
    /// Skips in O(1) whenever `(cached.ring_id(), cached.structural_epoch(),
    /// preparked_gen, preparked.len())` is unchanged, and probes `resident_index`
    /// in O(1) via `preparked_slot_hints` before falling back to a seq scan.
    fn prune_orphaned_preparked_with_index(
        &mut self,
        cached: &crate::serve::cache::CachedRing,
        resident_index: &crate::serve::cache::ResidentChainIndex,
    ) {
        if self.preparked.is_empty() {
            self.last_pruned_cached = None;
            return;
        }
        let sig = (
            cached.ring_id(),
            cached.structural_epoch(),
            self.preparked_gen,
            self.preparked.len(),
        );
        if self.last_pruned_cached == Some(sig) {
            return;
        }
        let mut idx = 0usize;
        while idx < self.preparked.len() {
            let seq = self.preparked[idx].seq;
            let fast_alive = self
                .preparked_slot_hints
                .get(&seq)
                .copied()
                .and_then(|slot| resident_index.try_find_slot_deque_index(cached, slot))
                .flatten()
                .is_some_and(|ci| cached.get(ci).is_some_and(|entry| entry.seq == seq));
            if fast_alive {
                idx += 1;
            } else if let Some(found) = cached.iter().find(|entry| entry.seq == seq) {
                self.preparked_slot_hints.insert(seq, found.slot);
                idx += 1;
            } else if let Some(record) = self.remove_preparked_at(idx) {
                self.recycle_record(record);
            }
        }
        self.last_pruned_cached = Some((
            cached.ring_id(),
            cached.structural_epoch(),
            self.preparked_gen,
            self.preparked.len(),
        ));
    }

    #[cfg(test)]
    fn prune_orphaned_preparked(&mut self, cached: &crate::serve::cache::CachedRing) {
        if self.preparked.is_empty() {
            self.last_pruned_cached = None;
            return;
        }
        let sig = (
            cached.ring_id(),
            cached.structural_epoch(),
            self.preparked_gen,
            self.preparked.len(),
        );
        if self.last_pruned_cached == Some(sig) {
            return;
        }
        let mut idx = 0usize;
        while idx < self.preparked.len() {
            let seq = self.preparked[idx].seq;
            if cached.iter().any(|entry| entry.seq == seq) {
                idx += 1;
            } else if let Some(record) = self.remove_preparked_at(idx) {
                self.recycle_record(record);
            }
        }
        self.last_pruned_cached = Some((
            cached.ring_id(),
            cached.structural_epoch(),
            self.preparked_gen,
            self.preparked.len(),
        ));
    }

    fn charged_bytes(&self) -> u64 {
        let staging = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.bounded_pinned_bytes() as u64);
        let unleased_pinned = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.pinned_pool_unleased_bytes() as u64);
        self.record_bytes()
            .saturating_add(self.preparked_bytes_checked())
            .saturating_add(self.active_prepark_bytes)
            .saturating_add(self.spares_bytes)
            .saturating_add(staging)
            .saturating_add(unleased_pinned)
            .saturating_add(self.inflight_bytes)
    }

    /// Reclaim up to `target_bytes` of completely idle pinned slabs back to the
    /// OS when host-tier budget pressure requires shrinking `total_pinned_bytes()`.
    fn trim_idle_pinned(&self, target_bytes: u64) -> u64 {
        if target_bytes == 0 {
            return 0;
        }
        let target = usize::try_from(target_bytes).unwrap_or(usize::MAX);
        self.transfer
            .as_ref()
            .map_or(0, |transfer| transfer.trim_idle_pinned_slabs(target) as u64)
    }

    /// Non-mutating feasibility check mirroring [`Self::ensure_room_preserving`]'s
    /// fixed-floor check so `park_one_victim` does not register a doomed
    /// in-flight `SharedHostTier` claim for an image that can never fit `bound`.
    fn can_fit_park(&self, payload: u64, meta: u64) -> bool {
        let Some(bound) = self.bound else {
            return false;
        };
        let staging = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.bounded_pinned_bytes() as u64);
        let unleased_pinned = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.pinned_pool_unleased_bytes() as u64);
        let reclaimable_pinned = self.transfer.as_ref().map_or(0, |transfer| {
            transfer.pinned_pool_reclaimable_bytes() as u64
        });
        let fixed = self
            .inflight_bytes
            .saturating_add(staging)
            .saturating_add(unleased_pinned.saturating_sub(reclaimable_pinned));
        fixed.saturating_add(payload).saturating_add(meta) <= bound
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

    /// Drop a record that is no longer charged, unregistering it from the
    /// shared DP-EP directory first so single-owner `Arc::try_unwrap` can keep
    /// its payload as a warm spare when it fits.
    fn recycle_record(&mut self, record: HostRecord) {
        self.unregister_shared_if_absent(&record);
        if let Some(payload) = record.try_into_payload() {
            self.recycle_payload(payload);
        }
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
    /// serving, capped at [`WORLD_HOST_TIER_CAP_BYTES`] (256 GiB) across the
    /// world, and divided evenly among ranks.
    fn resolve_bound(&mut self, degree: usize) -> Option<u64> {
        if self.probed {
            return self.bound;
        }
        self.probed = true;
        self.bound = resolve_per_rank_tier_bound(usable_host_bytes(), degree);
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
        self.test_insert_with_kind(origin, meta, image, RecordPages::Full, None)
    }

    #[cfg(test)]
    fn test_insert_with_kind(
        &mut self,
        origin: [u8; 32],
        meta: CachedPrefix,
        image: HostImage,
        pages_kind: RecordPages,
        backing_key: Option<BackingStoreKey>,
    ) -> u64 {
        let mut record = HostRecord {
            id: 0,
            origin,
            meta,
            image: Arc::new(image),
            pages_kind,
            backing_key,
            peer_sourced: false,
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
        self.transfer = Some(HostTransfer::new_with_handles(
            cuda,
            planes,
            page_tokens,
            row_bytes,
            staging,
            self.precreated_handles,
        )?);
        self.precreated_handles = None;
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
    #[cfg(test)]
    fn ensure_room(&mut self, payload: u64, meta: u64) -> Option<Option<Vec<u8>>> {
        self.ensure_room_preserving(payload, meta, None)
    }

    fn ensure_room_preserving(
        &mut self,
        payload: u64,
        meta: u64,
        protected_base: Option<[u8; 32]>,
    ) -> Option<Option<Vec<u8>>> {
        let bound = self.bound?;
        let staging = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.bounded_pinned_bytes() as u64);
        let unleased_pinned = self
            .transfer
            .as_ref()
            .map_or(0, |transfer| transfer.pinned_pool_unleased_bytes() as u64);
        let reclaimable_pinned = self.transfer.as_ref().map_or(0, |transfer| {
            transfer.pinned_pool_reclaimable_bytes() as u64
        });
        let fixed = self
            .inflight_bytes
            .saturating_add(staging)
            .saturating_add(unleased_pinned.saturating_sub(reclaimable_pinned));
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
            let deficit = self
                .charged_bytes()
                .saturating_add(charge(&buffer))
                .saturating_sub(bound);
            if self.trim_idle_pinned(deficit) > 0 {
                continue;
            }
            if let Some(freed) = self.free_one_preparked(protected_base) {
                let reuse = buffer.is_none()
                    && need.is_some_and(|need| spare_fits(freed.capacity(), need))
                    && fixed
                        .saturating_add(freed.capacity() as u64)
                        .saturating_add(meta)
                        <= bound;
                if reuse {
                    buffer = Some(freed);
                }
                continue;
            }
            if self.active_prepark.is_some() {
                if let Some(freed) = self.abort_active_prepark(false) {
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
                continue;
            }
            // Oldest unreferenced record first (evicting cold deltas before any
            // referenced `Full` shared-head base).
            let dropped = self.pop_evictable_record(protected_base)?;
            self.dropped += 1;
            self.unregister_shared_if_absent(&dropped);
            if let Some(freed) = dropped.try_into_payload() {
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
        }
        Some(buffer)
    }

    /// Make room for a speculative shadow pre-park without ever evicting a real
    /// parked record or an earlier pre-parked image. Enforces both the
    /// [`MAX_PREPARKED_RECORDS`] count ceiling and the `bound / 4` byte cap on
    /// `preparked_bytes + active_prepark_bytes`, freeing only `spares` if
    /// needed to stay within `bound`.
    fn ensure_prepark_room(&mut self, payload: u64, meta: u64) -> Option<Option<Vec<u8>>> {
        if self.preparked.len() >= MAX_PREPARKED_RECORDS || self.active_prepark.is_some() {
            return None;
        }
        let bound = self.bound?;
        let prepark_cap = bound / 4;
        let prepark_used = self
            .preparked_bytes
            .saturating_add(self.active_prepark_bytes);
        let exact_charge = payload.saturating_add(meta);
        if prepark_used.saturating_add(exact_charge) > prepark_cap {
            return None;
        }
        let reclaimable_pinned = self.transfer.as_ref().map_or(0, |transfer| {
            transfer.pinned_pool_reclaimable_bytes() as u64
        });
        let non_spare = self
            .charged_bytes()
            .saturating_sub(self.spares_bytes)
            .saturating_sub(reclaimable_pinned);
        if non_spare.saturating_add(exact_charge) > bound {
            return None;
        }
        let need = usize::try_from(payload).ok();
        let mut buffer = need.and_then(|need| {
            let idx = self
                .spares
                .iter()
                .enumerate()
                .filter(|(_, spare)| {
                    let cap = spare.capacity() as u64;
                    let total = cap.saturating_add(meta);
                    spare_fits(spare.capacity(), need)
                        && prepark_used.saturating_add(total) <= prepark_cap
                        && non_spare.saturating_add(total) <= bound
                })
                .min_by_key(|(_, spare)| spare.capacity())
                .map(|(idx, _)| idx)?;
            let spare = self.spares.swap_remove(idx);
            self.spares_bytes = self.spares_bytes.saturating_sub(spare.capacity() as u64);
            Some(spare)
        });
        let charge = buffer
            .as_ref()
            .map_or(payload, |b| b.capacity() as u64)
            .saturating_add(meta);
        while self.charged_bytes().saturating_add(charge) > bound {
            if self.free_spare() {
                continue;
            }
            let deficit = self
                .charged_bytes()
                .saturating_add(charge)
                .saturating_sub(bound);
            if self.trim_idle_pinned(deficit) > 0 {
                continue;
            }
            if let Some(buf) = buffer.take() {
                self.recycle_payload(buf);
            }
            return None;
        }
        Some(buffer)
    }

    /// Insert a finished image, replacing the same origin and pruning any older
    /// non-forked strict linear ancestors it supersedes (recycling their
    /// payloads into `spares`). Spares, speculative pre-parks, and then the
    /// oldest records are freed until the charged bytes fit the bound.
    ///
    /// Returns `true` when the record is committed to `records` (and published
    /// to any attached [`SharedHostTier`]), or `false` when declined because no
    /// byte bound is configured or room cannot be made.
    fn insert_record(&mut self, mut record: HostRecord) -> bool {
        let Some(bound) = self.bound else {
            return false;
        };
        let replaced = self
            .records
            .mru_slot_by_origin(record.origin)
            .and_then(|slot| self.remove_record_slot(slot));
        if replaced.is_some() {
            self.dropped += 1;
        }
        // Drop any stale speculative pre-park for this exact origin or any
        // non-forked linear ancestor it supersedes (unless referenced as a
        // delta base); never count them in `dropped` because they were never
        // real parked records.
        let mut prepark_recycled: Vec<HostRecord> = Vec::new();
        {
            let mut idx = 0usize;
            while idx < self.preparked.len() {
                let candidate_origin = self.preparked[idx].record.origin;
                let duplicate = candidate_origin == record.origin;
                let supersede = !record.meta.is_reply()
                    && record.meta.key.span() > 0
                    && !self.preparked[idx].record.meta.is_shared_or_forked()
                    && record.base_origin() != Some(candidate_origin)
                    && !self.has_delta_referencing(candidate_origin)
                    && is_strict_lineage_descendant(&record.meta, &self.preparked[idx].record.meta);
                if duplicate || supersede {
                    if let Some(old) = self.remove_preparked_at(idx) {
                        prepark_recycled.push(old);
                    }
                } else {
                    idx += 1;
                }
            }
        }
        // A newer exact checkpoint on a private linear conversation supersedes
        // its older parked ancestors: drop them first so their host RAM and
        // warm payload buffers return immediately instead of crowding out
        // other active conversations. Shared heads, fork points
        // (`shared_or_forked`), and any record referenced by a parked `Delta`
        // are never pruned.
        let mut pruned: Vec<HostRecord> = Vec::new();
        if !record.meta.is_reply() && record.meta.key.span() > 0 {
            if let Some(desc_chain) = record
                .meta
                .chain
                .as_ref()
                .filter(|c| !c.hashes().is_empty())
            {
                let mut inline_cands: [(bool, u64, u32); 16] = [(false, 0, 0); 16];
                let mut inline_len = 0usize;
                let mut overflow_cands: Vec<(bool, u64, u32)> = Vec::new();
                self.local_endpoints
                    .for_each_prefix_ancestor(desc_chain.hashes(), |cand_id| {
                        let Some((slot, cand, order_epoch)) = self.records.get_by_id(cand_id)
                        else {
                            return;
                        };
                        let item = (cand.base_origin().is_some(), order_epoch, slot);
                        if inline_len < inline_cands.len() {
                            inline_cands[inline_len] = item;
                            inline_len += 1;
                        } else {
                            overflow_cands.push(item);
                        }
                    });
                // Visit superseded deltas before full bases (and newest MRU
                // first within each tier) so a superseded delta referencing an
                // indexed ancestor is removed before that ancestor checks
                // `has_delta_referencing`.
                let ordered_slots: Vec<u32>;
                let mut inline_slots = [0u32; 16];
                let slot_slice: &[u32] = if overflow_cands.is_empty() {
                    if inline_len > 1 {
                        inline_cands[..inline_len]
                            .sort_unstable_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
                    }
                    for (dst, &(_, _, slot)) in inline_slots[..inline_len]
                        .iter_mut()
                        .zip(&inline_cands[..inline_len])
                    {
                        *dst = slot;
                    }
                    &inline_slots[..inline_len]
                } else {
                    overflow_cands.extend_from_slice(&inline_cands[..inline_len]);
                    overflow_cands.sort_unstable_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
                    ordered_slots = overflow_cands
                        .into_iter()
                        .map(|(_, _, slot)| slot)
                        .collect();
                    &ordered_slots
                };
                for &slot in slot_slice {
                    let Some(cand) = self.records.get_slot(slot) else {
                        continue;
                    };
                    let candidate_origin = cand.origin;
                    let supersede = !cand.meta.is_shared_or_forked()
                        && record.base_origin() != Some(candidate_origin)
                        && !self.has_delta_referencing(candidate_origin)
                        && is_strict_lineage_descendant(&record.meta, &cand.meta);
                    if supersede {
                        if let Some(old) = self.remove_record_slot(slot) {
                            self.dropped += 1;
                            pruned.push(old);
                        }
                    }
                }
            } else {
                let mut all_slots = Vec::new();
                self.records.collect_slots(&mut all_slots);
                for slot in all_slots {
                    let Some(cand) = self.records.get_slot(slot) else {
                        continue;
                    };
                    let candidate_origin = cand.origin;
                    let supersede = !cand.meta.is_shared_or_forked()
                        && record.base_origin() != Some(candidate_origin)
                        && !self.has_delta_referencing(candidate_origin)
                        && is_strict_lineage_descendant(&record.meta, &cand.meta);
                    if supersede {
                        if let Some(old) = self.remove_record_slot(slot) {
                            self.dropped += 1;
                            pruned.push(old);
                        }
                    }
                }
            }
        }
        let protected_base = record.base_origin();
        while self.charged_bytes().saturating_add(record.bytes()) > bound {
            if self.free_spare() {
                continue;
            }
            let deficit = self
                .charged_bytes()
                .saturating_add(record.bytes())
                .saturating_sub(bound);
            if self.trim_idle_pinned(deficit) > 0 {
                continue;
            }
            if self.free_one_preparked(protected_base).is_some() {
                continue;
            }
            if self.active_prepark.is_some() {
                let _ = self.abort_active_prepark(false);
                continue;
            }
            let Some(oldest) = self.pop_evictable_record(protected_base) else {
                self.dropped += 1;
                for record in replaced
                    .into_iter()
                    .chain(pruned)
                    .chain(prepark_recycled)
                    .chain(std::iter::once(record))
                {
                    self.recycle_record(record);
                }
                return false;
            };
            self.dropped += 1;
            self.unregister_shared_if_absent(&oldest);
            // Freeing it is the room this insert needs; a spare would not be.
            drop(oldest);
        }
        self.next_id = self.next_id.saturating_add(1);
        record.id = self.next_id;
        self.parked += 1;
        self.push_record_front(record);
        for old in replaced.into_iter().chain(pruned).chain(prepark_recycled) {
            self.recycle_record(old);
        }
        true
    }

    /// If `origin` is already parked in `records`, promote it to MRU and
    /// return `true` so an unchanged re-eviction skips the D2H gather.
    fn touch_origin(&mut self, origin: [u8; 32]) -> bool {
        let Some(slot) = self.records.mru_slot_by_origin(origin) else {
            return false;
        };
        if self.records.move_to_front(slot) {
            if let Some(record) = self.records.get_slot(slot) {
                if !record.peer_sourced {
                    if let Some(shared) = self.shared.as_ref() {
                        shared.publish(self.owner_id, record);
                    }
                }
            }
        }
        true
    }

    /// Whether `self.pending` currently holds any in-flight restore for `origin`.
    #[inline]
    fn has_pending_origin(&self, origin: [u8; 32]) -> bool {
        self.pending_origin_counts
            .get(&origin)
            .is_some_and(|&(total, _, _)| total > 0)
    }

    /// Whether `self.pending` currently holds a locally owned (non-peer-cloned)
    /// in-flight restore for `origin`.
    #[inline]
    fn has_pending_local_origin(&self, origin: [u8; 32]) -> bool {
        self.pending_origin_counts
            .get(&origin)
            .is_some_and(|&(_, local, _)| local > 0)
    }

    /// Whether `self.pending` currently holds a standalone (`Full`) restore for
    /// `origin`.
    #[inline]
    fn has_pending_full_origin(&self, origin: [u8; 32]) -> bool {
        self.pending_origin_counts
            .get(&origin)
            .is_some_and(|&(_, _, full)| full > 0)
    }

    /// Whether a committed standalone (`Full`) record with `origin` exists in
    /// `records` or `pending` (excluding transient shadow pre-parks). Used when
    /// selecting a new `Delta` base or promoting a pre-parked delta so a new
    /// delta never anchors on an uncommitted shadow pre-park.
    #[inline]
    fn has_committed_full_origin(&self, origin: [u8; 32]) -> bool {
        self.has_parked_full_origin(origin) || self.has_pending_full_origin(origin)
    }

    /// Whether a standalone (`Full`) record with `origin` is already parked,
    /// shadow pre-parked, actively pre-parking, or in-flight for restore in
    /// this host tier (covering the same containers as
    /// [`Self::has_delta_referencing`] for retention pruning).
    fn has_full_origin(&self, origin: [u8; 32]) -> bool {
        self.has_committed_full_origin(origin)
            || self.preparked.iter().any(|pre| {
                pre.record.origin == origin && pre.record.pages_kind == RecordPages::Full
            })
            || self.active_prepark.as_ref().is_some_and(|active| {
                active.origin == origin && active.pages_kind == RecordPages::Full
            })
    }

    /// Whether `self.records` itself already holds a standalone (`Full`) copy
    /// of `origin` (so `touch_origin` promotes a committed `Full` base without
    /// discarding a shadow-preparked `Full` upgrade).
    #[inline]
    fn has_parked_full_origin(&self, origin: [u8; 32]) -> bool {
        self.records.has_full_origin(origin)
    }

    /// Whether any parked, pre-parked, active-prepark, or pending `Delta`
    /// record depends on `origin` as its base prefix.
    #[inline]
    fn has_delta_referencing(&self, origin: [u8; 32]) -> bool {
        self.delta_base_counts.contains_key(&origin)
            || self
                .active_prepark
                .as_ref()
                .is_some_and(|active| active.pages_kind.base_origin() == Some(origin))
    }

    /// Reclaim any `Delta` record whose base ancestor is neither resident in
    /// `cached` nor backed as a `Full` record in `records` / `pending`,
    /// recycling its payload buffer into `spares`.
    fn prune_orphaned_deltas(&mut self, cached: &VecDeque<CachedPrefix>) {
        if self.delta_record_count == 0 {
            return;
        }
        // Build an O(|cached|) endpoint-hash index of attachable resident bases
        // keyed by `(span, stored_pages, anc_blocks, last_block_hash)` so each
        // delta checks only exact endpoint-matching bases instead of rescanning
        // every resident prefix.
        let fold_hash = |h: [u8; 16]| -> u64 {
            let lo = u64::from_le_bytes([h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]]);
            let hi = u64::from_le_bytes([h[8], h[9], h[10], h[11], h[12], h[13], h[14], h[15]]);
            lo ^ hi.rotate_left(29)
        };
        let mut by_endpoint: FastU64Map<Vec<usize>> = FastU64Map::default();
        let mut chainless: Vec<usize> = Vec::new();
        let mut any_resident = false;
        for (ci, entry) in cached.iter().enumerate() {
            if !entry.in_chain()
                || entry.poisoned
                || entry.lease.is_none()
                || !entry.snapshot_pages.is_empty()
                || entry.row_reuse_inflight
                || (entry.in_use && !entry.may_share_reader())
                || entry.stored_pages == 0
                || entry.pages.len() != entry.stored_pages
            {
                continue;
            }
            any_resident = true;
            let expected_blocks = entry.key.span() / (entry.key.prefix.page_tokens as usize).max(1);
            if let Some(anc_chain) = entry.chain.as_ref() {
                let hashes = anc_chain.hashes();
                if expected_blocks > 0 && hashes.len() == expected_blocks {
                    if let Some(&last_hash) = hashes.last() {
                        let k = (entry.key.span() as u64)
                            ^ ((entry.stored_pages as u64).rotate_left(32))
                            ^ fold_hash(last_hash)
                            ^ ((expected_blocks as u64).rotate_left(17));
                        by_endpoint.entry(k).or_default().push(ci);
                        continue;
                    }
                }
            }
            chainless.push(ci);
        }
        let matches_resident_idx =
            |ci: usize, meta: &CachedPrefix, base_span: usize, base_pages: usize| -> bool {
                let entry = &cached[ci];
                if entry.key.span() != base_span
                    || entry.stored_pages != base_pages
                    || entry.pages.len() != base_pages
                    || (meta.arm != StateArm::Dense && entry.arm != StateArm::Speculative)
                {
                    return false;
                }
                // Apply the shared chain-hash compatibility check so both
                // non-standard chain lengths (bucketed in `chainless`) and
                // 64-bit endpoint fold collisions are verified against full
                // block hashes identically to `find_compatible_resident_base_slot`.
                if !chain_prefix_compatible(
                    entry.chain.as_deref(),
                    meta.chain.as_deref().map(|c| c.hashes()),
                ) {
                    return false;
                }
                entry.key.same_domain(&meta.key)
                    && meta.key.prefix.tokens.starts_with(&entry.key.prefix.tokens)
            };
        let mut slots = Vec::new();
        self.records.collect_slots(&mut slots);
        for slot in slots {
            let Some(record) = self.records.get_slot(slot) else {
                continue;
            };
            let orphaned = match record.pages_kind {
                RecordPages::Full => false,
                RecordPages::Delta {
                    base_origin,
                    base_span,
                    base_pages,
                } => {
                    if self.has_full_origin(base_origin) {
                        false
                    } else if !any_resident
                        || base_span == 0
                        || base_pages == 0
                        || base_span >= record.meta.key.span()
                    {
                        true
                    } else {
                        let meta = &record.meta;
                        let pt = (meta.key.prefix.page_tokens as usize).max(1);
                        let anc_blocks = base_span / pt;
                        if let Some(desc_hash) = meta
                            .chain
                            .as_ref()
                            .filter(|_| anc_blocks > 0)
                            .and_then(|c| c.hashes().get(anc_blocks - 1).copied())
                        {
                            let k = (base_span as u64)
                                ^ ((base_pages as u64).rotate_left(32))
                                ^ fold_hash(desc_hash)
                                ^ ((anc_blocks as u64).rotate_left(17));
                            let hit = by_endpoint.get(&k).is_some_and(|bucket| {
                                bucket.iter().any(|&ci| {
                                    matches_resident_idx(ci, meta, base_span, base_pages)
                                })
                            }) || chainless
                                .iter()
                                .any(|&ci| matches_resident_idx(ci, meta, base_span, base_pages));
                            !hit
                        } else {
                            !has_compatible_resident_base(cached, meta, base_span, base_pages)
                        }
                    }
                }
            };
            if orphaned {
                if let Some(dropped) = self.remove_record_slot(slot) {
                    self.dropped += 1;
                    self.recycle_record(dropped);
                }
            }
        }
    }

    /// Whether a non-reply strictly longer descendant on `entry`'s exact
    /// lineage is already parked (or in-flight for restore) in this host tier.
    fn has_parked_descendant(&self, entry: &CachedPrefix) -> bool {
        if entry.key.span() == 0 {
            return false;
        }
        let in_records =
            if let Some(anc_chain) = entry.chain.as_ref().filter(|c| !c.hashes().is_empty()) {
                self.local_endpoints
                    .any_strict_descendant(anc_chain.hashes(), entry.arm, |id| {
                        self.records
                            .slot_by_id(id)
                            .and_then(|slot| self.records.get_slot(slot))
                            .is_some_and(|record| is_strict_lineage_descendant(&record.meta, entry))
                    })
            } else {
                self.records
                    .iter()
                    .any(|record| is_strict_lineage_descendant(&record.meta, entry))
            };
        in_records
            || self.pending.iter().any(|ticket| {
                let meta = match ticket {
                    PendingTicket::Queued(queued) => &queued.record.meta,
                    PendingTicket::Active(active) => &active.record.meta,
                };
                is_strict_lineage_descendant(meta, entry)
            })
    }

    /// Like [`Self::has_parked_descendant`], also checking already-completed
    /// shadow pre-parks so speculative pre-parking skips unshared ancestors
    /// whose strictly longer descendant is already pre-parked.
    fn has_parked_or_preparked_descendant(&self, entry: &CachedPrefix) -> bool {
        self.has_parked_descendant(entry)
            || self
                .preparked
                .iter()
                .any(|pre| is_strict_lineage_descendant(&pre.record.meta, entry))
    }

    fn take_for_restore_slot(&mut self, slot: u32) -> Option<HostRecord> {
        let record = self.remove_record_slot(slot)?;
        self.inflight_bytes = self.inflight_bytes.saturating_add(record.bytes());
        Some(record)
    }

    #[cfg(test)]
    fn take_for_restore(&mut self, index: usize) -> Option<HostRecord> {
        let slot = self.records.slot_at_nth(index)?;
        self.take_for_restore_slot(slot)
    }

    /// Put a candidate back after a failed restore. Nested pressure while the
    /// restore was pending may have added newer records in front of it, so its
    /// age is restored by the monotonic record id, never by the index it held
    /// before those inserts. Transient cross-rank peer clones drop cleanly
    /// without inserting into local `records` (the owning rank still retains
    /// the authoritative copy in `SharedHostTier`).
    fn rollback_restore(&mut self, record: HostRecord) {
        self.inflight_bytes = self.inflight_bytes.saturating_sub(record.bytes());
        if record.peer_sourced {
            return;
        }
        self.records_bytes = self.records_bytes.saturating_add(record.bytes());
        self.index_record_added(&record);
        self.records.insert_by_id_desc(record);
    }

    /// Complete a restore: for peer-sourced DP-EP restores, skip duplicating
    /// the image into local `records` whenever the peer rank still backs it in
    /// `SharedHostTier` (avoiding `W×` host-DRAM duplication); otherwise retain
    /// the clean host copy at MRU whenever it fits within the tier bound
    /// without evicting another parked record, or recycle its payload into
    /// `spares`. Returns `true` when the restored record was retained/adopted
    /// into local `records`.
    fn commit_restore(&mut self, mut record: HostRecord) -> bool {
        self.inflight_bytes = self.inflight_bytes.saturating_sub(record.bytes());
        self.restored += 1;
        if record.peer_sourced {
            self.peer_restored = self.peer_restored.saturating_add(1);
            let still_backed_by_peer = self.shared.as_ref().is_some_and(|shared| {
                record.backing_key.is_some_and(|bk| {
                    shared.contains_peer(
                        self.owner_id,
                        bk,
                        record.origin,
                        record.pages_kind == RecordPages::Full,
                    )
                })
            });
            if still_backed_by_peer {
                drop(record);
                return false;
            }
            // The original parking rank evicted the image while we uploaded it:
            // adopt ownership locally if it fits without evicting other records.
            record.peer_sourced = false;
        }
        let Some(bound) = self.bound else {
            self.recycle_record(record);
            return false;
        };
        if let Some(dup) = self.take_preparked(record.origin) {
            self.recycle_record(dup);
        }
        if self.has_local_origin(record.origin) {
            self.recycle_record(record);
            return false;
        }
        let need = record.bytes();
        let reclaimable_pinned = self.transfer.as_ref().map_or(0, |transfer| {
            transfer.pinned_pool_reclaimable_bytes() as u64
        });
        let reclaimable = self
            .spares_bytes
            .saturating_add(reclaimable_pinned)
            .saturating_add(self.preparked_bytes)
            .saturating_add(self.active_prepark_bytes);
        if self
            .charged_bytes()
            .saturating_sub(reclaimable)
            .saturating_add(need)
            > bound
        {
            self.recycle_record(record);
            return false;
        }
        let protected_base = record.base_origin();
        while self.charged_bytes().saturating_add(need) > bound {
            if self.free_spare() {
                continue;
            }
            let deficit = self
                .charged_bytes()
                .saturating_add(need)
                .saturating_sub(bound);
            if self.trim_idle_pinned(deficit) > 0 {
                continue;
            }
            if self.free_one_preparked(protected_base).is_some() {
                continue;
            }
            if self.active_prepark.is_some() {
                let _ = self.abort_active_prepark(false);
                continue;
            }
            self.recycle_record(record);
            return false;
        }
        self.next_id = self.next_id.saturating_add(1);
        record.id = self.next_id;
        self.push_record_front(record);
        true
    }

    /// The records admission may consider, newest first. Both state arms are
    /// offered: the row is byte-opaque and the full admission's key/arm policy
    /// decides whether this checkpoint may serve the request.
    #[cfg(test)]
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

/// Whether `cached` currently holds an unpoisoned, pooled, chain-attachable
/// resident ancestor covering exact prefix `(base_span, base_pages)` for
/// `meta`. Used by both `host_candidates` visibility filtering and orphan
/// delta pruning.
fn has_compatible_resident_base(
    cached: &VecDeque<CachedPrefix>,
    meta: &CachedPrefix,
    base_span: usize,
    base_pages: usize,
) -> bool {
    find_compatible_resident_base_slot(cached, meta, base_span, base_pages).is_some()
}

/// Find the best unpoisoned, pooled, pin-safe resident ancestor in `cached`
/// covering exact prefix `(base_span, base_pages)` for `meta`.
/// Returns `true` when an ancestor's block chain is compatible with a
/// descendant's chain hashes (same chain-end hash at the ancestor's final
/// block position, or either side lacks a chain). Shared across delta base
/// selection, resident delta ancestor lookup, and orphan pruning so the three
/// call sites cannot diverge.
#[inline]
fn chain_prefix_compatible(
    entry_chain: Option<&crate::session_cache::BlockChain>,
    desc_hashes: Option<&[crate::session_cache::BlockDigest]>,
) -> bool {
    if let (Some(anc_chain), Some(desc_hashes)) = (entry_chain, desc_hashes) {
        let anc_hashes = anc_chain.hashes();
        if !anc_hashes.is_empty() && desc_hashes.get(anc_hashes.len() - 1) != anc_hashes.last() {
            return false;
        }
    }
    true
}

fn find_compatible_resident_base_slot(
    cached: &VecDeque<CachedPrefix>,
    meta: &CachedPrefix,
    base_span: usize,
    base_pages: usize,
) -> Option<i64> {
    if base_span == 0 || base_pages == 0 || base_span >= meta.key.span() {
        return None;
    }
    let meta_blocks = meta.chain.as_ref().map(|chain| chain.hashes());
    let mut best: Option<(u64, u64, i64)> = None;
    for entry in cached {
        if !entry.in_chain()
            || entry.poisoned
            || entry.lease.is_none()
            || !entry.snapshot_pages.is_empty()
            || entry.row_reuse_inflight
            || (entry.in_use && !entry.may_share_reader())
            || entry.key.span() != base_span
            || entry.stored_pages != base_pages
            || entry.pages.len() != base_pages
            || (meta.arm != StateArm::Dense && entry.arm != StateArm::Speculative)
        {
            continue;
        }
        let rank = (entry.last_used, entry.seq);
        if best.is_some_and(|(b_used, b_seq, _)| rank <= (b_used, b_seq)) {
            continue;
        }
        if !chain_prefix_compatible(entry.chain.as_deref(), meta_blocks) {
            continue;
        }
        if entry.key.same_domain(&meta.key)
            && meta.key.prefix.tokens.starts_with(&entry.key.prefix.tokens)
        {
            best = Some((entry.last_used, entry.seq, entry.slot));
        }
    }
    best.map(|(_, _, slot)| slot)
}

impl Serving {
    fn record_restorable_now_parts(&self, meta: &CachedPrefix, pages_kind: RecordPages) -> bool {
        match pages_kind {
            RecordPages::Full => true,
            RecordPages::Delta {
                base_span,
                base_pages,
                ..
            } => self.has_compatible_resident_base_fast(meta, base_span, base_pages),
        }
    }

    /// Whether `record` can be restored immediately onto the current GPU cache.
    /// `Full` records are always restorable; `Delta` records require a
    /// compatible resident base ancestor on GPU (when the base itself is parked
    /// in host RAM, admission restores the base first and immediately unlocks
    /// all dependent deltas).
    fn record_restorable_now(&self, record: &HostRecord) -> bool {
        self.record_restorable_now_parts(&record.meta, record.pages_kind)
    }

    /// Lazily attach the process-wide DP-EP [`SharedHostTier`] for this rank's
    /// world (no-op on TP4, single-GPU, or external-rank boots) and refresh the
    /// local peer candidate cache whenever the shared directory generation has
    /// advanced. Steady-state cost with no peer park/eviction is one atomic load.
    pub(crate) fn sync_shared_host_tier(&mut self) {
        let plan = self.s.session.as_ref().map(|session| &session.plan);
        #[cfg(test)]
        let plan = self.plan_override.as_ref().or(plan);
        let Some(row_bytes) = plan.and_then(state_row_stride) else {
            return;
        };
        self.sync_shared_host_tier_with_row_bytes(row_bytes);
    }

    fn sync_shared_host_tier_with_row_bytes(&mut self, row_bytes: usize) {
        if !self.host_tier.vote_scope {
            return;
        }
        if self.host_tier.shared.is_none() {
            if let Some(shared) = self
                .rank_world()
                .and_then(|world| shared_tier_for_world(&world))
            {
                self.host_tier.attach_shared(shared);
            }
        }
        let Some(shared) = self.host_tier.shared.clone() else {
            return;
        };
        let gen = shared.generation();
        if gen == self.host_tier.shared_synced_gen {
            return;
        }
        let Some(boot) = self.prefix_boot.as_ref() else {
            return;
        };
        if boot.unknown_reason().is_some() {
            return;
        }
        let page_tokens = self.page_tokens.max(1);
        let validation_sig =
            boot_validation_fingerprint(boot, page_tokens, row_bytes, &self.kv_planes);
        let same_validation = self.host_tier.shared_validation_sig == Some(validation_sig);
        if !same_validation {
            self.host_tier.shared_rejected_ids.clear();
        }
        let prev_synced = self.host_tier.shared_candidates.len();
        let since_gen = if same_validation {
            self.host_tier.shared_synced_gen
        } else {
            0
        };
        let delta = shared.snapshot_peers_since(self.host_tier.owner_id, since_gen);
        let entry_valid = |entry: &SharedHostEntry| -> bool {
            if boot
                .domain_key_for_namespace(entry.render, entry.namespace.as_ref())
                .is_none()
            {
                return false;
            }
            let expected_key = BackingStoreKey::for_checkpoint(
                boot.world_domain_digest(entry.render),
                entry.arm,
                self.page_tokens,
                self.kv_planes.iter().map(|plane| plane.page_bytes),
                row_bytes,
                entry.namespace.as_ref().map(|ns| ns.as_str()),
            );
            let total_pages = entry.tokens.len() / page_tokens;
            let widths_match = entry.image.plane_widths().len() == self.kv_planes.len()
                && entry
                    .image
                    .plane_widths()
                    .iter()
                    .zip(&self.kv_planes)
                    .all(|(width, plane)| *width == plane.page_bytes);
            entry.backing_key.matches(&expected_key)
                && entry.image.page_tokens() as usize == page_tokens
                && entry.image.row_bytes() == row_bytes
                && widths_match
                && Some(entry.image.pages()) == entry.pages_kind.expected_image_pages(total_pages)
                && entry.page_count >= total_pages
        };
        let mut newly_rejected_this_sync = 0u64;
        let synced_gen = match delta {
            PeerSyncDelta::Incremental { generation, ops } => {
                for op in ops {
                    match op {
                        PeerDeltaOp::Remove(shared_id) => {
                            self.host_tier.remove_peer_by_shared_id(shared_id);
                        }
                        PeerDeltaOp::Upsert(entry) => {
                            let peer_id = PEER_CANDIDATE_ID_BIT | entry.shared_id;
                            if self.host_tier.peer_id_to_idx.contains_key(&peer_id)
                                || self
                                    .host_tier
                                    .shared_rejected_ids
                                    .contains(&entry.shared_id)
                            {
                                continue;
                            }
                            if !entry_valid(&entry) {
                                if self.host_tier.shared_rejected_ids.insert(entry.shared_id) {
                                    newly_rejected_this_sync =
                                        newly_rejected_this_sync.saturating_add(1);
                                }
                                continue;
                            }
                            let meta = entry.rebind_meta(boot, page_tokens);
                            self.host_tier.insert_peer_candidate(PeerCandidate {
                                id: peer_id,
                                shared_id: entry.shared_id,
                                meta,
                                entry,
                            });
                        }
                    }
                }
                generation
            }
            PeerSyncDelta::Full {
                generation,
                entries,
            } => {
                let mut prev: FastU64Map<PeerCandidate> = FastU64Map::default();
                prev.reserve(prev_synced);
                for cand in self.host_tier.shared_candidates.drain(..) {
                    prev.insert(cand.shared_id, cand);
                }
                let mut rebuilt = Vec::with_capacity(entries.len());
                let mut next_rejected = FastU64Set::default();
                for entry in entries {
                    if same_validation {
                        if let Some(existing) = prev.remove(&entry.shared_id) {
                            rebuilt.push(existing);
                            continue;
                        }
                        if self
                            .host_tier
                            .shared_rejected_ids
                            .contains(&entry.shared_id)
                        {
                            next_rejected.insert(entry.shared_id);
                            continue;
                        }
                    }
                    if !entry_valid(&entry) {
                        if next_rejected.insert(entry.shared_id)
                            && !self
                                .host_tier
                                .shared_rejected_ids
                                .contains(&entry.shared_id)
                        {
                            newly_rejected_this_sync = newly_rejected_this_sync.saturating_add(1);
                        }
                        continue;
                    }
                    if let Some(existing) = prev.remove(&entry.shared_id) {
                        if boot
                            .domain_key_for_namespace(entry.render, entry.namespace.as_ref())
                            .is_some_and(|expected_domain| {
                                expected_domain.same_domain(&existing.meta.key)
                            })
                        {
                            rebuilt.push(existing);
                            continue;
                        }
                    }
                    let meta = entry.rebind_meta(boot, page_tokens);
                    rebuilt.push(PeerCandidate {
                        id: PEER_CANDIDATE_ID_BIT | entry.shared_id,
                        shared_id: entry.shared_id,
                        meta,
                        entry,
                    });
                }
                self.host_tier.shared_candidates = rebuilt;
                self.host_tier.rebuild_peer_index();
                self.host_tier.shared_rejected_ids = next_rejected;
                generation
            }
        };
        let synced_now = self.host_tier.shared_candidates.len();
        self.host_tier.shared_validation_sig = Some(validation_sig);
        self.host_tier.shared_synced_gen = synced_gen;
        self.host_tier.peer_rejected = self
            .host_tier
            .peer_rejected
            .saturating_add(newly_rejected_this_sync);
        let now = Instant::now();
        let transition =
            (prev_synced == 0 && synced_now > 0) || (prev_synced > 0 && synced_now == 0);
        let interval_elapsed = self
            .host_tier
            .last_shared_log
            .is_none_or(|last| now.duration_since(last) >= SHARED_LOG_MIN_INTERVAL);
        if (synced_now > 0 || prev_synced > 0 || newly_rejected_this_sync > 0)
            && (transition || newly_rejected_this_sync > 0 || interval_elapsed)
        {
            self.host_tier.last_shared_log = Some(now);
            let stats = self.host_tier.shared_stats();
            let (pinned_total, pinned_leased) =
                self.host_tier.transfer.as_ref().map_or((0, 0), |t| {
                    (t.total_pinned_bytes(), t.pinned_pool_leased_bytes())
                });
            serve_out!(
                "[ host-tier ] shared rank={} gen={} synced_peers={} rejected_peers={} peer_restored={} peer_dedupe_skips={} aborted_claims={} pinned_bytes={} pinned_leased={}",
                self.rank,
                synced_gen,
                stats.synced_peers,
                stats.rejected_peers,
                stats.peer_restored,
                stats.peer_dedupe_skips,
                stats.aborted_inflight_claims,
                pinned_total,
                pinned_leased,
            );
        }
    }

    /// The host images admission may select: local records newest first,
    /// followed by synced cross-rank DP-EP peer candidates (skipping any origin
    /// already present locally). Delta records whose base ancestor is currently
    /// off-GPU are withheld until the base returns.
    #[cfg(test)]
    pub(crate) fn host_candidates(&self) -> impl Iterator<Item = (u64, &CachedPrefix)> {
        let local = self.host_tier.records.iter().filter_map(move |record| {
            self.record_restorable_now(record)
                .then_some((record.id, &record.meta))
        });
        let peers = self
            .host_tier
            .shared_candidates
            .iter()
            .filter_map(move |peer| {
                let dup_local = self.host_tier.has_local_origin(peer.entry.origin)
                    || self.host_tier.has_pending_origin(peer.entry.origin);
                (!dup_local && self.record_restorable_now_parts(&peer.meta, peer.entry.pages_kind))
                    .then_some((peer.id, &peer.meta))
            });
        local.chain(peers)
    }

    /// Indexed O(prompt_blocks) host-tier prefix candidate selection for
    /// admission (`cache_admit.rs`), bit-identical to scanning
    /// [`Self::host_candidates`], filtering out unprofitable candidates via
    /// [`restore_rate::ActiveRestoreRate::worth_host_restore`], and taking
    /// `max_by_key(|(span, ..)| *span)` (including last-on-tie ordering across
    /// local records followed by synced peer candidates). Evaluates
    /// [`Self::record_restorable_now`] lazily only on endpoint-hash-matching
    /// candidates whose span can beat the current best.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_best_host_candidate(
        &self,
        live: &crate::prefix_cache::PackageIdentity,
        ids: &[u32],
        live_chain: &crate::session_cache::BlockChain,
        floor: usize,
        mode: crate::prefix_cache::ContinuationMode,
        dense_reader: bool,
        exact: PrefixExact,
    ) -> Option<(usize, u64, [u8; 32], StateArm)> {
        if self.host_tier.records.is_empty() && self.host_tier.shared_candidates.is_empty() {
            return None;
        }
        let live_hashes = live_chain.hashes();
        // `(span, canonical_order, id, origin, arm)` where `canonical_order`
        // matches `local.chain(peers)` iteration order:
        // - local: `(false, u64::MAX - order_epoch)` (strictly increasing from
        //   MRU head to LRU tail, matching `0..local_len`),
        // - peer: `(true, peer_idx as u64)` (strictly greater than every local
        //   record and increasing with `peer_idx`, matching `local_len + peer_idx`)
        // so equal-span ties select the exact same last candidate as
        // `Iterator::max_by_key`.
        let mut best: Option<(usize, (bool, u64), u64, [u8; 32], StateArm)> = None;

        self.host_tier
            .local_endpoints
            .for_each_matching(live_hashes, |id| {
                let Some((_slot, record, order_epoch)) = self.host_tier.records.get_by_id(id)
                else {
                    return;
                };
                let entry = &record.meta;
                let span = entry.key.span();
                if span <= floor || span > ids.len() {
                    return;
                }
                let ord = (false, u64::MAX - order_epoch);
                if best.is_some_and(|(b_span, b_ord, _, _, _)| (span, ord) <= (b_span, b_ord)) {
                    return;
                }
                if entry.chain.as_ref().is_some_and(|stored| {
                    let blocks = stored.hashes();
                    !blocks.is_empty() && live_hashes.get(blocks.len() - 1) != blocks.last()
                }) {
                    return;
                }
                if !self.record_restorable_now(record) {
                    return;
                }
                if let Ok(matched_span) = prefix_eligible_with_tokens(
                    entry,
                    live,
                    ids,
                    ids.len(),
                    self.page_tokens,
                    mode,
                    dense_reader,
                    exact,
                ) {
                    if let Some(origin) = entry.host_origin {
                        let is_delta = !matches!(record.pages_kind, RecordPages::Full);
                        if !self.host_tier.active_rate.worth_host_restore(
                            matched_span,
                            floor,
                            ids.len(),
                            record.image_bytes(),
                            is_delta,
                        ) {
                            self.host_tier.active_rate.note_cost_rejected();
                            return;
                        }
                        if best.is_none_or(|(b_span, b_ord, _, _, _)| {
                            (matched_span, ord) >= (b_span, b_ord)
                        }) {
                            best = Some((matched_span, ord, record.id, origin, entry.arm));
                        }
                    }
                }
            });

        self.host_tier
            .peer_endpoints
            .for_each_matching(live_hashes, |id| {
                let Some(peer_idx) = self.host_tier.peer_index_by_id(id) else {
                    return;
                };
                let peer = &self.host_tier.shared_candidates[peer_idx];
                let entry = &peer.meta;
                let span = entry.key.span();
                if span <= floor || span > ids.len() {
                    return;
                }
                let ord = (true, peer_idx as u64);
                if best.is_some_and(|(b_span, b_ord, _, _, _)| (span, ord) <= (b_span, b_ord)) {
                    return;
                }
                if entry.chain.as_ref().is_some_and(|stored| {
                    let blocks = stored.hashes();
                    !blocks.is_empty() && live_hashes.get(blocks.len() - 1) != blocks.last()
                }) {
                    return;
                }
                if self.host_tier.has_local_origin(peer.entry.origin)
                    || self.host_tier.has_pending_origin(peer.entry.origin)
                {
                    return;
                }
                if !self.record_restorable_now_parts(entry, peer.entry.pages_kind) {
                    return;
                }
                if let Ok(matched_span) = prefix_eligible_with_tokens(
                    entry,
                    live,
                    ids,
                    ids.len(),
                    self.page_tokens,
                    mode,
                    dense_reader,
                    exact,
                ) {
                    if let Some(origin) = entry.host_origin {
                        let is_delta = !matches!(peer.entry.pages_kind, RecordPages::Full);
                        if !self.host_tier.active_rate.worth_host_restore(
                            matched_span,
                            floor,
                            ids.len(),
                            peer.entry.image.bytes() as u64,
                            is_delta,
                        ) {
                            self.host_tier.active_rate.note_cost_rejected();
                            return;
                        }
                        if best.is_none_or(|(b_span, b_ord, _, _, _)| {
                            (matched_span, ord) >= (b_span, b_ord)
                        }) {
                            best = Some((matched_span, ord, peer.id, origin, entry.arm));
                        }
                    }
                }
            });

        best.map(|(span, _, id, origin, arm)| (span, id, origin, arm))
    }

    /// Pin a resident base ancestor for the duration of a `Delta` restore so
    /// capacity or branch evictions cannot retire it mid-upload. Preserves
    /// `link.shared_or_forked` so a transient restore pin never permanently
    /// promotes a private linear ancestor to a fork point.
    fn pin_resident_parent(&mut self, parent_slot: i64) -> bool {
        let mut pinned = false;
        self.cached
            .mutate_metadata_by_slot(parent_slot, &mut self.resident_chain_index, |entry| {
                let was_shared_or_forked = entry.link.as_ref().map(|link| link.shared_or_forked);
                entry.claim_reader();
                if let (Some(was), Some(link)) = (was_shared_or_forked, entry.link.as_mut()) {
                    link.shared_or_forked = was;
                }
                pinned = true;
            });
        pinned
    }

    /// Release a resident base ancestor pinned by [`Self::pin_resident_parent`].
    fn release_pinned_parent(&mut self, pinned_parent: Option<i64>) {
        if let Some(slot) = pinned_parent {
            self.release_prefix(slot);
        }
    }

    /// Choose a surviving high-value resident ancestor (shared/forked head,
    /// reused parent, or already-parked `Full` base) to anchor a depth-1
    /// `RecordPages::Delta` park for `entry`. Returns `None` if `entry` itself
    /// is referenced by existing parked deltas (keeping delta depth `<= 1`) or
    /// if no qualifying ancestor survives outside `excluded_slots`.
    fn delta_base_for_park(
        &self,
        entry: &CachedPrefix,
        entry_origin: [u8; 32],
        excluded_slots: &[i64],
        row_bytes: usize,
    ) -> Option<RecordPages> {
        if !entry.in_chain()
            || entry.pages.is_empty()
            || entry.stored_pages <= 1
            || self.host_tier.has_delta_referencing(entry_origin)
        {
            return None;
        }
        let mut cur_parent = entry.parent_slot();
        let mut steps = 0usize;
        while let Some(parent_slot) = cur_parent {
            if steps >= self.cached.len() {
                break;
            }
            steps += 1;
            let anc = match self
                .resident_chain_index
                .try_find_slot_deque_index(&self.cached, parent_slot)
            {
                Some(Some(idx)) => &self.cached[idx],
                Some(None) => return None,
                None => self.cached.iter().find(|e| e.slot == parent_slot)?,
            };
            cur_parent = anc.parent_slot();
            if excluded_slots.contains(&anc.slot)
                || !anc.in_chain()
                || anc.poisoned
                || anc.lease.is_none()
                || !anc.snapshot_pages.is_empty()
                || anc.row_reuse_inflight
                || anc.stored_pages == 0
                || anc.stored_pages >= entry.stored_pages
                || anc.pages.len() != anc.stored_pages
                || anc.key.span() == 0
                || anc.key.span() >= entry.key.span()
                || (entry.arm != StateArm::Dense && anc.arm != StateArm::Speculative)
                || entry.pages[..anc.stored_pages] != anc.pages[..]
                || !anc.key.same_domain(&entry.key)
                || !entry.key.prefix.tokens.starts_with(&anc.key.prefix.tokens)
            {
                continue;
            }
            let Some(base_origin) = self.entry_park_origin(anc, row_bytes) else {
                continue;
            };
            if anc.is_shared_or_forked()
                || anc.is_reused()
                || self.host_tier.has_committed_full_origin(base_origin)
            {
                return Some(RecordPages::Delta {
                    base_origin,
                    base_span: anc.key.span(),
                    base_pages: anc.stored_pages,
                });
            }
        }
        None
    }

    /// Find the deepest compatible, pin-safe resident ancestor to re-attach a
    /// `Full` restored checkpoint onto, returning `(parent_slot, parent_pages)`
    /// when at least one prefix page can be deduplicated. Uses the same
    /// eligibility guards as [`find_compatible_resident_base_slot`] so `Delta`
    /// and `Full` re-attach agree on legal parents, and probes
    /// [`ResidentChainIndex`] in O(present_blocks) whenever `chain` is present.
    fn find_resident_reattach_parent(
        &mut self,
        key: &PackageIdentity,
        arm: StateArm,
        chain: Option<&crate::session_cache::BlockChain>,
        total_pages: usize,
    ) -> Option<(i64, Vec<i32>)> {
        let max_span = key.span();
        if max_span == 0 || total_pages == 0 {
            return None;
        }
        let page = self.page_tokens.max(1);
        let live_hashes = chain.map(|c| c.hashes());
        let mut best: Option<(usize, u64, u64, std::cmp::Reverse<usize>, i64, usize)> = None;
        let cached = &self.cached;

        let mut inspect_idx = |idx: usize| -> bool {
            let entry = &cached[idx];
            if !entry.in_chain()
                || entry.poisoned
                || entry.lease.is_none()
                || !entry.snapshot_pages.is_empty()
                || entry.row_reuse_inflight
                || (entry.in_use && !entry.may_share_reader())
                || entry.stored_pages == 0
                || entry.stored_pages > total_pages
                || entry.pages.len() != entry.stored_pages
                || (entry.stored_pages == total_pages && max_span.is_multiple_of(page))
                || (arm != StateArm::Dense && entry.arm != StateArm::Speculative)
            {
                return false;
            }
            let span = entry.key.span();
            if span == 0 || span >= max_span {
                return false;
            }
            let rank = (span, entry.last_used, entry.seq, std::cmp::Reverse(idx));
            if best.is_some_and(|(b_span, b_used, b_seq, b_rev, _, _)| {
                rank <= (b_span, b_used, b_seq, b_rev)
            }) {
                return true;
            }
            if !chain_prefix_compatible(entry.chain.as_deref(), live_hashes) {
                return false;
            }
            if entry.key.same_domain(key) && key.prefix.tokens.starts_with(&entry.key.prefix.tokens)
            {
                best = Some((
                    span,
                    entry.last_used,
                    entry.seq,
                    std::cmp::Reverse(idx),
                    entry.slot,
                    idx,
                ));
                return true;
            }
            false
        };

        let used_index = chain.is_some_and(|live_chain| {
            self.resident_chain_index.for_each_prefix_ancestor_desc(
                cached,
                page,
                live_chain,
                key,
                max_span,
                &mut inspect_idx,
            )
        });
        if !used_index {
            for idx in 0..cached.len() {
                let _ = inspect_idx(idx);
            }
        }
        best.map(|(_, _, _, _, slot, idx)| (slot, cached[idx].pages.clone()))
    }

    /// Compute the versioned `(world_domain, deployment_config, user_group)`
    /// backing-store identity for `entry` under this boot.
    fn entry_backing_key(&self, entry: &CachedPrefix, row_bytes: usize) -> Option<BackingStoreKey> {
        let boot = self.prefix_boot.as_ref()?;
        if boot.unknown_reason().is_some() {
            return None;
        }
        let render = entry.key.prefix.render;
        Some(BackingStoreKey::for_checkpoint(
            boot.world_domain_digest(render),
            entry.arm,
            self.page_tokens,
            self.kv_planes.iter().map(|plane| plane.page_bytes),
            row_bytes,
            entry.key.namespace.as_ref().map(|ns| ns.as_str()),
        ))
    }

    /// The payload bytes of one parked image (local or synced DP-EP peer),
    /// without touching its bytes. `None` when the record is no longer a candidate.
    pub(crate) fn host_candidate_bytes(&self, id: u64) -> Option<u64> {
        if id & PEER_CANDIDATE_ID_BIT != 0 {
            let idx = self.host_tier.peer_index_by_id(id)?;
            return Some(self.host_tier.shared_candidates[idx].entry.image.bytes() as u64);
        }
        let slot = self.host_tier.record_slot_by_id(id)?;
        Some(self.host_tier.records.get_slot(slot)?.image_bytes())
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
        if self.host_tier.shared.is_none() {
            if let Some(shared) = self
                .rank_world()
                .and_then(|world| shared_tier_for_world(&world))
            {
                self.host_tier.attach_shared(shared);
            }
        }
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

    /// Compute the rank-neutral publication origin for a park-eligible resident
    /// entry, validating that its key matches this boot's domain.
    fn entry_park_origin(&self, entry: &CachedPrefix, row_bytes: usize) -> Option<[u8; 32]> {
        let boot = self.prefix_boot.as_ref()?;
        if boot.unknown_reason().is_some() {
            return None;
        }
        // The resident key names this rank's mapped weights; the world stamp
        // below deliberately omits them. Validate the local identity against
        // the local boot key (accepting valid `#salt:<64hex>` child namespaces
        // derived from this boot's namespace), never against the world digest.
        let render = entry.key.prefix.render;
        if !boot
            .domain_key_for_namespace(render, entry.key.namespace.as_ref())
            .is_some_and(|expected| entry.key.same_domain(&expected))
        {
            return None;
        }
        let writer = entry.writer?;
        Some(match entry.host_origin {
            // A re-park keeps the publication identity the image was admitted
            // under, even though this entry's new local sequence differs.
            Some(origin) => origin,
            None => host_origin_with_widths_and_namespace(
                boot.world_domain_digest(render),
                &entry.key.prefix.tokens,
                writer,
                entry.arm,
                entry.is_reply(),
                self.page_tokens,
                self.kv_planes.iter().map(|plane| plane.page_bytes),
                row_bytes,
                entry.key.namespace.as_ref().map(|ns| ns.as_str()),
            ),
        })
    }

    fn finish_parked_record(
        &mut self,
        entry: &CachedPrefix,
        endpoint: usize,
        origin: [u8; 32],
        record: HostRecord,
        park_started: Option<std::time::Instant>,
        park_at_us: Option<u64>,
    ) -> bool {
        let bytes = record.image_bytes();
        debug_assert_eq!(
            Some(record.image.pages()),
            record.expected_image_pages(self.page_tokens),
            "the parked image holds exactly the expected whole or delta pages"
        );
        let stored = self.host_tier.insert_record(record);
        // Prune orphaned deltas even when `insert_record` declines: the
        // decline path can still have replaced, superseded, or evicted an
        // anchor record before giving up on room.
        self.host_tier.prune_orphaned_deltas(&self.cached);
        if let Some(started) = park_started {
            let pages = entry.pages(self.page_tokens);
            let now_ms = self.cache_now_ms();
            self.cache_events
                .push(crate::serve::cache_events::ResidencyEvent {
                    op: "park",
                    at_us: park_at_us.unwrap_or(0),
                    cause: "policy_eviction",
                    outcome: if stored { "stored" } else { "declined" },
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
        if stored {
            serve_out!(
                "[ host-tier ] park rank={} endpoint={} bytes={} origin={}",
                self.rank,
                endpoint,
                bytes,
                origin_hex(origin)
            );
        } else {
            serve_out!(
                "[ host-tier ] park declined rank={} endpoint={} bytes={} origin={}",
                self.rank,
                endpoint,
                bytes,
                origin_hex(origin)
            );
        }
        stored
    }

    /// Promote a matching shadow-preparked image for `entry` into `records` in
    /// O(1) without touching `HostTransfer` or device memory. Returns `true`
    /// when promoted, leaving `false` for the caller to run synchronous gather.
    fn try_promote_preparked_victim(
        &mut self,
        entry: &CachedPrefix,
        origin: [u8; 32],
        excluded_slots: &[i64],
        park_started: Option<std::time::Instant>,
        park_at_us: Option<u64>,
    ) -> bool {
        let Some(mut record) = self.host_tier.take_preparked(origin) else {
            return false;
        };
        let endpoint = entry.key.span();
        record.meta = stripped_meta(entry, origin);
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
                            .find_compatible_resident_base_slot_fast(
                                &record.meta,
                                base_span,
                                base_pages,
                            )
                            .is_some_and(|slot| !excluded_slots.contains(&slot)))
            }
        };
        if base_still_valid
            && Some(record.image.pages()) == record.expected_image_pages(self.page_tokens)
        {
            if self.finish_parked_record(entry, endpoint, origin, record, park_started, park_at_us)
            {
                self.host_tier.prepark_hits = self.host_tier.prepark_hits.saturating_add(1);
                true
            } else {
                false
            }
        } else {
            self.host_tier.recycle_record(record);
            false
        }
    }

    /// Park every entry in `victims` that is a legal host image, before the
    /// caller drops the leases and strict-clears the device bytes. The vector
    /// is left intact: the caller's release path still owns the entries.
    ///
    /// This is only called from proven policy-eviction paths. Same-slot
    /// invalidations never reach it: their row has already been overwritten.
    pub(crate) fn park_policy_victims(&mut self, victims: &mut [CachedPrefix]) {
        self.park_policy_victims_with(victims, true);
    }

    pub(super) fn park_policy_victims_with(
        &mut self,
        victims: &mut [CachedPrefix],
        allow_sync_gather: bool,
    ) {
        if victims.is_empty() {
            return;
        }
        // Always abort any in-progress shadow pre-park or quiesce watch
        // targeting a victim in this eviction burst before leases are dropped.
        if let Some(active) = self.host_tier.active_prepark.as_ref() {
            let (slot, seq) = (active.slot, active.seq);
            if victims.iter().any(|v| v.slot == slot || v.seq == seq) {
                let _ = self.host_tier.abort_active_prepark(true);
            }
        }
        if let Some(watch) = self.host_tier.prepark_watch {
            if victims
                .iter()
                .any(|v| v.slot == watch.slot || v.seq == watch.seq)
            {
                self.host_tier.prepark_watch = None;
            }
        }
        if !allow_sync_gather && self.host_tier.preparked.is_empty() {
            return;
        }
        if !self.host_tier_ready() {
            return;
        }
        if allow_sync_gather {
            self.fence_compute_stream_if_entries_hold_host_vmm(victims);
        }
        // A pending restore shares the one pinned window with this park. The
        // interleaving is safe: every bounded slice waits its H2D copies
        // before returning, so this gather cannot overlap an upload DMA. It
        // also cannot evict the pending record's bytes, which are charged as
        // in-flight and absent from `records`.
        let order = plan_victim_park_order(victims, |entry| {
            let ring = self.snapshot_row_in_ring(entry.slot);
            let virtual_row = self.overflow_virtual(entry.slot);
            park_eligible(entry, self.mtp, ring, virtual_row)
        });
        let excluded_slots: Vec<i64> = victims.iter().map(|v| v.slot).collect();
        let mut burst_fence = ParkBurstFence::Pending;
        for idx in order {
            if let Err(error) = self.park_one_victim(
                &victims[idx],
                &excluded_slots,
                &mut burst_fence,
                allow_sync_gather,
            ) {
                burst_fence = ParkBurstFence::Pending;
                serve_err!("[  warn  ] Host tier. could not park a checkpoint: {error:#}");
            }
        }
    }

    fn park_one_victim(
        &mut self,
        entry: &CachedPrefix,
        excluded_slots: &[i64],
        burst_fence: &mut ParkBurstFence,
        allow_sync_gather: bool,
    ) -> Result<()> {
        let park_started = self.cache_events.enabled().then(std::time::Instant::now);
        let park_at_us = park_started.map(|_| crate::serve::cache_events::now_us());
        let load_plan = self.s.session.as_ref().map(|session| &session.plan);
        #[cfg(test)]
        let load_plan = self.plan_override.as_ref().or(load_plan);
        let Some(row_bytes) = load_plan.and_then(state_row_stride) else {
            return Ok(());
        };
        let ring = self.snapshot_row_in_ring(entry.slot);
        let virtual_row = self.overflow_virtual(entry.slot);
        if !park_eligible(entry, self.mtp, ring, virtual_row) {
            return Ok(());
        }
        let slot = entry.slot;
        let Some(origin) = self.entry_park_origin(entry, row_bytes) else {
            return Ok(());
        };
        let endpoint = entry.key.span();
        let backing_key = self.entry_backing_key(entry, row_bytes);
        // Clean-copy dedupe: an unchanged restored entry whose exact
        // publication is still retained in local `records` or in-flight
        // `pending` needs no second D2H gather. If existing local parked
        // deltas depend on this origin, require a local `Full` copy in
        // `records` or `pending` so a peer's independent LRU eviction can never
        // orphan local deltas.
        let referenced_by_delta = self.host_tier.has_delta_referencing(origin);
        let local_dedupe = if referenced_by_delta {
            (self.host_tier.has_parked_full_origin(origin) && self.host_tier.touch_origin(origin))
                || self.host_tier.has_pending_full_origin(origin)
        } else {
            self.host_tier.touch_origin(origin) || self.host_tier.has_pending_origin(origin)
        };
        if local_dedupe {
            if let Some(dup) = self.host_tier.take_preparked(origin) {
                self.host_tier.recycle_record(dup);
            }
            return Ok(());
        }
        // Chain co-eviction suppression: when a non-forked linear ancestor is
        // evicted after its strictly longer exact descendant is already parked
        // in host RAM, copying the ancestor's flattened prefix + state row is
        // redundant O(depth^2) amplification. Shared heads, fork points
        // (`shared_or_forked`), and ancestors referenced by parked `Delta`
        // records always park.
        if entry.in_chain()
            && !entry.is_shared_or_forked()
            && !referenced_by_delta
            && self.host_tier.has_parked_descendant(entry)
        {
            if let Some(superseded) = self.host_tier.take_preparked(origin) {
                self.host_tier.recycle_record(superseded);
            }
            return Ok(());
        }
        let pages_kind = self
            .delta_base_for_park(entry, origin, excluded_slots, row_bytes)
            .unwrap_or(RecordPages::Full);
        let prepark_kind = self
            .host_tier
            .preparked
            .iter()
            .find(|pre| pre.record.origin == origin)
            .map(|pre| pre.record.pages_kind);
        let claim_kind = prepark_kind.unwrap_or(pages_kind);
        // When no pre-park exists, check non-mutating room feasibility before
        // registering a cross-rank in-flight claim so an impossible park never
        // causes sibling ranks to deduplicate against a doomed claim.
        if prepark_kind.is_none() {
            if !allow_sync_gather {
                return Ok(());
            }
            let pages = Self::checkpoint_pages(entry)?;
            let gather_pages = &pages[pages_kind.base_pages()..];
            let meta = stripped_meta(entry, origin);
            let payload = self
                .host_tier
                .transfer
                .as_ref()
                .context("the host tier transfer was not prepared")?
                .payload_bytes(gather_pages.len())?;
            if !self.host_tier.can_fit_park(payload, metadata_bytes(&meta)) {
                return Ok(());
            }
        }
        // Cross-rank DP-EP dedupe + RAII in-flight publish claim: under one
        // `SharedHostTier` lock, skip redundant D2H whenever a peer already
        // holds or is actively parking a `Full` copy (or a `Delta` whose base
        // is resident on this rank's GPU); otherwise hold `PublishClaimGuard`
        // across promotion/D2H until `finish_parked_record` commits the entry.
        let mut publish_claim = match (backing_key, self.host_tier.shared.clone()) {
            (Some(bk), Some(shared)) if !referenced_by_delta => {
                match shared.try_claim_or_dedupe_park(
                    self.host_tier.owner_id,
                    bk,
                    origin,
                    claim_kind,
                    |base_span, base_pages| {
                        self.has_compatible_resident_base_fast(entry, base_span, base_pages)
                    },
                ) {
                    Some(guard) => Some(guard),
                    None => {
                        self.host_tier.peer_dedupe_skips =
                            self.host_tier.peer_dedupe_skips.saturating_add(1);
                        if let Some(dup) = self.host_tier.take_preparked(origin) {
                            self.host_tier.recycle_record(dup);
                        }
                        return Ok(());
                    }
                }
            }
            (Some(bk), Some(shared)) => Some(shared.claim_publish_unconditional(
                self.host_tier.owner_id,
                bk,
                origin,
                claim_kind,
            )),
            _ => None,
        };
        // Shadow pre-park O(1) promotion: if this exact immutable publication
        // was already gathered behind earlier decode waves, promote it into
        // `records` with zero device I/O and identical metadata/metrics/events.
        if self.try_promote_preparked_victim(
            entry,
            origin,
            excluded_slots,
            park_started,
            park_at_us,
        ) {
            if let Some(claim) = publish_claim.as_mut() {
                claim.mark_published();
            }
            return Ok(());
        }
        if !allow_sync_gather {
            return Ok(());
        }
        // If a leftover shadow pre-park was rejected above and its `pages_kind`
        // differed from the synchronous gather's `pages_kind`, re-label the
        // active in-flight claim immediately so peers never dedupe against a
        // stale `Full` advertisement when we are publishing a `Delta`.
        if claim_kind != pages_kind {
            if let Some(claim) = publish_claim.as_mut() {
                claim.update_kind(pages_kind);
            }
        }
        let pages = Self::checkpoint_pages(entry)?;
        let gather_pages = &pages[pages_kind.base_pages()..];
        let meta = stripped_meta(entry, origin);
        let has_direct_host_row = self
            .overflow
            .as_ref()
            .and_then(|tier| tier.host_row_slice(slot))
            .is_some();
        let device_row_va = if has_direct_host_row {
            None
        } else {
            #[cfg(test)]
            let load_plan = self.plan_override.as_ref().unwrap_or_else(|| &self.s.plan);
            #[cfg(not(test))]
            let load_plan = &self.s.plan;
            Some(state_row_va(
                load_plan,
                self.overflow.as_ref(),
                slot,
                row_bytes,
            )?)
        };

        let payload = self
            .host_tier
            .transfer
            .as_ref()
            .context("the host tier transfer was not prepared")?
            .payload_bytes(gather_pages.len())?;
        // The room covers the buffer the gather writes into: a recycled spare
        // within the slack rule, or a fresh exact payload.
        let Some(spare) = self.host_tier.ensure_room_preserving(
            payload,
            metadata_bytes(&meta),
            pages_kind.base_origin(),
        ) else {
            return Ok(());
        };
        let source_stream = self.stream;
        let image = {
            let Serving {
                host_tier,
                s,
                overflow,
                ..
            } = self;
            let transfer = host_tier
                .transfer
                .as_mut()
                .context("the host tier transfer was not prepared")?;
            if *burst_fence == ParkBurstFence::Pending {
                transfer
                    .fence_read_behind_stream(&s.cuda, source_stream)
                    .context("ordering host-tier park behind serving stream")?;
                *burst_fence = ParkBurstFence::RecordedOnGpu;
            }
            let row_source = match device_row_va {
                Some(va) => RowSource::Device(va),
                None => RowSource::Host(
                    overflow
                        .as_ref()
                        .and_then(|tier| tier.host_row_slice(slot))
                        .context("host overflow row vanished before direct copy")?,
                ),
            };
            let fence = GatherSourceFence::Burst {
                host_synced: *burst_fence == ParkBurstFence::HostSynced,
            };
            match transfer.gather_with_row(&s.cuda, gather_pages, row_source, fence, spare) {
                Ok((image, host_synced)) => {
                    if host_synced {
                        *burst_fence = ParkBurstFence::HostSynced;
                    }
                    image
                }
                Err(error) => {
                    self.freeze_pool_after_fault();
                    return Err(error).context("parking a checkpoint image");
                }
            }
        };
        let record = HostRecord {
            id: 0,
            origin,
            meta,
            image: Arc::new(image),
            pages_kind,
            backing_key,
            peer_sourced: false,
        };
        if self.finish_parked_record(entry, endpoint, origin, record, park_started, park_at_us) {
            if let Some(claim) = publish_claim.as_mut() {
                claim.mark_published();
            }
        }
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
        let (record, row_bytes, lookup_us, note) = if id & PEER_CANDIDATE_ID_BIT != 0 {
            let Some((record, row_bytes, lookup_us, note)) =
                self.validate_and_take_peer_record(id, Some(lane_slot), started)
            else {
                return false;
            };
            (record, row_bytes, lookup_us, note)
        } else {
            let Some(slot) = self.host_tier.record_slot_by_id(id) else {
                return false;
            };
            let Some(rec_ref) = self.host_tier.records.get_slot(slot) else {
                return false;
            };
            let note = self
                .cache_events
                .enabled()
                .then(|| RestoreJournal::begin(rec_ref, &self.cache_events));
            let Some((record, row_bytes, lookup_us)) =
                self.validate_and_take_host_record(id, Some(lane_slot), slot, started)
            else {
                if let Some(note) = note {
                    note.finish(&mut self.cache_events, "failed");
                }
                return false;
            };
            (record, row_bytes, lookup_us, note)
        };
        if !self.host_tier.has_active_incomplete() {
            let Some(ticket) = self.activate_taken_record(
                id, lane_slot, record, row_bytes, lookup_us, 0, started, note, lives,
            ) else {
                return false;
            };
            self.host_tier
                .push_pending_ticket(PendingTicket::Active(Box::new(ticket)));
        } else {
            let total = record.image_bytes();
            self.host_tier
                .push_pending_ticket(PendingTicket::Queued(QueuedRestore {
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
        let (record, row_bytes, lookup_us, note) = if id & PEER_CANDIDATE_ID_BIT != 0 {
            self.validate_and_take_peer_record(id, None, started)?
        } else {
            let slot = self.host_tier.record_slot_by_id(id)?;
            let rec_ref = self.host_tier.records.get_slot(slot)?;
            let note = self
                .cache_events
                .enabled()
                .then(|| RestoreJournal::begin(rec_ref, &self.cache_events));
            let Some((record, row_bytes, lookup_us)) =
                self.validate_and_take_host_record(id, None, slot, started)
            else {
                if let Some(note) = note {
                    note.finish(&mut self.cache_events, "failed");
                }
                return None;
            };
            (record, row_bytes, lookup_us, note)
        };
        self.activate_taken_record(
            id, -1, record, row_bytes, lookup_us, 0, started, note, lives,
        )
    }

    /// Validate boot readiness, canonical 98-byte [`BackingStoreKey`], geometry,
    /// capacity, and delta-base availability for a synced DP-EP peer candidate,
    /// materializing a zero-copy `peer_sourced` [`HostRecord`] into
    /// `inflight_bytes`.
    fn validate_and_take_peer_record(
        &mut self,
        id: u64,
        lane_slot: Option<i64>,
        started: Instant,
    ) -> Option<(HostRecord, usize, u64, Option<RestoreJournal>)> {
        if lane_slot.is_some_and(|slot| self.host_tier.has_failed_lane(slot))
            || !self.host_tier_ready()
        {
            return None;
        }
        let row_bytes = state_row_stride(&self.s.plan)?;
        let idx = self.host_tier.peer_index_by_id(id)?;
        let (record, valid, pages) = {
            let peer = &self.host_tier.shared_candidates[idx];
            let entry = &peer.entry;
            let image = &entry.image;
            let page_tokens = self.page_tokens.max(1);
            let total_pages = peer.meta.key.span() / page_tokens;
            let widths_match = image.plane_widths().len() == self.kv_planes.len()
                && image
                    .plane_widths()
                    .iter()
                    .zip(&self.kv_planes)
                    .all(|(width, plane)| *width == plane.page_bytes);
            let backing_ok = self
                .entry_backing_key(&peer.meta, row_bytes)
                .is_some_and(|expected| entry.backing_key.matches(&expected));
            let boot_ok = self.prefix_boot.as_ref().is_some_and(|boot| {
                if boot.unknown_reason().is_some() {
                    return false;
                }
                boot.domain_key_for_namespace(
                    peer.meta.key.prefix.render,
                    peer.meta.key.namespace.as_ref(),
                )
                .is_some_and(|expected_domain| expected_domain.same_domain(&peer.meta.key))
            });
            let valid = image.page_tokens() as usize == page_tokens
                && image.row_bytes() == row_bytes
                && widths_match
                && Some(image.pages()) == entry.pages_kind.expected_image_pages(total_pages)
                && peer.meta.page_count >= total_pages
                && backing_ok
                && boot_ok;
            let record = HostRecord {
                id,
                origin: entry.origin,
                meta: stripped_meta(&peer.meta, entry.origin),
                image: Arc::clone(image),
                pages_kind: entry.pages_kind,
                backing_key: Some(entry.backing_key),
                peer_sourced: true,
            };
            (record, valid, image.pages())
        };
        let note = self
            .cache_events
            .enabled()
            .then(|| RestoreJournal::begin(&record, &self.cache_events));
        let over_capacity = self
            .prefix_boot
            .as_ref()
            .and_then(|boot| boot.capacity_pages)
            .is_some_and(|capacity| pages as u64 > capacity);
        if !valid || over_capacity {
            self.host_tier.remove_shared_candidate_at(idx);
            if let Some(note) = note {
                note.finish(&mut self.cache_events, "failed");
            }
            return None;
        }
        if !self.record_restorable_now(&record) {
            if let Some(note) = note {
                note.finish(&mut self.cache_events, "failed");
            }
            return None;
        }
        self.host_tier.inflight_bytes =
            self.host_tier.inflight_bytes.saturating_add(record.bytes());
        let lookup_us = elapsed_us(started, Instant::now());
        Some((record, row_bytes, lookup_us, note))
    }

    /// Validate boot readiness, geometry, key and capacity for the record at
    /// `index`, dropping permanently mismatched records and taking a valid
    /// record out of `records` into `inflight_bytes`.
    fn validate_and_take_host_record(
        &mut self,
        id: u64,
        lane_slot: Option<i64>,
        slot: u32,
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
            let record = self.host_tier.records.get_slot(slot)?;
            let image = &record.image;
            let page_tokens = self.page_tokens.max(1);
            let total_pages = record.meta.key.span() / page_tokens;
            let widths_match = image.plane_widths().len() == self.kv_planes.len()
                && image
                    .plane_widths()
                    .iter()
                    .zip(&self.kv_planes)
                    .all(|(width, plane)| *width == plane.page_bytes);
            let backing_ok = match record.backing_key {
                Some(saved) => self
                    .entry_backing_key(&record.meta, row_bytes)
                    .is_some_and(|expected| saved.matches(&expected)),
                None => true,
            };
            image.page_tokens() as usize == page_tokens
                && image.row_bytes() == row_bytes
                && widths_match
                && Some(image.pages()) == record.expected_image_pages(page_tokens)
                && record.meta.page_count >= total_pages
                && backing_ok
                && self.prefix_boot.as_ref().is_some_and(|boot| {
                    boot.unknown_reason().is_none()
                        && boot
                            .domain_key_for_namespace(
                                record.meta.key.prefix.render,
                                record.meta.key.namespace.as_ref(),
                            )
                            .is_some_and(|expected| expected.same_domain(&record.meta.key))
                })
        };
        if !valid {
            let dropped = self.host_tier.remove_record_slot(slot);
            self.host_tier.dropped += 1;
            if let Some(record) = dropped {
                self.host_tier.recycle_record(record);
            }
            self.host_tier.prune_orphaned_deltas(&self.cached);
            serve_err!(
                "[  warn  ] Host tier. parked image {} does not match this boot's geometry or key",
                id
            );
            return None;
        }
        let pages = self.host_tier.records.get_slot(slot)?.image.pages();
        if self
            .prefix_boot
            .as_ref()
            .and_then(|boot| boot.capacity_pages)
            .is_some_and(|capacity| pages as u64 > capacity)
        {
            let dropped = self.host_tier.remove_record_slot(slot);
            self.host_tier.dropped += 1;
            if let Some(record) = dropped {
                self.host_tier.recycle_record(record);
            }
            self.host_tier.prune_orphaned_deltas(&self.cached);
            return None;
        }
        // A `Delta` record needs a compatible resident ancestor on GPU right
        // now. If the base just moved off-GPU, refuse transiently without
        // permanently dropping the delta (its `Full` base may still restore).
        if !self.record_restorable_now(self.host_tier.records.get_slot(slot)?) {
            return None;
        }
        // Take the image before any allocation path that may park other
        // victims: its bytes are now charged as in-flight and cannot be
        // evicted underneath the restore.
        let record = self.host_tier.take_for_restore_slot(slot)?;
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
        // For a `Delta` record, pin a compatible resident base ancestor BEFORE
        // leasing/evicting so capacity eviction or later turns cannot retire
        // the ancestor while the tail pages upload.
        let pinned_parent = match record.pages_kind {
            RecordPages::Full => None,
            RecordPages::Delta {
                base_span,
                base_pages,
                ..
            } => {
                let Some(parent_slot) = self.find_compatible_resident_base_slot_fast(
                    &record.meta,
                    base_span,
                    base_pages,
                ) else {
                    self.host_tier.rollback_restore(record);
                    if let Some(note) = journal {
                        note.finish(&mut self.cache_events, "failed");
                    }
                    return None;
                };
                if !self.pin_resident_parent(parent_slot) {
                    self.host_tier.rollback_restore(record);
                    if let Some(note) = journal {
                        note.finish(&mut self.cache_events, "failed");
                    }
                    return None;
                }
                Some(parent_slot)
            }
        };
        let Some(pool) = self.kv_pool.as_ref().cloned() else {
            self.release_pinned_parent(pinned_parent);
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
                        self.release_pinned_parent(pinned_parent);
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
                self.release_pinned_parent(pinned_parent);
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
            self.release_pinned_parent(pinned_parent);
            self.rollback_fresh_lease(lease);
            self.host_tier.rollback_restore(record);
            if let Some(note) = journal {
                note.finish(&mut self.cache_events, "failed");
            }
            return None;
        };
        // `alloc_slot_for` may have queued a demotion D2D on the serving
        // stream, and a reclaim might have cleared released rows. The H2D
        // engine has its own stream: order `write_stream` behind `self.stream`
        // with a GPU-side event wait (mirroring `HostTransfer::gather`) rather
        // than stalling the host on `cuStreamSynchronize`. A failed fence keeps
        // the image and discards the placement.
        let fenced = match self.host_tier.transfer.as_ref() {
            Some(transfer) => transfer.fence_write_behind_stream(&self.s.cuda, self.stream),
            None => Err(anyhow::anyhow!("the host tier transfer was not prepared")),
        };
        if let Err(error) = fenced {
            self.freeze_pool_after_fault();
            self.release_pinned_parent(pinned_parent);
            self.discard_tentative_row(slot);
            self.rollback_fresh_lease(lease);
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
                self.release_pinned_parent(pinned_parent);
                self.discard_tentative_row(slot);
                self.rollback_fresh_lease(lease);
                self.host_tier.rollback_restore(record);
                if let Some(note) = journal {
                    note.finish(&mut self.cache_events, "failed");
                }
                serve_err!("[  warn  ] Host tier. no destination row: {error:#}");
                return None;
            }
        };
        let prepare_fence_us = elapsed_us(fence_start, Instant::now());
        // Validate image layout and build the piece plan once here (digest
        // verification streams during `upload_advance`). The cursor is owned by
        // the ticket, so every later round resumes the same plan instead of
        // re-planning or re-copying the image.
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
                    self.release_pinned_parent(pinned_parent);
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
            pinned_parent,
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
                activate_us: elapsed_us(started, lease_start),
                queue_wait_us,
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
                let Some(PendingTicket::Queued(queued)) =
                    self.host_tier.remove_pending_ticket_at(idx)
                else {
                    unreachable!("checked Queued above");
                };
                activations += 1;
                let lane_slot = queued.lane_slot;
                match self.activate_queued_restore(queued, lives) {
                    Some(active) => {
                        self.host_tier
                            .insert_pending_ticket_at(idx, PendingTicket::Active(Box::new(active)));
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
        match self.host_tier.remove_pending_ticket_at(idx) {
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
        pending.timing.local_ready_us = elapsed_us(pending.started, pending.last_touch);
        pending.timing.ready_wait_us = elapsed_us(pending.last_touch, finish_start);
        pending.timing.note_wait(pending.timing.ready_wait_us);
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
        self.publish_fenced_host_restore(pending)
    }

    fn publish_fenced_host_restore(&mut self, pending: PendingRestore) -> bool {
        self.publish_fenced_host_restore_with(pending, None)
    }

    fn publish_fenced_host_restore_with(
        &mut self,
        pending: PendingRestore,
        clear_device: Option<&dyn crate::session::KvClearDevice>,
    ) -> bool {
        let publish_start = Instant::now();
        let started = pending.started;
        let first_round = pending.first_round.unwrap_or(0);
        let last_round = pending.last_round.unwrap_or(0);
        let uploaded = pending.uploaded;
        let total = pending.total;
        let PendingRestore {
            record,
            pinned_parent,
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
        let capacity_pages = self
            .prefix_boot
            .as_ref()
            .and_then(|boot| boot.capacity_pages);
        let mut released = Vec::new();
        let mut victims = Vec::new();
        let evictions_before = self.prefix_hook.metrics().evictions;
        let now_ms = self.cache_now_ms();
        let mut duplicate_prefix_share: Option<ember_core::PageLease> = None;
        let outcome = match record.pages_kind {
            RecordPages::Delta { base_pages, .. } => {
                // Attach the uploaded tail directly onto the pinned resident
                // base ancestor (zero duplicate GPU KV pages).
                let parent_pages = pinned_parent.and_then(|parent_slot| {
                    let entry = match self
                        .resident_chain_index
                        .try_find_slot_deque_index(&self.cached, parent_slot)
                    {
                        Some(Some(idx)) => Some(&self.cached[idx]),
                        Some(None) => None,
                        None => self
                            .cached
                            .iter()
                            .find(|entry| entry.slot == parent_slot && !entry.poisoned),
                    };
                    entry
                        .filter(|entry| {
                            !entry.poisoned
                                && entry.stored_pages == base_pages
                                && entry.pages.len() == base_pages
                        })
                        .map(|entry| (parent_slot, entry.pages.clone()))
                });
                let out = if let Some((parent_slot, mut composed_ids)) = parent_pages {
                    composed_ids.extend_from_slice(&ids_i32);
                    let page_base = composed_ids.first().copied().map_or(0, i64::from);
                    insert_checkpoint_releasing_with_victims_and_chain(
                        &mut self.cached,
                        self.page_tokens,
                        capacity_pages,
                        now_ms,
                        key,
                        slot,
                        Some(parent_slot),
                        page_base,
                        composed_ids,
                        Some(&mut lease),
                        0,
                        page_count,
                        arm,
                        CHECKPOINTS_PER_CONVERSATION,
                        &mut self.prefix_seq,
                        &mut self.prefix_hook,
                        &mut released,
                        &mut victims,
                        record.meta.chain.clone(),
                    )
                } else {
                    StoreOutcome::Rejected(crate::prefix_cache::CacheError::ChainLink)
                };
                self.release_pinned_parent(pinned_parent);
                out
            }
            RecordPages::Full => {
                self.release_pinned_parent(pinned_parent);
                // Opportunistic resident-ancestor re-attach for standalone
                // `Full` records: if a compatible ancestor is already resident
                // on GPU, attach as a chain child and immediately reclaim the
                // duplicate prefix pages back to `PagePool` (strict-cleared).
                let mut attached = None;
                if let Some((parent_slot, parent_pages_vec)) = self.find_resident_reattach_parent(
                    &key,
                    arm,
                    record.meta.chain.as_deref(),
                    ids_i32.len(),
                ) {
                    let parent_pages = parent_pages_vec.len();
                    if let Ok(mut prefix_share) = lease.split_prefix(parent_pages) {
                        let mut composed_ids = parent_pages_vec;
                        composed_ids.extend_from_slice(&ids_i32[parent_pages..]);
                        let page_base = composed_ids.first().copied().map_or(0, i64::from);
                        let chain_out = insert_checkpoint_releasing_with_victims_and_chain(
                            &mut self.cached,
                            self.page_tokens,
                            capacity_pages,
                            now_ms,
                            key.clone(),
                            slot,
                            Some(parent_slot),
                            page_base,
                            composed_ids,
                            Some(&mut lease),
                            0,
                            page_count,
                            arm,
                            CHECKPOINTS_PER_CONVERSATION,
                            &mut self.prefix_seq,
                            &mut self.prefix_hook,
                            &mut released,
                            &mut victims,
                            record.meta.chain.clone(),
                        );
                        let expected_tail_pages = ids_i32.len() - parent_pages;
                        if matches!(chain_out, StoreOutcome::Stored) {
                            duplicate_prefix_share = Some(prefix_share);
                            attached = Some(chain_out);
                        } else if lease.len() == expected_tail_pages
                            && prefix_share.append(&mut lease).is_ok()
                        {
                            // `insert_checkpoint` rejected before splitting `lease`:
                            // recombine the intact prefix and tail leases so standalone
                            // insertion can proceed with the full lease.
                            lease = prefix_share;
                        } else {
                            // `insert_checkpoint` already split and returned `tail`
                            // (e.g., tag adoption failure) or `append` failed: clear
                            // only the still-owned prefix share and avoid falling back
                            // with a truncated lease.
                            self.rollback_fresh_lease_with(prefix_share, clear_device);
                            attached = Some(chain_out);
                        }
                    }
                }
                if let Some(chain_out) = attached {
                    chain_out
                } else {
                    let page_base = ids_i32.first().copied().map_or(0, i64::from);
                    insert_prefix_releasing_at_with_victims_and_chain(
                        &mut self.cached,
                        self.page_tokens,
                        capacity_pages,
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
                        record.meta.chain.clone(),
                    )
                }
            }
        };
        let stored = matches!(outcome, StoreOutcome::Stored);
        if stored {
            if let Some(prefix_share) = duplicate_prefix_share {
                self.rollback_fresh_lease_with(prefix_share, clear_device);
            }
            // Claim the row before any clear can reason about it, exactly like
            // the warm-store restore: the new entry owns this alias now.
            let alias = self.snapshot_alias(slot);
            let shared_or_forked = record.meta.is_shared_or_forked();
            let writer = record.meta.writer;
            let front_non_structural = self.cached.front().is_some_and(|entry| {
                entry.slot == slot && entry.link.is_some_and(|link| link.reply == reply)
            });
            if front_non_structural {
                self.cached
                    .mutate_metadata_at(0, &mut self.resident_chain_index, |entry| {
                        if let Some(alias) = alias {
                            entry.snapshot_pages = alias;
                        }
                        let attached_parent = entry.link.and_then(|link| link.parent);
                        entry.host_origin = Some(origin);
                        entry.link = Some(ChainLink {
                            parent: attached_parent,
                            reply,
                            stored_alloc: 0,
                            stored_turns: 0,
                            had_child: false,
                            shared_or_forked,
                            reused: true,
                        });
                        entry.writer = writer;
                    });
            } else if let Some(entry) = self.cached.iter_mut().find(|entry| entry.slot == slot) {
                if let Some(alias) = alias {
                    entry.snapshot_pages = alias;
                }
                let attached_parent = entry.link.and_then(|link| link.parent);
                entry.host_origin = Some(origin);
                entry.link = Some(ChainLink {
                    parent: attached_parent,
                    reply,
                    stored_alloc: 0,
                    stored_turns: 0,
                    had_child: false,
                    shared_or_forked,
                    // Restoring from host tier is triggered by a returning hit.
                    reused: true,
                });
                // Preserve the source publication's writer: it is the
                // attested stamp a later park hashes, not this rank's fresh
                // reader lease.
                entry.writer = writer;
            }
        }
        self.park_policy_victims(&mut victims);
        self.host_tier.prune_prefix_hits(&victims);
        self.host_tier.prune_prefix_hits(&released);
        self.clear_released_entries_caused(victims, "capacity");
        self.clear_released_entries_caused(released, "restore_pressure");
        self.host_tier.prune_orphaned_deltas(&self.cached);
        if !stored {
            self.freeze_pool_after_fault();
            self.discard_tentative_row(slot);
            self.rollback_fresh_lease_with(lease, clear_device);
            self.host_tier.rollback_restore(record);
            return false;
        }
        if self.session_cache {
            self.metrics.session_evictions +=
                self.prefix_hook.metrics().evictions - evictions_before;
        }
        self.reserved_snapshots.remove(&slot);
        self.sync_wide_parked_checkpoints_if_dirty();
        let peer_sourced = record.peer_sourced;
        let adopted = self.host_tier.commit_restore(record);
        self.host_tier
            .active_rate
            .record_active_transfer(uploaded, timing.scatter_us);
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
        if peer_sourced {
            serve_out!(
                "[ host-tier ] shared-restore rank={} endpoint={} bytes={} origin={} peer_restored={} adopted={}",
                self.rank,
                endpoint,
                bytes,
                origin_hex(origin),
                self.host_tier.peer_restored,
                adopted,
            );
        }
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
            match self.host_tier.remove_pending_ticket_at(idx) {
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

    /// Whether the paged KV pool has dropped to or below the pre-park pressure
    /// threshold (`free_pages / capacity <= 1/5`, i.e., `>= 80%` full).
    /// Cancel every pending restore on this rank (wave abort / teardown).
    pub(crate) fn host_restore_abort_all(&mut self) {
        self.host_tier.failed_lanes.clear();
        self.host_tier.shadow_inflight = None;
        self.host_tier.shadow_prepark_inflight = None;
        self.host_tier.shadow_round = None;
        self.host_tier.uncredited_shadow_remaining = None;
        self.host_tier.shadow_prepark_round = None;
        self.host_tier.prepark_watch = None;
        let _ = self.host_tier.abort_active_prepark(true);
        while let Some(ticket) = self.host_tier.pop_pending_ticket_front() {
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

    /// Return a ticket that was already taken from the tier: drop the row
    /// reservation, clear and release its lease, and put the image back as a
    /// candidate at its old age.
    fn return_taken_pending(&mut self, pending: PendingRestore, outcome: &'static str) {
        let PendingRestore {
            record,
            pinned_parent,
            lease,
            slot,
            journal,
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

    /// Extract the exact physical page ids still owned by `lease`, failing
    /// closed if any page id overflows `i32` so a failed restore under
    /// `KvHygiene::Strict` never silently skips clearing a live page.
    fn lease_clear_ids(lease: &ember_core::PageLease) -> Result<Vec<i32>> {
        let mut ids = Vec::with_capacity(lease.len());
        for &page in lease.pages() {
            debug_assert!(
                i32::try_from(page).is_ok(),
                "lease page id {page} does not fit i32"
            );
            ids.push(i32::try_from(page).context("failed restore lease page id overflows i32")?);
        }
        Ok(ids)
    }

    /// Clear the device bytes a failed restore wrote into the pages this
    /// `lease` still owns, then return the lease. Deriving the clear list
    /// directly from `lease.pages()` ensures any pages already split off and
    /// returned to `PagePool` during a rejected publish are never cleared
    /// after release; if any owned id cannot be represented, the pool freezes
    /// fail-closed rather than returning an uncleared page.
    fn rollback_fresh_lease(&mut self, lease: ember_core::PageLease) {
        self.rollback_fresh_lease_with(lease, None);
    }

    fn rollback_fresh_lease_with(
        &mut self,
        lease: ember_core::PageLease,
        clear_device: Option<&dyn crate::session::KvClearDevice>,
    ) {
        if self.hygiene == KvHygiene::Strict && !self.kv_planes.is_empty() && !lease.is_empty() {
            match Self::lease_clear_ids(&lease) {
                Ok(ids) if !ids.is_empty() => {
                    let cleared = match clear_device {
                        Some(device) => {
                            strict_clear_ids_with(device, self.stream, &self.kv_planes, &ids)
                        }
                        None => {
                            strict_clear_ids_with(&self.s.cuda, self.stream, &self.kv_planes, &ids)
                        }
                    };
                    if let Err(error) = cleared {
                        serve_err!(
                            "[  warn  ] Host tier. could not clear a failed restore's pages: {error:#}"
                        );
                    } else {
                        self.pages_cleared_on_reuse =
                            self.pages_cleared_on_reuse.saturating_add(ids.len() as u64);
                    }
                }
                Ok(_) => {}
                Err(error) => {
                    serve_err!(
                        "[  warn  ] Host tier. refusing to return unrepresentable failed-restore pages: {error:#}"
                    );
                    if let Some(pool) = self.kv_pool.as_ref() {
                        pool.freeze();
                    }
                }
            }
        }
        drop(lease);
    }
}

#[cfg(test)]
mod index_tests;
#[cfg(test)]
mod tests;
