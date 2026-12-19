//! Boot-time residency for the Engram weight planes.
//!
//! The measured defect (ember#603, JOINCAP-1 receipt): on a cold page cache
//! the first request after boot pays the whole row source. A pinned 164k
//! prompt read 45 rungs of 4,096 tokens; the first 21 gathered rows at
//! 0.36–1.05 s per rung against 0.025–0.077 s warm, and a boot whose cache had
//! just been evicted by another container spent **59.1 s** in rung 1 alone.
//! A prompt's rows are scattered over the 196.6 GB plane (up to 24 hashed rows
//! per token — the rank's staged width — 256 B each), so one request's
//! read-ahead can never pre-touch the next prompt's rows. Only two shapes
//! remove the cost: hold the tables in RAM (vLLM-Moet's ~18 min boot), or
//! warm the page cache behind serving.
//!
//! `helios` (hyperflare) takes the first: `helios/src/engram/reader.rs` fills a
//! sealed `memfd` from parallel loaders at preparation time, then maps it
//! read-only with `MADV_POPULATE_READ`. This module takes the second, because
//! Ember's boot is measured: the listener binds and `/health` answers while
//! the pass runs, so residency is never in front of `ready`.
//!
//! **The pass populates the request mapping, not a file read.** A page-cache
//! warm through `pread` leaves the mapping's page-table entries cold: the
//! first row that lands on a page still takes a fault to install its PTE even
//! when the page cache holds it. The ENGRAMPOP receipt measured that bill at
//! 2.4–3.9 µs per row with the page cache already warm
//! (`docs/engram-populate-boot-prefault.md`, #453). `MADV_POPULATE_READ` on
//! the shared [`MappedWeights`] does the disk read and the page-table work
//! once, so a later prompt's scattered rows are hits.
//!
//! The pass:
//!
//! * starts as soon as the boot opens the row sources, before the catalogue
//!   seed and before `/health` — a background thread, nothing on the boot path;
//! * walks each mapped weight plane in file order in 4 MiB chunks, so the
//!   sequential read is the kernel's readahead, not a fault per scattered row;
//! * is unpaced (`DEFAULT_WARM_MIB_PER_SECOND = 0`), so the
//!   page-table work finishes in one boot pass instead of many;
//! * reports residency from the mapping the request path reads through
//!   ([`MappedWeights::resident_bytes`]), not from its own progress, so an
//!   evicted page shows up as a lower number;
//! * `mlock`s the mapping by default when the host's locked-memory limit and
//!   free memory (cgroup included) cover every rank's planes, and refuses
//!   that half quietly otherwise. Ranks that map the same file extent (a
//!   shared table) need one lock: `mlock` pins the page-cache pages every
//!   such mapping reads, so a later rank admits [`PageLock::Shared`];
//! * before it reports `done`, runs a **settle gate**: a full `mincore` scan
//!   of every plane re-populates each window the kernel evicted while the
//!   pass ran (an unlocked 45.78 GiB plane loses pages to the boot's other
//!   page-cache traffic), so `done` means resident, not merely read once. A
//!   host that keeps evicting past [`SETTLE_ROUNDS`] ends the pass
//!   `unsettled`, never `done`.
//!
//! It never gates a request. `/health` 200 means the listener and service are
//! ready; `engram_warm.state` says whether the table is still `warming` or
//! `done`. A request that arrives mid-pass reads its own rows through the
//! admission read-ahead (`ember-cli/src/serve/engram.rs`); the pages the
//! pass has reached are already hits.

pub use super::source::CgroupHeadroom;
use super::source::{
    available_memory_bytes, cgroup_headroom, locked_vm_bytes, FileExtent, MappedWeights,
};
use super::{EngramCatalog, RowSource};
use crate::payload2::Payload2;
use crate::{Error, Result};
pub use rehome::{NodeMemory, RehomeBudget, RehomeLedger, RehomeReport, REHOME_RESERVE_BYTES};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The re-home of the planes' page cache onto the cards' NUMA node (#998).
mod rehome;

/// Target contiguous byte span per batched `mlock` syscall during a parallel
/// unpaced warm. Batching along a monotonic per-plane frontier collapses
/// 4 MiB chunk locking by 64× (eliminating `mmap_lock` write-lock stalls and
/// out-of-order VMA fragmentation) while still pinning completed prefixes
/// before the tail finishes.
const MLOCK_BATCH_BYTES: u64 = 256 << 20;

/// Maximum concurrent worker threads for unpaced warm walks and settle scans.
/// Eight workers saturate both NVMe readahead and parallel PTE installation
/// without adding `mmap_read_lock` bounce or thread-spawn overhead on warm
/// mappings.
const MAX_WARM_WORKERS: usize = 8;

/// Upper bound on chunks coalesced into one contiguous worker stripe during an
/// unpaced warm walk (16 × 4 MiB = 64 MiB at default `WARM_CHUNK_BYTES`, cleanly
/// dividing `MLOCK_BATCH_BYTES` into 4 stripes while keeping each worker on a
/// long sequential run with 4× fewer `MADV_POPULATE_READ` syscalls).
const MAX_STRIPE_CHUNKS: u64 = 16;

/// Default pacing of the pass: unpaced. The pass starts during boot, before
/// the front serves a request, and its work is one page-table install per
/// page. Throttling it moves the same cost into the request window, which is
/// the defect this pass removes.
pub const DEFAULT_WARM_MIB_PER_SECOND: u64 = 0;

/// Bytes populated per `MADV_POPULATE_READ` call and its cancel granularity;
/// 4 MiB is one page-table pass per chunk and the chunk size hyperflare's
/// loader uses (`helios/src/engram/reader.rs:31`).
pub const WARM_CHUNK_BYTES: u64 = 4 << 20;

// Residency is sampled by `MappedWeights::resident_bytes` (4,096 probes of
// 1 MiB each, so a 196.6 GB plane is measured at 4 GiB of its 48 M pages).

/// How long a residency sample is reused. A scrape loop must not re-walk a
/// plane's page tables every time.
const RESIDENT_SAMPLE_MS: u64 = 1000;

/// How often `run` reports progress through its callback.
const PROGRESS_REPORT: Duration = Duration::from_secs(10);

/// The smallest host reserve a warm leaves untouched: an eighth of what is
/// available, at least 16 GiB, so a warm never evicts the boot's own working
/// set to reach its last page.
const MIN_RESERVE_BYTES: u64 = 16 << 30;

/// Full `mincore` scans the settle gate runs before `done`; each scan that
/// finds an evicted window re-populates it. Three bounds the gate on a host
/// that keeps evicting (the pass then ends [`WarmState::Unsettled`] with its
/// `unsettled_bytes`) while covering the common case: one re-warm of what
/// the boot's own traffic displaced.
pub const SETTLE_ROUNDS: u64 = 3;

/// Bytes this process has admitted for `mlock` across every planned warm,
/// and bytes actually locked. A `--gpus` world plans one warm per rank in one
/// process: `RLIMIT_MEMLOCK` is per process and the ranks plan against the
/// same free memory, so each admission has to see the others' reservations.
static LOCK_RESERVED: AtomicU64 = AtomicU64::new(0);
static LOCK_HELD: AtomicU64 = AtomicU64::new(0);
/// Bytes currently armed via `mlock2(MLOCK_ONFAULT)` whose pages are still
/// being faulted in by `walk()`. Linux charges `VmLck` immediately at
/// `mlock2` time while physical RAM is consumed as stripes populate, so
/// [`HostMemory::read`] subtracts this in-flight portion to avoid double
/// counting against `RLIMIT_MEMLOCK` on concurrent rank admissions.
static LOCK_ONFAULT_ARMED: AtomicU64 = AtomicU64::new(0);
/// Serializes one admission's read of the budget with its reservation, and
/// holds the file extents admitted passes lock.
static LOCK_ADMISSION: std::sync::Mutex<Vec<LockedExtents>> = std::sync::Mutex::new(Vec::new());

/// The file extents one admitted pass locks, and the rank that planned it.
///
/// A `--gpus` world whose ranks share a full Engram table (the V4.1 family;
/// export 11 maps the same 183.11 GiB on every rank) has one `mmap` of the
/// same file extent per rank. `mlock` pins the page-cache pages, which every
/// mapping of the extent reads, so the first rank's lock holds them for all
/// of them; admitting another 183.11 GiB per rank would count the same pages
/// four times.
#[derive(Debug)]
struct LockedExtents {
    rank: u32,
    extents: Vec<FileExtent>,
    /// The owner's [`LockHold`]: gone with the last warm that holds it (the
    /// owner or a rank sharing it), and not [`LockHold::pinned`] once the
    /// owner's lock stopped short of its planes.
    hold: std::sync::Weak<LockHold>,
}

impl LockedExtents {
    fn live(&self) -> bool {
        self.hold
            .upgrade()
            .is_some_and(|hold| hold.pinned.load(Ordering::Acquire))
    }
}

/// The process's `mlock` reservations at the time of an admission.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LockBudget {
    /// Bytes earlier warms reserved (locked or still to lock).
    pub reserved: u64,
    /// Bytes of those reservations already locked. Locked pages are no
    /// longer in `MemAvailable`, so they are added back before the
    /// reservations are subtracted.
    pub locked: u64,
}

impl LockBudget {
    /// The process-wide reservations right now.
    #[must_use]
    pub fn current() -> Self {
        Self {
            reserved: LOCK_RESERVED.load(Ordering::Acquire),
            locked: LOCK_HELD.load(Ordering::Acquire),
        }
    }
}

/// One table's weight plane: the mapping the request path reads the same rows
/// through, plus the file extent the boot line and the tests name it by.
#[derive(Debug)]
pub struct WarmPlane {
    /// The package file holding the plane. Two ranks can map the same extent;
    /// the mapping identity, not this path, decides whether a pass is redundant.
    pub file: PathBuf,
    /// Plane start, absolute in `file`.
    pub offset: u64,
    /// Plane length. Row reads inside a request stay within this extent.
    pub bytes: u64,
    /// The mapping the row source reads rows through. The pass populates this
    /// mapping, so the page-table entries are the ones a request finds.
    pub mapped: MappedWeights,
}

/// How a boot's warm is paced and locked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmPolicy {
    /// Pacing budget. `0` (the default) reads as fast as the device allows.
    pub bytes_per_second: u64,
    /// Bytes per sequential chunk.
    pub chunk_bytes: u64,
    /// The `mlock` half, once the host has been asked.
    pub page_lock: PageLock,
}

/// The `mlock` half of a warm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageLock {
    /// Page locking disabled (test seam).
    Off,
    /// Asked for (the default); [`plan`] has not resolved the host yet.
    Requested,
    /// The host's locked-memory limit and free memory cover every plane.
    On,
    /// Asked for, and every plane is a file extent an earlier pass of this
    /// process (planned by `rank`) was admitted to lock. Its lock pins the
    /// pages this mapping reads too, so this pass reserves and locks nothing.
    /// The pages stay pinned while that pass's lock does; a lock that stops
    /// short is reported on its own pass.
    Shared { rank: u32 },
    /// Asked for and refused; the token is the refusal reason. The settle
    /// gate then carries residency alone.
    Refused(&'static str),
}

impl WarmPolicy {
    /// The production serving warm policy: unpaced sequential warm with page
    /// locking requested (`plan` decides whether the host's `RLIMIT_MEMLOCK`
    /// and free memory can carry the lock).
    #[must_use]
    pub const fn default_serving() -> Self {
        Self {
            bytes_per_second: DEFAULT_WARM_MIB_PER_SECOND << 20,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: PageLock::Requested,
        }
    }

    /// The budget as the boot line prints it (MiB/s, `unpaced` for zero).
    #[must_use]
    pub fn budget_label(&self) -> String {
        if self.bytes_per_second == 0 {
            "unpaced".to_string()
        } else {
            format!("{} MiB/s", self.bytes_per_second >> 20)
        }
    }
}

/// What a boot decided about warming its Engram row source.
#[derive(Debug)]
pub enum WarmPlan {
    /// The boot opens no Engram row source: nothing to warm, and no series.
    Absent,
    /// A row source exists and the warm is off or refused. The token names why:
    /// `off`, `mbps`, `direct`, `memory` or `no-tables`.
    Skipped(&'static str),
    /// The warm the boot starts as soon as it has the row sources.
    Planned(EngramResidentWarm),
}

impl WarmPlan {
    /// Total bytes the plan would read (zero unless planned).
    #[must_use]
    pub fn planned_bytes(&self) -> u64 {
        match self {
            WarmPlan::Planned(warm) => warm.total_bytes(),
            _ => 0,
        }
    }

    /// The policy a planned warm runs under.
    #[must_use]
    pub fn policy(&self) -> Option<WarmPolicy> {
        match self {
            WarmPlan::Planned(warm) => Some(warm.policy()),
            _ => None,
        }
    }

    /// The boot line's short description: a planned pass names its budget, a
    /// skipped one names why, and an absent one says so. A skip must never
    /// print as an explicit operator `off`.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            WarmPlan::Planned(warm) => warm.policy().budget_label(),
            WarmPlan::Skipped(reason) => format!("skipped ({reason})"),
            WarmPlan::Absent => "absent".to_string(),
        }
    }
}

/// The pass's state, for `/metrics` and the boot log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarmState {
    Running,
    /// Every plane was read and the settle gate found no evicted page.
    Done,
    Cancelled,
    Failed,
    /// Every plane was read, but pages were still evicted after
    /// [`SETTLE_ROUNDS`] re-populations (`unsettled_bytes` says how many).
    /// Terminal like `done`, and never reported as it: a request that
    /// hashes to an evicted window still takes a major fault.
    Unsettled,
}

impl WarmState {
    /// The metrics token.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            WarmState::Running => "running",
            WarmState::Done => "done",
            WarmState::Cancelled => "cancelled",
            WarmState::Failed => "failed",
            WarmState::Unsettled => "unsettled",
        }
    }

    fn wire(self) -> u8 {
        match self {
            WarmState::Running => 0,
            WarmState::Done => 1,
            WarmState::Cancelled => 2,
            WarmState::Failed => 3,
            WarmState::Unsettled => 4,
        }
    }

    fn from_wire(value: u8) -> Self {
        match value {
            1 => WarmState::Done,
            2 => WarmState::Cancelled,
            3 => WarmState::Failed,
            4 => WarmState::Unsettled,
            _ => WarmState::Running,
        }
    }
}

/// What the pass has done, and how much of the row source the page cache
/// holds right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentSnapshot {
    pub total_bytes: u64,
    pub warmed_bytes: u64,
    /// Resident bytes sampled from the mapping the request path reads.
    pub resident_bytes: u64,
    pub locked_bytes: u64,
    /// Settle-gate scans that found an evicted window and re-populated it
    /// (0 when the pass's pages were all still resident at the end).
    pub settle_rounds: u64,
    /// Bytes the settle gate re-populated, summed over its rounds.
    pub rewarmed_bytes: u64,
    /// Bytes of plane windows still holding an evicted page after the last
    /// settle scan (window granularity, [`WARM_CHUNK_BYTES`]). A `done` pass
    /// has zero; a nonzero count ends the pass `unsettled` (or `cancelled`
    /// when a cancel stopped the gate).
    pub unsettled_bytes: u64,
    pub state: WarmState,
}

impl ResidentSnapshot {
    /// Whether the pass finished with every page resident.
    #[must_use]
    pub fn done(&self) -> bool {
        self.state == WarmState::Done
    }
}

/// What one `run` did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarmReport {
    pub snapshot: ResidentSnapshot,
    pub elapsed: Duration,
    /// The failure that stopped the pass, when its state is `Failed`.
    pub error: Option<String>,
    /// Why page locking stopped mid-pass, when it did. Residency is the fix;
    /// the lock is an optimisation and never fails the pass.
    pub lock_error: Option<String>,
}

/// The boot's paced pass over the mapped Engram weight planes.
#[derive(Debug)]
pub struct EngramResidentWarm {
    planes: Vec<WarmPlane>,
    total_bytes: u64,
    policy: WarmPolicy,
    /// The instant [`Self::run`] started the pass. Planned when the boot opens
    /// the row sources and started in the background from the same site: the
    /// budget and the progress cadence are measured from here, not from `new`,
    /// so a plan-to-pass gap cannot erase the debt.
    started: std::sync::OnceLock<Instant>,
    warmed: AtomicU64,
    locked: AtomicU64,
    resident: AtomicU64,
    sampled_ms: AtomicU64,
    /// Test-only hooks, boxed so they do not grow [`WarmPlan`].
    #[cfg(test)]
    hooks: Box<TestHooks>,
    state: AtomicU8,
    cancel: AtomicBool,
    /// Set by the first failed `mlock`; page locking is a best-effort half.
    lock_stopped: AtomicBool,
    lock_error: std::sync::Mutex<Option<String>>,
    /// This warm's share of the process-wide [`LOCK_RESERVED`] and
    /// [`LOCK_HELD`]: its planes when [`plan`] admitted the lock, shrunk to
    /// what it locked once locking stops, and released when the last warm
    /// holding it drops. A [`PageLock::Shared`] warm holds its owner's, so the
    /// owner's locked mappings outlive the owner while a sharer serves.
    /// [`LOCK_ADMISSION`]'s entry for the owner holds it weakly.
    lock_hold: std::sync::Arc<LockHold>,
    settle_rounds: AtomicU64,
    rewarmed: AtomicU64,
    unsettled: AtomicU64,
}

/// Test-only hooks of an [`EngramResidentWarm`].
#[cfg(test)]
#[derive(Debug, Default)]
struct TestHooks {
    /// A logical clock advanced only by the pacing loop's requested sleeps.
    pacing_clock: Option<std::sync::Mutex<Instant>>,
    /// Observe what `/health` can see immediately before the final sample is published.
    before_final_publish: Option<fn(&EngramResidentWarm)>,
    /// A file whose pages the pass drops (`MappedWeights::evict`) between its
    /// last chunk and the settle gate, modelling the kernel reclaiming an
    /// unlocked plane.
    evict_before_settle: std::sync::Mutex<Option<std::fs::File>>,
    /// Drop the pages again before every later settle scan too: a host that
    /// keeps evicting faster than the gate re-populates.
    evict_every_scan: AtomicBool,
    /// Cancel the pass as the gate starts re-populating.
    cancel_in_settle: AtomicBool,
    /// The evicted bytes the gate's first scan then found.
    evicted_at_settle: AtomicU64,
    /// Number of `MappedWeights::lock` / `lock_onfault` syscalls issued by this pass.
    lock_calls: AtomicU64,
    /// Optional test override for the parallel `mlock` batch size (0 = default).
    mlock_batch_bytes: AtomicU64,
    /// Number of full-plane `mincore` settle-scan passes actually executed.
    settle_scans: AtomicU64,
    /// Force skipping `mlock2(MLOCK_ONFAULT)` to test frontier `mlock` fallback.
    force_onfault_fallback: AtomicBool,
}

impl EngramResidentWarm {
    /// A warm over `planes` under `policy`.
    #[must_use]
    pub fn new(planes: Vec<WarmPlane>, policy: WarmPolicy) -> Self {
        let total_bytes = planes.iter().map(|plane| plane.bytes).sum();
        Self {
            planes,
            total_bytes,
            policy,
            started: std::sync::OnceLock::new(),
            warmed: AtomicU64::new(0),
            locked: AtomicU64::new(0),
            resident: AtomicU64::new(0),
            sampled_ms: AtomicU64::new(0),
            #[cfg(test)]
            hooks: Box::default(),
            state: AtomicU8::new(WarmState::Running.wire()),
            cancel: AtomicBool::new(false),
            lock_stopped: AtomicBool::new(false),
            lock_error: std::sync::Mutex::new(None),
            lock_hold: std::sync::Arc::default(),
            settle_rounds: AtomicU64::new(0),
            rewarmed: AtomicU64::new(0),
            unsettled: AtomicU64::new(0),
        }
    }

    /// Total bytes of weight plane the pass covers.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// The pacing and lock policy.
    #[must_use]
    pub fn policy(&self) -> WarmPolicy {
        self.policy
    }

    /// The number of planes (one per Engram table).
    #[must_use]
    pub fn planes(&self) -> usize {
        self.planes.len()
    }

    /// Whether every plane of `other` is the same mapping as one of this
    /// warm's.
    ///
    /// Page-table entries belong to the mapping, not to the file extent: two
    /// ranks in one process each open their own `mmap` of the same package
    /// shard, so each rank's pass is real work. Only a repeated plan over the
    /// **same** mapping (`Arc<MappedPlane>` identity) is redundant; a second
    /// mapping of the same bytes still needs its own entries installed.
    #[must_use]
    pub fn covers(&self, other: &EngramResidentWarm) -> bool {
        other.planes.iter().all(|plane| {
            self.planes.iter().any(|mine| {
                mine.mapped.same_mapping(&plane.mapped)
                    && mine.offset == plane.offset
                    && mine.bytes == plane.bytes
            })
        })
    }

    /// Whether this warm is [`PageLock::Shared`] and every one of its planes
    /// shares the exact `Arc<MappedPlane>` already owned and locked by the
    /// [`PageLock::On`] pass.
    ///
    /// When ranks reuse one read-only weight mapping, only the lock-owning pass
    /// needs to walk and `mlock` its PTEs; skipping a `Shared` pass over the
    /// exact same mapping prevents it from shadowing the owner if it arrives at
    /// `start()` first.
    #[must_use]
    pub fn shares_lock_owner_mapping(&self) -> bool {
        if !matches!(self.policy.page_lock, PageLock::Shared { .. }) {
            return false;
        }
        !self.planes.is_empty()
            && self.planes.iter().all(|plane| {
                self.lock_hold
                    ._maps
                    .iter()
                    .any(|owner| owner.same_mapping(&plane.mapped))
            })
    }

    /// Ask the pass to stop at its next chunk boundary. Idempotent.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
        for plane in &self.planes {
            plane.mapped.notify_foreground_waiters();
        }
    }

    /// Yield while any plane in this warm pass has an active foreground
    /// request gather (`!populated`), so background sequential NVMe reads
    /// never starve live random page faults behind a saturated disk queue.
    fn wait_for_foreground(&self) {
        if !self
            .planes
            .iter()
            .any(|plane| plane.mapped.has_foreground())
        {
            return;
        }
        while !self.cancel.load(Ordering::Acquire) {
            let mut waited = false;
            for plane in &self.planes {
                if plane.mapped.has_foreground() {
                    plane.mapped.wait_while_foreground(&self.cancel);
                    waited = true;
                }
            }
            if !waited {
                break;
            }
        }
    }

    /// The pass's state and progress. Residency is sampled from the mappings,
    /// at most once per [`RESIDENT_SAMPLE_MS`].
    #[must_use]
    pub fn snapshot(&self) -> ResidentSnapshot {
        let now = self
            .started
            .get()
            .map_or(0, |started| started.elapsed().as_millis() as u64);
        let sampled = self.sampled_ms.load(Ordering::Acquire);
        if sampled == 0 || now.saturating_sub(sampled) >= RESIDENT_SAMPLE_MS {
            // Two scrapers may race here; both compute the same value from the
            // mappings, and the store is idempotent.
            let resident = self.sample_resident();
            self.sampled_ms.store(now.max(1), Ordering::Release);
            self.resident.store(resident, Ordering::Release);
        }
        self.snapshot_with(
            self.resident.load(Ordering::Acquire),
            WarmState::from_wire(self.state.load(Ordering::Acquire)),
        )
    }

    /// The counters as one snapshot, with the caller's residency and state.
    fn snapshot_with(&self, resident_bytes: u64, state: WarmState) -> ResidentSnapshot {
        ResidentSnapshot {
            total_bytes: self.total_bytes,
            warmed_bytes: self.warmed.load(Ordering::Acquire),
            resident_bytes,
            locked_bytes: self.locked.load(Ordering::Acquire),
            settle_rounds: self.settle_rounds.load(Ordering::Acquire),
            rewarmed_bytes: self.rewarmed.load(Ordering::Acquire),
            unsettled_bytes: self.unsettled.load(Ordering::Acquire),
            state,
        }
    }

    /// The last published state and progress, without sampling the mappings.
    ///
    /// [`Self::snapshot`] is for the pass itself and a `/metrics` scrape: it
    /// walks up to 4,096 page-table windows per mapped plane when its 1 s
    /// cache is stale. A liveness probe must not pay that walk, so `/health`
    /// reads this instead. The pass publishes a sample when it starts, at
    /// every progress report (every [`PROGRESS_REPORT`]) and when it ends, so
    /// `state` is current and `resident_bytes` is at most one report old.
    #[must_use]
    pub fn published_snapshot(&self) -> ResidentSnapshot {
        // Read the state first: the pass stores its final resident sample
        // before the terminal state, so an Acquire load that sees the terminal
        // state also sees that sample in the fields read after it.
        let state = WarmState::from_wire(self.state.load(Ordering::Acquire));
        self.snapshot_with(self.resident.load(Ordering::Acquire), state)
    }

    /// Run the pass to completion, cancellation or failure. Blocking; the boot
    /// calls it on its own thread, before the front answers `/health`.
    /// `on_progress` is called at most once per [`PROGRESS_REPORT`] and once at
    /// the end.
    pub fn run(&self, mut on_progress: impl FnMut(&ResidentSnapshot)) -> WarmReport {
        // The pass may start long after `new`: take the pacing clock here so
        // the budget is measured over the pass, not over the boot.
        let now = Instant::now;
        #[cfg(test)]
        let now = || match &self.hooks.pacing_clock {
            Some(clock) => *clock.lock().unwrap(),
            None => now(),
        };
        let start = *self.started.get_or_init(now);
        // Publish the first sample before the walk: `/health` answers from the
        // published value, so a probe during the pass still reports what the
        // mapping holds without walking it on the probe's thread.
        let _ = self.snapshot();
        let mut error = None;
        let state = match self.walk(start, &mut on_progress) {
            // A cancel that lands after the last chunk still read everything:
            // the settle gate then decides between done and cancelled rather
            // than a cancelled state that claims a full byte count.
            Ok(())
                if self.cancel.load(Ordering::Acquire)
                    && self.warmed.load(Ordering::Acquire) < self.total_bytes =>
            {
                WarmState::Cancelled
            }
            Ok(()) => match self.settle() {
                Ok(WarmState::Done) => {
                    // Publish only a mapping the planned extent covers in
                    // full: `WarmPlane` is public, and a caller can name fewer
                    // bytes than its mapping holds. The row source reads the
                    // mapping's rows, so a short extent cannot vouch for them.
                    let all_full_extents = self
                        .planes
                        .iter()
                        .all(|plane| plane.bytes == plane.mapped.len());
                    let fully_locked_owner = self.policy.page_lock == PageLock::On
                        && !self.lock_stopped.load(Ordering::Acquire)
                        && self.locked.load(Ordering::Acquire) == self.total_bytes
                        && all_full_extents;
                    for plane in &self.planes {
                        if plane.bytes == plane.mapped.len() {
                            plane.mapped.mark_populated();
                            if fully_locked_owner {
                                plane.mapped.mark_locked();
                            } else if matches!(self.policy.page_lock, PageLock::Shared { .. }) {
                                plane.mapped.attach_shared_lock(std::sync::Arc::clone(
                                    &self.lock_hold.complete_lock,
                                ));
                            }
                        }
                    }
                    if fully_locked_owner {
                        self.lock_hold.complete_lock.store(true, Ordering::Release);
                    }
                    WarmState::Done
                }
                // `unsettled` or `cancelled`: an evicted page is still in the
                // mapping, so the row source keeps its cache in front of it.
                Ok(state) => state,
                Err(failure) => {
                    error = Some(failure);
                    WarmState::Failed
                }
            },
            Err(failure) => {
                error = Some(failure);
                WarmState::Failed
            }
        };
        // Whatever the pass did not lock is no longer reserved: another
        // rank's admission may use it.
        self.shrink_lock_reservation();
        // A shared lock that stopped short pins nothing for this rank either:
        // report it instead of trusting it.
        if let PageLock::Shared { rank } = self.policy.page_lock {
            if !self.lock_hold.pinned.load(Ordering::Acquire) {
                self.lock_error
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .get_or_insert_with(|| {
                        format!("rank {rank}'s page lock stopped short; these pages are not locked")
                    });
            }
        }
        // Publish the pass's own result before the terminal state word:
        // `/health` reads both from the published snapshot, so a reader that
        // observes `done` must also observe the value this final sample
        // computed, never the previous pass's sample.
        let resident = self.sample_resident();
        #[cfg(test)]
        if let Some(observe) = self.hooks.before_final_publish {
            observe(self);
        }
        self.resident.store(resident, Ordering::Release);
        self.state.store(state.wire(), Ordering::Release);
        // Sampled now so the boot log reports the pass's own result without
        // waiting for a scrape.
        let snapshot = self.snapshot_with(resident, state);
        on_progress(&snapshot);
        WarmReport {
            snapshot,
            elapsed: start.elapsed(),
            error,
            lock_error: self
                .lock_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take(),
        }
    }

    /// The settle gate between the last chunk and `done`.
    ///
    /// The walk reads 45.78 GiB per rank in file order; on an unlocked plane
    /// the kernel can evict its early windows before the walk reaches the end
    /// (the c45205 receipt: 43.06 of 45.78 GiB resident at `done`). Every
    /// such page is a major fault on the mailbox worker of the first request
    /// that hashes to it, because a populated mapping bypasses the row cache.
    /// The gate scans every plane's `mincore` bits in [`WARM_CHUNK_BYTES`]
    /// windows and re-populates each window holding an evicted page, up to
    /// [`SETTLE_ROUNDS`] times. It returns the pass's terminal state:
    ///
    /// * `Done` when a scan finds every page resident;
    /// * `Unsettled` when the last allowed scan still finds an evicted page
    ///   (published as `unsettled_bytes`);
    /// * `Cancelled` when a cancel lands while pages are still evicted — a
    ///   shutdown must not publish `done` over a half-run gate.
    ///
    /// A fully locked plane (`PageLock::On` with every byte populated and
    /// pinned without error) cannot lose a page to reclaim, so the gate skips
    /// the redundant full-plane `mincore` scan and returns `Done` immediately.
    fn settle(&self) -> std::result::Result<WarmState, String> {
        #[cfg(test)]
        let has_test_evict = self
            .hooks
            .evict_before_settle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some();
        #[cfg(not(test))]
        let has_test_evict = false;

        if !has_test_evict
            && self.policy.page_lock == PageLock::On
            && !self.lock_stopped.load(Ordering::Acquire)
            && self.warmed.load(Ordering::Acquire) == self.total_bytes
            && self.locked.load(Ordering::Acquire) == self.total_bytes
        {
            self.unsettled.store(0, Ordering::Release);
            return Ok(WarmState::Done);
        }

        let window = self.policy.chunk_bytes.max(1);
        let scan_window = MappedWeights::evict_window_bytes(window);
        let max_workers = if self.policy.bytes_per_second == 0 {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .clamp(1, MAX_WARM_WORKERS)
        } else {
            1
        };
        let mut rounds = 0u64;
        loop {
            #[cfg(test)]
            self.hooks.settle_scans.fetch_add(1, Ordering::AcqRel);
            #[cfg(test)]
            self.evict_for_test(rounds == 0)?;
            let evicted: Vec<(usize, Vec<(u64, u64)>)> = if max_workers >= 2 {
                // Build window-aligned scan slices across all planes so even a
                // single large plane fans `mincore` across up to 8 cores.
                let mut tasks: Vec<(usize, u64, u64)> = Vec::new();
                for (index, plane) in self.planes.iter().enumerate() {
                    if plane.bytes == 0 {
                        continue;
                    }
                    let windows_in_plane = plane.bytes.div_ceil(scan_window);
                    let slices = if windows_in_plane >= 8 {
                        let target = if self.planes.len() == 1 {
                            max_workers
                        } else {
                            (max_workers / self.planes.len()).max(1)
                        };
                        target.min(usize::try_from(windows_in_plane).unwrap_or(target))
                    } else {
                        1
                    };
                    let per_slice_windows = windows_in_plane.div_ceil(slices as u64).max(1);
                    let slice_bytes = per_slice_windows.saturating_mul(scan_window);
                    let mut start = 0u64;
                    while start < plane.bytes {
                        let end = start.saturating_add(slice_bytes).min(plane.bytes);
                        tasks.push((index, start, end));
                        start = end;
                    }
                }
                if tasks.len() >= 2 {
                    let workers = max_workers.min(tasks.len());
                    let next_task = AtomicUsize::new(0);
                    let results: Vec<std::sync::Mutex<Vec<(u64, u64)>>> = (0..tasks.len())
                        .map(|_| std::sync::Mutex::new(Vec::new()))
                        .collect();
                    let run_scan = || loop {
                        let idx = next_task.fetch_add(1, Ordering::Relaxed);
                        if idx >= tasks.len() {
                            break;
                        }
                        let (plane_idx, start, end) = tasks[idx];
                        let plane = &self.planes[plane_idx];
                        let found: Vec<(u64, u64)> = plane
                            .mapped
                            .evicted_windows_range(start, end, window)
                            .into_iter()
                            .filter(|&(offset, _)| offset < plane.bytes)
                            .map(|(offset, len)| (offset, len.min(plane.bytes - offset)))
                            .collect();
                        *results[idx]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = found;
                    };
                    std::thread::scope(|scope| {
                        for _ in 1..workers {
                            scope.spawn(run_scan);
                        }
                        run_scan();
                    });
                    let mut by_plane: Vec<Vec<(u64, u64)>> =
                        (0..self.planes.len()).map(|_| Vec::new()).collect();
                    for ((plane_idx, _, _), cell) in tasks.iter().zip(results) {
                        let mut found = cell
                            .into_inner()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        by_plane[*plane_idx].append(&mut found);
                    }
                    by_plane.into_iter().enumerate().collect()
                } else {
                    self.planes
                        .iter()
                        .enumerate()
                        .map(|(index, plane)| {
                            let windows = plane
                                .mapped
                                .evicted_windows(window)
                                .into_iter()
                                .filter(|&(offset, _)| offset < plane.bytes)
                                .map(|(offset, len)| (offset, len.min(plane.bytes - offset)))
                                .collect();
                            (index, windows)
                        })
                        .collect()
                }
            } else {
                self.planes
                    .iter()
                    .enumerate()
                    .map(|(index, plane)| {
                        let windows = plane
                            .mapped
                            .evicted_windows(window)
                            .into_iter()
                            .filter(|&(offset, _)| offset < plane.bytes)
                            .map(|(offset, len)| (offset, len.min(plane.bytes - offset)))
                            .collect();
                        (index, windows)
                    })
                    .collect()
            };
            let bytes: u64 = evicted
                .iter()
                .flat_map(|(_, windows)| windows.iter().map(|&(_, len)| len))
                .sum();
            self.unsettled.store(bytes, Ordering::Release);
            #[cfg(test)]
            if rounds == 0 {
                self.hooks.evicted_at_settle.store(bytes, Ordering::Release);
            }
            if bytes == 0 {
                return Ok(WarmState::Done);
            }
            if self.cancel.load(Ordering::Acquire) {
                return Ok(WarmState::Cancelled);
            }
            if rounds == SETTLE_ROUNDS {
                return Ok(WarmState::Unsettled);
            }
            rounds += 1;
            self.settle_rounds.store(rounds, Ordering::Release);
            #[cfg(test)]
            if self.hooks.cancel_in_settle.load(Ordering::Acquire) {
                self.cancel();
            }
            if self.cancel.load(Ordering::Acquire) {
                return Ok(WarmState::Cancelled);
            }

            // Coalesce contiguous evicted windows per plane up to 4x window
            // (16 MiB at default 4 MiB chunk), then interleave across planes
            // so parallel workers spread across distinct files and VMAs.
            let max_span = window.saturating_mul(4).max(window);
            let mut per_plane_spans: Vec<(usize, Vec<(u64, u64)>)> =
                Vec::with_capacity(evicted.len());
            let mut max_len = 0usize;
            for (index, windows) in &evicted {
                if windows.is_empty() {
                    continue;
                }
                let mut merged: Vec<(u64, u64)> = Vec::new();
                for &(offset, len) in windows {
                    if len == 0 {
                        continue;
                    }
                    if let Some((prev_off, prev_len)) = merged.last_mut() {
                        if prev_off.saturating_add(*prev_len) == offset
                            && prev_len.saturating_add(len) <= max_span
                        {
                            *prev_len += len;
                            continue;
                        }
                    }
                    merged.push((offset, len));
                }
                max_len = max_len.max(merged.len());
                if !merged.is_empty() {
                    per_plane_spans.push((*index, merged));
                }
            }
            let mut spans: Vec<(usize, u64, u64)> = Vec::new();
            for s in 0..max_len {
                for (index, plane_spans) in &per_plane_spans {
                    if let Some(&(offset, len)) = plane_spans.get(s) {
                        spans.push((*index, offset, len));
                    }
                }
            }

            if max_workers >= 2 && spans.len() >= 2 {
                let workers = max_workers.min(spans.len());
                let next_span = AtomicUsize::new(0);
                let failed = AtomicBool::new(false);
                let first_error: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
                let run_rewarm = || {
                    while !self.cancel.load(Ordering::Acquire) && !failed.load(Ordering::Acquire) {
                        let idx = next_span.fetch_add(1, Ordering::Relaxed);
                        if idx >= spans.len() {
                            break;
                        }
                        let (plane_idx, offset, len) = spans[idx];
                        let mut sub = 0u64;
                        while sub < len {
                            if self.cancel.load(Ordering::Acquire) || failed.load(Ordering::Acquire)
                            {
                                break;
                            }
                            self.wait_for_foreground();
                            if self.cancel.load(Ordering::Acquire) || failed.load(Ordering::Acquire)
                            {
                                break;
                            }
                            let step = window.min(len - sub);
                            let sub_off = offset + sub;
                            self.planes[plane_idx].mapped.willneed(sub_off, step);
                            if let Err(error) =
                                self.planes[plane_idx].mapped.populate(sub_off, step)
                            {
                                failed.store(true, Ordering::Release);
                                let mut slot = first_error
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if slot.is_none() {
                                    *slot = Some(format!("table {plane_idx} settle: {error}"));
                                }
                                break;
                            }
                            sub += step;
                            self.rewarmed.fetch_add(step, Ordering::AcqRel);
                        }
                    }
                };
                std::thread::scope(|scope| {
                    for _ in 1..workers {
                        scope.spawn(run_rewarm);
                    }
                    run_rewarm();
                });
                if let Some(error) = first_error
                    .into_inner()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                {
                    return Err(error);
                }
                if self.cancel.load(Ordering::Acquire) {
                    return Ok(WarmState::Cancelled);
                }
            } else {
                for &(plane_idx, offset, len) in &spans {
                    let mut sub = 0u64;
                    while sub < len {
                        if self.cancel.load(Ordering::Acquire) {
                            return Ok(WarmState::Cancelled);
                        }
                        self.wait_for_foreground();
                        if self.cancel.load(Ordering::Acquire) {
                            return Ok(WarmState::Cancelled);
                        }
                        let step = window.min(len - sub);
                        let sub_off = offset + sub;
                        self.planes[plane_idx].mapped.willneed(sub_off, step);
                        self.planes[plane_idx]
                            .mapped
                            .populate(sub_off, step)
                            .map_err(|error| format!("table {plane_idx} settle: {error}"))?;
                        sub += step;
                        self.rewarmed.fetch_add(step, Ordering::AcqRel);
                    }
                }
            }
        }
    }

    /// The settle tests' stand-in for the kernel: drop every plane's pages
    /// before the gate's first scan, and before each later one when the test
    /// asks for a host that keeps evicting.
    #[cfg(test)]
    fn evict_for_test(&self, first_scan: bool) -> std::result::Result<(), String> {
        if !first_scan && !self.hooks.evict_every_scan.load(Ordering::Acquire) {
            return Ok(());
        }
        let file = self
            .hooks
            .evict_before_settle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(file) = file.as_ref() {
            for plane in &self.planes {
                plane
                    .mapped
                    .evict(file)
                    .map_err(|error| error.to_string())?;
            }
        }
        Ok(())
    }

    /// Mark this warm as holding a `bytes` reservation of the process-wide
    /// lock budget; [`plan`] calls it once, under [`LOCK_ADMISSION`].
    fn hold_lock_reservation(&self, bytes: u64) {
        LOCK_RESERVED.fetch_add(bytes, Ordering::AcqRel);
        self.lock_hold.reserved.fetch_add(bytes, Ordering::AcqRel);
    }

    /// Return the reserved bytes this warm did not (and now will not) lock.
    /// A lock that stopped short no longer pins every plane, so no later rank
    /// may share it. Runs on the pass's thread or on drop, and never for a
    /// sharer: its hold is the owner's, which it does not lock into.
    fn shrink_lock_reservation(&self) {
        if matches!(self.policy.page_lock, PageLock::Shared { .. }) {
            return;
        }
        let locked = self.locked.load(Ordering::Acquire);
        let held = self.lock_hold.reserved.load(Ordering::Acquire);
        if held > locked {
            self.lock_hold.pinned.store(false, Ordering::Release);
            self.lock_hold.reserved.store(locked, Ordering::Release);
            release(&LOCK_RESERVED, held - locked);
        }
    }

    fn walk(
        &self,
        started: Instant,
        on_progress: &mut impl FnMut(&ResidentSnapshot),
    ) -> std::result::Result<(), String> {
        let chunk = self.policy.chunk_bytes.max(1);
        let mut plane_chunks = Vec::with_capacity(self.planes.len());
        let mut total_chunks = 0u64;
        for plane in &self.planes {
            plane.mapped.advise_hugepage();
            let count = plane.bytes.div_ceil(chunk);
            plane_chunks.push(count);
            total_chunks += count;
        }
        if total_chunks == 0 {
            return Ok(());
        }
        // Keep every mapped plane on `MADV_RANDOM` (`VM_RAND_READ`) for the
        // entire walk so any live request arriving mid-warm never pays
        // `VM_SEQ_READ` sequential read amplification (up to 64x) on scattered
        // 256-byte row faults. Sequential throughput for the walk itself comes
        // from per-chunk `MADV_WILLNEED` immediately before
        // `MADV_POPULATE_READ`, which issues large-folio readahead for the
        // warm chunk without flipping VMA flags.
        for plane in &self.planes {
            plane.mapped.advise_random();
        }
        let workers = if self.policy.bytes_per_second == 0 && total_chunks >= 2 {
            std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(1)
                .clamp(1, MAX_WARM_WORKERS)
                .min(total_chunks as usize)
        } else {
            1
        };
        if workers <= 1 {
            let mut next_report = PROGRESS_REPORT;
            for (index, plane) in self.planes.iter().enumerate() {
                let mut done = 0u64;
                while done < plane.bytes {
                    if self.cancel.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    self.wait_for_foreground();
                    if self.cancel.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    let step = chunk.min(plane.bytes - done);
                    plane.mapped.willneed(done, step);
                    // On a single-worker locked pass, `mlock` faults and pins
                    // the range in one PTE walk; only a lock refusal falls back
                    // to `populate` so residency is still established.
                    let locked_in_one_pass = self.policy.page_lock == PageLock::On
                        && !self.lock_stopped.load(Ordering::Acquire)
                        && self.try_lock_and_populate_range(plane, done, step);
                    if !locked_in_one_pass {
                        plane
                            .mapped
                            .populate(done, step)
                            .map_err(|error| format!("table {index}: {error}"))?;
                    }
                    done += step;
                    self.warmed.fetch_add(step, Ordering::AcqRel);
                    self.wait_for_the_budget(started);
                    if started.elapsed() >= next_report {
                        next_report += PROGRESS_REPORT;
                        on_progress(&self.snapshot());
                    }
                }
            }
            return Ok(());
        }

        // Partition contiguous chunk ranges per worker (each worker walks its
        // own slice sequentially, keeping kernel readahead intact and spreading
        // workers across separate planes/VMAs instead of contending on one PMD).
        // Scale stripe width up to `MAX_STRIPE_CHUNKS` (64 MiB at 4 MiB chunks)
        // while still guaranteeing every active worker at least one stripe on
        // smaller planes.
        let stripe = (total_chunks / (workers as u64)).clamp(1, MAX_STRIPE_CHUNKS);
        let stripe_bytes = chunk.saturating_mul(stripe);
        let worker_spans: Vec<(usize, usize, u64, u64)> = {
            let mut all_chunks: Vec<(usize, usize, u64, u64)> =
                Vec::with_capacity(usize::try_from(total_chunks).unwrap_or(0).min(131_072));
            // Interleave coarse stripes across planes when multiple planes exist
            // so workers touch distinct mappings concurrently while keeping
            // sequential readahead within each stripe.
            let max_stripes = plane_chunks
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                .div_ceil(stripe);
            for s in 0..max_stripes {
                let s_idx = usize::try_from(s).unwrap_or(usize::MAX);
                for (index, &count) in plane_chunks.iter().enumerate() {
                    let start_c = s.saturating_mul(stripe);
                    if start_c >= count {
                        continue;
                    }
                    let end_c = start_c.saturating_add(stripe).min(count);
                    let offset = start_c.saturating_mul(chunk);
                    let end_bytes = end_c.saturating_mul(chunk).min(self.planes[index].bytes);
                    all_chunks.push((index, s_idx, offset, end_bytes - offset));
                }
            }
            all_chunks
        };
        if self.cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let total_stripes = worker_spans.len();
        let active_workers = workers.min(total_stripes).max(1);
        let next_stripe = AtomicU64::new(0);
        let failed = AtomicBool::new(false);
        let first_error: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

        // Preferred single-pass parallel path for `PageLock::On`: arm each
        // non-empty plane once with `mlock2(MLOCK_ONFAULT)` (`~O(1)`, sets
        // `VM_LOCKED | VM_LOCKONFAULT` without faulting), then let all parallel
        // workers run `MADV_POPULATE_READ` under shared `mmap_read_lock` to
        // fault, install PTEs, and pin into Linux's unevictable LRU in ONE pass
        // with zero `mmap_write_lock` stalls and zero second PTE walk.
        //
        // On kernels/seccomp policies without `mlock2` or a tight
        // `RLIMIT_MEMLOCK` that rejects the full plane upfront, roll back any
        // armed planes and fall back cleanly to the frontier-batched `mlock(2)`
        // scheduler below so partial limits and `lock_error` behave identically.
        struct OnfaultGuard<'a> {
            warm: &'a EngramResidentWarm,
            armed_planes: Vec<usize>,
            armed_bytes: u64,
            populated: &'a AtomicU64,
            rollback_on_drop: bool,
        }
        impl Drop for OnfaultGuard<'_> {
            fn drop(&mut self) {
                if !self.rollback_on_drop {
                    return;
                }
                for &idx in &self.armed_planes {
                    let plane = &self.warm.planes[idx];
                    let _ = plane.mapped.unlock(0, plane.bytes);
                }
                let pop = self.populated.load(Ordering::Acquire);
                release(&LOCK_ONFAULT_ARMED, self.armed_bytes.saturating_sub(pop));
                release(&self.warm.locked, pop);
                release(&self.warm.lock_hold.locked, pop);
                release(&LOCK_HELD, pop);
            }
        }

        // Fallback: batch `mlock` along each plane's contiguous populated
        // frontier in `MLOCK_BATCH_BYTES` (256 MiB) spans and drain them from
        // at most one worker at a time without blocking sibling workers'
        // parallel `MADV_POPULATE_READ` passes.
        struct PlaneLockFrontier {
            done: Vec<bool>,
            next_ready_stripe: usize,
            locked_end: u64,
            plane_bytes: u64,
            stripe_bytes: u64,
        }
        struct LockScheduler {
            planes: Vec<PlaneLockFrontier>,
            pending: VecDeque<(usize, u64, u64)>,
            draining: bool,
        }
        struct DrainGuard<'a> {
            sched: &'a std::sync::Mutex<LockScheduler>,
            armed: bool,
        }
        impl Drop for DrainGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    let mut state = self
                        .sched
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    state.draining = false;
                }
            }
        }
        #[cfg(test)]
        let mlock_batch_bytes = match self.hooks.mlock_batch_bytes.load(Ordering::Acquire) {
            0 => MLOCK_BATCH_BYTES,
            v => v,
        };
        #[cfg(not(test))]
        let mlock_batch_bytes = MLOCK_BATCH_BYTES;

        #[cfg(test)]
        let allow_onfault = mlock_batch_bytes == MLOCK_BATCH_BYTES
            && !self.hooks.force_onfault_fallback.load(Ordering::Acquire);
        #[cfg(not(test))]
        let allow_onfault = true;

        let onfault_populated = AtomicU64::new(0);
        let mut armed_planes: Vec<usize> = Vec::new();
        let mut onfault_armed_bytes = 0u64;
        let onfault_active = if self.policy.page_lock == PageLock::On
            && !self.lock_stopped.load(Ordering::Acquire)
            && allow_onfault
        {
            let mut ok = true;
            for (index, plane) in self.planes.iter().enumerate() {
                if plane.bytes == 0 {
                    continue;
                }
                if plane.mapped.lock_onfault(0, plane.bytes).is_ok() {
                    armed_planes.push(index);
                    onfault_armed_bytes = onfault_armed_bytes.saturating_add(plane.bytes);
                    LOCK_ONFAULT_ARMED.fetch_add(plane.bytes, Ordering::AcqRel);
                } else {
                    for &prev in &armed_planes {
                        let prev_plane = &self.planes[prev];
                        let _ = prev_plane.mapped.unlock(0, prev_plane.bytes);
                    }
                    release(&LOCK_ONFAULT_ARMED, onfault_armed_bytes);
                    armed_planes.clear();
                    onfault_armed_bytes = 0;
                    ok = false;
                    break;
                }
            }
            if ok {
                #[cfg(test)]
                self.hooks
                    .lock_calls
                    .fetch_add(armed_planes.len() as u64, Ordering::AcqRel);
            }
            ok
        } else {
            false
        };
        let mut onfault_guard = OnfaultGuard {
            warm: self,
            armed_planes,
            armed_bytes: onfault_armed_bytes,
            populated: &onfault_populated,
            rollback_on_drop: onfault_active,
        };

        let lock_sched: Option<std::sync::Mutex<LockScheduler>> =
            if self.policy.page_lock == PageLock::On && !onfault_active {
                let frontiers = self
                    .planes
                    .iter()
                    .zip(&plane_chunks)
                    .map(|(plane, &count)| {
                        let stripes = usize::try_from(count.div_ceil(stripe)).unwrap_or(0);
                        PlaneLockFrontier {
                            done: vec![false; stripes],
                            next_ready_stripe: 0,
                            locked_end: 0,
                            plane_bytes: plane.bytes,
                            stripe_bytes,
                        }
                    })
                    .collect();
                Some(std::sync::Mutex::new(LockScheduler {
                    planes: frontiers,
                    pending: VecDeque::new(),
                    draining: false,
                }))
            } else {
                None
            };

        let run_stripe = |span_idx: usize| -> bool {
            if self.cancel.load(Ordering::Acquire) || failed.load(Ordering::Acquire) {
                return false;
            }
            let (index, stripe_in_plane, offset, len) = worker_spans[span_idx];
            let plane = &self.planes[index];
            let mut sub = 0u64;
            while sub < len {
                if self.cancel.load(Ordering::Acquire) || failed.load(Ordering::Acquire) {
                    return false;
                }
                self.wait_for_foreground();
                if self.cancel.load(Ordering::Acquire) || failed.load(Ordering::Acquire) {
                    return false;
                }
                let step = chunk.min(len - sub);
                let sub_off = offset + sub;
                plane.mapped.willneed(sub_off, step);
                if let Err(error) = plane.mapped.populate(sub_off, step) {
                    failed.store(true, Ordering::Release);
                    let mut slot = first_error
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if slot.is_none() {
                        *slot = Some(format!("table {index}: {error}"));
                    }
                    return false;
                }
                sub += step;
                self.warmed.fetch_add(step, Ordering::AcqRel);
                if onfault_active {
                    // Transfer `step` from `LOCK_ONFAULT_ARMED` to `LOCK_HELD`:
                    // subtract armed first so concurrent `HostMemory::read()` stays
                    // conservative (never under-counting `VmLck`).
                    release(&LOCK_ONFAULT_ARMED, step);
                    onfault_populated.fetch_add(step, Ordering::AcqRel);
                    self.locked.fetch_add(step, Ordering::AcqRel);
                    self.lock_hold.locked.fetch_add(step, Ordering::AcqRel);
                    LOCK_HELD.fetch_add(step, Ordering::AcqRel);
                }
            }
            if onfault_active {
                return true;
            }
            if let Some(sched) = lock_sched.as_ref() {
                if !self.lock_stopped.load(Ordering::Acquire) {
                    let first_job = {
                        let mut state = sched
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        let frontier = &mut state.planes[index];
                        if stripe_in_plane < frontier.done.len() {
                            frontier.done[stripe_in_plane] = true;
                        }
                        while frontier.next_ready_stripe < frontier.done.len()
                            && frontier.done[frontier.next_ready_stripe]
                        {
                            frontier.next_ready_stripe += 1;
                        }
                        let ready_end = (frontier.next_ready_stripe as u64)
                            .saturating_mul(frontier.stripe_bytes)
                            .min(frontier.plane_bytes);
                        if ready_end > frontier.locked_end
                            && (ready_end - frontier.locked_end >= mlock_batch_bytes
                                || frontier.next_ready_stripe == frontier.done.len())
                        {
                            let lock_off = frontier.locked_end;
                            let lock_len = ready_end - lock_off;
                            frontier.locked_end = ready_end;
                            state.pending.push_back((index, lock_off, lock_len));
                        }
                        if !state.draining {
                            if let Some(job) = state.pending.pop_front() {
                                state.draining = true;
                                Some(job)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(mut job) = first_job {
                        let mut guard = DrainGuard { sched, armed: true };
                        loop {
                            if self.cancel.load(Ordering::Acquire)
                                || failed.load(Ordering::Acquire)
                                || self.lock_stopped.load(Ordering::Acquire)
                            {
                                let mut state = sched
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                state.pending.clear();
                                state.draining = false;
                                guard.armed = false;
                                break;
                            }
                            let (p_idx, lock_off, lock_len) = job;
                            self.lock_range(&self.planes[p_idx], lock_off, lock_len);
                            let next = {
                                let mut state = sched
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if self.cancel.load(Ordering::Acquire)
                                    || failed.load(Ordering::Acquire)
                                    || self.lock_stopped.load(Ordering::Acquire)
                                {
                                    state.pending.clear();
                                    state.draining = false;
                                    guard.armed = false;
                                    None
                                } else if let Some(next_job) = state.pending.pop_front() {
                                    Some(next_job)
                                } else {
                                    state.draining = false;
                                    guard.armed = false;
                                    None
                                }
                            };
                            match next {
                                Some(next_job) => job = next_job,
                                None => break,
                            }
                        }
                    }
                }
            }
            true
        };

        let mut next_report = PROGRESS_REPORT;
        std::thread::scope(|scope| {
            for _ in 1..active_workers {
                let run_stripe = &run_stripe;
                let next_stripe = &next_stripe;
                let failed = &failed;
                scope.spawn(move || {
                    while !self.cancel.load(Ordering::Acquire) && !failed.load(Ordering::Acquire) {
                        let idx = next_stripe.fetch_add(1, Ordering::Relaxed) as usize;
                        if idx >= total_stripes {
                            break;
                        }
                        if !run_stripe(idx) {
                            break;
                        }
                    }
                });
            }
            while !self.cancel.load(Ordering::Acquire) && !failed.load(Ordering::Acquire) {
                let idx = next_stripe.fetch_add(1, Ordering::Relaxed) as usize;
                if idx >= total_stripes {
                    break;
                }
                if !run_stripe(idx) {
                    break;
                }
                if started.elapsed() >= next_report {
                    next_report += PROGRESS_REPORT;
                    on_progress(&self.snapshot());
                }
            }
        });

        if onfault_active
            && !failed.load(Ordering::Acquire)
            && onfault_populated.load(Ordering::Acquire) == onfault_armed_bytes
        {
            onfault_guard.rollback_on_drop = false;
        }
        drop(onfault_guard);

        // Flush any remaining contiguous locked tail when the walk finished
        // cleanly without cancel, error, or lock refusal.
        if let Some(sched) = lock_sched.as_ref() {
            if !self.cancel.load(Ordering::Acquire)
                && !failed.load(Ordering::Acquire)
                && !self.lock_stopped.load(Ordering::Acquire)
            {
                let remaining: Vec<(usize, u64, u64)> = {
                    let mut guard = sched
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let state = &mut *guard;
                    for (index, frontier) in state.planes.iter_mut().enumerate() {
                        let ready_end = (frontier.next_ready_stripe as u64)
                            .saturating_mul(frontier.stripe_bytes)
                            .min(frontier.plane_bytes);
                        if ready_end > frontier.locked_end {
                            let lock_off = frontier.locked_end;
                            let lock_len = ready_end - lock_off;
                            frontier.locked_end = ready_end;
                            state.pending.push_back((index, lock_off, lock_len));
                        }
                    }
                    state.pending.drain(..).collect()
                };
                for (p_idx, lock_off, lock_len) in remaining {
                    if self.cancel.load(Ordering::Acquire)
                        || self.lock_stopped.load(Ordering::Acquire)
                    {
                        break;
                    }
                    self.lock_range(&self.planes[p_idx], lock_off, lock_len);
                }
            }
        }

        match first_error
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// Lock `offset..offset+len` in one kernel pass (`mlock` faults and pins
    /// the range together). Returns `true` when the lock succeeded so the
    /// caller does not need a redundant `populate` walk; on failure, records
    /// the lock error and returns `false` so the caller still populates.
    fn try_lock_and_populate_range(&self, plane: &WarmPlane, offset: u64, len: u64) -> bool {
        #[cfg(test)]
        self.hooks.lock_calls.fetch_add(1, Ordering::AcqRel);
        if let Err(error) = plane.mapped.lock(offset, len) {
            self.lock_stopped.store(true, Ordering::Release);
            *self
                .lock_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error.to_string());
            self.shrink_lock_reservation();
            return false;
        }
        self.locked.fetch_add(len, Ordering::AcqRel);
        self.lock_hold.locked.fetch_add(len, Ordering::AcqRel);
        LOCK_HELD.fetch_add(len, Ordering::AcqRel);
        true
    }

    /// Sleep what the bytes read so far owe the budget. The wait is taken in
    /// short slices so a cancel never sits behind a long sleep; skipping the
    /// remainder would let the pass outrun its budget, so a slice never ends
    /// the wait early on its own.
    fn wait_for_the_budget(&self, started: Instant) {
        if self.policy.bytes_per_second == 0 {
            return;
        }
        let elapsed = started.elapsed();
        #[cfg(test)]
        let elapsed = match &self.hooks.pacing_clock {
            Some(clock) => clock.lock().unwrap().duration_since(started),
            None => elapsed,
        };
        let sleep = std::thread::sleep;
        #[cfg(test)]
        let sleep = |slice| match &self.hooks.pacing_clock {
            Some(clock) => *clock.lock().unwrap() += slice,
            None => sleep(slice),
        };
        let mut owed = pace_shortfall(
            self.warmed.load(Ordering::Acquire),
            self.policy.bytes_per_second,
            elapsed,
        );
        while !owed.is_zero() {
            if self.cancel.load(Ordering::Acquire) {
                return;
            }
            let slice = owed.min(Duration::from_millis(50));
            sleep(slice);
            owed -= slice;
        }
    }

    /// Lock `offset..offset+len` of a plane when the policy asked for it and
    /// the host can carry it. The first failure stops the attempt and is
    /// reported through [`WarmReport::lock_error`]: residency is the fix, the
    /// lock is an optimisation.
    fn lock_range(&self, plane: &WarmPlane, offset: u64, len: u64) {
        if self.policy.page_lock != PageLock::On || self.lock_stopped.load(Ordering::Acquire) {
            return;
        }
        #[cfg(test)]
        self.hooks.lock_calls.fetch_add(1, Ordering::AcqRel);
        if let Err(error) = plane.mapped.lock(offset, len) {
            self.lock_stopped.store(true, Ordering::Release);
            *self
                .lock_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error.to_string());
            self.shrink_lock_reservation();
            return;
        }
        self.locked.fetch_add(len, Ordering::AcqRel);
        self.lock_hold.locked.fetch_add(len, Ordering::AcqRel);
        LOCK_HELD.fetch_add(len, Ordering::AcqRel);
    }

    fn sample_resident(&self) -> u64 {
        self.planes
            .iter()
            .map(|plane| {
                // Once a plane's entire mapping is populated and `mlock(2)`-pinned
                // in RAM, the kernel cannot evict its pages; avoid issuing 4,096
                // `mincore(2)` syscalls per plane under `mmap_read_lock` on every
                // `/metrics` scrape.
                if plane.mapped.is_populated()
                    && plane.mapped.is_locked()
                    && plane.bytes == plane.mapped.len()
                {
                    plane.bytes
                } else {
                    plane.mapped.resident_bytes()
                }
            })
            .sum()
    }
}

impl Drop for EngramResidentWarm {
    /// An owner dropped before its lock finished (a plan the boot discarded,
    /// a pass that never started) pins nothing more: unpin it for the ranks
    /// still sharing it, and return what it did not lock.
    fn drop(&mut self) {
        self.shrink_lock_reservation();
    }
}

/// A warm's share of the process-wide lock counters: what [`plan`] reserved
/// for it and what it locked, plus the mappings it locked. The owner and
/// every rank sharing its lock hold one; the last to drop returns the counts
/// and unmaps the owner's mappings, which unlocks the pages and returns them
/// to `MemAvailable`.
#[derive(Debug, Default)]
struct LockHold {
    reserved: AtomicU64,
    locked: AtomicU64,
    /// `true` while the admitted lock covers (or will cover) every plane: set
    /// by [`admit`] with the lock, cleared when locking stops short. A later
    /// rank shares the lock only while it holds.
    pinned: AtomicBool,
    /// `true` strictly after the owner finishes `mlock(2)`ing 100% of every
    /// full-extent plane and until `LockHold::drop` runs (before `_maps` drops).
    /// Shared ranks observe this to skip per-gather `getrusage` syscalls once
    /// the owner's lock is complete.
    complete_lock: std::sync::Arc<AtomicBool>,
    /// The owner's mappings, held only to keep them mapped: `mlock` is per
    /// mapping, so the pages stay locked while any holder keeps them.
    _maps: Vec<MappedWeights>,
}

impl LockHold {
    fn over(maps: Vec<MappedWeights>) -> Self {
        Self {
            reserved: AtomicU64::new(0),
            locked: AtomicU64::new(0),
            pinned: AtomicBool::new(false),
            complete_lock: std::sync::Arc::new(AtomicBool::new(false)),
            _maps: maps,
        }
    }
}

impl Drop for LockHold {
    fn drop(&mut self) {
        self.complete_lock.store(false, Ordering::Release);
        release(&LOCK_RESERVED, *self.reserved.get_mut());
        release(&LOCK_HELD, *self.locked.get_mut());
    }
}

/// Subtract `bytes` from a process-wide lock counter without wrapping.
fn release(counter: &AtomicU64, bytes: u64) {
    if bytes == 0 {
        return;
    }
    let _ = counter.fetch_update(Ordering::AcqRel, Ordering::Acquire, |value| {
        Some(value.saturating_sub(bytes))
    });
}

/// The wall time a pass may have taken after reading `bytes` at `budget`
/// bytes per second.
fn pace_target(bytes: u64, budget: u64) -> Duration {
    if budget == 0 {
        return Duration::ZERO;
    }
    Duration::from_nanos((u128::from(bytes) * 1_000_000_000 / u128::from(budget)) as u64)
}

/// How much longer the pass may sleep after `bytes` in `elapsed`: the budget's
/// target time minus the time already spent.
fn pace_shortfall(bytes: u64, budget: u64, elapsed: Duration) -> Duration {
    pace_target(bytes, budget).saturating_sub(elapsed)
}

/// The bytes a warm must leave free: an eighth of what is available, at least
/// [`MIN_RESERVE_BYTES`].
#[must_use]
pub fn warm_reserve(available: u64) -> u64 {
    (available / 8).max(MIN_RESERVE_BYTES)
}

/// Whether a host can hold `bytes` of Engram weights plus its reserve. A host
/// that reports no `MemAvailable` is refused: the warm must never be the
/// reason a boot's working set is evicted.
pub fn warm_admission(bytes: u64, available: Option<u64>) -> std::result::Result<(), &'static str> {
    let Some(available) = available else {
        return Err("memory");
    };
    if available < bytes.saturating_add(warm_reserve(available)) {
        Err("memory")
    } else {
        Ok(())
    }
}

/// What the host can give a warm, read once per admission while
/// [`LOCK_ADMISSION`] is held.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemory {
    /// `MemAvailable`. It excludes pages already locked (they are
    /// unevictable); `None` refuses the warm.
    pub available: Option<u64>,
    /// The cgroup's headroom; locked pages are charged to it too.
    pub cgroup: CgroupHeadroom,
    /// The soft `RLIMIT_MEMLOCK` (`u64::MAX` with `CAP_IPC_LOCK`); `None`
    /// refuses the lock.
    pub lock_limit: Option<u64>,
    /// Bytes this process holds locked (`VmLck`), Engram's own included;
    /// `None` refuses the lock.
    pub locked_vm: Option<u64>,
}

impl HostMemory {
    /// This host and process, now.
    #[must_use]
    pub fn read() -> Self {
        Self {
            available: available_memory_bytes(),
            cgroup: cgroup_headroom(),
            lock_limit: MappedWeights::lock_limit_bytes(),
            locked_vm: locked_vm_bytes()
                .map(|vm| vm.saturating_sub(LOCK_ONFAULT_ARMED.load(Ordering::Acquire))),
        }
    }
}

/// Whether `mlock` can cover `bytes` on top of what this process already
/// reserved (`budget`) and locked: the locked-memory limit must hold every
/// reservation, every other lock the process holds and `bytes`, and the free
/// memory left after the other reservations must hold `bytes` plus the warm
/// reserve.
///
/// `host.available` and the cgroup headroom exclude pages already locked, so
/// the locked part of `budget` is added back before all of `budget.reserved`
/// is subtracted; a world whose ranks plan concurrently therefore admits the
/// same total whatever order their passes lock in. `host.locked_vm` counts
/// Engram's own locked pages too, so they are taken out of it before the
/// limit check adds the reservations.
pub fn lock_admission(
    bytes: u64,
    host: HostMemory,
    budget: LockBudget,
) -> std::result::Result<(), &'static str> {
    let (Some(limit), Some(locked_vm)) = (host.lock_limit, host.locked_vm) else {
        return Err("mlock-limit");
    };
    if host.cgroup == CgroupHeadroom::Unknown {
        return Err("mlock-cgroup");
    }
    let Some(available) = lock_available(host.available, host.cgroup) else {
        return Err("mlock-memory");
    };
    let free = available
        .saturating_add(budget.locked)
        .saturating_sub(budget.reserved);
    let other_locks = locked_vm.saturating_sub(budget.locked);
    if limit
        < other_locks
            .saturating_add(budget.reserved)
            .saturating_add(bytes)
    {
        Err("mlock-limit")
    } else if free < bytes.saturating_add(warm_reserve(free)) {
        Err("mlock-memory")
    } else {
        Ok(())
    }
}

/// The free memory the lock is admitted against: `MemAvailable`, capped by
/// the cgroup v2 headroom when the process runs in a limited cgroup. An
/// unknown cgroup has no figure to admit against.
fn lock_available(available: Option<u64>, cgroup: CgroupHeadroom) -> Option<u64> {
    match cgroup {
        CgroupHeadroom::Unlimited => available,
        CgroupHeadroom::Limited(headroom) => available.map(|available| available.min(headroom)),
        CgroupHeadroom::Unknown => None,
    }
}

/// Plan the boot's warm from the sources it just opened.
///
/// * `Skipped("no-tables")` when the catalog has no tables (the CLI's
///   no-row-source case is [`WarmPlan::Absent`], built by `serve`), or when
///   the opened source count disagrees with the catalog — the catch-all skip,
///   since the pass cannot cover planes it did not open;
/// * `Skipped("direct")` when every weight plane is read with `O_DIRECT` — page
///   cache pages cannot reach that path, so warming them would be wasted I/O;
/// * `Skipped("memory")` when `MemAvailable` does not cover the planes plus the
///   reserve;
/// * `Planned` otherwise, with the lock half already accepted or refused
///   ([`lock_admission`] against `MemAvailable` capped by the cgroup's
///   headroom, the process's other locked pages and its earlier
///   reservations).
pub fn plan(p2: &Payload2, catalog: &EngramCatalog, sources: &[RowSource]) -> Result<WarmPlan> {
    plan_with_host(p2, catalog, sources, HostMemory::read)
}

/// [`plan`] with the host supplied, so a test can exercise every admission
/// outcome without depending on this machine's memory. `host` is called once,
/// under the admission lock.
pub fn plan_with_host(
    p2: &Payload2,
    catalog: &EngramCatalog,
    sources: &[RowSource],
    host: impl Fn() -> HostMemory,
) -> Result<WarmPlan> {
    if catalog.tables.is_empty() {
        return Ok(WarmPlan::Skipped("no-tables"));
    }
    let policy = WarmPolicy::default_serving();
    if sources.len() != catalog.tables.len() {
        return Ok(WarmPlan::Skipped("no-tables"));
    }
    let mut planes = Vec::with_capacity(catalog.tables.len());
    for (table, source) in catalog.tables.iter().zip(sources) {
        let Some(mapped) = source.mapped_weights() else {
            // Disk-placed (direct I/O) tables are intentionally excluded from
            // the page-cache warm/mlock pass so RAM-resident sibling tables
            // still receive full residency & page locking in hybrid mode.
            continue;
        };
        let span = p2.engram_plane_span(table.layer, table.selected.rank, true)?;
        if span.bytes != mapped.len() {
            return Err(Error::Container(format!(
                "Engram table {} weight plane is {} B but its mapping covers {} B",
                table.layer,
                span.bytes,
                mapped.len()
            )));
        }
        planes.push(WarmPlane {
            file: span.file,
            offset: span.offset,
            bytes: span.bytes,
            mapped,
        });
    }
    if planes.is_empty() {
        return Ok(WarmPlan::Skipped("direct"));
    }
    // Every table of one catalog is the same rank's view.
    let rank = catalog.tables[0].selected.rank;
    admit(planes, policy, rank, host)
}

/// Admit `planes` against the host and this process's lock reservations,
/// and reserve the lock when it is admitted.
///
/// Read, admission and reservation are one step under [`LOCK_ADMISSION`]: a
/// `--gpus` world's ranks plan on their own threads against the same limit
/// and memory. The host is read inside the lock, after the process's
/// reservations: a sibling pass that locks a chunk between the two reads
/// can make free memory read at most that chunk low, never high.
///
/// A plan whose every plane is an extent of the same file an earlier, still
/// pinning pass was admitted to lock is [`PageLock::Shared`] with that pass's
/// `rank`: the pages are the same, so it is neither charged nor locked again.
/// It holds the owner's [`LockHold`], which keeps the owner's locked mappings
/// (and their charge) until the last rank sharing them drops.
fn admit(
    planes: Vec<WarmPlane>,
    mut policy: WarmPolicy,
    rank: u32,
    host: impl Fn() -> HostMemory,
) -> Result<WarmPlan> {
    let total_bytes = planes.iter().try_fold(0u64, |total, plane| {
        total
            .checked_add(plane.bytes)
            .ok_or_else(|| Error::Container("Engram resident: plane bytes overflow".into()))
    })?;
    // What the pass would lock: each plane's planned extent of its file.
    let extents: Vec<FileExtent> = planes
        .iter()
        .map(|plane| FileExtent {
            bytes: plane.bytes,
            ..plane.mapped.file_extent()
        })
        .collect();
    let mut locked = LOCK_ADMISSION
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    locked.retain(LockedExtents::live);
    let budget = LockBudget::current();
    let host = host();
    if let Err(reason) = warm_admission(total_bytes, host.available) {
        return Ok(WarmPlan::Skipped(reason));
    }
    let mut hold = None;
    if policy.page_lock == PageLock::Requested {
        let owner = locked
            .iter()
            .filter(|owner| {
                !extents.is_empty() && extents.iter().all(|extent| owner.extents.contains(extent))
            })
            .find_map(|owner| Some((owner.rank, owner.hold.upgrade()?)));
        policy.page_lock = match owner {
            Some((rank, owner)) => {
                hold = Some(owner);
                PageLock::Shared { rank }
            }
            None => match lock_admission(total_bytes, host, budget) {
                Ok(()) => {
                    let maps = planes.iter().map(|plane| plane.mapped.clone()).collect();
                    hold = Some(std::sync::Arc::new(LockHold::over(maps)));
                    PageLock::On
                }
                Err(reason) => PageLock::Refused(reason),
            },
        };
    }
    let mut warm = EngramResidentWarm::new(planes, policy);
    if let Some(hold) = hold {
        warm.lock_hold = hold;
    }
    if policy.page_lock == PageLock::On {
        warm.hold_lock_reservation(total_bytes);
        warm.lock_hold.pinned.store(true, Ordering::Release);
        locked.push(LockedExtents {
            rank,
            extents,
            hold: std::sync::Arc::downgrade(&warm.lock_hold),
        });
    }
    Ok(WarmPlan::Planned(warm))
}

#[cfg(test)]
#[rustfmt::skip]
mod tests;
