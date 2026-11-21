//! Boot-time residency for the Engram weight planes.
//!
//! The measured defect: on a cold page cache
//! the first request after boot pays the whole row source. A pinned 164k
//! prompt read 45 rungs of 4,096 tokens; the first 21 gathered rows at
//! 0.36–1.05 s per rung against 0.025–0.077 s warm, and a boot whose cache had
//! just been evicted by another container spent **59.1 s** in rung 1 alone.
//! A prompt's rows are scattered over the 196.6 GB plane (24 hashed rows per
//! token, 256 B each), so one request's read-ahead can never pre-touch the next
//! prompt's rows. Only two shapes remove the cost: hold the tables in RAM
//! (vLLM-Moet's ~18 min boot), or warm the page cache behind serving.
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
//! . `MADV_POPULATE_READ` on
//! the shared [`MappedWeights`] does the disk read and the page-table work
//! once, so a later prompt's scattered rows are hits.
//!
//! The pass:
//!
//! * starts as soon as the boot opens the row sources, before the catalogue
//!   seed and before `/health` — a background thread, nothing on the boot path;
//! * walks each mapped weight plane in file order in 4 MiB chunks, so the
//!   sequential read is the kernel's readahead, not a fault per scattered row;
//! * is unpaced by default (`EMBER_ENGRAM_WARM_MBPS` throttles it), so the
//!   page-table work finishes in one boot pass instead of many;
//! * reports residency from the mapping the request path reads through
//!   ([`MappedWeights::resident_bytes`]), not from its own progress, so an
//!   evicted page shows up as a lower number;
//! * optionally `mlock`s the mapping, and refuses that half quietly when the
//!   host's locked-memory limit or `MemAvailable` is short.
//!
//! It never gates a request. `/health` 200 means the listener and service are
//! ready; `engram_warm.state` says whether the table is still `warming` or
//! `done`. A request that arrives mid-pass reads its own rows through the
//! admission read-ahead (`ember-cli/src/serve/engram.rs`); the pages the
//! pass has reached are already hits.

use super::source::{available_memory_bytes, MappedWeights};
use super::{EngramCatalog, RowSource};
use crate::payload2::Payload2;
use crate::{Error, Result};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::time::{Duration, Instant};

/// Default pacing of the pass: unpaced. The pass starts during boot, before
/// the front serves a request, and its work is one page-table install per
/// page. Throttling it moves the same cost into the request window, which is
/// the defect this pass removes. `EMBER_ENGRAM_WARM_MBPS` throttles it when a
/// boot shares the device with a co-live workload.
pub const DEFAULT_WARM_MIB_PER_SECOND: u64 = 0;

/// Bytes populated per `MADV_POPULATE_READ` call. It is also the pass's
/// scheduling granularity for `EMBER_ENGRAM_WARM_MBPS` and its cancel point;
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
    /// `EMBER_ENGRAM_MLOCK` did not ask for it.
    Off,
    /// Asked for; [`plan`] has not resolved the host yet.
    Requested,
    /// The host's locked-memory limit and free memory cover every plane.
    On,
    /// Asked for and refused; the token is the refusal reason.
    Refused(&'static str),
}

impl WarmPolicy {
    /// The policy this process's environment asks for. The pass is paced by
    /// `EMBER_ENGRAM_WARM_MBPS` (MiB/s, default [`DEFAULT_WARM_MIB_PER_SECOND`],
    /// `0` for unpaced) and optionally locked by `EMBER_ENGRAM_MLOCK=1`. The
    /// lock is only *requested* here; [`plan`] decides whether the host can
    /// carry it. A budget that is not a MiB/s count refuses the warm with
    /// `Skipped("mbps")` rather than silently falling back to the default.
    pub fn from_env() -> std::result::Result<Self, &'static str> {
        let bytes_per_second = match std::env::var("EMBER_ENGRAM_WARM_MBPS") {
            Ok(value) => parse_warm_budget(Some(&value))?,
            Err(std::env::VarError::NotPresent) => parse_warm_budget(None)?,
            Err(std::env::VarError::NotUnicode(_)) => return Err("mbps"),
        };
        let requested =
            std::env::var("EMBER_ENGRAM_MLOCK").is_ok_and(|value| flag(&value) == Some(true));
        Ok(Self {
            bytes_per_second,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: if requested {
                PageLock::Requested
            } else {
                PageLock::Off
            },
        })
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

/// Parse `EMBER_ENGRAM_WARM_MBPS`: absent is the default, a MiB/s count is
/// multiplied by 1 MiB with an overflow refusal, and anything else is
/// `Err("mbps")`. A value that does not fit the shift is not silently unpaced.
fn parse_warm_budget(value: Option<&str>) -> std::result::Result<u64, &'static str> {
    let Some(value) = value else {
        return Ok(DEFAULT_WARM_MIB_PER_SECOND << 20);
    };
    value
        .trim()
        .parse::<u64>()
        .map_err(|_| "mbps")?
        .checked_mul(1 << 20)
        .ok_or("mbps")
}

/// A three-way flag: `Some(true)` for the on words, `Some(false)` for the off
/// words, `None` for anything else (a typo must not enable a 196.6 GB read).
fn flag(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// Whether this boot wants the warm at all. `EMBER_ENGRAM_WARM` is on when
/// unset; `0`/`off`/`false` and
/// any unrecognized value turn it off.
fn warm_enabled() -> bool {
    match std::env::var("EMBER_ENGRAM_WARM") {
        Ok(value) => flag(&value) == Some(true),
        Err(_) => true,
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
    Done,
    Cancelled,
    Failed,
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
        }
    }

    fn wire(self) -> u8 {
        match self {
            WarmState::Running => 0,
            WarmState::Done => 1,
            WarmState::Cancelled => 2,
            WarmState::Failed => 3,
        }
    }

    fn from_wire(value: u8) -> Self {
        match value {
            1 => WarmState::Done,
            2 => WarmState::Cancelled,
            3 => WarmState::Failed,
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
    pub state: WarmState,
}

impl ResidentSnapshot {
    /// Whether the pass finished.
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
    /// Test-only: how long a sample sleeps before it reads the mappings, so a
    /// test can hold a sample still while another thread polls the state.
    #[cfg(test)]
    sample_delay_us: AtomicU64,
    state: AtomicU8,
    cancel: AtomicBool,
    /// Set by the first failed `mlock`; page locking is a best-effort half.
    lock_stopped: AtomicBool,
    lock_error: std::sync::Mutex<Option<String>>,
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
            sample_delay_us: AtomicU64::new(0),
            state: AtomicU8::new(WarmState::Running.wire()),
            cancel: AtomicBool::new(false),
            lock_stopped: AtomicBool::new(false),
            lock_error: std::sync::Mutex::new(None),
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

    /// Ask the pass to stop at its next chunk boundary. Idempotent.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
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
        ResidentSnapshot {
            total_bytes: self.total_bytes,
            warmed_bytes: self.warmed.load(Ordering::Acquire),
            resident_bytes: self.resident.load(Ordering::Acquire),
            locked_bytes: self.locked.load(Ordering::Acquire),
            state: WarmState::from_wire(self.state.load(Ordering::Acquire)),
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
        ResidentSnapshot {
            total_bytes: self.total_bytes,
            warmed_bytes: self.warmed.load(Ordering::Acquire),
            resident_bytes: self.resident.load(Ordering::Acquire),
            locked_bytes: self.locked.load(Ordering::Acquire),
            state,
        }
    }

    /// Run the pass to completion, cancellation or failure. Blocking; the boot
    /// calls it on its own thread, before the front answers `/health`.
    /// `on_progress` is called at most once per [`PROGRESS_REPORT`] and once at
    /// the end.
    pub fn run(&self, mut on_progress: impl FnMut(&ResidentSnapshot)) -> WarmReport {
        // The pass may start long after `new`: take the pacing clock here so
        // the budget is measured over the pass, not over the boot.
        let start = *self.started.get_or_init(Instant::now);
        // Publish the first sample before the walk: `/health` answers from the
        // published value, so a probe during the pass still reports what the
        // mapping holds without walking it on the probe's thread.
        let _ = self.snapshot();
        let mut error = None;
        let state = match self.walk(start, &mut on_progress) {
            // A cancel that lands after the last chunk still read everything:
            // report the pass as done rather than as a cancelled one that
            // claims a full byte count.
            Ok(())
                if self.cancel.load(Ordering::Acquire)
                    && self.warmed.load(Ordering::Acquire) < self.total_bytes =>
            {
                WarmState::Cancelled
            }
            Ok(()) => {
                // Publish only a mapping the planned extent covers in full:
                // `WarmPlane` is public, and a caller can name fewer bytes
                // than its mapping holds. The row source reads the mapping's
                // rows, so a short extent cannot vouch for them.
                for plane in &self.planes {
                    if plane.bytes == plane.mapped.len() {
                        plane.mapped.mark_populated();
                    }
                }
                WarmState::Done
            }
            Err(failure) => {
                error = Some(failure);
                WarmState::Failed
            }
        };
        // Publish the pass's own result before the terminal state word:
        // `/health` reads both from the published snapshot, so a reader that
        // observes `done` must also observe the value this final sample
        // computed, never the previous pass's sample.
        let resident = self.sample_resident();
        self.resident.store(resident, Ordering::Release);
        self.state.store(state.wire(), Ordering::Release);
        let snapshot = ResidentSnapshot {
            total_bytes: self.total_bytes,
            warmed_bytes: self.warmed.load(Ordering::Acquire),
            // Sample now so the boot log reports the pass's own result without
            // waiting for a scrape.
            resident_bytes: resident,
            locked_bytes: self.locked.load(Ordering::Acquire),
            state,
        };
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

    fn walk(
        &self,
        started: Instant,
        on_progress: &mut impl FnMut(&ResidentSnapshot),
    ) -> std::result::Result<(), String> {
        let chunk = self.policy.chunk_bytes.max(1);
        let mut next_report = PROGRESS_REPORT;
        for (index, plane) in self.planes.iter().enumerate() {
            plane.mapped.advise_hugepage();
            let mut done = 0u64;
            while done < plane.bytes {
                if self.cancel.load(Ordering::Acquire) {
                    return Ok(());
                }
                let step = chunk.min(plane.bytes - done);
                plane
                    .mapped
                    .populate(done, step)
                    .map_err(|error| format!("table {index}: {error}"))?;
                done += step;
                self.warmed.fetch_add(step, Ordering::AcqRel);
                self.lock_range(plane, done - step, step);
                self.wait_for_the_budget(started);
                if started.elapsed() >= next_report {
                    next_report += PROGRESS_REPORT;
                    on_progress(&self.snapshot());
                }
            }
        }
        Ok(())
    }

    /// Sleep what the bytes read so far owe the budget. The wait is taken in
    /// short slices so a cancel never sits behind a long sleep; skipping the
    /// remainder would let the pass outrun its budget, so a slice never ends
    /// the wait early on its own.
    fn wait_for_the_budget(&self, started: Instant) {
        if self.policy.bytes_per_second == 0 {
            return;
        }
        let mut owed = pace_shortfall(
            self.warmed.load(Ordering::Acquire),
            self.policy.bytes_per_second,
            started.elapsed(),
        );
        while !owed.is_zero() {
            if self.cancel.load(Ordering::Acquire) {
                return;
            }
            let slice = owed.min(Duration::from_millis(50));
            std::thread::sleep(slice);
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
        if let Err(error) = plane.mapped.lock(offset, len) {
            self.lock_stopped.store(true, Ordering::Release);
            *self
                .lock_error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(error.to_string());
            return;
        }
        self.locked.fetch_add(len, Ordering::AcqRel);
    }

    fn sample_resident(&self) -> u64 {
        #[cfg(test)]
        {
            let delay = self.sample_delay_us.load(Ordering::Acquire);
            if delay != 0 {
                std::thread::sleep(Duration::from_micros(delay));
            }
        }
        self.planes
            .iter()
            .map(|plane| plane.mapped.resident_bytes())
            .sum()
    }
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

/// Whether `mlock` can cover `bytes`: the host's locked-memory limit and its
/// free memory both have to.
pub fn lock_admission(
    bytes: u64,
    locked_limit: Option<u64>,
    available: Option<u64>,
) -> std::result::Result<(), &'static str> {
    let Some(limit) = locked_limit else {
        return Err("mlock-limit");
    };
    let Some(available) = available else {
        return Err("mlock-memory");
    };
    if limit < bytes {
        Err("mlock-limit")
    } else if available < bytes.saturating_add(warm_reserve(available)) {
        Err("mlock-memory")
    } else {
        Ok(())
    }
}

/// Plan the boot's warm from the sources it just opened.
///
/// * `Skipped("no-tables")` when the catalog has no tables (the CLI's
///   no-row-source case is [`WarmPlan::Absent`], built by `serve`, or when
///   the opened source count disagrees with the catalog — the catch-all skip,
///   since the pass cannot cover planes it did not open;
/// * `Skipped("off")` when `EMBER_ENGRAM_WARM` turns it off;
/// * `Skipped("mbps")` when `EMBER_ENGRAM_WARM_MBPS` is not a MiB/s count;
/// * `Skipped("direct")` when any weight plane is read with `O_DIRECT` — page
///   cache pages cannot reach that path, so warming them would be wasted I/O;
/// * `Skipped("memory")` when `MemAvailable` does not cover the planes plus the
///   reserve;
/// * `Planned` otherwise, with the lock half already accepted or refused.
pub fn plan(p2: &Payload2, catalog: &EngramCatalog, sources: &[RowSource]) -> Result<WarmPlan> {
    plan_with_memory(p2, catalog, sources, available_memory_bytes())
}

/// [`plan`] with the host memory supplied, so a test can exercise both
/// admission outcomes without depending on the host's `MemAvailable`.
pub fn plan_with_memory(
    p2: &Payload2,
    catalog: &EngramCatalog,
    sources: &[RowSource],
    available: Option<u64>,
) -> Result<WarmPlan> {
    if catalog.tables.is_empty() {
        return Ok(WarmPlan::Skipped("no-tables"));
    }
    if !warm_enabled() {
        return Ok(WarmPlan::Skipped("off"));
    }
    let mut policy = match WarmPolicy::from_env() {
        Ok(policy) => policy,
        Err(reason) => return Ok(WarmPlan::Skipped(reason)),
    };
    if sources.len() != catalog.tables.len() {
        return Ok(WarmPlan::Skipped("no-tables"));
    }
    let mut planes = Vec::with_capacity(catalog.tables.len());
    let mut total_bytes = 0u64;
    for (table, source) in catalog.tables.iter().zip(sources) {
        let Some(mapped) = source.mapped_weights() else {
            return Ok(WarmPlan::Skipped("direct"));
        };
        let span = p2.engram_plane_span(table.layer, true)?;
        if span.bytes != mapped.len() {
            return Err(Error::Container(format!(
                "Engram table {} weight plane is {} B but its mapping covers {} B",
                table.layer,
                span.bytes,
                mapped.len()
            )));
        }
        total_bytes = total_bytes
            .checked_add(span.bytes)
            .ok_or_else(|| Error::Container("Engram resident: plane bytes overflow".into()))?;
        planes.push(WarmPlane {
            file: span.file,
            offset: span.offset,
            bytes: span.bytes,
            mapped,
        });
    }
    if let Err(reason) = warm_admission(total_bytes, available) {
        return Ok(WarmPlan::Skipped(reason));
    }
    if policy.page_lock == PageLock::Requested {
        policy.page_lock =
            match lock_admission(total_bytes, MappedWeights::lock_limit_bytes(), available) {
                Ok(()) => PageLock::On,
                Err(reason) => PageLock::Refused(reason),
            };
    }
    Ok(WarmPlan::Planned(EngramResidentWarm::new(planes, policy)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::PlaneRef;

    /// Serializes the one test that reads `EMBER_ENGRAM_WARM` through the
    /// process environment.
    static WARM_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn the_warm_is_on_when_unset_and_off_when_disabled() {
        let _guard = WARM_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = std::env::var_os("EMBER_ENGRAM_WARM");
        std::env::remove_var("EMBER_ENGRAM_WARM");
        assert!(warm_enabled(), "unset must leave the warm on");
        for value in ["0", "off", "false", "typo"] {
            std::env::set_var("EMBER_ENGRAM_WARM", value);
            assert!(!warm_enabled(), "{value} must turn the warm off");
        }
        for value in ["1", "on", "true"] {
            std::env::set_var("EMBER_ENGRAM_WARM", value);
            assert!(warm_enabled(), "{value} must turn the warm on");
        }
        match previous {
            Some(value) => std::env::set_var("EMBER_ENGRAM_WARM", value),
            None => std::env::remove_var("EMBER_ENGRAM_WARM"),
        }
    }

    /// A plane file plus the mapped source the request path would read: the
    /// residency assertions then measure what a request measures.
    fn plane(name: &str, weights_bytes: u64) -> (EngramResidentWarm, PathBuf) {
        use std::io::Write;
        let dir =
            std::env::temp_dir().join(format!("engram-resident-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("planes.bin");
        let weight_row = 16u64;
        let scale_row = 2u64;
        let rows = weights_bytes.div_ceil(weight_row);
        let mut file = std::fs::File::create(&path).expect("create");
        let weights: Vec<u8> = (0..rows * weight_row).map(|i| i as u8).collect();
        file.write_all(&weights).expect("weights");
        file.write_all(&vec![7u8; (rows * scale_row) as usize])
            .expect("scales");
        drop(file);
        let weights_span = PlaneRef {
            offset: 0,
            bytes: rows * weight_row,
        };
        let scales_span = PlaneRef {
            offset: weights_span.bytes,
            bytes: rows * scale_row,
        };
        let source = RowSource::mapped(
            1,
            rows,
            weight_row,
            scale_row,
            weights_span,
            scales_span,
            std::fs::File::open(&path).expect("open"),
        )
        .expect("mapped source");
        let plane = WarmPlane {
            file: path.clone(),
            offset: 0,
            bytes: weights_span.bytes,
            mapped: source.mapped_weights().expect("mapped weights"),
        };
        let policy = WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: PageLock::Off,
        };
        (EngramResidentWarm::new(vec![plane], policy), path)
    }

    fn uncapped() -> WarmPolicy {
        WarmPolicy {
            bytes_per_second: 0,
            chunk_bytes: WARM_CHUNK_BYTES,
            page_lock: PageLock::Off,
        }
    }

    #[test]
    fn a_warm_pass_reads_every_plane_byte() {
        let (warm, path) = plane("whole", 32 * 16);
        let total = warm.total_bytes();
        assert!(
            !warm.planes[0].mapped.is_populated(),
            "a planned pass starts with the mapping unpopulated"
        );
        let report = warm.run(|_| {});
        assert_eq!(report.error, None, "{report:?}");
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(report.snapshot.warmed_bytes, total);
        assert!(report.snapshot.done());
        assert!(
            warm.planes[0].mapped.is_populated(),
            "a done pass publishes the populated mapping to the row source"
        );
        std::fs::remove_file(&path).ok();
    }

    /// A caller can name a shorter extent than the mapping holds. The pass
    /// then read only that extent, so it must not vouch for the rest of the
    /// mapping's rows.
    #[test]
    fn a_pass_does_not_publish_a_mapping_it_did_not_cover() {
        let (mut warm, path) = plane("partial-cover", 32 * 16);
        warm.planes[0].bytes = 16;
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert!(
            !warm.planes[0].mapped.is_populated(),
            "a short planned extent must leave the row cache in use"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_pass_covers_only_the_mapping_it_warms() {
        let (same, path) = plane("covers-same", 32 * 16);
        let (other, _) = plane("covers-other", 32 * 16);
        let (mut shifted, _) = plane("covers-shifted", 32 * 16);
        shifted.planes[0].offset = 4096;
        assert!(same.covers(&same), "a pass covers its own mapping");
        // A clone of the handle shares the `mmap`: one populate installs the
        // entries for both.
        let same_map = EngramResidentWarm::new(
            vec![WarmPlane {
                file: same.planes[0].file.clone(),
                offset: same.planes[0].offset,
                bytes: same.planes[0].bytes,
                mapped: same.planes[0].mapped.clone(),
            }],
            uncapped(),
        );
        assert!(same.covers(&same_map), "one mapping is warmed once");
        // A second mapping of the same file extent has its own page tables.
        let twin = EngramResidentWarm::new(vec![mapped_plane(&path, 32 * 16)], uncapped());
        assert!(
            !same.covers(&twin),
            "two mappings of one extent need two passes"
        );
        assert!(
            !same.covers(&other),
            "two packages' planes are different mappings"
        );
        assert!(
            !same.covers(&shifted),
            "a rank's shard starts at its own offset in the file"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_cancelled_pass_stops_before_it_reads_everything() {
        let (warm, path) = plane("cancel", 4 << 20);
        warm.cancel();
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Cancelled);
        assert_eq!(
            report.snapshot.warmed_bytes, 0,
            "cancel is checked before a chunk"
        );
        assert!(!report.snapshot.done());
        assert!(
            !warm.planes[0].mapped.is_populated(),
            "a pass that read nothing must leave the row cache in use"
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_paced_pass_cannot_outrun_its_budget() {
        // 16 chunks of 4 KiB at 32 KiB/s: ~2 s of wall time if the budget is
        // honoured, microseconds if it is not.
        let (warm, path) = plane("paced", 64 << 10);
        let warm = EngramResidentWarm::new(
            warm.planes,
            WarmPolicy {
                bytes_per_second: 32 << 10,
                chunk_bytes: 4 << 10,
                page_lock: PageLock::Off,
            },
        );
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(report.snapshot.warmed_bytes, 64 << 10);
        assert!(
            report.elapsed >= Duration::from_millis(1500),
            "a 64 KiB pass at 32 KiB/s must take about 2 s, took {:?}",
            report.elapsed
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn an_unpaced_pass_is_not_held_back() {
        let (warm, path) = plane("unpaced", 64 << 10);
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.warmed_bytes, 64 << 10);
        assert!(
            report.elapsed < Duration::from_secs(1),
            "unpaced must not sleep, took {:?}",
            report.elapsed
        );
        std::fs::remove_file(&path).ok();
    }

    /// The budget is measured from the pass, not from the plan. Boot plans the
    /// warm when it opens the row sources and starts it from the same site, but
    /// a plan-to-pass gap longer than the budget must not erase the debt and
    /// let the pass read at device speed.
    #[test]
    fn the_pacing_clock_starts_when_the_pass_starts() {
        let (warm, path) = plane("pacing-clock", 64 << 10);
        let warm = EngramResidentWarm::new(
            warm.planes,
            WarmPolicy {
                bytes_per_second: 64 << 10,
                chunk_bytes: 4 << 10,
                page_lock: PageLock::Off,
            },
        );
        // 64 KiB at 64 KiB/s owes ~1 s; sleep past that budget before the
        // pass so a clock captured at `new` would owe nothing.
        std::thread::sleep(Duration::from_millis(1250));
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(report.snapshot.warmed_bytes, 64 << 10);
        assert!(
            report.elapsed >= Duration::from_millis(800),
            "a 64 KiB pass at 64 KiB/s must pace from the pass start, took {:?}",
            report.elapsed
        );
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_pacing_target_is_the_byte_count_over_the_budget() {
        assert_eq!(pace_target(0, 1 << 30), Duration::ZERO);
        assert_eq!(pace_target(1 << 30, 1 << 30), Duration::from_secs(1));
        assert_eq!(pace_target(1 << 29, 1 << 30), Duration::from_millis(500));
        assert_eq!(pace_target(1 << 30, 0), Duration::ZERO, "zero is unpaced");
        assert_eq!(
            pace_shortfall(1 << 29, 1 << 30, Duration::from_millis(200)),
            Duration::from_millis(300)
        );
        assert_eq!(
            pace_shortfall(1 << 30, 1 << 30, Duration::from_secs(2)),
            Duration::ZERO,
            "a pass already behind its budget owes no sleep"
        );
    }

    #[test]
    fn the_budget_refuses_an_unparsable_or_overflowing_value() {
        assert_eq!(
            parse_warm_budget(None),
            Ok(DEFAULT_WARM_MIB_PER_SECOND << 20)
        );
        assert_eq!(parse_warm_budget(Some("0")), Ok(0), "zero is unpaced");
        assert_eq!(
            parse_warm_budget(Some(" 2048 ")),
            Ok(2048 << 20),
            "an explicit budget still applies"
        );
        assert_eq!(parse_warm_budget(Some("fast")), Err("mbps"));
        assert_eq!(parse_warm_budget(Some("")), Err("mbps"));
        assert_eq!(
            parse_warm_budget(Some(&(1u64 << 44).to_string())),
            Err("mbps"),
            "a shift that would land on zero is refused, not read as unpaced"
        );
    }

    #[test]
    fn a_plan_labels_a_skip_by_its_reason() {
        assert_eq!(WarmPlan::Absent.label(), "absent");
        assert_eq!(WarmPlan::Skipped("memory").label(), "skipped (memory)");
        assert_eq!(WarmPlan::Skipped("mbps").label(), "skipped (mbps)");
        let (warm, path) = plane("label", 16);
        assert_eq!(WarmPlan::Planned(warm).label(), "unpaced");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_short_host_is_refused_and_a_roomy_one_accepted() {
        let gib = 1u64 << 30;
        assert_eq!(warm_reserve(400 * gib), 50 * gib);
        assert_eq!(warm_reserve(32 * gib), 16 * gib, "the floor is 16 GiB");
        // 196.6 GB of planes on the measured host: 425 GB of page cache.
        assert_eq!(warm_admission(197 * gib, Some(460 * gib)), Ok(()));
        // Same planes, a host that cannot also keep its reserve.
        assert_eq!(warm_admission(197 * gib, Some(200 * gib)), Err("memory"));
        // The reserve floor is 16 GiB: 16 GiB available cannot also hold 1 GiB
        // of planes, 20 GiB can.
        assert_eq!(warm_admission(gib, Some(16 * gib)), Err("memory"));
        assert_eq!(warm_admission(gib, Some(20 * gib)), Ok(()));
        assert_eq!(warm_admission(gib, None), Err("memory"));
    }

    #[test]
    fn the_lock_is_refused_without_the_locked_memory_limit_or_the_ram() {
        let gib = 1u64 << 30;
        assert_eq!(
            lock_admission(196 * gib, Some(4 * gib), Some(460 * gib)),
            Err("mlock-limit")
        );
        assert_eq!(
            lock_admission(196 * gib, None, Some(460 * gib)),
            Err("mlock-limit")
        );
        assert_eq!(
            lock_admission(196 * gib, Some(200 * gib), Some(210 * gib)),
            Err("mlock-memory")
        );
        assert_eq!(
            lock_admission(196 * gib, Some(200 * gib), Some(460 * gib)),
            Ok(())
        );
    }

    /// The residency probe is what `/metrics` reports, so it has to move with
    /// the mapping's pages. The plane is sparse, so no page of it is in the
    /// page cache until the pass populates it.
    #[test]
    fn the_residency_probe_moves_with_the_pages_the_pass_read() {
        let (warm, path) = sparse_plane("resident", 4 << 20);
        let plane = &warm.planes[0];
        assert_eq!(
            plane.mapped.resident_bytes(),
            0,
            "a sparse, never-read plane must sample as empty"
        );
        let total = warm.total_bytes();
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done);
        assert_eq!(
            report.snapshot.resident_bytes, total,
            "every byte the pass read must be resident in the mapping"
        );
        std::fs::remove_file(&path).ok();
    }

    /// The pass must populate the request mapping's page tables, not just the
    /// page cache. `mincore` cannot tell the two apart (a `pread` warms the
    /// page cache but a fresh mapping's first access still faults), so this
    /// reads the mapping's `Rss` from `/proc/self/smaps`: a mapping whose PTEs
    /// are installed counts its pages there, and one warmed only by a file read
    /// counts zero. The plane is sparse, so it starts with neither.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_warm_populates_the_request_mappings_page_tables() {
        let (warm, path) = sparse_plane("mapping-pte", 4 << 20);
        let total = warm.total_bytes();
        let (addr, _) = warm.planes[0].mapped.mapping_extent();
        assert_eq!(
            mapped_rss(addr),
            0,
            "a sparse mapping no thread has touched must map no page"
        );
        let report = warm.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done, "{report:?}");
        assert_eq!(report.snapshot.warmed_bytes, total);
        assert_eq!(report.snapshot.resident_bytes, total);
        assert!(
            mapped_rss(addr) >= total,
            "the pass must install the mapping's page tables (Rss {} of {total} B)",
            mapped_rss(addr)
        );
        std::fs::remove_file(&path).ok();
    }

    /// Two ranks map the same package shard with separate `mmap`s: the page
    /// cache is shared, the page tables are not. A pass must install only its
    /// own mapping's entries; the second mapping needs its own pass, which is
    /// why `covers` keys on the mapping identity.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_warm_populates_each_mapping_it_is_planned_with() {
        let dir =
            std::env::temp_dir().join(format!("engram-resident-two-maps-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("sparse.bin");
        let weights_bytes: u64 = 4 << 20;
        let rows = weights_bytes.div_ceil(16);
        let file = std::fs::File::create(&path).expect("create");
        file.set_len(rows * 18).expect("sparse length");
        drop(file);
        let first = EngramResidentWarm::new(vec![mapped_plane(&path, weights_bytes)], uncapped());
        let second = EngramResidentWarm::new(vec![mapped_plane(&path, weights_bytes)], uncapped());
        let (a, _) = first.planes[0].mapped.mapping_extent();
        let (b, _) = second.planes[0].mapped.mapping_extent();
        assert_ne!(a, b, "the test needs two mappings");
        assert_eq!(mapped_rss(a), 0);
        assert_eq!(mapped_rss(b), 0);
        let report = first.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done, "{report:?}");
        assert!(mapped_rss(a) >= weights_bytes);
        assert_eq!(
            mapped_rss(b),
            0,
            "populating one mapping must not install another mapping's entries"
        );
        let report = second.run(|_| {});
        assert_eq!(report.snapshot.state, WarmState::Done, "{report:?}");
        assert!(mapped_rss(b) >= weights_bytes);
        std::fs::remove_file(&path).ok();
    }

    /// The mapped `Rss` of the VMA containing `addr`, from `/proc/self/smaps`.
    #[cfg(target_os = "linux")]
    fn mapped_rss(addr: usize) -> u64 {
        let text = std::fs::read_to_string("/proc/self/smaps").expect("smaps");
        let mut inside = false;
        for line in text.lines() {
            if let Some((range, _)) = line.split_once(' ') {
                if let Some((start, end)) = range.split_once('-') {
                    if let (Ok(start), Ok(end)) =
                        (u64::from_str_radix(start, 16), u64::from_str_radix(end, 16))
                    {
                        inside = start <= addr as u64 && (addr as u64) < end;
                        continue;
                    }
                }
            }
            if inside {
                if let Some(value) = line.strip_prefix("Rss:") {
                    return value
                        .trim()
                        .trim_end_matches(" kB")
                        .parse::<u64>()
                        .unwrap_or(0)
                        * 1024;
                }
            }
        }
        0
    }

    /// `/health` must never report `done` with the previous pass's sample: the
    /// final sample is published before the terminal state word, so a poller
    /// that observes `done` also observes the finished `resident_bytes`.
    ///
    /// The sparse plane starts empty and becomes resident as the pass reads
    /// it. `sample_delay_us` holds the final sample for 300 ms: with the old
    /// order (state stored first) the poller sees `done` while that sample is
    /// still delayed, and `resident_bytes` is the start-time 0.
    #[test]
    fn health_cannot_observe_done_before_the_final_sample_is_published() {
        let (warm, path) = sparse_plane("done-order", 4 << 20);
        let total = warm.total_bytes();
        warm.sample_delay_us.store(300_000, Ordering::Release);
        std::thread::scope(|scope| {
            let pass = scope.spawn(|| warm.run(|_| {}));
            let deadline = Instant::now() + Duration::from_secs(10);
            let observed = loop {
                let snapshot = warm.published_snapshot();
                if snapshot.state == WarmState::Done {
                    break snapshot;
                }
                assert!(
                    Instant::now() < deadline,
                    "the pass never reported done: {snapshot:?}"
                );
                std::thread::sleep(Duration::from_millis(1));
            };
            assert_eq!(
                observed.resident_bytes, total,
                "done must carry the final sample, not the previous pass's"
            );
            let report = pass.join().expect("the pass thread");
            assert_eq!(report.snapshot.resident_bytes, total);
        });
        std::fs::remove_file(&path).ok();
    }

    /// A second independent mapping of an existing sparse file's weight plane.
    fn mapped_plane(path: &std::path::Path, weights_bytes: u64) -> WarmPlane {
        let weight_row = 16u64;
        let scale_row = 2u64;
        let rows = weights_bytes.div_ceil(weight_row);
        let weights_span = PlaneRef {
            offset: 0,
            bytes: rows * weight_row,
        };
        let scales_span = PlaneRef {
            offset: weights_span.bytes,
            bytes: rows * scale_row,
        };
        let source = RowSource::mapped(
            1,
            rows,
            weight_row,
            scale_row,
            weights_span,
            scales_span,
            std::fs::File::open(path).expect("open"),
        )
        .expect("mapped source");
        WarmPlane {
            file: path.to_path_buf(),
            offset: 0,
            bytes: weights_span.bytes,
            mapped: source.mapped_weights().expect("mapped weights"),
        }
    }

    /// A plane whose bytes are a hole: mapped, never in the page cache.
    fn sparse_plane(name: &str, weights_bytes: u64) -> (EngramResidentWarm, PathBuf) {
        let dir =
            std::env::temp_dir().join(format!("engram-resident-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join("sparse.bin");
        let weight_row = 16u64;
        let scale_row = 2u64;
        let rows = weights_bytes.div_ceil(weight_row);
        let file = std::fs::File::create(&path).expect("create");
        file.set_len(rows * (weight_row + scale_row))
            .expect("sparse length");
        drop(file);
        let weights_span = PlaneRef {
            offset: 0,
            bytes: rows * weight_row,
        };
        let scales_span = PlaneRef {
            offset: weights_span.bytes,
            bytes: rows * scale_row,
        };
        let source = RowSource::mapped(
            1,
            rows,
            weight_row,
            scale_row,
            weights_span,
            scales_span,
            std::fs::File::open(&path).expect("open"),
        )
        .expect("mapped source");
        let plane = WarmPlane {
            file: path.clone(),
            offset: 0,
            bytes: weights_span.bytes,
            mapped: source.mapped_weights().expect("mapped weights"),
        };
        (EngramResidentWarm::new(vec![plane], uncapped()), path)
    }
}
