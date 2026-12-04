//! Full Engram delivery: the captured mailbox handshake, every consuming launch.
//!
//! The official runtime does not pre-stage rows for a launch. The captured
//! decoder hashes its packed token ids on the device into
//! `engram_<layer>_hashes`, copies them into the mapped-host ring
//! `engram_<layer>_requests`, and publishes the submission sequence in the
//! ring's last word (`ignition/components/ngram_delivery.py:24-32`). A
//! per-table worker spins on that word, gathers `tokens x heads` compact rows,
//! and a transfer stream DMAs both planes into `engram_<layer>_weights` and
//! `engram_<layer>_scales` before a captured event-wait node releases
//! `_lookup` in the same graph (`helios/src/engram.rs:636-703`,
//! `ignition/components/engram.py:27`).
//!
//! Ember's signed DSV41 graphs carry that wait as two opaque records (the
//! `meta` count in every graph); [`crate::session::build_graph_with`] only
//! instantiates it under [`EngramMode::Full`]. This module provides the other
//! half: one worker and one transfer stream per table, a mapped-host staging
//! flag the stream waits on (`cuStreamWaitValue32`), and the ready event the
//! graph waits for. The worker never touches CUDA; it reads the device's own
//! hashes and fills a pinned staging plane.
//!
//! The device compact planes are one per table, not one per host frame. A
//! successor is therefore released by a **consumer-completed event** recorded
//! on the serving stream after the previous graph launch; the next transfer
//! stream waits on it before either HtoD. That event, not the two host frames,
//! is what keeps a prefetched launch from overwriting rows the previous graph
//! can still read.
//!
//! **One unit, one name.** Every size in this module is in **compact rows**,
//! the `[position][head]` rows the device hashes name: one launch covers
//! `tokens` packed positions and `rows = tokens * heads` compact rows per
//! table, where `heads` is the rank's **staged** width — 24 for the canonical
//! full layout, `24 / world` for the rank-local compact one. The ring, the
//! staging plane, the two HtoD copies and the zero-fill all count the same
//! rows. A dense step at C32 is `32 * 24 = 768` compact rows per table on the
//! full layout (`1536` across both tables, `405,504 B` at the DSV41 geometry)
//! and a quarter of that on a four-rank compact package; a `prefill4096` step
//! is `98,304` full-layout compact rows and `25,952,256 B` per table. The ring
//! and staging planes are bounded by the package's signed capacities, not by
//! a request.
//!
//! `--engram skip` is the coherent no-Engram image: no host staging and no
//! mailbox, with both compact planes zeroed at boot so a later launch cannot
//! read a previous request's rows. `--engram full` is the default.

use std::any::Any;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::Session;

/// The serving Engram switch, `--engram full|skip`.
///
/// `full` is the default and the only conformant arm: it runs the captured
/// mailbox handshake on every consuming launch, so the served distribution is
/// the official model. `skip` is the explicit, non-conformant no-Engram image:
/// no rows are staged anywhere, the compact planes are zeroed at boot, and the
/// boot receipt and model card label it as such.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum EngramMode {
    #[default]
    Full,
    Skip,
}

impl EngramMode {
    /// This arm runs the captured mailbox handshake.
    #[must_use]
    pub(crate) fn full(self) -> bool {
        matches!(self, Self::Full)
    }

    /// This arm stages no token-mapped rows at all.
    #[must_use]
    pub(crate) fn skip(self) -> bool {
        matches!(self, Self::Skip)
    }

    /// Whether this arm computes the official model.
    #[must_use]
    pub(crate) fn conformant(self) -> bool {
        self.full()
    }

    /// The flag value, for receipts and the model card.
    #[must_use]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Skip => "skip",
        }
    }

    /// The receipt's one-line description. The non-conformant arm must be
    /// labelled at boot, not inferred from a missing line.
    #[must_use]
    pub(crate) fn receipt(self) -> &'static str {
        match self {
            Self::Full => "full · official model",
            Self::Skip => "skip · NON-CONFORMANT no-Engram image",
        }
    }
}

/// Whether this boot must open the Engram row sources.
///
/// The mailbox workers own the row sources under `full`, whether the catalog
/// is host-hashed or GPU-indexed. `skip` opens none: it stages no rows.
pub(crate) fn boots_row_sources(mode: EngramMode) -> bool {
    mode.full()
}

///
/// There are two forms, chosen by [`prefill_lookahead_arm`]. A whole ladder
/// stages the successor's frame and queues its HtoD behind this graph's
/// consumer event. A chunk-stepped continuous join (`prefill_joiner_turns`)
/// interleaves decode launches between rungs, so it only gathers the rows into
/// a host buffer; the frame's HtoD is queued at the rung's own launch. The
/// caller supplies the distinction as `PrefillState::whole_ladder`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillLookahead {
    /// The successor is the immediately following Engram launch: stage it in
    /// a spare frame and queue its HtoD behind this graph's consumer event.
    Staged,
    Deferred,
}

/// Which form one rung's tail uses to arm the next rung's Engram delivery.
///
/// The chunk-stepped continuous join (`whole_ladder == false`) is the default
/// four-rank prefill path. It interleaves decode launches between rungs, so it
/// cannot queue the next rung's HtoD early; it can still hash and gather its
/// rows on the host, which is the window's whole 0.2 s gather wait.
pub(crate) fn prefill_lookahead_arm(whole_ladder: bool) -> PrefillLookahead {
    if whole_ladder {
        PrefillLookahead::Staged
    } else {
        PrefillLookahead::Deferred
    }
}

/// One catalog table's mailbox geometry, in compact rows.
///
/// The three signed bounds are the two compact plane capacities and the
/// mailbox ring. The ring holds one `i64` per compact row plus the sequence
/// word, so it bounds compact rows directly: `(ring_words - 1)`.
#[derive(Clone, Copy, Debug)]
struct MailboxGeometry {
    heads: usize,
    weight_row: usize,
    scale_row: usize,
    /// Compact rows the smallest of the three signed capacities can hold.
    row_capacity: usize,
    /// Ring words, including the trailing sequence word.
    ring_words: usize,
    /// Bytes of the pinned staging plane: weights then scales.
    staging_bytes: usize,
    /// Offset of the scale region: `row_capacity * weight_row`.
    scale_offset: usize,
    ring_va: u64,
    weight_va: u64,
    scale_va: u64,
}

impl MailboxGeometry {
    /// Validate the signed capacities and fix the compact-row layout.
    #[allow(clippy::too_many_arguments)]
    fn checked(
        heads: usize,
        weight_row: usize,
        scale_row: usize,
        weight_bytes: usize,
        scale_bytes: usize,
        weight_va: u64,
        scale_va: u64,
        ring_va: u64,
        ring_words: usize,
    ) -> Result<Self> {
        if heads == 0 {
            bail!("Engram table declares no hash head");
        }
        if weight_row == 0 || scale_row == 0 {
            bail!("Engram table declares a zero-byte row");
        }
        let row_bytes = weight_row
            .checked_add(scale_row)
            .ok_or_else(|| anyhow::anyhow!("Engram row geometry overflows usize"))?;
        let weight_rows = weight_bytes / weight_row;
        let scale_rows = scale_bytes / scale_row;
        let ring_rows = ring_words.saturating_sub(1);
        let row_capacity = weight_rows.min(scale_rows).min(ring_rows);
        if row_capacity == 0 {
            bail!(
                "Engram mailbox has no compact-row capacity (weights {weight_rows}, scales \
                 {scale_rows}, ring {ring_rows})"
            );
        }
        let staging_bytes = row_capacity
            .checked_mul(row_bytes)
            .ok_or_else(|| anyhow::anyhow!("Engram staging plane overflows usize"))?;
        let scale_offset = row_capacity
            .checked_mul(weight_row)
            .ok_or_else(|| anyhow::anyhow!("Engram scale offset overflows usize"))?;
        if row_capacity / heads == 0 {
            bail!(
                "Engram mailbox has {row_capacity} compact row(s), less than its {heads} head(s); \
                 no token fits"
            );
        }
        Ok(Self {
            heads,
            weight_row,
            scale_row,
            row_capacity,
            ring_words,
            staging_bytes,
            scale_offset,
            ring_va,
            weight_va,
            scale_va,
        })
    }

    /// Resolve one table's ring and planes from this rank's signed plan.
    ///
    fn resolve(
        dir: &ember_core::Directory,
        plan: &ember_core::LoadPlan,
        table: &ember_core::engram::EngramTable,
    ) -> Result<Self> {
        let layer = table.layer;
        // Compact stages `canonical / world` columns per rank; the ring,
        // staging plane and worker all count those rows.
        let heads = table.staged_heads();
        let (weight_row, scale_row) = table.row_geometry();
        let (weight_row, scale_row) = (weight_row as usize, scale_row as usize);
        let weight_va = plan_buffer_va(dir, plan, &table.buffers.weight_buffer)
            .with_context(|| format!("Engram layer {layer} has no weight plane"))?;
        let scale_va = plan_buffer_va(dir, plan, &table.buffers.scale_buffer)
            .with_context(|| format!("Engram layer {layer} has no scale plane"))?;
        let weight_bytes = plan_buffer_bytes(plan, &table.buffers.weight_buffer)
            .with_context(|| format!("Engram layer {layer} weight capacity"))?;
        let scale_bytes = plan_buffer_bytes(plan, &table.buffers.scale_buffer)
            .with_context(|| format!("Engram layer {layer} scale capacity"))?;
        let request = table.buffers.request_buffer.as_str();
        let ring_va = plan_buffer_va(dir, plan, request).with_context(|| {
            format!(
                "Engram layer {layer} has no {request}; --engram full is the captured mailbox \
                 handshake and cannot pre-stage device-generated draft positions"
            )
        })?;
        let ring_bytes = plan_buffer_bytes(plan, request)
            .with_context(|| format!("Engram layer {layer} request-ring capacity"))?;
        if !host_mapped(dir, plan, request) {
            bail!(
                "Engram layer {layer} buffer {request} is not a mapped-host allocation; the \
                 mailbox worker cannot read it"
            );
        }
        if ring_bytes % 8 != 0 {
            bail!(
                "Engram layer {layer} request ring {request} is {ring_bytes} B, not a whole \
                 number of i64 words"
            );
        }
        // The worker forms `*mut i64` pointers from this address and hands
        // them to `AtomicI64::from_ptr`, which requires the address to be
        // 8-byte aligned. A package can name any offset for the buffer, so the
        // alignment is a signed-field check, not an assumption.
        if ring_va % std::mem::align_of::<i64>() as u64 != 0 {
            bail!(
                "Engram layer {layer} request ring {request} starts at {ring_va:#x}, not an \
                 8-byte aligned address"
            );
        }
        Self::checked(
            heads,
            weight_row,
            scale_row,
            weight_bytes,
            scale_bytes,
            weight_va,
            scale_va,
            ring_va,
            ring_bytes / 8,
        )
        .with_context(|| format!("Engram layer {layer} mailbox geometry"))
    }

    /// The compact rows one launch's packed `tokens` positions name per table.
    ///
    /// This check is the launch assertion for the piped prefill ladder's
    /// 8,192-token rung: the signed plane must hold `8192 * heads` compact rows
    /// because the packed width of both 4,096-row lane groups lives in one
    /// captured graph launch, and that packed count is what must fit. The
    /// worker still gathers only the job's live rows (`live_tokens * heads`),
    /// which is fewer for a short prompt on a piped rung. One mailbox
    /// generation serves the whole launch: there is no per-lane-group handshake
    /// and no in-graph checkpoint for the second group. A plane that only holds
    /// the 4,096-token launch is refused before any worker or stream write.
    fn rows_for_tokens(&self, tokens: usize) -> Result<usize> {
        let rows = tokens
            .checked_mul(self.heads)
            .ok_or_else(|| anyhow::anyhow!("Engram row count overflows usize"))?;
        if rows == 0 {
            bail!("Engram launch hashes no compact row");
        }
        if rows > self.row_capacity {
            bail!(
                "Engram launch hashes {tokens} token(s) = {rows} compact row(s); the mailbox/\
                 staging capacity is {} compact row(s) ({} token(s))",
                self.row_capacity,
                self.row_capacity / self.heads
            );
        }
        Ok(rows)
    }

    fn weight_bytes(&self, rows: usize) -> usize {
        rows * self.weight_row
    }

    fn scale_bytes(&self, rows: usize) -> usize {
        rows * self.scale_row
    }
}

/// Bucket bounds (seconds) for `ember_engram_gather_seconds`: one mailbox
/// worker's row gather. A resident decode round is tens of microseconds; one
/// major fault adds a disk read, and a prefill window over an evicted plane
/// runs to seconds, so the bounds span both.
pub(crate) const ENGRAM_GATHER_BUCKETS: [f64; 12] = [
    0.000_025, 0.000_05, 0.000_1, 0.000_25, 0.000_5, 0.001, 0.002_5, 0.01, 0.05, 0.25, 1.0, 5.0,
];

/// Exact integer nanosecond equivalents of [`ENGRAM_GATHER_BUCKETS`], used on
/// the worker hot path so [`EngramGatherCounters::observe`] performs one
/// non-cumulative integer bucket increment instead of 12 `f64` comparisons and
/// up to 12 contended cross-thread atomic RMWs.
const ENGRAM_GATHER_BUCKETS_NS: [u64; ENGRAM_GATHER_BUCKETS.len()] = [
    25_000,
    50_000,
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_500_000,
    10_000_000,
    50_000_000,
    250_000_000,
    1_000_000_000,
    5_000_000_000,
];

/// One rank's mailbox gather counters, shared by every table's worker.
///
/// The workers write them after each job; `/metrics` reads them through
/// `Metrics::engram_gather`, so a rank's first-request faults are visible on
/// its own port without a trace build. Internal `buckets` store per-bucket
/// (non-cumulative) counts so each gather touches at most one bucket atomic;
/// [`Self::histogram`] computes the cumulative (`le`) prefix sum on scrape.
#[derive(Debug, Default)]
pub(crate) struct EngramGatherCounters {
    buckets: [AtomicU64; ENGRAM_GATHER_BUCKETS.len()],
    count: AtomicU64,
    sum_ns: AtomicU64,
    max_ns: AtomicU64,
    rows: AtomicU64,
    major_faults: AtomicU64,
}

impl EngramGatherCounters {
    /// Record one job: its gather time, the rows it copied and the major
    /// faults the gather took.
    pub(crate) fn observe(&self, gather_ns: u64, rows: u64, major_faults: u64) {
        let idx = ENGRAM_GATHER_BUCKETS_NS.partition_point(|&bound| gather_ns > bound);
        if let Some(slot) = self.buckets.get(idx) {
            slot.fetch_add(1, Ordering::Relaxed);
        }
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_ns.fetch_add(gather_ns, Ordering::Relaxed);
        if gather_ns > self.max_ns.load(Ordering::Relaxed) {
            self.max_ns.fetch_max(gather_ns, Ordering::Relaxed);
        }
        if rows != 0 {
            self.rows.fetch_add(rows, Ordering::Relaxed);
        }
        if major_faults != 0 {
            self.major_faults.fetch_add(major_faults, Ordering::Relaxed);
        }
    }

    /// The gather-time histogram in seconds.
    pub(crate) fn histogram(&self) -> crate::serve::Histogram<{ ENGRAM_GATHER_BUCKETS.len() }> {
        let mut running = 0u64;
        let mut buckets = [0u64; ENGRAM_GATHER_BUCKETS.len()];
        for (dst, slot) in buckets.iter_mut().zip(&self.buckets) {
            running = running.saturating_add(slot.load(Ordering::Relaxed));
            *dst = running;
        }
        crate::serve::Histogram {
            buckets,
            count: self.count.load(Ordering::Relaxed).max(running),
            sum: self.sum_ns.load(Ordering::Relaxed) as f64 / 1e9,
        }
    }

    /// The slowest gather so far, in seconds.
    pub(crate) fn max_seconds(&self) -> f64 {
        self.max_ns.load(Ordering::Relaxed) as f64 / 1e9
    }

    /// Rows the workers copied.
    pub(crate) fn rows(&self) -> u64 {
        self.rows.load(Ordering::Relaxed)
    }

    /// Major faults the workers took inside a gather.
    pub(crate) fn major_faults(&self) -> u64 {
        self.major_faults.load(Ordering::Relaxed)
    }

    /// Every counter in one fixed order, for the self-test window's copy.
    fn cells(&self) -> impl Iterator<Item = &AtomicU64> {
        let scalars = [&self.count, &self.sum_ns, &self.max_ns, &self.rows];
        let scalars = scalars.into_iter().chain([&self.major_faults]);
        self.buckets.iter().chain(scalars)
    }

    /// The counters' values, for the boot self-test window to put back.
    pub(crate) fn snapshot(&self) -> Vec<u64> {
        self.cells()
            .map(|cell| cell.load(Ordering::Relaxed))
            .collect()
    }

    /// Store back [`Self::snapshot`]'s values. Only the self-test window calls
    /// this, while its gate holds every client request.
    pub(crate) fn restore(&self, values: &[u64]) {
        for (cell, value) in self.cells().zip(values) {
            cell.store(*value, Ordering::Relaxed);
        }
    }
}

/// Per-table worker statistics. Atomic so the serving thread can read the last
/// step's numbers without joining the worker.
#[derive(Default)]
struct Stats {
    /// Time the worker spent in the row gather (the stage call only).
    gather_ns: AtomicU64,
    /// Time the worker spent waiting for the device to publish its ids. Zero
    /// for a host-hashed job.
    wait_ns: AtomicU64,
    /// Absolute host time (`ENGRAM_EPOCH`-relative) when the gather started.
    gather_start_ns: AtomicU64,
    /// Absolute host time when the gather finished. A lookahead's value is
    /// before its own launch; the captured mailbox's is after it.
    gather_end_ns: AtomicU64,
}

/// Staging frames per table. Two frames are what the official runtime keeps
/// (`helios/src/engram.rs:244`): the successor launch may be armed while the
/// current graph still consumes the first frame.
pub(crate) const STAGING_FRAMES: usize = 2;

/// Readers one table's host gather may split across.
///
/// The DSV41 window is 196,608 compact rows, almost all distinct n-gram rows
/// scattered over a 91.5 GiB table; one reader waits on a random page per row.
/// Two readers per table (two tables per rank) use four of the sixteen CPUs a
/// four-rank world owns, and the split is only taken for a populated mapping
/// with at least `PARALLEL_MIN_ROWS` rows, so a decode round never pays a
/// thread scope.
const GATHER_WORKERS: usize = 2;

/// The process-wide base of the trace's host timestamps.
static ENGRAM_EPOCH: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

/// Nanoseconds since the delivery epoch.
fn engram_now_ns() -> u64 {
    let epoch = ENGRAM_EPOCH.get_or_init(Instant::now);
    u64::try_from(epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// One job: wait for `sequence` in the table's mailbox, then gather the live
/// launch's `rows` **compact rows** into frame `frame`, or (a host prefetch
/// job) into the table's lookahead buffer.
struct Job {
    sequence: i64,
    rows: usize,
    generation: u32,
    frame: usize,
    /// The cancellation word's value when this job was enqueued (the table's,
    /// or for a deferred gather its slot's; [`cancel_jobs`]). The worker
    /// cancels the job when that word moves, so an earlier abort cannot.
    cancel_generation: u64,
    /// Host-computed compact row ids for a prefill lookahead. `None` is the
    /// captured mailbox handshake: the worker waits for the graph's sequence
    /// and reads the ids the device hashed. `Some` is the lookahead arm: the
    /// rows were hashed on the host from the chunk's known token window, so
    /// the worker may fill the frame before the graph reaches its `_lookup`.
    /// The device still hashes and publishes its own ids; nobody reads them
    /// for this launch.
    ids: Option<Vec<i64>>,
    /// A host prefetch job writes into [`PrefetchSlot`]'s buffer and publishes
    /// the result there, instead of a staging frame and its device flag. No
    /// device work is ordered against this job: the bytes are copied into a
    /// frame later, when the rung they belong to actually launches.
    prefetch: Option<PrefetchJob>,
}

/// The slot and stamp of one host prefetch job.
struct PrefetchJob {
    slot: Arc<PrefetchSlot>,
    generation: u64,
}

/// Cache-line padded atomic index preventing false sharing between the serving
/// thread (`tail`) and the Engram mailbox worker (`head`).
#[repr(align(64))]
struct PaddedAtomicUsize(AtomicUsize);

const JOB_RING_SLOTS: usize = 4;
const JOB_RING_MASK: usize = JOB_RING_SLOTS - 1;
/// Short user-space spin before parking on the condvar; absorbs back-to-back
/// decode rounds without a futex round-trip while staying idle when quiet.
const WORKER_RECV_SPINS: u32 = 1024;
/// Short producer spin when the bounded queue is full or in capacity-0
/// rendezvous mode before parking on the producer condvar.
const PRODUCER_SEND_SPINS: u32 = 256;

/// Lock-free bounded SPSC job mailbox between one serving rank thread and one
/// Engram mailbox worker thread, replacing `std::sync::mpsc::sync_channel`'s
/// per-send mutex and futex round-trip on the steady-state decode path.
///
/// Supports `capacity == 0` (synchronous rendezvous used by test fixtures) and
/// `1..=JOB_RING_SLOTS` (bounded ring; `STAGING_FRAMES == 2` in production).
struct JobQueue {
    slots: [std::cell::UnsafeCell<Option<Job>>; JOB_RING_SLOTS],
    capacity: usize,
    head: PaddedAtomicUsize,
    tail: PaddedAtomicUsize,
    closed: AtomicBool,
    consumer_parked: AtomicBool,
    producer_parked: AtomicBool,
    park_mu: Mutex<()>,
    consumer_cv: Condvar,
    producer_cv: Condvar,
}

// SAFETY: `JobQueue` is strictly single-producer (`JobSender`, `!Clone` and
// `!Sync`) and single-consumer (`JobReceiver`, `!Clone` and `!Sync`). Each
// ring slot is written exclusively by the producer while
// `tail.wrapping_sub(head) < effective_cap <= JOB_RING_SLOTS` before
// `tail.store(next, Release)` and read exclusively by the consumer after
// `tail.load(Acquire)` observes `next` and before `head.store(next, Release)`.
// `Job: Send` transfers cleanly across threads.
unsafe impl Sync for JobQueue {}

impl Drop for JobQueue {
    fn drop(&mut self) {
        for slot in &mut self.slots {
            *slot.get_mut() = None;
        }
    }
}

impl JobQueue {
    #[inline]
    fn effective_cap(&self) -> usize {
        self.capacity.max(1)
    }

    #[inline]
    fn wake_consumer_if_parked(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.consumer_parked.load(Ordering::Relaxed) {
            let _guard = self
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.consumer_cv.notify_one();
        }
    }

    #[inline]
    fn wake_producer_if_parked(&self) {
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.producer_parked.load(Ordering::Relaxed) {
            let _guard = self
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.producer_cv.notify_one();
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let _guard = self
            .park_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.consumer_cv.notify_all();
        self.producer_cv.notify_all();
    }
}

/// Producer half of [`job_channel`]; `!Clone` and `!Sync` to enforce strict
/// single-producer ownership at compile time.
struct JobSender {
    queue: Arc<JobQueue>,
    _not_sync: std::marker::PhantomData<std::cell::Cell<()>>,
}

impl JobSender {
    fn send(&self, job: Job) -> std::result::Result<(), ()> {
        let q = &*self.queue;
        if q.closed.load(Ordering::Acquire) {
            return Err(());
        }
        let tail = q.tail.0.load(Ordering::Relaxed);
        let cap = q.effective_cap();
        if tail.wrapping_sub(q.head.0.load(Ordering::Acquire)) >= cap {
            let mut spins = 0u32;
            while tail.wrapping_sub(q.head.0.load(Ordering::Acquire)) >= cap {
                if q.closed.load(Ordering::Acquire) {
                    return Err(());
                }
                if spins < PRODUCER_SEND_SPINS {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    let mut guard = q
                        .park_mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.producer_parked.store(true, Ordering::SeqCst);
                    if tail.wrapping_sub(q.head.0.load(Ordering::Acquire)) < cap
                        || q.closed.load(Ordering::Acquire)
                    {
                        q.producer_parked.store(false, Ordering::Relaxed);
                        break;
                    }
                    guard = q
                        .producer_cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.producer_parked.store(false, Ordering::Relaxed);
                    drop(guard);
                }
            }
            if q.closed.load(Ordering::Acquire) {
                return Err(());
            }
        }
        // SAFETY: single producer owns `tail`, and `tail - head < cap <= JOB_RING_SLOTS`
        // guarantees the consumer has already released this ring slot.
        unsafe {
            *q.slots[tail & JOB_RING_MASK].get() = Some(job);
        }
        let next_tail = tail.wrapping_add(1);
        q.tail.0.store(next_tail, Ordering::Release);
        q.wake_consumer_if_parked();
        // Capacity-0 rendezvous (test fixtures): wait until the consumer pops
        // this item (or closes the channel) before returning.
        if q.capacity == 0 {
            let mut spins = 0u32;
            while q.head.0.load(Ordering::Acquire) != next_tail {
                if q.closed.load(Ordering::Acquire) {
                    if q.head.0.load(Ordering::Acquire) == next_tail {
                        break;
                    }
                    return Err(());
                }
                if spins < PRODUCER_SEND_SPINS {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    let mut guard = q
                        .park_mu
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.producer_parked.store(true, Ordering::SeqCst);
                    if q.head.0.load(Ordering::Acquire) == next_tail
                        || q.closed.load(Ordering::Acquire)
                    {
                        q.producer_parked.store(false, Ordering::Relaxed);
                        break;
                    }
                    guard = q
                        .producer_cv
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    q.producer_parked.store(false, Ordering::Relaxed);
                    drop(guard);
                }
            }
        }
        Ok(())
    }
}

impl Drop for JobSender {
    fn drop(&mut self) {
        self.queue.close();
    }
}

/// Consumer half of [`job_channel`]; `!Clone` and `!Sync` to enforce strict
/// single-consumer ownership at compile time.
struct JobReceiver {
    queue: Arc<JobQueue>,
    _not_sync: std::marker::PhantomData<std::cell::Cell<()>>,
}

impl JobReceiver {
    fn recv(&self) -> Option<Job> {
        let q = &*self.queue;
        let head = q.head.0.load(Ordering::Relaxed);
        loop {
            if head != q.tail.0.load(Ordering::Acquire) {
                // SAFETY: `head != tail` observed with `Acquire` proves the
                // producer finished writing `slots[head & JOB_RING_MASK]` and
                // will not overwrite it until `head` advances with `Release`.
                let job = unsafe { (*q.slots[head & JOB_RING_MASK].get()).take() };
                q.head.0.store(head.wrapping_add(1), Ordering::Release);
                q.wake_producer_if_parked();
                return job;
            }
            if q.closed.load(Ordering::Acquire) {
                // Re-check `tail` once after observing `closed` so any job sent
                // before `JobSender::drop` is drained before exiting.
                if head != q.tail.0.load(Ordering::Acquire) {
                    continue;
                }
                return None;
            }
            let mut found = false;
            for _ in 0..WORKER_RECV_SPINS {
                std::hint::spin_loop();
                if head != q.tail.0.load(Ordering::Acquire) || q.closed.load(Ordering::Acquire) {
                    found = true;
                    break;
                }
            }
            if found {
                continue;
            }
            let mut guard = q
                .park_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.consumer_parked.store(true, Ordering::SeqCst);
            if head != q.tail.0.load(Ordering::Acquire) || q.closed.load(Ordering::Acquire) {
                q.consumer_parked.store(false, Ordering::Relaxed);
                continue;
            }
            guard = q
                .consumer_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            q.consumer_parked.store(false, Ordering::Relaxed);
            drop(guard);
        }
    }
}

impl Drop for JobReceiver {
    fn drop(&mut self) {
        self.queue.close();
    }
}

fn job_channel(capacity: usize) -> (JobSender, JobReceiver) {
    assert!(capacity <= JOB_RING_SLOTS);
    let queue = Arc::new(JobQueue {
        slots: std::array::from_fn(|_| std::cell::UnsafeCell::new(None)),
        capacity,
        head: PaddedAtomicUsize(AtomicUsize::new(0)),
        tail: PaddedAtomicUsize(AtomicUsize::new(0)),
        closed: AtomicBool::new(false),
        consumer_parked: AtomicBool::new(false),
        producer_parked: AtomicBool::new(false),
        park_mu: Mutex::new(()),
        consumer_cv: Condvar::new(),
        producer_cv: Condvar::new(),
    });
    (
        JobSender {
            queue: Arc::clone(&queue),
            _not_sync: std::marker::PhantomData,
        },
        JobReceiver {
            queue,
            _not_sync: std::marker::PhantomData,
        },
    )
}

/// One table's host pre-gather slot.
///
/// The worker owns the buffer; this slot is the only thing the serving thread
/// and the worker share. `armed` stamps the one outstanding gather and makes a
/// second arm wait for the next window (the lookahead is opportunistic: a
/// busy table falls back to the captured mailbox, it never queues a second
/// 52 MB gather). A stale completion — the rung was abandoned, or another lane
/// took the slot — is dropped by the generation check.
struct PrefetchSlot {
    state: Mutex<PrefetchState>,
    done: Condvar,
    /// The current lookahead buffer base address. When `MailboxTable` owns a
    /// pinned `prefetch_plane`, `complete_prefetch_with` swaps it with the
    /// idle `staging[frame]` plane in O(1) and publishes the new address here
    /// (`Release`) before the next deferred prefetch job is sent.
    buffer: AtomicUsize,
    /// The cancellation word a deferred gather on this table is stamped with
    /// instead of the table's `cancel_generation`; only a stop moves it
    /// ([`cancel_jobs`]).
    cancel: AtomicU64,
}

#[derive(Default)]
struct PrefetchState {
    armed: Option<u64>,
    done: Option<PrearmDone>,
}

/// The worker's completion of one host prefetch.
struct PrearmDone {
    generation: u64,
    rows: usize,
    failure: Option<Failure>,
    gather_ns: u64,
    gather_start_ns: u64,
    gather_end_ns: u64,
}

impl PrefetchSlot {
    fn new(buffer: usize) -> Self {
        Self {
            state: Mutex::new(PrefetchState::default()),
            done: Condvar::new(),
            buffer: AtomicUsize::new(buffer),
            cancel: AtomicU64::new(0),
        }
    }

    /// Whether a host gather already owns this slot.
    fn is_armed(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .armed
            .is_some()
    }

    /// Claim the slot for `generation`, or `false` when a gather is still in
    /// flight (the caller keeps the captured mailbox for this rung).
    fn arm(&self, generation: u64) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.armed.is_some() {
            return false;
        }
        state.armed = Some(generation);
        state.done = None;
        true
    }

    /// Give up an arm whose rung was never launched. A gather still running
    /// for this stamp is discarded when it publishes.
    fn abandon(&self, generation: u64) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.armed == Some(generation) {
            state.armed = None;
            state.done = None;
        }
        self.done.notify_all();
    }

    /// Publish one completed gather. A completion whose rung was abandoned or
    /// superseded is dropped.
    fn publish(&self, done: PrearmDone) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.armed == Some(done.generation) {
            state.done = Some(done);
            self.done.notify_all();
        }
    }

    /// Wait for this generation's gather.
    fn wait(&self, generation: u64) -> Result<PrearmDone> {
        let deadline = Instant::now() + MAILBOX_TIMEOUT;
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if let Some(done) = state.done.take_if(|done| done.generation == generation) {
                state.armed = None;
                return Ok(done);
            }
            if state.armed != Some(generation) {
                bail!("Engram prefetch generation {generation} was abandoned");
            }
            let now = Instant::now();
            if now >= deadline {
                bail!("Engram prefetch did not finish within {MAILBOX_TIMEOUT:?}");
            }
            let (next, timeout) = self
                .done
                .wait_timeout(state, deadline.saturating_duration_since(now))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state = next;
            if timeout.timed_out() && state.done.is_none() {
                bail!("Engram prefetch did not finish within {MAILBOX_TIMEOUT:?}");
            }
        }
    }
}

/// One lane's outstanding host prefetch: the slot stamp per table and the
/// row geometry the frames must fit.
///
/// Dropping it abandons the stamps, so a rung that never launches (a refused
/// ladder, a stop, a mismatched graph) cannot leave a table's slot armed.
pub(crate) struct PendingPrefetch {
    generation: u64,
    tokens: usize,
    live_tokens: usize,
    rows: Vec<usize>,
    tables: Vec<(u32, Arc<PrefetchSlot>)>,
}

impl Drop for PendingPrefetch {
    fn drop(&mut self) {
        for (_, slot) in &self.tables {
            slot.abandon(self.generation);
        }
    }
}

/// Why a launch's delivery failed. A failure is always published on the
/// staging flag before `finish` reads it, so the device is never left waiting
/// for a worker that will not signal.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Failure {
    /// The launch was aborted before its mailbox published.
    Cancelled,
    /// The graph did not publish its sequence before the deadline.
    Timeout { sequence: i64 },
    /// The row gather failed (a bad id, an I/O error, a short read).
    Gather(String),
    /// The worker thread panicked; the staging plane was zeroed.
    Panicked(String),
    /// The worker thread exited without publishing this generation.
    WorkerGone,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cancelled => f.write_str("mailbox delivery cancelled"),
            Self::Timeout { sequence } => {
                write!(f, "mailbox did not publish sequence {sequence} in time")
            }
            Self::Gather(detail) => write!(f, "mailbox gather failed: {detail}"),
            Self::Panicked(detail) => write!(f, "mailbox worker panicked: {detail}"),
            Self::WorkerGone => f.write_str("mailbox worker exited before it published"),
        }
    }
}

/// The raw pointers and geometry one worker thread owns.
///
/// Per-frame failure slots with a lock-free empty fast path.
///
/// Healthy decode rounds clear the armed frame on enqueue (`arm` /
/// `commit_prefetch`) and take the retiring frame in `finish`. Guarding the
/// mutex with per-frame `AtomicBool` presence bits bypasses mutex acquisition
/// on every healthy round while preserving linearizable `Release`/`Acquire`
/// failure visibility.
struct ErrorSlots {
    has_error: [AtomicBool; STAGING_FRAMES],
    slots: Mutex<[Option<Failure>; STAGING_FRAMES]>,
}

impl ErrorSlots {
    fn new() -> Self {
        Self {
            has_error: std::array::from_fn(|_| AtomicBool::new(false)),
            slots: Mutex::new(std::array::from_fn(|_| None)),
        }
    }

    fn clear(&self, frame: usize) {
        if !self.has_error[frame].load(Ordering::Acquire) {
            return;
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[frame] = None;
        self.has_error[frame].store(false, Ordering::Release);
    }

    fn record(&self, frame: usize, failure: Failure) {
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard[frame] = Some(failure);
        self.has_error[frame].store(true, Ordering::Release);
    }

    fn take(&self, frame: usize) -> Option<Failure> {
        if !self.has_error[frame].load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let taken = guard[frame].take();
        self.has_error[frame].store(false, Ordering::Release);
        taken
    }

    #[cfg(test)]
    fn is_all_none(&self) -> bool {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .all(Option::is_none)
    }

    #[cfg(test)]
    fn peek(&self, frame: usize) -> Option<Failure> {
        self.slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[frame]
            .clone()
    }
}

/// The two staging frames are the same in every table: the delivery cycles
/// frame 0, 1, 0, … in lockstep, so a table's worker can write one frame while
/// the transfer stream still uploads the other.
struct WorkerSetup {
    layer: u32,
    geometry: MailboxGeometry,
    ring: usize,
    ring_flag: usize,
    staging_flag: [usize; STAGING_FRAMES],
    staging: Arc<[AtomicUsize; STAGING_FRAMES]>,
    /// Generation whose ring ids this worker has already copied. `begin` waits
    /// for the previous launch's value before it clears the shared ring word.
    ring_consumed: Arc<AtomicU64>,
    error: Arc<ErrorSlots>,
    stats: Arc<[Stats; STAGING_FRAMES]>,
    /// Legacy pageable lookahead buffer used only by CPU test harnesses that
    /// construct `WorkerSetup` directly without a pinned `prefetch_plane`.
    /// Production boots allocate a CUDA-pinned `MailboxTable::prefetch_plane`
    /// and leave this vector empty.
    prefetch: Vec<u8>,
    /// The rank's gather counters, shared by every table's worker.
    gather: Arc<EngramGatherCounters>,
    /// How long the worker waits for the graph's ring sequence: the serving
    /// loop's [`MAILBOX_TIMEOUT`]. A test that parks a worker shortens it.
    ring_timeout: Duration,
    /// The CPU stream model can advance just this job past its ring deadline.
    #[cfg(test)]
    expire_ring_generation: Option<Arc<AtomicU64>>,
}

/// One table's pinned staging frames and transfer stream.
struct MailboxTable {
    layer: u32,
    geometry: MailboxGeometry,
    ring: u64,
    stream: u64,
    event: u64,
    /// The graph's device-visible mailbox flag is the ring's last i64; each
    /// frame has its own mapped staging flag and DEVICEMAP plane. Owned here
    /// for its lifetime; launches read the boot-cached device alias below.
    #[allow(dead_code)]
    staging_flag: [ember_cuda::Pinned; STAGING_FRAMES],
    /// Boot-cached `cuMemHostGetDevicePointer_v2` aliases for `staging_flag`,
    /// avoiding a driver lookup on every launch × table × rank.
    staging_flag_dev: [u64; STAGING_FRAMES],
    staging: [ember_cuda::Pinned; STAGING_FRAMES],
    /// Live base addresses of `staging[0..STAGING_FRAMES]`, shared with the
    /// worker so an O(1) pinned swap with `prefetch_plane` updates the address
    /// the worker writes on subsequent launches without any memcpy.
    staging_ptrs: Arc<[AtomicUsize; STAGING_FRAMES]>,
    /// Third CUDA-pinned DEVICEMAP staging plane reserved for deferred host
    /// lookahead gathers (`None` in legacy test harnesses). Swapped in O(1)
    /// with `staging[frame]` at launch.
    prefetch_plane: Option<ember_cuda::Pinned>,
    sender: Option<JobSender>,
    worker: Option<JoinHandle<()>>,
    /// Cancellation generation for this table. `abort` increments it; every
    /// job carries the value it saw at enqueue and is cancelled only when
    /// this word no longer matches. A new job after an abort therefore starts
    /// uncancelled without clearing a bit an old worker still reads.
    cancel_generation: Arc<AtomicU64>,
    /// One failure slot per frame: an aborted launch's late error cannot fail
    /// the next request, and two outstanding launches cannot overwrite each
    /// other's failure.
    error: Arc<ErrorSlots>,
    stats: Arc<[Stats; STAGING_FRAMES]>,
    ring_consumed: Arc<AtomicU64>,
    /// The host pre-gather slot the worker publishes into. Its buffer is the
    /// `WorkerSetup::prefetch` vector the worker owns.
    prefetch: Arc<PrefetchSlot>,
}

impl MailboxTable {
    fn ring_flag(&self) -> *mut i64 {
        // SAFETY: the ring is a package-declared mapped-host allocation and the
        // table validated its capacity and alignment at boot.
        unsafe { (self.ring as *mut i64).add(self.geometry.ring_words - 1) }
    }
}

/// The transfer-stream operations one launch enqueues, in order.
///
/// Split from `Session` so the ordering edge the successor race depends on is
/// executable in a CPU test: the consumer wait must precede both HtoD copies.
trait FrameTransfer {
    fn wait_consumer(&self, event: u64) -> Result<()>;
    fn wait_staging(&self, addr: u64, generation: u32) -> Result<()>;
    fn upload(&self, dst: u64, src: *const u8, bytes: usize, what: &'static str) -> Result<()>;
    /// Upload both weight and scale planes of one frame.
    ///
    /// The default submits the two planes sequentially via [`Self::upload`];
    /// [`CudaFrameTransfer`] overrides this on the SM mailbox-copy path to
    /// launch `ember_mailbox_copy_pair` once using the frame's boot-cached
    /// `DEVICEMAP` alias.
    #[allow(clippy::too_many_arguments)]
    fn upload_pair(
        &self,
        weight_dst: u64,
        weight_src: *const u8,
        weight_bytes: usize,
        scale_dst: u64,
        scale_src: *const u8,
        scale_bytes: usize,
        _scale_offset: usize,
    ) -> Result<()> {
        if weight_bytes > 0 {
            self.upload(weight_dst, weight_src, weight_bytes, "weight")?;
        }
        if scale_bytes > 0 {
            self.upload(scale_dst, scale_src, scale_bytes, "scale")?;
        }
        Ok(())
    }
    fn record_ready(&self) -> Result<()>;
}

/// The production transfer stream: one `cuStreamWaitValue32`, one
/// `cuStreamWaitEvent`, two HtoD copies (or one fused SM copy kernel on the
/// captured mailbox path) and `cuEventRecord`.
struct CudaFrameTransfer<'a> {
    cuda: &'a ember_cuda::Cuda,
    stream: u64,
    event: u64,
    layer: u32,
    sm_copy: Option<ember_cuda::Function>,
    /// Boot-cached `DEVICEMAP` device alias of the active staging frame's base
    /// pointer (`Some` on the SM mailbox-copy path; `None` for Copy-Engine
    /// HtoD transfers).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    staging_dev: Option<u64>,
}

impl FrameTransfer for CudaFrameTransfer<'_> {
    fn wait_consumer(&self, event: u64) -> Result<()> {
        self.cuda
            .stream_wait_event(self.stream, event)
            .with_context(|| format!("Engram layer {} consumer wait", self.layer))
    }

    fn wait_staging(&self, addr: u64, generation: u32) -> Result<()> {
        self.cuda
            .stream_wait_value32(self.stream, addr, generation)
            .with_context(|| format!("Engram layer {} staging wait", self.layer))
    }

    fn upload(&self, dst: u64, src: *const u8, bytes: usize, what: &'static str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        // SAFETY: `src` names `bytes` inside a DEVICEMAP-pinned frame the
        // caller owns; the destination is the package's signed compact plane.
        unsafe {
            match &self.sm_copy {
                Some(kernel) => self
                    .cuda
                    .upload_mailbox_sm(kernel, self.stream, dst, src, bytes),
                None => self.cuda.copy_htod_async_raw(self.stream, dst, src, bytes),
            }
        }
        .with_context(|| format!("Engram layer {} {what} upload", self.layer))
    }

    fn upload_pair(
        &self,
        weight_dst: u64,
        weight_src: *const u8,
        weight_bytes: usize,
        scale_dst: u64,
        scale_src: *const u8,
        scale_bytes: usize,
        scale_offset: usize,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let (Some(kernel), Some(base_dev)) = (&self.sm_copy, self.staging_dev) {
            let scale_dev = base_dev.checked_add(scale_offset as u64).ok_or_else(|| {
                anyhow::anyhow!("Engram layer {} scale device alias overflow", self.layer)
            })?;
            // SAFETY: `base_dev` is the `DEVICEMAP` device alias of the live
            // `Pinned::new_mapped` staging frame (`staging_bytes` long), and
            // `scale_offset + scale_bytes <= staging_bytes` by
            // `MailboxGeometry::resolve`. Both device destinations are this
            // table's signed compact planes, ordered after the consumer and
            // staging waits already enqueued on `self.stream`.
            return unsafe {
                self.cuda.upload_mailbox_sm_pair_dev(
                    kernel,
                    self.stream,
                    weight_dst,
                    base_dev,
                    weight_bytes,
                    scale_dst,
                    scale_dev,
                    scale_bytes,
                )
            }
            .with_context(|| format!("Engram layer {} weight+scale upload", self.layer));
        }
        #[cfg(not(feature = "cuda"))]
        let _ = scale_offset;
        if weight_bytes > 0 {
            self.upload(weight_dst, weight_src, weight_bytes, "weight")?;
        }
        if scale_bytes > 0 {
            self.upload(scale_dst, scale_src, scale_bytes, "scale")?;
        }
        Ok(())
    }

    fn record_ready(&self) -> Result<()> {
        self.cuda
            .event_record(self.event, self.stream)
            .with_context(|| format!("Engram layer {} readiness event", self.layer))
    }
}

/// Enqueue one frame's transfer work.
///
/// Order is the safety property: the consumer-completed wait comes first, so a
/// successor's HtoD cannot overwrite the shared device compact plane while the
/// previous graph's `_lookup` can still read it. Then the worker's staging
/// generation releases the frame, the two planes copy at destination offset 0,
/// and the readiness event releases the waiting graph. Destination offset 0
/// leaves the dead tail untouched.
fn enqueue_frame_copy(
    transfer: &impl FrameTransfer,
    staging_flag: u64,
    generation: u32,
    consumer: Option<u64>,
    geometry: &MailboxGeometry,
    staging: *const u8,
    rows: usize,
    // Whether the worker must publish `generation` on the frame's staging
    // flag before the copy. A host prefetch's frame was filled on the serving
    // thread, so there is no worker write to wait for; the copy still waits
    // for the previous graph's consumer event.
    staged: bool,
) -> Result<()> {
    if let Some(event) = consumer {
        transfer.wait_consumer(event)?;
    }
    if staged {
        transfer.wait_staging(staging_flag, generation)?;
    }
    let weight_bytes = geometry.weight_bytes(rows);
    let scale_bytes = geometry.scale_bytes(rows);
    if weight_bytes > 0 || scale_bytes > 0 {
        // SAFETY: `staging` is the base of a frame of `geometry.staging_bytes`;
        // `scale_offset + scale_bytes(rows) <= staging_bytes` by the geometry
        // check, so the scale region is inside the same allocation.
        let scale = unsafe { staging.add(geometry.scale_offset) };
        transfer.upload_pair(
            geometry.weight_va,
            staging,
            weight_bytes,
            geometry.scale_va,
            scale,
            scale_bytes,
            geometry.scale_offset,
        )?;
    }
    transfer.record_ready()
}

/// The n-gram look-back DSV41's maximum order 4 needs: the hasher at position
/// `i` reads `i-3..=i`. The signed table's multiplier count is the authority
/// (`host_prefill_rows` reads it per table); this constant names the DSV41
/// case the tests and the doc use.
#[cfg(test)]
const ENGRAM_LOOKBACK: usize = 3;

/// Hash one prefill window on the host, in the same `[position][head]` order
/// the device `_hash` node writes to the mailbox ring.
///
/// `start..end` is the live window in `prompt` (raw tokenizer ids). Positions
/// whose id is outside the signed token map are the reference's DEAD marker;
/// their compact rows are `-1`, which `RowSource::stage_ids` zero-fills and
/// the consumer masks. A blocked n-gram inside the window still hashes the
/// pad row, exactly as `EngramHasher::row_ids` does.
///
/// The graph's `_hash` publishes a different id for a live out-of-vocabulary
/// (image) position: it compresses the token to `-1`, hashes the **pad** row
/// and publishes that nonnegative id, while this function replaces all
/// `heads` ids for the position with `-1`. The DSV41 mix masks image
/// positions, so the consumer never reads either id there; this is a
/// host/graph row-id difference on a masked position, not a different text
/// output. `mailbox_window_ids_vs_pinned_graph_equation` pins the host `-1` and
/// the graph's nonnegative id for every position of a window.
#[cfg(test)]
fn host_prefill_rows(
    catalog: &ember_core::engram::EngramCatalog,
    table: &ember_core::engram::EngramTable,
    prompt: &[u32],
    start: usize,
    end: usize,
) -> Result<Vec<i64>> {
    if start >= end || end > prompt.len() {
        bail!(
            "Engram lookahead window {start}..{end} is outside the {}-token prompt",
            prompt.len()
        );
    }
    let hasher = table.hasher(catalog)?;
    Ok(hasher.hash_window_u32_to_i64(prompt, start, end)?)
}

fn host_prefill_rows_compiled(
    compiled: &ember_core::engram::CompiledEngramHasher,
    catalog: &ember_core::engram::EngramCatalog,
    table: &ember_core::engram::EngramTable,
    prompt: &[u32],
    start: usize,
    end: usize,
) -> Result<Vec<i64>> {
    if start >= end || end > prompt.len() {
        bail!(
            "Engram lookahead window {start}..{end} is outside the {}-token prompt",
            prompt.len()
        );
    }
    Ok(compiled.hash_window_u32_to_i64(catalog, table, prompt, start, end)?)
}

fn trace_engram_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("EMBER_TRACE_ENGRAM").is_some())
}

struct Ticket {
    generation: u32,
    frame: usize,
    graph: std::rc::Rc<str>,
    sequence: i64,
    /// The graph's packed-token capacity.
    tokens: usize,
    /// The live prefix this launch consumes; the uploaded row extent.
    live_tokens: usize,
    rows: usize,
    /// Host time of this launch's consumer-event record (`ENGRAM_EPOCH`-
    /// relative). Compared with the frame's `gather_end_ns`, a positive
    /// difference is the lookahead's headroom before its own launch.
    launch_ns: u64,
    /// Whether the frame came from the deferred host lookahead (its rows were
    /// gathered before this launch and copied in at arm time).
    host_prefetch: bool,
}

/// The launch ledger shared between the delivery and its launch guards.
///
#[derive(Default)]
struct TicketState {
    tickets: std::collections::VecDeque<Ticket>,
    next_frame: usize,
    generation: u32,
    /// The generation of the last armed launch; its worker must copy the ring
    /// ids before the next launch clears the shared sequence word.
    last_armed: Option<u32>,
    /// The frame of the last launch whose consumer event was recorded and
    /// which the next copy must wait on. Survives `abort`: a failed successor
    /// must still be ordered after the last graph that actually ran.
    last_consumer: Option<usize>,
    /// The frame the last `begin` armed; `record_consumer` consumes it after
    /// the graph launch. A launch that never armed (no Engram rows) leaves it
    /// `None`.
    pending_frame: Option<usize>,
    /// Last armed graph name, interned so consecutive decode steps on the same
    /// graph avoid allocating a fresh `String` or taking atomic refcounts.
    last_graph: Option<std::rc::Rc<str>>,
}

impl TicketState {
    fn intern_graph(&mut self, graph: &str) -> std::rc::Rc<str> {
        if let Some(cached) = self.last_graph.as_ref() {
            if cached.as_ref() == graph {
                return std::rc::Rc::clone(cached);
            }
        }
        let interned: std::rc::Rc<str> = std::rc::Rc::from(graph);
        self.last_graph = Some(std::rc::Rc::clone(&interned));
        interned
    }
}

/// The delivery's abort action, shared with every launch guard.
type AbortAction = std::rc::Rc<dyn Fn()>;

///
///
///
/// Exactly one of the two happens because `finish` removes the generation from
/// the same ledger Drop inspects.
pub(crate) struct EngramTicketGuard {
    state: std::rc::Rc<std::cell::RefCell<TicketState>>,
    abort: AbortAction,
    /// The same abort without the transfer-stream waits, used when the rank is
    /// stopping: the ledger still clears, but a worker parked in row-gather I/O
    /// cannot hold the rank past the drain bound.
    abort_stop: AbortAction,
    generation: u32,
}

impl Drop for EngramTicketGuard {
    fn drop(&mut self) {
        let armed = self
            .state
            .borrow()
            .tickets
            .iter()
            .any(|ticket| ticket.generation == self.generation);
        if armed {
            if crate::serve::shutdown::requested() {
                (self.abort_stop)();
            } else {
                (self.abort)();
            }
        }
    }
}

/// All tables' delivery state.
pub(crate) struct MailboxDelivery {
    tables: Vec<MailboxTable>,
    /// The signed catalog, kept for the prefill lookahead's host hasher. The
    /// row bytes a lookahead uploads are the same rows the device `_hash`
    /// would name for the same packed window; the catalog is the authority
    /// for that hash and is small (the 99,092-entry token map).
    catalog: ember_core::engram::EngramCatalog,
    /// Precomputed table hash reciprocals keyed by layer id, compiled once at
    /// boot so prefill lookahead rungs avoid per-rung 64-bit divisions.
    compiled_hashers: Vec<(u32, ember_core::engram::CompiledEngramHasher)>,
    state: std::rc::Rc<std::cell::RefCell<TicketState>>,
    /// Stamps one deferred host prefetch. Separate from the launch generation:
    /// a prefetch is claimed when the rung before it launches and consumed
    /// when its own rung launches, which can be several launches later.
    prefetch_generation: u64,
    abort: AbortAction,
    /// The stop variant of [`Self::abort`]: clears the same ledger and cancels
    /// the same workers, but performs no transfer-stream wait, because a SIGINT
    /// stop must not be held by a worker that is still gathering rows.
    abort_stop: AbortAction,
    unproven: std::rc::Rc<std::cell::Cell<bool>>,
    /// Set by [`Self::join_at_stop`] before it joins the workers.
    ///
    leak_row_sources: Arc<AtomicBool>,
    /// The rank's gather counters; `/metrics` holds a clone.
    gather: Arc<EngramGatherCounters>,
    /// Per-graph packed-token capacity cache for [`crate::serve::Serving::engram_rows_for`],
    /// avoiding repeated linear scans over `contracts.model.graphs` and
    /// `plan.buffers` (and avoiding per-step `HashMap` SipHash overhead) on
    /// every decode round.
    graph_rows_cache: std::cell::RefCell<Vec<(Box<str>, usize)>>,
    /// One completion event per staging frame, recorded on the **serving**
    /// stream after the graph that consumes the frame's device rows. The next
    /// launch's transfer stream waits on it before its HtoD, so the shared
    /// device compact plane is never overwritten while the previous graph's
    /// `_lookup` can still read it. This is the official runtime's ordering
    /// edge: the readiness event releases the consumer, and the next producer
    /// is ordered after that consumer, not after the ring-id copy.
    consumer: [u64; STAGING_FRAMES],
    /// Owns the consumer events so `Drop` can destroy them. The readiness
    /// events belong to the session. `None` in the ledger tests, which never
    /// create an event.
    cuda: Option<std::rc::Rc<ember_cuda::Cuda>>,
    /// A witness held by the stop-disposition test ([`Self::witnessed_for_test`]):
    /// the test keeps a clone, so its strong count outlives this value exactly
    /// while the owner leaked the delivery rather than freeing the staging
    /// planes it owns. `Pinned` needs a device, so no CPU test can hold a real
    /// plane. Read only by being dropped, hence the `dead_code` allow.
    #[cfg(test)]
    #[allow(dead_code)]
    drop_witness: Option<std::rc::Rc<()>>,
    /// The thread half of one stand-in table, for the CPU stop test
    /// ([`Self::with_test_worker`]). A real `MailboxTable` needs pinned planes,
    /// which need a device; the channel and the join handle are what the stop
    /// disposition decides about, and they need no CUDA.
    #[cfg(test)]
    test_worker: Option<TestWorker>,
}

/// One stand-in mailbox worker: the part a stop joins.
#[cfg(test)]
struct TestWorker {
    sender: Option<std::sync::mpsc::Sender<()>>,
    worker: Option<JoinHandle<()>>,
}

/// Cancel one table's enqueued jobs for an abort.
///
fn cancel_jobs(cancel_generation: &AtomicU64, prefetch: &PrefetchSlot, stop: bool) {
    // Move the generation, not a shared boolean: every job already enqueued
    // carries the old value and is cancelled; a job enqueued after this point
    // carries the new value and is not.
    cancel_generation.fetch_add(1, Ordering::AcqRel);
    if stop {
        prefetch.cancel.fetch_add(1, Ordering::AcqRel);
    }
}

/// Build the abort action shared by the delivery and its launch guards.
///
/// `tables` yields one `(transfer stream, cancellation generation, prefetch
/// slot)` per table ([`cancel_jobs`]). Keeping the action in a closure
/// (rather than putting the tables behind a shared `RefCell`) lets a guard
/// run the same abort from `Drop`, where no `&Session` or `&mut
/// MailboxDelivery` exists, without changing any table ownership.
///
/// `sync` waits on one transfer stream (`cuStreamSynchronize` in production);
/// it is a parameter so the CPU fuzz (`tests/abort_fuzz.rs`) runs this same
/// action over a real worker with no device.
///
///
fn abort_action(
    state: std::rc::Rc<std::cell::RefCell<TicketState>>,
    sync: std::rc::Rc<dyn Fn(u64)>,
    tables: impl IntoIterator<Item = (u64, Arc<AtomicU64>, Arc<PrefetchSlot>)>,
    unproven: std::rc::Rc<std::cell::Cell<bool>>,
    sync_streams: bool,
) -> AbortAction {
    let tables: Vec<_> = tables.into_iter().collect();
    std::rc::Rc::new(move || {
        if !sync_streams {
            unproven.set(true);
        }
        for (stream, cancel_generation, prefetch) in &tables {
            cancel_jobs(cancel_generation, prefetch, !sync_streams);
            if sync_streams {
                // The worker publishes its generation on cancellation, so this
                // wait cannot outlive the timeout.
                sync(*stream);
            }
        }
        let mut state = state.borrow_mut();
        state.tickets.clear();
        state.last_armed = None;
        state.pending_frame = None;
        // `last_consumer` deliberately survives: the last graph that actually
        // launched may still read the device plane, so the next copy must keep
        // waiting on its event. A completed event costs nothing to wait on.
    })
}

/// The timeout a worker gives the device to publish its sequence. A graph that
/// never publishes must fail the request, not hang the serving stream.
const MAILBOX_TIMEOUT: Duration = Duration::from_secs(10);

impl MailboxDelivery {
    /// Open one worker and transfer stream per catalog table.
    ///
    /// The catalog, the plan's `engram_<layer>_requests` host allocation and
    /// the catalog's `ready_event` are all required: `full` is the captured
    /// handshake, not a fallback that guesses the ring. A package without the
    /// mailbox is refused at boot, never served with wrong rows.
    pub(crate) fn new(
        s: &mut Session,
        catalog: &ember_core::engram::EngramCatalog,
        sources: Vec<ember_core::engram::RowSource>,
    ) -> Result<Self> {
        if sources.len() != catalog.tables.len() {
            bail!(
                "Engram full delivery needs one row source per table ({} of {})",
                sources.len(),
                catalog.tables.len()
            );
        }
        let mut tables = Vec::with_capacity(catalog.tables.len());
        let leak_row_sources = Arc::new(AtomicBool::new(false));
        let gather = Arc::new(EngramGatherCounters::default());
        let mut readiness_names = std::collections::BTreeSet::new();
        for (table, source) in catalog.tables.iter().zip(sources) {
            let layer = table.layer;
            let geometry = MailboxGeometry::resolve(&s.dir, &s.plan, table)?;
            if !table.buffers.ready_event.is_empty()
                && !s.engram_ready_events.contains(&table.buffers.ready_event)
            {
                // The caller populates the set from this catalog; an inconsistent
                // catalog is a programming error, not a package default.
                bail!(
                    "Engram layer {layer} readiness event {} was not registered",
                    table.buffers.ready_event
                );
            }
            let mut staging_flag: [ember_cuda::Pinned; STAGING_FRAMES] = (0..STAGING_FRAMES)
                .map(|frame| {
                    let mut flag = ember_cuda::Pinned::new_mapped(4)
                        .with_context(|| format!("Engram layer {layer} staging flag {frame}"))?;
                    // cuMemHostAlloc does not promise zeroed bytes; generation
                    // 0 means "not staged", so a nonzero boot value would
                    // release the first transfer stream early.
                    // SAFETY: the allocation is four bytes.
                    unsafe { std::ptr::write_bytes(flag.as_mut_ptr(), 0, 4) };
                    Ok(flag)
                })
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("Engram layer {layer} frame count"))?;
            let staging_flag_dev: [u64; STAGING_FRAMES] = [
                staging_flag[0]
                    .device_ptr()
                    .with_context(|| format!("Engram layer {layer} staging flag 0 alias"))?,
                staging_flag[1]
                    .device_ptr()
                    .with_context(|| format!("Engram layer {layer} staging flag 1 alias"))?,
            ];
            let staging: [ember_cuda::Pinned; STAGING_FRAMES] = (0..STAGING_FRAMES)
                .map(|frame| {
                    // DEVICEMAP: the mailbox capture kernel reads the frame by
                    // its device alias, which only this allocation provides.
                    ember_cuda::Pinned::new_mapped(geometry.staging_bytes)
                        .with_context(|| format!("Engram layer {layer} staging plane {frame}"))
                })
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("Engram layer {layer} frame count"))?;
            if !readiness_names.insert(table.buffers.ready_event.clone()) {
                bail!(
                    "Engram tables share the readiness event {}; each table needs its own wait",
                    table.buffers.ready_event
                );
            }
            let stream = s.cuda.stream_create()?;
            let event = s.readiness_event(&table.buffers.ready_event)?;
            let (sender, receiver) = job_channel(STAGING_FRAMES);
            let cancel_generation = Arc::new(AtomicU64::new(0));
            let error = Arc::new(ErrorSlots::new());
            let stats: Arc<[Stats; STAGING_FRAMES]> =
                Arc::new(std::array::from_fn(|_| Stats::default()));
            let ring_consumed = Arc::new(AtomicU64::new(0));
            // The host prefetch buffer is one extra CUDA-pinned staging plane
            // per table (same 52 MiB footprint as the former pageable Vec<u8>,
            // but swappable in O(1) with an idle staging frame instead of
            // copying up to 52 MiB/table synchronously on the serving thread).
            let prefetch_plane = Some(
                // Also a staging frame after the O(1) swap, so it must
                // carry the same DEVICEMAP alias as `staging`.
                ember_cuda::Pinned::new_mapped(geometry.staging_bytes)
                    .with_context(|| format!("Engram layer {layer} prefetch plane"))?,
            );
            let prefetch_slot = Arc::new(PrefetchSlot::new(
                prefetch_plane
                    .as_ref()
                    .map_or(0, |plane| plane.as_ptr() as usize),
            ));
            let staging_ptrs: Arc<[AtomicUsize; STAGING_FRAMES]> = Arc::new([
                AtomicUsize::new(staging[0].as_ptr() as usize),
                AtomicUsize::new(staging[1].as_ptr() as usize),
            ]);
            let worker = {
                let cancel_generation = Arc::clone(&cancel_generation);
                let error = Arc::clone(&error);
                let stats = Arc::clone(&stats);
                let ring_consumed = Arc::clone(&ring_consumed);
                let setup = WorkerSetup {
                    layer,
                    geometry,
                    ring: geometry.ring_va as usize,
                    // SAFETY: `MailboxGeometry::resolve` refused a ring whose
                    // buffer is not a mapped-host allocation, whose start is
                    // not 8-byte aligned, or whose size is not a whole number
                    // of i64 words; `ring_words >= 2` (a zero compact-row
                    // capacity is refused), so the last word is in bounds of
                    // the host allocation the plan mapped at `ring_va`.
                    ring_flag: unsafe {
                        (geometry.ring_va as *mut i64).add(geometry.ring_words - 1)
                    } as usize,
                    staging_flag: [
                        staging_flag[0].as_mut_ptr() as usize,
                        staging_flag[1].as_mut_ptr() as usize,
                    ],
                    staging: Arc::clone(&staging_ptrs),
                    ring_consumed,
                    error,
                    stats,
                    prefetch: Vec::new(),
                    gather: Arc::clone(&gather),
                    ring_timeout: MAILBOX_TIMEOUT,
                    #[cfg(test)]
                    expire_ring_generation: None,
                };
                let leak_row_sources = Arc::clone(&leak_row_sources);
                thread::Builder::new()
                    .name(format!("engram-{layer}-mailbox"))
                    .spawn(move || {
                        worker_loop(source, setup, receiver, cancel_generation, leak_row_sources);
                    })
                    .with_context(|| format!("starting the Engram layer {layer} mailbox worker"))?
            };
            tables.push(MailboxTable {
                layer,
                geometry,
                ring: geometry.ring_va,
                stream,
                event,
                staging_flag,
                staging_flag_dev,
                staging,
                staging_ptrs,
                prefetch_plane,
                sender: Some(sender),
                worker: Some(worker),
                cancel_generation,
                error,
                stats,
                ring_consumed,
                prefetch: prefetch_slot,
            });
        }
        ENGRAM_EPOCH.get_or_init(Instant::now);
        let first = tables.first().map(|table| table.geometry);
        let mut consumer = [0u64; STAGING_FRAMES];
        for (frame, event) in consumer.iter_mut().enumerate() {
            *event = s
                .cuda
                .event_create_disable_timing()
                .with_context(|| format!("Engram consumer event {frame}"))?;
        }
        let cuda = std::rc::Rc::clone(&s.cuda);
        let state = std::rc::Rc::new(std::cell::RefCell::new(TicketState::default()));
        let unproven = std::rc::Rc::new(std::cell::Cell::new(false));
        let words = || {
            tables.iter().map(|table| {
                let cancel = Arc::clone(&table.cancel_generation);
                (table.stream, cancel, Arc::clone(&table.prefetch))
            })
        };
        let sync: std::rc::Rc<dyn Fn(u64)> = {
            let cuda = std::rc::Rc::clone(&cuda);
            std::rc::Rc::new(move |stream| {
                let _ = cuda.stream_sync(stream);
            })
        };
        let abort = abort_action(
            std::rc::Rc::clone(&state),
            std::rc::Rc::clone(&sync),
            words(),
            std::rc::Rc::clone(&unproven),
            true,
        );
        let abort_stop = abort_action(
            std::rc::Rc::clone(&state),
            std::rc::Rc::clone(&sync),
            words(),
            std::rc::Rc::clone(&unproven),
            false,
        );
        serve_out!(
            "[    OK    ] Engram full.  {} mailbox worker(s), {} frame(s); {} compact row(s) and \
             {} B staging per frame and table; {} token(s) and {} compact row(s) for the first \
             table",
            tables.len(),
            STAGING_FRAMES,
            first.map_or(0, |geometry| geometry.row_capacity),
            first.map_or(0, |geometry| geometry.staging_bytes),
            first.map_or(0, |geometry| geometry.row_capacity / geometry.heads),
            first.map_or(0, |geometry| geometry.row_capacity),
        );
        serve_out!(
            "[    OK    ] Engram lookahead.  the next prefill rung is hashed and gathered on \
             the host under the current launch; a whole ladder queues its HtoD early, a \
             chunk-stepped join copies the gathered rows at the rung's own launch"
        );
        let compiled_hashers = if catalog.token_map.is_empty() {
            Vec::new()
        } else {
            catalog
                .tables
                .iter()
                .filter_map(|t| t.compile_hasher(catalog).ok().map(|h| (t.layer, h)))
                .collect()
        };
        Ok(Self {
            tables,
            catalog: catalog.clone(),
            compiled_hashers,
            state,
            prefetch_generation: 0,
            abort,
            abort_stop,
            unproven,
            leak_row_sources,
            gather,
            graph_rows_cache: std::cell::RefCell::new(Vec::new()),
            consumer,
            cuda: Some(cuda),
            #[cfg(test)]
            drop_witness: None,
            #[cfg(test)]
            test_worker: None,
        })
    }

    /// The rank's gather counters, for `/metrics`.
    pub(crate) fn gather_counters(&self) -> Arc<EngramGatherCounters> {
        Arc::clone(&self.gather)
    }

    /// Look up a cached packed-token row capacity for `graph`.
    pub(crate) fn cached_graph_rows(&self, graph: &str) -> Option<usize> {
        let cache = self.graph_rows_cache.borrow();
        cache
            .iter()
            .find_map(|(name, rows)| (name.as_ref() == graph).then_some(*rows))
    }

    /// Cache a validated packed-token row capacity for `graph`.
    pub(crate) fn cache_graph_rows(&self, graph: &str, rows: usize) {
        let mut cache = self.graph_rows_cache.borrow_mut();
        if let Some((_, slot)) = cache.iter_mut().find(|(name, _)| name.as_ref() == graph) {
            *slot = rows;
        } else {
            cache.push((Box::<str>::from(graph), rows));
        }
    }

    /// Enqueue the mailbox wait, the two plane copies and the ready-event record
    /// **before** the graph launch, so the captured event-wait node cannot see
    /// a previous launch's signal. The worker polls the ring's device-written
    /// sequence; the graph publishes it while executing.
    ///
    /// `tokens` is the graph's packed-token capacity and `live_tokens` is the
    /// prefix the launch consumes (the graph's dead tail is `-1`, and the
    /// lookup masks it). Only `live_tokens * heads` compact rows are gathered
    /// and uploaded, at destination offset 0. The dead tail is not uploaded;
    /// it may hold a stale row from a wider earlier launch, which the
    /// package's `-1` hash / `clear_tail` rule masks. A launch with
    /// `live_tokens == 0` records the ready event without a copy, so the graph
    /// still cannot hang.
    ///
    /// Two frames, the per-table `ring_consumed` word and the consumer event
    /// let a successor be armed before the current graph completes. `begin`
    /// clears the shared ring word only after the previous launch's worker has
    /// copied its ids; the frame's HtoD is ordered after the previous graph's
    /// consumer event, so the one device compact plane is not overwritten while
    /// that graph's `_lookup` can read it.
    pub(crate) fn begin(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        live_tokens: usize,
    ) -> Result<Option<u32>> {
        if tokens == 0 {
            return Ok(None);
        }
        const INLINE_TABLES: usize = 4;
        if self.tables.len() <= INLINE_TABLES {
            let mut stack: [Option<Vec<i64>>; INLINE_TABLES] = [None, None, None, None];
            let n = self.tables.len();
            self.arm(s, graph, sequence, tokens, live_tokens, &mut stack[..n])
        } else {
            let mut jobs = vec![None; self.tables.len()];
            self.arm(s, graph, sequence, tokens, live_tokens, &mut jobs)
        }
    }

    /// Arm one launch against rows the host hashes from its known token
    /// window.
    ///
    ///
    /// `start..end` must be the exact prompt window the graph's packed token
    /// buffer carries; `tokens` is the graph's packed capacity and
    /// `live_tokens == end - start`. The three-token look-back makes a chunk
    /// boundary produce the same n-gram rows as a whole-prompt hash.
    pub(crate) fn prefetch_prefill_rows(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        live_tokens: usize,
        prompt: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Option<(u32, EngramTicketGuard)>> {
        if tokens == 0 || self.catalog.token_map.is_empty() {
            return Ok(None);
        }
        if start >= end || end > prompt.len() || live_tokens != end - start {
            bail!(
                "Engram lookahead window {start}..{end} of {} token(s) does not name \
                 {live_tokens} live token(s)",
                prompt.len()
            );
        }
        let mut jobs = Vec::with_capacity(self.tables.len());
        for table in &self.tables {
            let catalog_table = self.catalog.layer(table.layer).ok_or_else(|| {
                anyhow::anyhow!(
                    "Engram lookahead has no catalog table for layer {}",
                    table.layer
                )
            })?;
            let ids = if let Some((_, compiled)) = self
                .compiled_hashers
                .iter()
                .find(|(layer, _)| *layer == table.layer)
            {
                host_prefill_rows_compiled(
                    compiled,
                    &self.catalog,
                    catalog_table,
                    prompt,
                    start,
                    end,
                )?
            } else {
                let compiled = catalog_table.compile_hasher(&self.catalog)?;
                let ids = host_prefill_rows_compiled(
                    &compiled,
                    &self.catalog,
                    catalog_table,
                    prompt,
                    start,
                    end,
                )?;
                self.compiled_hashers.push((table.layer, compiled));
                ids
            };
            let expected = live_tokens
                .checked_mul(table.geometry.heads)
                .ok_or_else(|| anyhow::anyhow!("Engram lookahead row count overflow"))?;
            if ids.len() != expected {
                bail!(
                    "Engram layer {} lookahead hashed {} row(s) for {live_tokens} token(s); \
                     expected {expected}",
                    table.layer,
                    ids.len()
                );
            }
            jobs.push(Some(ids));
        }
        let Some(generation) = self.arm(s, graph, sequence, tokens, live_tokens, &mut jobs)? else {
            return Ok(None);
        };
        Ok(Some((generation, self.guard(generation))))
    }

    /// Hash the next prefill rung's rows into the table's host lookahead
    /// buffer, **without** touching a device plane or a transfer stream.
    ///
    /// [`Self::prefetch_prefill_rows`] queues the HtoD immediately because its
    /// successor is the next Engram launch. A chunk-stepped continuous join
    /// interleaves decode launches between rungs; an HtoD queued now would be
    /// overwritten by theirs before this rung launches. This form fills host
    /// bytes only; [`Self::complete_prefetch`] copies them into a staging
    /// frame and enqueues the HtoD at the rung's own launch. The device still
    /// hashes and publishes its own ids; nobody reads them for this launch.
    ///
    /// The slot is per table and opportunistic: if a table is still gathering
    /// another lane's window, this returns `None` and the caller keeps the
    /// captured mailbox for this rung. A table never holds two host gathers.
    ///
    /// The gather runs on the table's mailbox worker, the same worker a decode
    /// launch uses. A decode gather that arrives while this job is in service
    /// waits behind it: one lookahead gather plus at most one queued decode
    /// gather per table, and the two tables' workers run concurrently, so a
    /// round's added wait is the per-table bound, not their sum. The one-arm
    /// slot keeps the wait from compounding within a rung.
    pub(crate) fn prefetch_prefill_rows_deferred(
        &mut self,
        tokens: usize,
        live_tokens: usize,
        prompt: &[u32],
        start: usize,
        end: usize,
    ) -> Result<Option<PendingPrefetch>> {
        if tokens == 0 || self.catalog.token_map.is_empty() {
            return Ok(None);
        }
        if start >= end || end > prompt.len() || live_tokens != end - start {
            bail!(
                "Engram lookahead window {start}..{end} of {} token(s) does not name \
                 {live_tokens} live token(s)",
                prompt.len()
            );
        }
        if live_tokens > tokens {
            bail!(
                "Engram lookahead names {live_tokens} live token(s) but only {tokens} packed \
                 position(s) exist"
            );
        }
        if self.tables.iter().any(|table| table.prefetch.is_armed()) {
            return Ok(None);
        }
        let mut generation = self.prefetch_generation.wrapping_add(1);
        if generation == 0 {
            generation = 1;
        }
        self.prefetch_generation = generation;
        // Hash and validate every table before claiming a slot: a failure
        // after the first arm would otherwise leave it held with no pending to
        // abandon it.
        let mut prepared: Vec<(u32, usize, Vec<i64>)> = Vec::with_capacity(self.tables.len());
        for table in &self.tables {
            table
                .geometry
                .rows_for_tokens(tokens)
                .with_context(|| format!("Engram layer {} lookahead launch", table.layer))?;
            let live_rows = table
                .geometry
                .rows_for_tokens(live_tokens)
                .with_context(|| format!("Engram layer {} lookahead live prefix", table.layer))?;
            let catalog_table = self.catalog.layer(table.layer).ok_or_else(|| {
                anyhow::anyhow!(
                    "Engram lookahead has no catalog table for layer {}",
                    table.layer
                )
            })?;
            let ids = if let Some((_, compiled)) = self
                .compiled_hashers
                .iter()
                .find(|(layer, _)| *layer == table.layer)
            {
                host_prefill_rows_compiled(
                    compiled,
                    &self.catalog,
                    catalog_table,
                    prompt,
                    start,
                    end,
                )?
            } else {
                let compiled = catalog_table.compile_hasher(&self.catalog)?;
                let ids = host_prefill_rows_compiled(
                    &compiled,
                    &self.catalog,
                    catalog_table,
                    prompt,
                    start,
                    end,
                )?;
                self.compiled_hashers.push((table.layer, compiled));
                ids
            };
            if ids.len() != live_rows {
                bail!(
                    "Engram layer {} lookahead hashed {} row(s) for {live_tokens} token(s); \
                     expected {live_rows}",
                    table.layer,
                    ids.len()
                );
            }
            prepared.push((table.layer, live_rows, ids));
        }
        let mut tables: Vec<(u32, Arc<PrefetchSlot>)> = Vec::with_capacity(self.tables.len());
        let mut rows: Vec<usize> = Vec::with_capacity(self.tables.len());
        let mut jobs: Vec<Vec<i64>> = Vec::with_capacity(self.tables.len());
        for (table, (_, live_rows, ids)) in self.tables.iter().zip(prepared) {
            if !table.prefetch.arm(generation) {
                for (_, slot) in &tables {
                    slot.abandon(generation);
                }
                return Ok(None);
            }
            tables.push((table.layer, Arc::clone(&table.prefetch)));
            rows.push(live_rows);
            jobs.push(ids);
        }
        for ((table, live_rows), ids) in self.tables.iter().zip(&rows).zip(jobs) {
            let sent = table.sender.as_ref().is_some_and(|sender| {
                sender
                    .send(Job {
                        sequence: 0,
                        rows: *live_rows,
                        generation: 0,
                        frame: 0,
                        cancel_generation: table.prefetch.cancel.load(Ordering::Acquire),
                        ids: Some(ids),
                        prefetch: Some(PrefetchJob {
                            slot: Arc::clone(&table.prefetch),
                            generation,
                        }),
                    })
                    .is_ok()
            });
            if !sent {
                for (_, slot) in &tables {
                    slot.abandon(generation);
                }
                bail!("Engram layer {} mailbox worker is gone", table.layer);
            }
        }
        Ok(Some(PendingPrefetch {
            generation,
            tokens,
            live_tokens,
            rows,
            tables,
        }))
    }

    /// Copy a completed host prefetch into a staging frame and enqueue its
    /// HtoD against the previous graph's consumer event.
    ///
    /// This is the arming half of the deferred lookahead: it allocates the
    /// launch generation and frame exactly as [`Self::arm`] does, but the bytes
    /// come from the table's lookahead buffer and no staging-flag wait is
    /// enqueued (the serving thread, not a worker, wrote the frame). The
    /// previous launch's consumer event is still the ordering edge that keeps
    /// the shared device compact plane safe.
    pub(crate) fn complete_prefetch(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        pending: PendingPrefetch,
    ) -> Result<u32> {
        self.complete_prefetch_with(
            graph,
            sequence,
            pending,
            |table, generation, frame, consumer, rows| {
                let transfer = CudaFrameTransfer {
                    cuda: &s.cuda,
                    stream: table.stream,
                    event: table.event,
                    layer: table.layer,
                    sm_copy: None,
                    staging_dev: None,
                };
                enqueue_frame_copy(
                    &transfer,
                    0,
                    generation,
                    consumer,
                    &table.geometry,
                    table.staging[frame].as_ptr(),
                    rows,
                    false,
                )
            },
        )
    }

    /// The device-independent half of [`Self::complete_prefetch`].
    ///
    fn complete_prefetch_with(
        &mut self,
        graph: &str,
        sequence: i64,
        pending: PendingPrefetch,
        mut enqueue: impl FnMut(&MailboxTable, u32, usize, Option<u64>, usize) -> Result<()>,
    ) -> Result<u32> {
        // Keep the pending guard alive until every table's slot has been
        // consumed. An early return after one worker reports a failure must
        // abandon the later tables' stamps, or the next generation cannot arm
        // them. The vectors stay owned by the guard and free on every path.
        let prefetch_generation = pending.generation;
        let tokens = pending.tokens;
        let live_tokens = pending.live_tokens;
        if pending.tables.len() != self.tables.len() {
            bail!(
                "Engram prefetch names {} table(s) for {} table(s)",
                pending.tables.len(),
                self.tables.len()
            );
        }
        let mut completed = Vec::with_capacity(self.tables.len());
        for (index, table) in self.tables.iter().enumerate() {
            let (layer, slot) = &pending.tables[index];
            if *layer != table.layer {
                bail!(
                    "Engram prefetch table {index} is layer {layer}, not {}",
                    table.layer
                );
            }
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited before its prefetch",
                    table.layer
                );
            }
            let done = slot.wait(prefetch_generation)?;
            if let Some(failure) = done.failure {
                bail!("Engram layer {}: {failure}", table.layer);
            }
            if done.rows != pending.rows[index] {
                bail!(
                    "Engram layer {} prefetch gathered {} row(s); expected {}",
                    table.layer,
                    done.rows,
                    pending.rows[index]
                );
            }
            completed.push(done);
        }
        let (generation, frame, consumer) = {
            let mut state = self.state.borrow_mut();
            state.generation = state.generation.wrapping_add(1);
            if state.generation == 0 {
                state.generation = 1;
            }
            let generation = state.generation;
            let frame = state.next_frame;
            state.next_frame = (state.next_frame + 1) % STAGING_FRAMES;
            // The previous launch's consumer event is the only ordering edge
            // that makes the shared device compact plane safe. Recorded after
            // that graph's launch on the serving stream, so this HtoD waits
            // until the graph has finished reading the plane.
            let consumer = state.last_consumer.map(|frame| self.consumer[frame]);
            (generation, frame, consumer)
        };
        for ((table, rows), done) in self.tables.iter_mut().zip(&pending.rows).zip(&completed) {
            table.error.clear(frame);
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited; refusing to launch a graph whose \
                     rows no worker can deliver",
                    table.layer
                );
            }
            if let Some(prefetch_plane) = table.prefetch_plane.as_mut() {
                // Zero-copy O(1) swap: `slot.wait` proved the worker finished
                // writing `prefetch_plane` and cleared `armed`, and
                // `table.staging[frame]` is idle because every Engram launch is
                // followed by a `stream_sync` before the next launch
                // (`serve/prefill.rs`, `serve/mtp.rs`). Publishing the swapped
                // pointers (`Release`) before the next channel send keeps the
                // worker and serving thread strictly synchronized with zero
                // host memcpy.
                std::mem::swap(&mut table.staging[frame], prefetch_plane);
                table.staging_ptrs[frame]
                    .store(table.staging[frame].as_ptr() as usize, Ordering::Release);
                table
                    .prefetch
                    .buffer
                    .store(prefetch_plane.as_ptr() as usize, Ordering::Release);
            } else {
                let scale_offset = table.geometry.scale_offset;
                let weight_bytes = table.geometry.weight_bytes(*rows);
                let scale_bytes = table.geometry.scale_bytes(*rows);
                // SAFETY: the fallback prefetch buffer and every staging frame
                // hold `row_capacity * (weight_row + scale_row)` bytes, and
                // `rows` is the live row count the prefetch validated. `wait`
                // above established that the worker finished writing the buffer
                // and is not writing it again. The staging frame is idle after
                // the previous launch's `stream_sync`, and the regions do not
                // overlap.
                unsafe {
                    let buffer = table.prefetch.buffer.load(Ordering::Acquire) as *const u8;
                    let staging = table.staging[frame].as_ptr() as *mut u8;
                    std::ptr::copy_nonoverlapping(buffer, staging, weight_bytes);
                    std::ptr::copy_nonoverlapping(
                        buffer.add(scale_offset),
                        staging.add(scale_offset),
                        scale_bytes,
                    );
                }
            }
            if trace_engram_enabled() {
                let stats = &table.stats[frame];
                stats.gather_ns.store(done.gather_ns, Ordering::Relaxed);
                stats
                    .gather_start_ns
                    .store(done.gather_start_ns, Ordering::Relaxed);
                stats
                    .gather_end_ns
                    .store(done.gather_end_ns, Ordering::Relaxed);
                stats.wait_ns.store(0, Ordering::Relaxed);
            }
            enqueue(&*table, generation, frame, consumer, *rows)?;
        }
        {
            let mut state = self.state.borrow_mut();
            let graph_name = state.intern_graph(graph);
            state.pending_frame = Some(frame);
            state.tickets.push_back(Ticket {
                generation,
                frame,
                graph: graph_name,
                sequence,
                tokens,
                live_tokens,
                rows: pending.rows.iter().copied().max().unwrap_or(0),
                launch_ns: 0,
                host_prefetch: true,
            });
        }
        // `wait` above cleared each slot's `armed` stamp, so the guard's
        // Drop finds no stamp left to abandon; it frees the pending vectors
        // and slot refs here on both the success and failure paths.
        Ok(generation)
    }

    /// The one arming path for a mailbox launch and a host lookahead.
    fn arm(
        &mut self,
        s: &Session,
        graph: &str,
        sequence: i64,
        tokens: usize,
        live_tokens: usize,
        jobs: &mut [Option<Vec<i64>>],
    ) -> Result<Option<u32>> {
        if tokens == 0 {
            return Ok(None);
        }
        if sequence <= 0 {
            bail!("Engram full delivery needs a positive submission sequence, got {sequence}");
        }
        if live_tokens > tokens {
            bail!(
                "Engram launch names {live_tokens} live token(s) but only {tokens} packed \
                 position(s) exist"
            );
        }
        if jobs.len() != self.tables.len() {
            bail!(
                "Engram lookahead names {} job(s) for {} table(s)",
                jobs.len(),
                self.tables.len()
            );
        }
        // Validate every table before queueing any stream work: a launch that
        // asks for more than one table can hold must not leave another table's
        // stream waiting for a job that was never sent. The capacity check is
        // on the packed extent (the hash grid's real bound); the upload is the
        // live prefix.
        const INLINE_TABLES: usize = 4;
        let mut stack_rows = [0usize; INLINE_TABLES];
        let mut heap_rows: Vec<usize> = Vec::new();
        let rows: &[usize] = if self.tables.len() <= INLINE_TABLES {
            for (dst, table) in stack_rows.iter_mut().zip(&self.tables) {
                table
                    .geometry
                    .rows_for_tokens(tokens)
                    .with_context(|| format!("Engram layer {} launch", table.layer))?;
                *dst = table
                    .geometry
                    .rows_for_tokens(live_tokens)
                    .with_context(|| format!("Engram layer {} live prefix", table.layer))?;
            }
            &stack_rows[..self.tables.len()]
        } else {
            heap_rows.reserve(self.tables.len());
            for table in &self.tables {
                table
                    .geometry
                    .rows_for_tokens(tokens)
                    .with_context(|| format!("Engram layer {} launch", table.layer))?;
                heap_rows.push(
                    table
                        .geometry
                        .rows_for_tokens(live_tokens)
                        .with_context(|| format!("Engram layer {} live prefix", table.layer))?,
                );
            }
            &heap_rows
        };
        for (job, rows) in jobs.iter().zip(rows) {
            if let Some(ids) = job {
                if ids.len() != *rows {
                    bail!(
                        "Engram lookahead hashed {} row(s); the frame holds {rows}",
                        ids.len()
                    );
                }
            }
        }
        // Host-hashed lookahead can finish before launch. Captured jobs
        // cannot: the graph itself publishes their row IDs. Choose the engine
        // before ANY table queues a wait for this generation.
        let sm_copy = if jobs.iter().any(Option::is_none) {
            s.cuda.prepare_mailbox_copy(graph)?
        } else {
            None
        };
        // The ring's sequence word is shared by every launch. The previous
        // worker must have copied its ids before this launch clears it.
        if let Some(previous) = self.state.borrow().last_armed {
            self.wait_for_ring_consumed(previous)?;
        }
        let (generation, frame, consumer) = {
            let mut state = self.state.borrow_mut();
            state.generation = state.generation.wrapping_add(1);
            if state.generation == 0 {
                state.generation = 1;
            }
            let generation = state.generation;
            let frame = state.next_frame;
            state.next_frame = (state.next_frame + 1) % STAGING_FRAMES;
            // The previous launch's consumer event is the only ordering edge
            // that makes the shared device compact plane safe. Recorded after
            // that graph's launch on the serving stream, so the next HtoD waits
            // until the graph has finished reading the plane.
            let consumer = state.last_consumer.map(|frame| self.consumer[frame]);
            (generation, frame, consumer)
        };
        for ((table, rows), slot) in self.tables.iter_mut().zip(rows).zip(jobs.iter_mut()) {
            let ids = slot.take();
            // A late error belongs to an older launch and must not fail this
            // one. Only this frame is cleared: the other frame may still hold
            // the outstanding launch's failure for `finish`.
            table.error.clear(frame);
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited; refusing to launch a graph whose \
                     rows no worker can deliver",
                    table.layer
                );
            }
            // The previous launch's worker has copied its ids (the wait above),
            // so clearing the flag cannot race a device read of the ring. It
            // makes the worker wait for this launch even when a ladder restarts
            // at sequence 1. A host lookahead does not wait on the word, but
            // the next mailbox launch's clear still has a defined handshake.
            // SAFETY: mapped-host ring word validated at boot.
            unsafe { AtomicI64::from_ptr(table.ring_flag()).store(0, Ordering::Release) };
            table
                .sender
                .as_ref()
                .ok_or_else(|| {
                    anyhow::anyhow!("Engram layer {} mailbox worker is gone", table.layer)
                })?
                .send(Job {
                    sequence,
                    rows: *rows,
                    generation,
                    frame,
                    cancel_generation: table.cancel_generation.load(Ordering::Acquire),
                    ids,
                    prefetch: None,
                })
                .map_err(|_| {
                    anyhow::anyhow!("Engram layer {} mailbox worker is gone", table.layer)
                })?;
            let staging_flag = table.staging_flag_dev[frame];
            let staging_dev = if sm_copy.is_some() {
                Some(table.staging[frame].device_ptr().with_context(|| {
                    format!("Engram layer {} staging plane {frame} alias", table.layer)
                })?)
            } else {
                None
            };
            let transfer = CudaFrameTransfer {
                cuda: &s.cuda,
                stream: table.stream,
                event: table.event,
                layer: table.layer,
                sm_copy,
                staging_dev,
            };
            // The worker fills this frame while the copy is queued; the
            // staging wait inside the enqueue is what makes the bytes final.
            enqueue_frame_copy(
                &transfer,
                staging_flag,
                generation,
                consumer,
                &table.geometry,
                table.staging[frame].as_ptr(),
                *rows,
                true,
            )?;
        }
        let mut state = self.state.borrow_mut();
        let graph_name = state.intern_graph(graph);
        state.last_armed = Some(generation);
        state.pending_frame = Some(frame);
        state.tickets.push_back(Ticket {
            generation,
            frame,
            graph: graph_name,
            sequence,
            tokens,
            live_tokens,
            rows: rows.iter().copied().max().unwrap_or(0),
            launch_ns: 0,
            host_prefetch: false,
        });
        Ok(Some(generation))
    }

    ///
    pub(crate) fn guard(&self, generation: u32) -> EngramTicketGuard {
        EngramTicketGuard {
            state: std::rc::Rc::clone(&self.state),
            abort: std::rc::Rc::clone(&self.abort),
            abort_stop: std::rc::Rc::clone(&self.abort_stop),
            generation,
        }
    }

    /// Record the frame's consumer event **after** the graph that reads it is
    /// launched on `stream`.
    ///
    /// The event captures every preceding operation on the serving stream,
    /// including the whole graph. The next `begin` makes its transfer stream
    /// wait on it before the HtoD, which is the only edge that orders the next
    /// producer after the previous consumer when both share one device compact
    /// plane. A launch that did not arm (no consuming rows) records nothing.
    pub(crate) fn record_consumer(&mut self, s: &Session, stream: u64) -> Result<()> {
        let Some(frame) = self.state.borrow_mut().pending_frame.take() else {
            return Ok(());
        };
        s.cuda
            .event_record(self.consumer[frame], stream)
            .with_context(|| format!("Engram consumer event {frame}"))?;
        let mut state = self.state.borrow_mut();
        state.last_consumer = Some(frame);
        if trace_engram_enabled() {
            let launch_ns = engram_now_ns();
            if let Some(ticket) = state.tickets.iter_mut().rev().find(|t| t.frame == frame) {
                ticket.launch_ns = launch_ns;
            }
        }
        Ok(())
    }

    /// Wait until every table's worker has copied the ids of `generation`.
    ///
    /// The ring word is shared by launches, so the next launch may only clear
    /// it after this copy. The wait is bounded by [`MAILBOX_TIMEOUT`]: a worker
    /// that never publishes still sets the word on its cancellation path, but a
    /// dead thread must fail the request rather than hang the serving loop.
    fn wait_for_ring_consumed(&self, generation: u32) -> Result<()> {
        let want = u64::from(generation);
        let mut deadline: Option<Instant> = None;
        for table in &self.tables {
            if table.ring_consumed.load(Ordering::Acquire) == want {
                continue;
            }
            let mut spins = 0u32;
            while table.ring_consumed.load(Ordering::Acquire) != want {
                spins = spins.wrapping_add(1);
                if spins & 63 == 0 {
                    let dl = *deadline.get_or_insert_with(|| Instant::now() + MAILBOX_TIMEOUT);
                    if Instant::now() > dl {
                        bail!(
                            "Engram layer {} mailbox did not consume generation {generation} in \
                             time",
                            table.layer
                        );
                    }
                }
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    /// Check the oldest armed launch's workers after the model stream sync and
    /// report its host cost. Any worker error is a request failure: the graph
    /// ran on the rows the worker staged, so a gather failure must not look
    /// like a good answer.
    pub(crate) fn finish(&mut self) -> Result<()> {
        let Some(ticket) = self.state.borrow_mut().tickets.pop_front() else {
            return Ok(());
        };
        let trace = trace_engram_enabled() && ticket.tokens > 0;
        let mut failure = None;
        let mut gather_ns = 0u64;
        let mut wait_ns = 0u64;
        let mut gather_start_ns = 0u64;
        let mut gather_end_ns = 0u64;
        for table in &self.tables {
            let recorded = take_failure(&table.error, ticket.frame);
            if let Some(recorded) = recorded {
                failure.get_or_insert_with(|| format!("Engram layer {}: {recorded}", table.layer));
            }
            if failure.is_none() && table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                failure.get_or_insert_with(|| {
                    format!("Engram layer {}: {}", table.layer, Failure::WorkerGone)
                });
            }
            if trace {
                gather_ns = gather_ns.max(
                    table.stats[ticket.frame]
                        .gather_ns
                        .swap(0, Ordering::Relaxed),
                );
                wait_ns = wait_ns.max(table.stats[ticket.frame].wait_ns.swap(0, Ordering::Relaxed));
                gather_start_ns = gather_start_ns.max(
                    table.stats[ticket.frame]
                        .gather_start_ns
                        .swap(0, Ordering::Relaxed),
                );
                gather_end_ns = gather_end_ns.max(
                    table.stats[ticket.frame]
                        .gather_end_ns
                        .swap(0, Ordering::Relaxed),
                );
            }
        }
        if trace {
            // `gather_before_launch_us` is the overlap the lookahead bought:
            // positive when the gather had finished this many µs before its own
            // launch, negative when its window started before the gather did
            // (the captured mailbox always is). `launch_us` is unobserved (0)
            // when a launch never recorded its consumer event.
            let before_launch = if ticket.launch_ns == 0 || gather_end_ns == 0 {
                String::from("unobserved")
            } else {
                ((ticket.launch_ns as i64 - gather_end_ns as i64) / 1000).to_string()
            };
            serve_out!(
                "[ engram ] full graph={} seq={} tokens={} live={} compact_rows/table={} \
                 tables={} gather_us={} wait_us={} host_prefetch={} gather_start_us={} \
                 gather_end_us={} launch_us={} gather_before_launch_us={}",
                ticket.graph,
                ticket.sequence,
                ticket.tokens,
                ticket.live_tokens,
                ticket.rows,
                self.tables.len(),
                gather_ns / 1000,
                wait_ns / 1000,
                u8::from(ticket.host_prefetch),
                gather_start_ns / 1000,
                gather_end_ns / 1000,
                ticket.launch_ns / 1000,
                before_launch,
            );
        }
        if let Some(error) = failure {
            bail!("{error}");
        }
        Ok(())
    }

    /// Wait for every queued operation on the per-table transfer streams.
    ///
    pub(crate) fn sync_transfer_streams(&self) -> Result<()> {
        let Some(cuda) = &self.cuda else {
            return Ok(());
        };
        for table in &self.tables {
            cuda.stream_sync(table.stream)
                .with_context(|| format!("Engram layer {} transfer stream", table.layer))?;
        }
        Ok(())
    }

    /// Unblock the transfer streams after a failed launch: the worker zeroes its
    /// staging plane and publishes the generation, so `cuStreamWaitValue32`
    /// returns and no stream is left waiting on a graph that never ran.
    pub(crate) fn abort(&mut self) {
        if crate::serve::shutdown::requested() || self.staging_unproven() {
            self.abort_at_stop();
        } else {
            (self.abort)();
        }
    }

    ///
    pub(crate) fn abort_at_stop(&mut self) {
        (self.abort_stop)();
    }

    /// Whether a stop-form abort ran, i.e. whether a queued H2D may still read
    /// this delivery's staging planes.
    ///
    pub(crate) fn staging_unproven(&self) -> bool {
        self.unproven.get()
    }

    /// The oldest armed launch's graph, for the abandon-path tests.
    #[cfg(test)]
    pub(crate) fn pending_graph_for_test(&self) -> Option<String> {
        self.state
            .borrow()
            .tickets
            .front()
            .map(|ticket| ticket.graph.to_string())
    }

    ///
    #[cfg(test)]
    pub(crate) fn arm_for_test(&mut self, graph: &str) -> EngramTicketGuard {
        let generation = {
            let mut state = self.state.borrow_mut();
            let graph_name = state.intern_graph(graph);
            state.generation = state.generation.wrapping_add(1);
            if state.generation == 0 {
                state.generation = 1;
            }
            let frame = state.next_frame;
            state.next_frame = (state.next_frame + 1) % STAGING_FRAMES;
            let generation = state.generation;
            state.tickets.push_back(Ticket {
                generation,
                frame,
                graph: graph_name,
                sequence: 1,
                tokens: 1,
                live_tokens: 1,
                rows: 0,
                launch_ns: 0,
                host_prefetch: false,
            });
            generation
        };
        self.guard(generation)
    }

    /// A delivery with no tables or CUDA context, for the ledger tests.
    #[cfg(test)]
    pub(crate) fn empty_for_test() -> Self {
        Self::ledger_only_for_test(None)
    }

    #[cfg(test)]
    pub(crate) fn witnessed_for_test(witness: std::rc::Rc<()>) -> Self {
        Self::ledger_only_for_test(Some(witness))
    }

    #[cfg(test)]
    fn ledger_only_for_test(drop_witness: Option<std::rc::Rc<()>>) -> Self {
        // The ledger half of an abort, split the same way the production pair
        // is: only the stop form marks the delivery unproven, so a test cannot
        // pass by leaking on every abort.
        fn clear(
            state: &std::rc::Rc<std::cell::RefCell<TicketState>>,
            stop: bool,
            unproven: &std::rc::Rc<std::cell::Cell<bool>>,
        ) -> AbortAction {
            let state = std::rc::Rc::clone(state);
            let unproven = std::rc::Rc::clone(unproven);
            std::rc::Rc::new(move || {
                if stop {
                    unproven.set(true);
                }
                let mut state = state.borrow_mut();
                state.tickets.clear();
                state.last_armed = None;
                state.pending_frame = None;
            })
        }
        let state = std::rc::Rc::new(std::cell::RefCell::new(TicketState::default()));
        let unproven = std::rc::Rc::new(std::cell::Cell::new(false));
        let abort = clear(&state, false, &unproven);
        let abort_stop = clear(&state, true, &unproven);
        Self {
            tables: Vec::new(),
            catalog: ember_core::engram::EngramCatalog {
                token_map: Vec::new(),
                pad_token_id: 0,
                compressed_vocabulary: 0,
                tables: Vec::new(),
            },
            compiled_hashers: Vec::new(),
            state,
            prefetch_generation: 0,
            abort,
            abort_stop,
            unproven,
            leak_row_sources: Arc::new(AtomicBool::new(false)),
            gather: Arc::default(),
            graph_rows_cache: std::cell::RefCell::new(Vec::new()),
            consumer: [0u64; STAGING_FRAMES],
            cuda: None,
            drop_witness,
            #[cfg(test)]
            test_worker: None,
        }
    }

    /// A delivery with one stand-in mailbox worker and no tables.
    ///
    /// `Pinned` needs a device, so no CPU test can build a real `MailboxTable`;
    /// the channel and the join handle are the half a stop decides about. The
    /// returned flag is set when the worker's `recv` returns — i.e. only when
    /// its channel was closed and the thread was joined — so a test can assert
    /// that the stop left no mailbox thread behind.
    #[cfg(test)]
    pub(crate) fn with_test_worker() -> (Self, std::sync::Arc<AtomicBool>) {
        let mut delivery = Self::ledger_only_for_test(None);
        let (sender, receiver) = std::sync::mpsc::channel::<()>();
        let exited = std::sync::Arc::new(AtomicBool::new(false));
        let witness = std::sync::Arc::clone(&exited);
        let worker = std::thread::Builder::new()
            .name("engram-test-mailbox".into())
            .spawn(move || {
                while receiver.recv().is_ok() {}
                witness.store(true, Ordering::Release);
            })
            .expect("the stand-in mailbox worker");
        delivery.test_worker = Some(TestWorker {
            sender: Some(sender),
            worker: Some(worker),
        });
        (delivery, exited)
    }
}

impl Drop for MailboxDelivery {
    fn drop(&mut self) {
        self.disarm_workers();
        if let Some(cuda) = &self.cuda {
            for event in self.consumer {
                let _ = cuda.event_destroy(event);
            }
        }
    }
}

impl MailboxDelivery {
    /// Clear the ledger, cancel every worker, close its channel and join it.
    ///
    /// Bounded by construction: a worker parked in `recv` sees the closed
    /// channel at once, and one inside a row gather sees the cancel at its next
    /// `STAGE_CHUNK_BYTES` chunk (`ember_core::engram::RowSource::stage_until`).
    ///
    fn disarm_workers(&mut self) {
        // A launch guard may outlive this delivery (the launch record is a
        // later field). Clear the ledger first so its Drop has nothing to
        // abort against a context that is going away.
        self.state.borrow_mut().tickets.clear();
        for table in &mut self.tables {
            cancel_jobs(&table.cancel_generation, &table.prefetch, true);
            table.sender.take();
            if let Some(worker) = table.worker.take() {
                let _ = worker.join();
            }
        }
        #[cfg(test)]
        if let Some(mut worker) = self.test_worker.take() {
            worker.sender.take();
            if let Some(handle) = worker.worker.take() {
                let _ = handle.join();
            }
        }
    }

    /// The stop form of the worker teardown: join the threads, free nothing.
    ///
    ///
    ///
    /// Both callers of this form (`Serving`'s stop arm and its abandoned-launch
    /// arm) drop the delivery only when the rank is leaving, so the leak has no
    /// owner left to outlive.
    pub(crate) fn join_at_stop(&mut self) {
        self.leak_row_sources.store(true, Ordering::Release);
        self.disarm_workers();
    }
}

/// Number of log2 `job.rows` buckets tracked by [`WaitPredictor`].
const WAIT_BUCKETS: usize = 16;
/// Rolling sample window per bucket for tracking the device-publication floor.
const WAIT_HISTORY: usize = 16;
/// Initial tight spin catching immediate host/test publications.
const INITIAL_SPIN: Duration = Duration::from_micros(32);
/// Wake this far ahead of the rolling minimum publication time so normal
/// round-to-round speedup still lands inside the spin window without oversleeping.
const SPIN_LEAD: Duration = Duration::from_micros(120);
/// Minimum and maximum tight-spin window after waking ahead of the predicted
/// publication before falling back to short slack-free sleeps.
const MIN_PREDICTED_SPIN: Duration = Duration::from_micros(250);
const MAX_PREDICTED_SPIN: Duration = Duration::from_micros(600);
/// Minimum sleep duration worth a kernel timer syscall; shorter waits spin.
const MIN_SLEEP_THRESHOLD: Duration = Duration::from_micros(15);
/// Cap any single sleep chunk so cancellation and `ring_timeout` are observed
/// promptly even during multi-second prefill chunks.
const MAX_SLEEP_CHUNK: Duration = Duration::from_micros(500);
/// Slack-free fallback polling interval for cold or outlier waits.
const FALLBACK_SLEEP: Duration = Duration::from_micros(10);
/// Coarser fallback interval once a wait exceeds `LONG_WAIT_THRESHOLD`.
const LONG_WAIT_THRESHOLD: Duration = Duration::from_millis(10);
const LONG_FALLBACK_SLEEP: Duration = Duration::from_micros(50);

#[derive(Default)]
struct WaitBucket {
    samples_ns: [u64; WAIT_HISTORY],
    next: u8,
    len: u8,
}

impl WaitBucket {
    fn record(&mut self, wait_ns: u64) {
        self.samples_ns[usize::from(self.next)] = wait_ns;
        self.next = (self.next + 1) % WAIT_HISTORY as u8;
        self.len = self.len.saturating_add(1).min(WAIT_HISTORY as u8);
    }

    /// Returns `(wake_at, spin_until)` for the next round in this bucket.
    /// Sleeping until `wake_at` and spinning through `spin_until` catches the
    /// GPU's `ring_flag` release store in sub-microsecond latency while keeping
    /// CPU usage near zero during the preceding device work.
    fn spin_window(&self) -> Option<(Duration, Duration)> {
        let len = usize::from(self.len);
        if len == 0 {
            return None;
        }
        let mut min_ns = u64::MAX;
        let mut max_ns = 0u64;
        for &ns in &self.samples_ns[..len] {
            min_ns = min_ns.min(ns);
            max_ns = max_ns.max(ns);
        }
        let min_dur = Duration::from_nanos(min_ns);
        let spread = Duration::from_nanos(max_ns.saturating_sub(min_ns));
        let wake_at = min_dur.saturating_sub(SPIN_LEAD);
        let spin_len = (spread + MIN_PREDICTED_SPIN).clamp(MIN_PREDICTED_SPIN, MAX_PREDICTED_SPIN);
        Some((wake_at, wake_at.saturating_add(spin_len)))
    }
}

/// Worker-local rolling-minimum predictor of device-to-host ring publication
/// time, keyed by log2 bucket of `job.rows` (separating C=1 decode, C=32
/// decode, and prefill chunks).
#[derive(Default)]
struct WaitPredictor {
    buckets: [WaitBucket; WAIT_BUCKETS],
}

impl WaitPredictor {
    #[inline]
    fn bucket(rows: usize) -> usize {
        let bits = usize::BITS - rows.max(1).leading_zeros();
        bits.min((WAIT_BUCKETS - 1) as u32) as usize
    }

    fn spin_window(&self, rows: usize) -> Option<(Duration, Duration)> {
        self.buckets[Self::bucket(rows)].spin_window()
    }

    fn record(&mut self, rows: usize, wait_ns: u64) {
        self.buckets[Self::bucket(rows)].record(wait_ns);
    }
}

#[cfg(target_os = "linux")]
fn tighten_worker_timer_slack() {
    // Lower this mailbox worker thread's kernel timer slack from Linux's 50 us
    // default to 1 ns so predictive and fallback sleeps do not add 50-100 us of
    // wakeup stall while the GPU graph waits on this table's readiness event.
    // SAFETY: `PR_SET_TIMERSLACK` accepts one scalar nanosecond slack value on
    // the calling thread and takes no pointer arguments.
    unsafe {
        let _ = libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong, 0, 0, 0);
    }
}

#[cfg(not(target_os = "linux"))]
fn tighten_worker_timer_slack() {}

/// The worker half: no CUDA calls, only the mapped ring, the source and the
/// pinned staging frames.
fn worker_loop(
    mut source: ember_core::engram::RowSource,
    mut setup: WorkerSetup,
    receiver: JobReceiver,
    cancel_generation: Arc<AtomicU64>,
    leak_row_source: Arc<AtomicBool>,
) {
    tighten_worker_timer_slack();
    // A panic outside the per-job guard must still release the device: the
    // graph is waiting on this table's event, so a dead worker that stays
    // silent would hang the serving stream.
    let release = UnwindRelease {
        geometry: setup.geometry,
        staging_flag: setup.staging_flag,
        staging: Arc::clone(&setup.staging),
        error: Arc::clone(&setup.error),
        ring_consumed: Arc::clone(&setup.ring_consumed),
        current: std::cell::Cell::new(None),
    };
    let mut ring_scratch: Vec<i64> = Vec::new();
    let mut wait_predictor = WaitPredictor::default();
    while let Some(job) = receiver.recv() {
        // A host prefetch orders no device work: it fills the table's lookahead
        // buffer and publishes the result on its slot. The unwind guard only
        // knows staged frames, so a prefetch job leaves it unarmed.
        let prefetch = job.prefetch.as_ref();
        release.current.set(if prefetch.is_some() {
            None
        } else {
            Some((job.frame, job.generation))
        });
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            process_job_with_state(
                &mut source,
                &mut setup,
                &job,
                &cancel_generation,
                &mut ring_scratch,
                &mut wait_predictor,
                true,
            )
        }));
        release.current.set(None);
        if let Some(prefetch) = prefetch {
            // `process_job` publishes a successful gather itself (it has the
            // timing); a failure or a panic is published here (or by the
            // unwind guard) with no bytes anyone may read.
            let failure = match outcome {
                Ok(Ok(_)) => None,
                Ok(Err(failure)) => Some(failure),
                Err(payload) => Some(Failure::Panicked(panic_message(payload.as_ref()))),
            };
            if let Some(failure) = failure {
                prefetch.slot.publish(PrearmDone {
                    generation: prefetch.generation,
                    rows: job.rows,
                    failure: Some(failure),
                    gather_ns: 0,
                    gather_start_ns: 0,
                    gather_end_ns: 0,
                });
            }
            continue;
        }
        match outcome {
            Ok(Ok(true)) => {
                // Both `ring_consumed` and `staging_flag` were already
                // published on the fast success path inside
                // `process_job_with_state` before histogram accounting.
            }
            Ok(Ok(false)) => {
                // `ring_consumed` was published before gathering; publish the
                // staging flag now (trace mode wrote per-frame stats first).
                signal(setup.staging_flag[job.frame], job.generation);
            }
            Ok(Err(failure)) => {
                // Publish the ring consumption even on a timeout/cancel: `begin`
                // waits on this word before clearing the shared sequence word
                // for the next launch, and a failed launch must not deadlock
                // the next admission.
                setup
                    .ring_consumed
                    .store(u64::from(job.generation), Ordering::Release);
                zero_staging(&setup.geometry, &setup.staging, job.frame, job.rows);
                record_failure(&setup.error, job.frame, failure);
                signal(setup.staging_flag[job.frame], job.generation);
            }
            Err(payload) => {
                setup
                    .ring_consumed
                    .store(u64::from(job.generation), Ordering::Release);
                zero_staging(&setup.geometry, &setup.staging, job.frame, job.rows);
                record_failure(
                    &setup.error,
                    job.frame,
                    Failure::Panicked(panic_message(payload.as_ref())),
                );
                signal(setup.staging_flag[job.frame], job.generation);
            }
        }
    }
    if leak_row_source.load(Ordering::Acquire) {
        std::mem::forget(source);
    }
}

/// Zero the two compact regions a failed gather must not leave stale. The
/// weights begin at 0 and the scales at `row_capacity * weight_row`; a flat
/// `rows * (w + s)` clear would miss the scales' region.
fn zero_staging(
    geometry: &MailboxGeometry,
    staging: &[AtomicUsize; STAGING_FRAMES],
    frame: usize,
    rows: usize,
) {
    let rows = rows.min(geometry.row_capacity);
    let ptr = staging[frame].load(Ordering::Acquire) as *mut u8;
    // SAFETY: both regions are inside the frame's staging plane, whose size is
    // `row_capacity * (weight_row + scale_row)` and whose `rows <= capacity`.
    unsafe {
        std::ptr::write_bytes(ptr, 0, geometry.weight_bytes(rows));
        std::ptr::write_bytes(
            ptr.add(geometry.scale_offset),
            0,
            geometry.scale_bytes(rows),
        );
    }
}

/// Run one job: wait for the device sequence, read its live compact hash ids
/// and fill the frame. Errors leave the frame to the caller's zero-fill; only
/// a complete gather copies bytes.
#[cfg(test)]
fn process_job(
    source: &mut ember_core::engram::RowSource,
    setup: &mut WorkerSetup,
    job: &Job,
    cancel_generation: &AtomicU64,
) -> std::result::Result<(), Failure> {
    let mut ring_scratch = Vec::new();
    process_job_with_scratch(source, setup, job, cancel_generation, &mut ring_scratch)
}

#[cfg(test)]
fn process_job_with_scratch(
    source: &mut ember_core::engram::RowSource,
    setup: &mut WorkerSetup,
    job: &Job,
    cancel_generation: &AtomicU64,
    ring_scratch: &mut Vec<i64>,
) -> std::result::Result<(), Failure> {
    let mut wait_predictor = WaitPredictor::default();
    process_job_with_state(
        source,
        setup,
        job,
        cancel_generation,
        ring_scratch,
        &mut wait_predictor,
        false,
    )
    .map(|_| ())
}

/// [`process_job`] reusing a worker-owned `ring_scratch` buffer so captured
/// mailbox launches never allocate or free a per-launch `Vec<i64>` (up to
/// 1.57 MiB per prefill chunk) and bulk-copy the published ring slice after
/// synchronizing with the device's Acquire flag.
///
/// When `signal_early` is `true` and the job is a non-prefetch, non-trace
/// captured gather, publishes `setup.staging_flag[job.frame]` immediately after
/// `stage_ids_parallel_into` finishes writing the staging frame and returns
/// `Ok(true)`, so histogram accounting overlaps with the GPU transfer instead
/// of delaying it.
fn process_job_with_state(
    source: &mut ember_core::engram::RowSource,
    setup: &mut WorkerSetup,
    job: &Job,
    cancel_generation: &AtomicU64,
    ring_scratch: &mut Vec<i64>,
    wait_predictor: &mut WaitPredictor,
    signal_early: bool,
) -> std::result::Result<bool, Failure> {
    let staged_frame = job.prefetch.is_none().then_some(job.frame);
    // A job is cancelled only when its word has moved past the value it
    // recorded at enqueue. An abort before the enqueue leaves this job's value
    // equal to the current word, so it is served. A deferred gather reads its
    // slot's word, which only a stop moves ([`cancel_jobs`]).
    let word = job
        .prefetch
        .as_ref()
        .map_or(cancel_generation, |prefetch| &prefetch.slot.cancel);
    let cancelled = || word.load(Ordering::Acquire) != job.cancel_generation;
    let prefetch_ptr = job
        .prefetch
        .as_ref()
        .map(|prefetch| prefetch.slot.buffer.load(Ordering::Acquire));
    if let Some(ptr) = prefetch_ptr {
        if ptr == 0 && setup.prefetch.is_empty() {
            return Err(Failure::Gather(
                "Engram host prefetch job arrived with no lookahead buffer".to_string(),
            ));
        }
    }
    // A lookahead carries its own ids; the captured mailbox reads the device's
    // after the graph publishes its sequence. Borrow the host ids where they
    // exist, or bulk-copy the mapped ring into the worker's persistent
    // `ring_scratch` buffer with zero per-launch heap allocation.
    let ids: &[i64] = if let Some(ids) = &job.ids {
        // The host hashed this window from the chunk's known tokens, so the
        // worker does not wait for the graph to publish a sequence it will
        // never read. The word is still marked consumed: the next mailbox
        // launch's `begin` clears the shared ring only after the previous
        // worker has finished with it, whether that worker read the ring or
        // the host's ids.
        if let Some(frame) = staged_frame {
            if trace_engram_enabled() {
                setup.stats[frame].wait_ns.store(0, Ordering::Relaxed);
            }
            setup
                .ring_consumed
                .store(u64::from(job.generation), Ordering::Release);
        }
        if job.rows > setup.geometry.row_capacity {
            return Err(Failure::Gather(format!(
                "Engram layer {} job has {} compact rows; the staging capacity is {}",
                setup.layer, job.rows, setup.geometry.row_capacity
            )));
        }
        ids.as_slice()
    } else {
        if job.prefetch.is_some() {
            return Err(Failure::Gather(
                "Engram host prefetch job carries no row ids".to_string(),
            ));
        }
        let begin = Instant::now();
        // SAFETY: both pointers name mapped-host words the package plan owns;
        // the graph stores the ring flag with release semantics and the worker
        // reads it with acquire.
        let flag = unsafe { AtomicI64::from_ptr(setup.ring_flag as *mut i64) };
        let predicted = wait_predictor.spin_window(job.rows);
        let mut timed_out = false;
        let mut spins = 0u32;
        while flag.load(Ordering::Acquire) != job.sequence {
            spins = spins.wrapping_add(1);
            if spins & 63 != 0 {
                std::hint::spin_loop();
                continue;
            }
            if cancelled() {
                timed_out = true;
                break;
            }
            let elapsed = begin.elapsed();
            #[cfg(test)]
            let elapsed = match &setup.expire_ring_generation {
                Some(expired) if expired.load(Ordering::Acquire) == u64::from(job.generation) => {
                    Duration::MAX
                }
                Some(_) => {
                    assert!(
                        elapsed <= setup.ring_timeout,
                        "test driver neither published nor expired sequence {}",
                        job.sequence
                    );
                    elapsed
                }
                None => elapsed,
            };
            if elapsed > setup.ring_timeout {
                timed_out = true;
                break;
            }
            let sleep_dur = if elapsed < INITIAL_SPIN {
                None
            } else if let Some((wake_at, spin_until)) = predicted {
                if elapsed < wake_at {
                    let until_wake = wake_at.saturating_sub(elapsed);
                    (until_wake >= MIN_SLEEP_THRESHOLD).then(|| until_wake.min(MAX_SLEEP_CHUNK))
                } else if elapsed < spin_until {
                    None
                } else if elapsed >= LONG_WAIT_THRESHOLD {
                    Some(LONG_FALLBACK_SLEEP)
                } else {
                    Some(FALLBACK_SLEEP)
                }
            } else if elapsed >= LONG_WAIT_THRESHOLD {
                Some(LONG_FALLBACK_SLEEP)
            } else {
                Some(FALLBACK_SLEEP)
            };
            if let Some(dur) = sleep_dur {
                // A device store cannot wake a host futex. Sleep with tight
                // timer slack until the predicted publication window opens.
                let rem_timeout = setup.ring_timeout.saturating_sub(elapsed);
                let bounded = dur.min(rem_timeout.max(Duration::from_micros(1)));
                std::thread::sleep(bounded);
            } else {
                std::hint::spin_loop();
            }
        }
        let wait_ns = u64::try_from(begin.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if trace_engram_enabled() {
            setup.stats[job.frame]
                .wait_ns
                .store(wait_ns, Ordering::Relaxed);
        }
        if timed_out {
            return Err(if cancelled() {
                Failure::Cancelled
            } else {
                Failure::Timeout {
                    sequence: job.sequence,
                }
            });
        }
        wait_predictor.record(job.rows, wait_ns);
        if job.rows > setup.geometry.row_capacity {
            return Err(Failure::Gather(format!(
                "Engram layer {} job has {} compact rows; the staging capacity is {}",
                setup.layer, job.rows, setup.geometry.row_capacity
            )));
        }
        ring_scratch.clear();
        if job.rows > 0 {
            ring_scratch.reserve(job.rows);
            // SAFETY: `job.rows <= setup.geometry.row_capacity <= ring_words - 1`
            // was just checked above and `resolve` verified `setup.ring`'s
            // alignment to `i64`. The device finished writing `ring[0..job.rows]`
            // before its Release store to `ring_flag` synchronized with the
            // Acquire load above, and no writer may touch `ring` until
            // `ring_consumed.store(..., Release)` below. `ring_scratch` is
            // exclusively owned with capacity >= `job.rows` and does not overlap
            // the mapped-host ring.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    setup.ring as *const i64,
                    ring_scratch.as_mut_ptr(),
                    job.rows,
                );
                ring_scratch.set_len(job.rows);
            }
        }
        // The ids are the only state this launch shares with the next one
        // through the ring; let `begin` clear the sequence word now. A
        // zero-row launch has nothing to copy and still reaches this point
        // after the publication.
        setup
            .ring_consumed
            .store(u64::from(job.generation), Ordering::Release);
        ring_scratch.as_slice()
    };
    let expected_weights = setup.geometry.weight_bytes(job.rows);
    let expected_scales = setup.geometry.scale_bytes(job.rows);
    let scale_offset = setup.geometry.scale_offset;
    // SAFETY: a staging frame and the lookahead buffer both hold
    // `row_capacity * (weight_row + scale_row)` bytes; `job.rows <= capacity`
    // was just checked, so each destination below is inside its allocation.
    // The two regions (`0..weights` and `scale_offset..+scales`) do not overlap
    // because `scale_offset == row_capacity * weight_row >= expected_weights`.
    let (weight_dst, scale_dst) = unsafe {
        // SAFETY: when `prefetch_ptr` is `Some`, it points either to the
        // table's pinned `prefetch_plane` (exclusive to the worker while this
        // generation is armed) or to `setup.prefetch` in legacy CPU harnesses;
        // otherwise `setup.staging[job.frame]` holds the current pinned plane
        // address for this frame. Both allocations are `staging_bytes` long
        // and the two regions do not overlap.
        let base = if let Some(ptr) = prefetch_ptr {
            if ptr != 0 {
                ptr as *mut u8
            } else {
                setup.prefetch.as_mut_ptr()
            }
        } else {
            setup.staging[job.frame].load(Ordering::Acquire) as *mut u8
        };
        (
            std::slice::from_raw_parts_mut(base, expected_weights),
            std::slice::from_raw_parts_mut(base.add(scale_offset), expected_scales),
        )
    };
    let trace = trace_engram_enabled();
    let gather_start_ns = if trace { engram_now_ns() } else { 0 };
    let gather = Instant::now();
    let faults_before = source.stats.major_faults;
    source
        .stage_ids_parallel_into(ids, weight_dst, scale_dst, GATHER_WORKERS, &cancelled)
        .map_err(|failure| {
            if cancelled() {
                Failure::Cancelled
            } else {
                Failure::Gather(format!("Engram layer {}: {failure:#}", setup.layer))
            }
        })?;
    // On the non-prefetch, non-trace critical path, every weight and scale byte
    // is already written and `ring_consumed` was already published before the
    // gather. Signal the GPU transfer stream *before* `gather.elapsed()` and
    // shared atomic histogram updates so telemetry runs off the GPU critical
    // path.
    let signaled = if signal_early && job.prefetch.is_none() && !trace {
        signal(setup.staging_flag[job.frame], job.generation);
        true
    } else {
        false
    };
    let gather_ns = u64::try_from(gather.elapsed().as_nanos()).unwrap_or(u64::MAX);
    setup.gather.observe(
        gather_ns,
        ids.len() as u64,
        source.stats.major_faults.saturating_sub(faults_before),
    );
    let gather_end_ns = if trace { engram_now_ns() } else { 0 };
    if let Some(prefetch) = &job.prefetch {
        prefetch.slot.publish(PrearmDone {
            generation: prefetch.generation,
            rows: job.rows,
            failure: None,
            gather_ns,
            gather_start_ns,
            gather_end_ns,
        });
    } else if trace {
        let stats = &setup.stats[job.frame];
        stats.gather_ns.store(gather_ns, Ordering::Relaxed);
        stats
            .gather_start_ns
            .store(gather_start_ns, Ordering::Relaxed);
        stats.gather_end_ns.store(gather_end_ns, Ordering::Relaxed);
    }
    Ok(signaled)
}

/// Release the device if the worker itself unwinds outside the per-job guard.
///
/// It copies the fields it needs instead of borrowing `WorkerSetup`: the loop
/// must hand the setup mutably to `process_job`, so the prefetch buffer's only
/// write access is derived from its exclusive owner.
struct UnwindRelease {
    geometry: MailboxGeometry,
    staging_flag: [usize; STAGING_FRAMES],
    staging: Arc<[AtomicUsize; STAGING_FRAMES]>,
    error: Arc<ErrorSlots>,
    ring_consumed: Arc<AtomicU64>,
    /// The frame and generation of the job in flight, if any.
    current: std::cell::Cell<Option<(usize, u32)>>,
}

impl Drop for UnwindRelease {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        let Some((frame, generation)) = self.current.get() else {
            return;
        };
        if generation == 0 {
            return;
        }
        zero_staging(
            &self.geometry,
            &self.staging,
            frame,
            self.geometry.row_capacity,
        );
        record_failure(
            &self.error,
            frame,
            Failure::Panicked("mailbox worker thread unwound".to_string()),
        );
        self.ring_consumed
            .store(u64::from(generation), Ordering::Release);
        signal(self.staging_flag[frame], generation);
    }
}

fn record_failure(error: &ErrorSlots, frame: usize, failure: Failure) {
    // One slot per frame: two outstanding launches cannot overwrite each
    // other's failure, and `finish` reads only the frame it armed.
    error.record(frame, failure);
}

/// Take the failure of the frame `finish` is reporting. A late error from an
/// aborted launch stays behind (and the next `begin` clears it), so a later
/// request cannot inherit it.
fn take_failure(error: &ErrorSlots, frame: usize) -> Option<Failure> {
    error.take(frame)
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn signal(flag: usize, generation: u32) {
    // SAFETY: the flag is the table's mapped-host word, four bytes.
    unsafe { AtomicU32::from_ptr(flag as *mut u32) }.store(generation, Ordering::Release);
}

/// A scheduler buffer's byte capacity, from this rank's plan.
fn plan_buffer_bytes(plan: &ember_core::LoadPlan, name: &str) -> Option<usize> {
    plan.buffers
        .iter()
        .find(|buffer| buffer.name == name)
        .and_then(|buffer| usize::try_from(buffer.capacity).ok())
}

/// A scheduler buffer's byte address, resolved through this rank's own
/// directory. `host-0`/`host-1` are rank-local allocations.
fn plan_buffer_va(
    dir: &ember_core::Directory,
    plan: &ember_core::LoadPlan,
    name: &str,
) -> Option<u64> {
    let (device, offset) = ember_core::RequestFrame::address(dir, name)?;
    let allocation = plan
        .allocations
        .iter()
        .find(|allocation| allocation.name == device)?;
    allocation.va.checked_add(offset)
}

fn host_mapped(dir: &ember_core::Directory, plan: &ember_core::LoadPlan, name: &str) -> bool {
    let Some((device, _)) = ember_core::RequestFrame::address(dir, name) else {
        return false;
    };
    plan.allocations
        .iter()
        .find(|allocation| allocation.name == device)
        .is_some_and(ember_core::plan::Allocation::is_mapped_host)
}

/// Zero both compact planes of every Engram table.
///
/// Under `off` this is the coherent no-Engram image; under `full` it removes a
/// package image's stale rows beyond the launch's own count before the first
/// mailbox delivery.
pub(crate) fn zero_compact_planes(
    s: &Session,
    catalog: &ember_core::engram::EngramCatalog,
) -> Result<()> {
    for table in &catalog.tables {
        for buffer in [&table.buffers.weight_buffer, &table.buffers.scale_buffer] {
            let Some(va) = crate::session::buffer_va(s, buffer) else {
                continue;
            };
            let Some(bytes) = plan_buffer_bytes(&s.plan, buffer) else {
                continue;
            };
            s.cuda
                .memset_d8(va, 0, bytes)
                .with_context(|| format!("zeroing Engram layer {} {buffer}", table.layer))?;
        }
    }
    Ok(())
}

mod stall_report;

#[cfg(test)]
mod prefetch_fuzz;

#[cfg(all(test, not(feature = "cuda")))]
mod prefetch_guard;

#[cfg(test)]
#[rustfmt::skip]
mod tests;
