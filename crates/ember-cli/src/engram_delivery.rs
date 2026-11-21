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
//! table. The ring, the staging plane, the two HtoD copies and the zero-fill
//! all count the same rows. A dense step at C32 is `32 * 24 = 768` compact
//! rows per table, `1536` across both tables and `405,504 B` at the DSV41
//! geometry; a `prefill4096` step is `98,304` compact rows and `25,952,256 B`
//! per table. The ring and staging planes are bounded by the package's signed
//! capacities, not by a request.
//!
//! `--engram skip` is the coherent no-Engram image: no host staging and no
//! mailbox, with both compact planes zeroed at boot so a later launch cannot
//! read a previous request's rows. `--engram full` is the default.

use std::any::Any;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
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

/// Whether the prefill Engram lookahead is enabled for this boot.
///
/// The lookahead hashes and gathers the next prefill rung's rows on the host
/// under the current launch. It is **on by default**. The 2026-11-14 A/B
///  measured
/// the staged whole-ladder form at 16.404 s → 14.972 s at 164k;
/// the deferred join form's evidence is the CPU bench and the queued GPU
/// design, not that A/B.
///
/// There are two forms, chosen by [`prefill_lookahead_arm`]. A whole ladder
/// stages the successor's frame and queues its HtoD behind this graph's
/// consumer event. A chunk-stepped continuous join (`prefill_joiner_turns`)
/// interleaves decode launches between rungs, so it only gathers the rows into
/// a host buffer; the frame's HtoD is queued at the rung's own launch. The
/// caller supplies the distinction as `PrefillState::whole_ladder`.
///
/// `EMBER_NO_PREFILL_ENGRAM_PREFETCH` (any value) is the off switch: it
/// selects the captured mailbox handshake for every rung, the same fallback
/// the device program runs natively. The positive
/// `EMBER_PREFILL_ENGRAM_PREFETCH` opt-in is deleted; a stale value in the
/// environment changes nothing.
pub(crate) fn prefill_lookahead_enabled() -> bool {
    prefill_lookahead_switch(std::env::var_os("EMBER_NO_PREFILL_ENGRAM_PREFETCH").is_some())
}

/// [`prefill_lookahead_enabled`]'s decision from the raw opt-out presence.
///
/// Separate from the environment so the default is testable without mutating
/// the process environment: an unset opt-out is on.
pub(crate) fn prefill_lookahead_switch(opt_out: bool) -> bool {
    !opt_out
}

/// How one rung's tail arms the next rung's Engram delivery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillLookahead {
    /// `EMBER_NO_PREFILL_ENGRAM_PREFETCH` selected the captured mailbox.
    Off,
    /// The successor is the immediately following Engram launch: stage it in
    /// a spare frame and queue its HtoD behind this graph's consumer event.
    Staged,
    /// A chunk-stepped continuous join interleaves decode launches between
    /// rungs, so an HtoD queued now would be overwritten before its rung
    /// launches. Gather the rows into a host buffer instead and copy them into
    /// a frame at the rung's own launch.
    Deferred,
}

/// Whether one rung's tail may arm the next rung's Engram delivery, and which
/// form it takes.
///
/// The chunk-stepped continuous join (`whole_ladder == false`) is the default
/// four-rank prefill path. It interleaves decode launches between rungs, so it
/// cannot queue the next rung's HtoD early; it can still hash and gather its
/// rows on the host, which is the window's whole 0.2 s gather wait.
pub(crate) fn prefill_lookahead_arm(enabled: bool, whole_ladder: bool) -> PrefillLookahead {
    if !enabled {
        PrefillLookahead::Off
    } else if whole_ladder {
        PrefillLookahead::Staged
    } else {
        PrefillLookahead::Deferred
    }
}

/// Host bytes the boot's lookahead buffer allocates per table.
///
/// It is one extra staging plane while the lookahead is enabled, and none when
/// `EMBER_NO_PREFILL_ENGRAM_PREFETCH` selects the captured mailbox: the off
/// switch must restore the pre-lookahead host footprint, not only its path.
fn prefetch_buffer_bytes(enabled: bool, staging_bytes: usize) -> usize {
    if enabled {
        staging_bytes
    } else {
        0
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
    /// Multi-rank safety: `host-0`/`host-1` are the rank's **own** signed
    /// allocations
    /// so each rank's
    /// `engram_<layer>_requests` ring is rank-local and a worker never reads
    /// another rank's mailbox. The four-rank test pins that from four plan
    /// views.
    fn resolve(
        dir: &ember_core::Directory,
        plan: &ember_core::LoadPlan,
        table: &ember_core::engram::EngramTable,
    ) -> Result<Self> {
        let layer = table.layer;
        let heads = table.heads();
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
    /// The table's cancellation generation when this job was enqueued. The
    /// worker cancels the job when the table's generation moves, so an abort
    /// before this enqueue cannot reject it and an abort after it still can.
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
    /// The worker's buffer base. Allocated at boot, owned by the worker for
    /// its whole life, and only read here after `done` names this generation.
    buffer: usize,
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
            buffer,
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
/// The two staging frames are the same in every table: the delivery cycles
/// frame 0, 1, 0, … in lockstep, so a table's worker can write one frame while
/// the transfer stream still uploads the other.
struct WorkerSetup {
    layer: u32,
    geometry: MailboxGeometry,
    ring: usize,
    ring_flag: usize,
    staging_flag: [usize; STAGING_FRAMES],
    staging: [usize; STAGING_FRAMES],
    /// Generation whose ring ids this worker has already copied. `begin` waits
    /// for the previous launch's value before it clears the shared ring word.
    ring_consumed: Arc<AtomicU64>,
    error: Arc<Mutex<[Option<Failure>; STAGING_FRAMES]>>,
    stats: Arc<[Stats; STAGING_FRAMES]>,
    /// This table's host prefetch buffer. The worker owns it and writes one
    /// compact staging layout (weights then scales) into it; the serving
    /// thread copies it into a frame when the rung launches.
    prefetch: Vec<u8>,
}

/// One table's pinned staging frames and transfer stream.
struct MailboxTable {
    layer: u32,
    geometry: MailboxGeometry,
    ring: u64,
    stream: u64,
    event: u64,
    /// The graph's device-visible mailbox flag is the ring's last i64; each
    /// frame has its own mapped staging flag and pinned plane.
    staging_flag: [ember_cuda::Pinned; STAGING_FRAMES],
    staging: [ember_cuda::Pinned; STAGING_FRAMES],
    sender: Option<std::sync::mpsc::SyncSender<Job>>,
    worker: Option<JoinHandle<()>>,
    /// Cancellation generation for this table. `abort` increments it; every
    /// job carries the value it saw at enqueue and is cancelled only when
    /// this word no longer matches. A new job after an abort therefore starts
    /// uncancelled without clearing a bit an old worker still reads.
    cancel_generation: Arc<AtomicU64>,
    /// One failure slot per frame: an aborted launch's late error cannot fail
    /// the next request, and two outstanding launches cannot overwrite each
    /// other's failure.
    error: Arc<Mutex<[Option<Failure>; STAGING_FRAMES]>>,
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
    fn record_ready(&self) -> Result<()>;
}

/// The production transfer stream: one `cuStreamWaitValue32`, one
/// `cuStreamWaitEvent`, two HtoD copies and `cuEventRecord`.
struct CudaFrameTransfer<'a> {
    cuda: &'a ember_cuda::Cuda,
    stream: u64,
    event: u64,
    layer: u32,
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
        // SAFETY: `src` names `bytes` inside the pinned frame the caller owns;
        // the destination is the package's signed compact plane.
        unsafe { self.cuda.copy_htod_async_raw(self.stream, dst, src, bytes) }
            .with_context(|| format!("Engram layer {} {what} upload", self.layer))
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
    if weight_bytes > 0 {
        transfer.upload(geometry.weight_va, staging, weight_bytes, "weight")?;
    }
    let scale_bytes = geometry.scale_bytes(rows);
    if scale_bytes > 0 {
        // SAFETY: `staging` is the base of a frame of `geometry.staging_bytes`;
        // `scale_offset + scale_bytes(rows) <= staging_bytes` by the geometry
        // check, so the scale region is inside the same allocation.
        let scale = unsafe { staging.add(geometry.scale_offset) };
        transfer.upload(geometry.scale_va, scale, scale_bytes, "scale")?;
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
/// output. `ef885_window_ids_vs_pinned_graph_equation` pins the host `-1` and
/// the graph's nonnegative id for every position of a window.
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
    let lookback = table.hash.multipliers.len().saturating_sub(1);
    let context = start.saturating_sub(lookback);
    let window: Vec<i64> = prompt[context..end]
        .iter()
        .map(|token| i64::from(*token))
        .collect();
    let hasher = table.hasher(catalog)?;
    let heads = table.heads();
    let rows = hasher.row_ids(&window)?;
    let from = (start - context) * heads;
    let to = (end - context) * heads;
    if to > rows.len() {
        bail!(
            "Engram layer {} hashed {} row(s) for {} window token(s)",
            table.layer,
            rows.len(),
            window.len()
        );
    }
    let mut out: Vec<i64> = rows[from..to]
        .iter()
        .map(|row| i64::try_from(*row).unwrap_or(-1))
        .collect();
    let map_len = catalog.token_map.len() as i64;
    for (position, token) in prompt[start..end].iter().enumerate() {
        let raw = i64::from(*token);
        if raw < 0 || raw >= map_len {
            for head in 0..heads {
                out[position * heads + head] = -1;
            }
        }
    }
    Ok(out)
}

/// One armed launch. `finish` pops the oldest ticket, so a prefetched
/// successor's delivery is reported by the step that consumes it, not by the
/// step that armed it.
struct Ticket {
    /// The `begin` generation that armed this ticket. A launch's RAII guard
    /// uses it to tell whether its ticket was finished or is still armed.
    generation: u32,
    frame: usize,
    graph: String,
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
/// A guard must be able to clear its own ticket without borrowing the whole
/// `MailboxDelivery` (which the owning launch record cannot keep alongside its
/// other fields). Everything an abort mutates therefore lives here, behind one
/// `RefCell`; the tables and their worker handles stay in the delivery.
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
}

/// The delivery's abort action, shared with every launch guard.
type AbortAction = std::rc::Rc<dyn Fn()>;

/// RAII ownership of one armed launch's ticket.
///
/// Every launch that arms an Engram ticket carries one of these from the moment
/// `begin` returns until that launch is drained, whichever path abandons it
/// first: the completion-group release, a failed lookahead prefetch after the
/// current launch was armed, or a pipelined group dropped by
/// `restore_dense_groups`. Drop therefore guarantees the ticket FIFO never
/// outlives its launch:
///
/// - a normal drain calls `MailboxDelivery::finish`, which pops this ticket;
///   the guard then finds nothing armed and does nothing;
/// - every abandoned launch drops its record, and the guard runs
///   `MailboxDelivery::abort` so the next request's `finish` pops its **own**
///   ticket.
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
    state: std::rc::Rc<std::cell::RefCell<TicketState>>,
    /// Stamps one deferred host prefetch. Separate from the launch generation:
    /// a prefetch is claimed when the rung before it launches and consumed
    /// when its own rung launches, which can be several launches later.
    prefetch_generation: u64,
    /// Cancels every worker, syncs every transfer stream and clears the armed
    /// tickets. Shared with the guards so an abandoned launch record can run it
    /// from `Drop`, where no `&Session` is available.
    abort: AbortAction,
    /// The stop variant of [`Self::abort`]: clears the same ledger and cancels
    /// the same workers, but performs no transfer-stream wait, because a SIGINT
    /// stop must not be held by a worker that is still gathering rows.
    abort_stop: AbortAction,
    /// Set once the stop variant runs. It skipped the per-table
    /// `cuStreamSynchronize`, so a queued H2D may still read the pinned
    /// `MailboxTable.staging` plane or its mapped staging flag: this delivery
    /// must then be leaked by its owner (`Serving::drop`), never dropped,
    /// because `Drop` frees those planes and destroys the consumer events
    /// . Monotonic: a later synced abort does not clear it,
    /// because the disposition is an exit-time leak, not a recovery.
    unproven: std::rc::Rc<std::cell::Cell<bool>>,
    /// Set by [`Self::join_at_stop`] before it joins the workers.
    ///
    /// Each worker owns its table's `RowSource`, and dropping that source
    /// unmaps the table's read-only Engram weight plane
    /// (`ember_core::engram::source::MappedPlane::drop`). The mapping is one
    /// per table — 183.11 GiB of planes on the DSV41 package — and its unmap
    /// costs time proportional to the pages the boot touched, so a join that
    /// lets the worker drop the source puts that cost *inside* the stop's own
    /// path: the receipt's `[ STOP ] Exit.` landed at +4.8 s (`--mtp`)
    /// and +9.8 s (dense, after a cold 164k) with the mailbox workers in
    /// `__vm_munmap`. The process is about to `_exit(0)`,
    /// which reclaims the address space anyway, so a worker that ends on this
    /// disposition forgets its source instead of dropping it; a normal close
    /// (`Drop for MailboxDelivery`) still drops it.
    leak_row_sources: Arc<AtomicBool>,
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

/// Build the abort action shared by the delivery and its launch guards.
///
/// `tables` yields one `(transfer stream, cancellation generation)` per table.
/// Keeping the action in a closure (rather than putting the tables behind a
/// shared `RefCell`) lets a guard run the same abort from `Drop`, where no
/// `&Session` or `&mut MailboxDelivery` exists, without changing any table
/// ownership.
///
/// `sync_streams` is `false` for the stop variant: the ticket ledger is still
/// cleared (so no later `finish` pops an abandoned launch's ticket) but the
/// transfer streams are not waited on. A worker parked in row-gather I/O
/// observes the generation move on its own schedule, and that wait is a device
/// wait no stop flag can wake; at a SIGINT stop the rank must reach its drain
/// instead of the 10 s watchdog.
///
/// The planes that skipped wait would have proven complete belong to the
/// **tables**, not the worker (`MailboxTable.staging` / `staging_flag`), so the
/// stop form also sets `unproven`: the delivery's owner leaks it instead of
/// letting `Drop` free pinned host memory a live `cuMemcpyHtoDAsync` may still
/// read.
fn abort_action(
    state: std::rc::Rc<std::cell::RefCell<TicketState>>,
    cuda: std::rc::Rc<ember_cuda::Cuda>,
    tables: impl IntoIterator<Item = (u64, Arc<AtomicU64>)>,
    unproven: std::rc::Rc<std::cell::Cell<bool>>,
    sync_streams: bool,
) -> AbortAction {
    let tables: Vec<(u64, Arc<AtomicU64>)> = tables.into_iter().collect();
    std::rc::Rc::new(move || {
        if !sync_streams {
            unproven.set(true);
        }
        for (stream, cancel_generation) in &tables {
            // Move the generation, not a shared boolean: every job already
            // enqueued carries the old value and is cancelled; a job enqueued
            // after this point carries the new value and is not.
            cancel_generation.fetch_add(1, Ordering::AcqRel);
            if sync_streams {
                // The worker publishes its generation on cancellation, so this
                // wait cannot outlive the timeout.
                let _ = cuda.stream_sync(*stream);
            }
        }
        let mut state = state.borrow_mut();
        // The armed launches belong to the failed step. When the streams were
        // synced above, the workers have already copied their ring ids, so the
        // next launch may clear the word without a stale ticket; on the stop
        // variant they publish on their own schedule and the process is
        // exiting, so no later launch reads the ring again. The ticket FIFO is
        // cleared either way: a fenced/abandoned launch must not be reported by
        // the next request's `finish`.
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
        // Shared by every worker: a stop disposition is per delivery, and the
        // join that sets it is the only writer.
        let leak_row_sources = Arc::new(AtomicBool::new(false));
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
            let staging: [ember_cuda::Pinned; STAGING_FRAMES] = (0..STAGING_FRAMES)
                .map(|frame| {
                    ember_cuda::Pinned::new(geometry.staging_bytes)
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
            let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(STAGING_FRAMES);
            let cancel_generation = Arc::new(AtomicU64::new(0));
            let error = Arc::new(Mutex::new(std::array::from_fn(|_| None)));
            let stats: Arc<[Stats; STAGING_FRAMES]> =
                Arc::new(std::array::from_fn(|_| Stats::default()));
            let ring_consumed = Arc::new(AtomicU64::new(0));
            // The host prefetch buffer is one extra staging plane per table.
            // Its address is stable for the worker's whole life; the slot
            // publishes it to the serving thread only after a completed job.
            // The opt-out allocates none: a boot that withholds the lookahead
            // must not pay its 52 MB/table footprint.
            let prefetch =
                vec![
                    0u8;
                    prefetch_buffer_bytes(prefill_lookahead_enabled(), geometry.staging_bytes)
                ];
            let prefetch_slot = Arc::new(PrefetchSlot::new(if prefetch.is_empty() {
                0
            } else {
                prefetch.as_ptr() as usize
            }));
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
                    staging: [staging[0].as_ptr() as usize, staging[1].as_ptr() as usize],
                    ring_consumed,
                    error,
                    stats,
                    prefetch,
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
                staging,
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
        let abort = abort_action(
            std::rc::Rc::clone(&state),
            std::rc::Rc::clone(&cuda),
            tables.iter().map(|table| {
                (
                    table.stream,
                    std::sync::Arc::clone(&table.cancel_generation),
                )
            }),
            std::rc::Rc::clone(&unproven),
            true,
        );
        let abort_stop = abort_action(
            std::rc::Rc::clone(&state),
            std::rc::Rc::clone(&cuda),
            tables.iter().map(|table| {
                (
                    table.stream,
                    std::sync::Arc::clone(&table.cancel_generation),
                )
            }),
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
        if prefill_lookahead_enabled() {
            serve_out!(
                "[    OK    ] Engram lookahead.  the next prefill rung is hashed and gathered on \
                 the host under the current launch; a whole ladder queues its HtoD early, a \
                 chunk-stepped join copies the gathered rows at the rung's own launch"
            );
        } else {
            serve_out!(
                "[    OK    ] Engram lookahead withheld.  EMBER_NO_PREFILL_ENGRAM_PREFETCH \
                 selects the captured mailbox handshake for every rung"
            );
        }
        Ok(Self {
            tables,
            catalog: catalog.clone(),
            state,
            prefetch_generation: 0,
            abort,
            abort_stop,
            unproven,
            leak_row_sources,
            consumer,
            cuda: Some(cuda),
            #[cfg(test)]
            drop_witness: None,
            #[cfg(test)]
            test_worker: None,
        })
    }

    /// Enqueue the mailbox wait, the two plane copies and the ready-event record
    /// **before** the graph launch, so the captured event-wait node cannot see
    /// a previous launch's signal. The worker starts spinning on the ring's
    /// device-written sequence; the graph publishes it while executing.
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
        let jobs = vec![None; self.tables.len()];
        self.arm(s, graph, sequence, tokens, live_tokens, jobs)
    }

    /// Arm one launch against rows the host hashes from its known token
    /// window.
    ///
    /// This is the prefill lookahead: while chunk N executes, the host hashes
    /// and stages chunk N+1's rows into the spare frame and queues its HtoD
    /// after chunk N's consumer event. The graph still runs its own `_hash`
    /// and `_publish` nodes, so the package's captured program is unchanged;
    /// the lookahead only fills the compact planes earlier than the mailbox
    /// worker could. The caller must use [`Self::guard`] with
    /// [`Self::begin`]-free launch arming, and the returned generation is the
    /// ticket a later `finish` pops.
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
            let ids = host_prefill_rows(&self.catalog, catalog_table, prompt, start, end)?;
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
        let Some(generation) = self.arm(s, graph, sequence, tokens, live_tokens, jobs)? else {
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
            let ids = host_prefill_rows(&self.catalog, catalog_table, prompt, start, end)?;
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
                        cancel_generation: table.cancel_generation.load(Ordering::Acquire),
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
    /// The per-table HtoD enqueue is injected so the CPU test can run the
    /// real success path (pending release, slot waits, frame arithmetic and
    /// ticket push) without a CUDA context.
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
            table
                .error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)[frame] = None;
            if table.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                bail!(
                    "Engram layer {} mailbox worker exited; refusing to launch a graph whose \
                     rows no worker can deliver",
                    table.layer
                );
            }
            let scale_offset = table.geometry.scale_offset;
            let weight_bytes = table.geometry.weight_bytes(*rows);
            let scale_bytes = table.geometry.scale_bytes(*rows);
            // SAFETY: the prefetch buffer and every staging frame hold
            // `row_capacity * (weight_row + scale_row)` bytes, and `rows` is
            // the live row count the prefetch validated. `wait` above
            // established that the worker finished writing the buffer and is
            // not writing it again. The staging frame is this launch's frame
            // from the two-frame cursor; its previous HtoD completed before
            // this point because every Engram launch is followed by a
            // `stream_sync` before the next launch (`serve/prefill.rs`,
            // `serve/mtp.rs`), so no live copy is reading it. The buffer and
            // frame regions do not overlap.
            unsafe {
                let buffer = table.prefetch.buffer as *const u8;
                let staging = table.staging[frame].as_ptr() as *mut u8;
                std::ptr::copy_nonoverlapping(buffer, staging, weight_bytes);
                std::ptr::copy_nonoverlapping(
                    buffer.add(scale_offset),
                    staging.add(scale_offset),
                    scale_bytes,
                );
            }
            let stats = &table.stats[frame];
            stats.gather_ns.store(done.gather_ns, Ordering::Relaxed);
            stats
                .gather_start_ns
                .store(done.gather_start_ns, Ordering::Relaxed);
            stats
                .gather_end_ns
                .store(done.gather_end_ns, Ordering::Relaxed);
            stats.wait_ns.store(0, Ordering::Relaxed);
            enqueue(&*table, generation, frame, consumer, *rows)?;
        }
        {
            let mut state = self.state.borrow_mut();
            state.pending_frame = Some(frame);
            state.tickets.push_back(Ticket {
                generation,
                frame,
                graph: graph.to_string(),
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
        jobs: Vec<Option<Vec<i64>>>,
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
        let rows: Vec<usize> = self
            .tables
            .iter()
            .map(|table| {
                table
                    .geometry
                    .rows_for_tokens(tokens)
                    .with_context(|| format!("Engram layer {} launch", table.layer))?;
                table
                    .geometry
                    .rows_for_tokens(live_tokens)
                    .with_context(|| format!("Engram layer {} live prefix", table.layer))
            })
            .collect::<Result<_>>()?;
        for (job, rows) in jobs.iter().zip(&rows) {
            if let Some(ids) = job {
                if ids.len() != *rows {
                    bail!(
                        "Engram lookahead hashed {} row(s); the frame holds {rows}",
                        ids.len()
                    );
                }
            }
        }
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
        for ((table, rows), ids) in self.tables.iter_mut().zip(&rows).zip(jobs) {
            // A late error belongs to an older launch and must not fail this
            // one. Only this frame is cleared: the other frame may still hold
            // the outstanding launch's failure for `finish`.
            table
                .error
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)[frame] = None;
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
            let staging_flag = table.staging_flag[frame]
                .device_ptr()
                .with_context(|| format!("Engram layer {} staging flag alias", table.layer))?;
            let transfer = CudaFrameTransfer {
                cuda: &s.cuda,
                stream: table.stream,
                event: table.event,
                layer: table.layer,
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
        state.last_armed = Some(generation);
        state.pending_frame = Some(frame);
        state.tickets.push_back(Ticket {
            generation,
            frame,
            graph: graph.to_string(),
            sequence,
            tokens,
            live_tokens,
            rows: rows.iter().copied().max().unwrap_or(0),
            launch_ns: 0,
            host_prefetch: false,
        });
        Ok(Some(generation))
    }

    /// Own the ticket `begin` armed for this launch.
    ///
    /// The guard is the launch record's property, so an exit path that drops
    /// the record without a `finish` aborts the delivery and cannot leave the
    /// ticket at the FIFO head for the next request.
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
        let launch_ns = engram_now_ns();
        if let Some(ticket) = state.tickets.iter_mut().rev().find(|t| t.frame == frame) {
            ticket.launch_ns = launch_ns;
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
        let deadline = Instant::now() + MAILBOX_TIMEOUT;
        for table in &self.tables {
            while table.ring_consumed.load(Ordering::Acquire) != u64::from(generation) {
                if Instant::now() > deadline {
                    bail!(
                        "Engram layer {} mailbox did not consume generation {generation} in \
                         time",
                        table.layer
                    );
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
        if std::env::var("EMBER_TRACE_ENGRAM").is_ok() && ticket.tokens > 0 {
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
    /// The acceptance dump reads the compact planes these streams write. The
    /// prefill lookahead arms the next rung's HtoD while the current graph
    /// runs, on a `CU_STREAM_NON_BLOCKING` stream; the dump's synchronous
    /// `cuMemcpyDtoH` on the legacy stream is not ordered against it, so a
    /// window can mix rung k and rung k+1. The sole caller is
    /// `Serving::dump_logits`, behind `EMBER_SERVE_LOGITS_DUMP`: the serving
    /// path never waits here.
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
        (self.abort)();
    }

    /// The stop disposition of [`Self::abort`]: cancel every worker and clear
    /// the armed tickets, but do not wait on the transfer streams.
    ///
    /// `abort`'s `cuStreamSynchronize` per table ends when the worker publishes
    /// its generation, and a worker parked in row-gather I/O can take longer
    /// than the 10 s drain bound. So the rank takes the ledger-clear half and
    /// reaches its drain. It frees nothing, and the staging planes it leaves
    /// with a possibly-live copy are **not** safe to free: the stop form marks
    /// the delivery [`Self::staging_unproven`], and the owner leaks it instead
    /// of letting `Drop` free `MailboxTable.staging` / `staging_flag` under a
    /// queued `cuMemcpyHtoDAsync`.
    pub(crate) fn abort_at_stop(&mut self) {
        (self.abort_stop)();
    }

    /// Whether a stop-form abort ran, i.e. whether a queued H2D may still read
    /// this delivery's staging planes.
    ///
    /// The owner must then leak the delivery: dropping it frees
    /// `MailboxTable.staging` / `staging_flag` (`Pinned::drop` ->
    /// `cuMemFreeHost`) and destroys the consumer events, and the transfer
    /// streams were never waited on. Monotonic, so a later
    /// synced abort cannot make an unproven copy safe to free.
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
            .map(|ticket| ticket.graph.clone())
    }

    /// Arm one ticket without a package, table or CUDA context.
    ///
    /// The launch-record tests use this to model a launch that armed a ticket
    /// and was then abandoned; the ledger and the guard are the production
    /// ones, only the transfer work is absent.
    #[cfg(test)]
    pub(crate) fn arm_for_test(&mut self, graph: &str) -> EngramTicketGuard {
        let generation = {
            let mut state = self.state.borrow_mut();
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
                graph: graph.to_string(),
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

    /// The same ledger-only delivery, holding a strong reference the test keeps
    /// a clone of. It survives exactly while the owner **leaked** the delivery
    /// instead of dropping it, i.e. while the `MailboxTable` staging planes it
    /// owns were not freed. `Pinned` needs a device, so a CPU test cannot
    /// allocate a real plane; this witnesses the free those planes depend on
    /// .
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
            state,
            prefetch_generation: 0,
            abort,
            abort_stop,
            unproven,
            leak_row_sources: Arc::new(AtomicBool::new(false)),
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
    /// Joining is not optional at a stop. A worker this delivery leaked but did
    /// not join stays alive past `main`'s `_exit(0)`, and `exit_group` waits for
    /// it: a gather inside an uninterruptible read holds the process open after
    /// the drain bound has already been proven, which is exactly the shape of
    /// the receipt (exit 0, no forced-130 line, 26.26 s SIGINT→exit).
    fn disarm_workers(&mut self) {
        // A launch guard may outlive this delivery (the launch record is a
        // later field). Clear the ledger first so its Drop has nothing to
        // abort against a context that is going away.
        self.state.borrow_mut().tickets.clear();
        for table in &mut self.tables {
            table.cancel_generation.fetch_add(1, Ordering::AcqRel);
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
    /// `Drop`'s plane frees are what a stop may not run: the
    /// stop abort skipped the transfer-stream sync, so a queued H2D may still
    /// read `MailboxTable.staging`. The owner therefore still `mem::forget`s
    /// this delivery after this call. What it must not leave behind is the
    /// thread: `exit_group` waits for a live worker after `_exit(0)`, which is
    /// where the leak put the mailbox workers.
    ///
    /// The join also runs the worker's `RowSource` destructor, which unmaps its
    /// table's read-only Engram weight plane. That unmap is the stop's remaining
    /// 4.8-9.8 s in the receipt: the mapping is process
    /// state and `_exit(0)` reclaims it anyway, so this arm sets
    /// [`Self::leak_row_sources`] first and every worker forgets its source
    /// instead of dropping it. The join is then bounded by the cancelled 4 MiB
    /// gather chunk, not by the plane's page count.
    ///
    /// Both callers of this form (`Serving`'s stop arm and its abandoned-launch
    /// arm) drop the delivery only when the rank is leaving, so the leak has no
    /// owner left to outlive.
    pub(crate) fn join_at_stop(&mut self) {
        self.leak_row_sources.store(true, Ordering::Release);
        self.disarm_workers();
    }
}

/// The worker half: no CUDA calls, only the mapped ring, the source and the
/// pinned staging frames.
fn worker_loop(
    mut source: ember_core::engram::RowSource,
    mut setup: WorkerSetup,
    receiver: std::sync::mpsc::Receiver<Job>,
    cancel_generation: Arc<AtomicU64>,
    leak_row_source: Arc<AtomicBool>,
) {
    // A panic outside the per-job guard must still release the device: the
    // graph is waiting on this table's event, so a dead worker that stays
    // silent would hang the serving stream.
    let release = UnwindRelease {
        geometry: setup.geometry,
        staging_flag: setup.staging_flag,
        staging: setup.staging,
        error: Arc::clone(&setup.error),
        ring_consumed: Arc::clone(&setup.ring_consumed),
        current: std::cell::Cell::new(None),
    };
    while let Ok(job) = receiver.recv() {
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
            process_job(&mut source, &mut setup, &job, &cancel_generation)
        }));
        if let Some(prefetch) = prefetch {
            // `process_job` publishes a successful gather itself (it has the
            // timing); a failure or a panic is published here (or by the
            // unwind guard) with no bytes anyone may read.
            let failure = match outcome {
                Ok(Ok(())) => None,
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
        // Publish the ring consumption even on a timeout/cancel: `begin` waits
        // on this word before it clears the shared sequence word for the next
        // launch, and a failed launch must not deadlock the next admission.
        setup
            .ring_consumed
            .store(u64::from(job.generation), Ordering::Release);
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(failure)) => {
                zero_staging(&setup.geometry, &setup.staging, job.frame, job.rows);
                record_failure(&setup.error, job.frame, failure);
            }
            Err(payload) => {
                zero_staging(&setup.geometry, &setup.staging, job.frame, job.rows);
                record_failure(
                    &setup.error,
                    job.frame,
                    Failure::Panicked(panic_message(payload.as_ref())),
                );
            }
        }
        signal(setup.staging_flag[job.frame], job.generation);
    }
    // A stop's join must not unmap this table's Engram weight plane: the
    // mapping is process-wide and `_exit(0)` reclaims it without this thread
    // walking it, while `munmap` of the 183.11 GiB mapped set was the 4.8-9.8 s
    // between `[ STOP ] Rank.` and `[ STOP ] Exit.` in the receipt
    // . The source is the only owner of its `Arc<MappedPlane>`,
    // so forgetting it here is the whole leak; the resident scales go with it.
    // A normal close still drops the source and unmaps the plane.
    if leak_row_source.load(Ordering::Acquire) {
        std::mem::forget(source);
    }
}

/// Zero the two compact regions a failed gather must not leave stale. The
/// weights begin at 0 and the scales at `row_capacity * weight_row`; a flat
/// `rows * (w + s)` clear would miss the scales' region.
fn zero_staging(
    geometry: &MailboxGeometry,
    staging: &[usize; STAGING_FRAMES],
    frame: usize,
    rows: usize,
) {
    let rows = rows.min(geometry.row_capacity);
    // SAFETY: both regions are inside the frame's staging plane, whose size is
    // `row_capacity * (weight_row + scale_row)` and whose `rows <= capacity`.
    unsafe {
        std::ptr::write_bytes(staging[frame] as *mut u8, 0, geometry.weight_bytes(rows));
        std::ptr::write_bytes(
            (staging[frame] as *mut u8).add(geometry.scale_offset),
            0,
            geometry.scale_bytes(rows),
        );
    }
}

/// Run one job: wait for the device sequence, read its live compact hash ids
/// and fill the frame. Errors leave the frame to the caller's zero-fill; only
/// a complete gather copies bytes.
fn process_job(
    source: &mut ember_core::engram::RowSource,
    setup: &mut WorkerSetup,
    job: &Job,
    cancel_generation: &AtomicU64,
) -> std::result::Result<(), Failure> {
    let staged_frame = job.prefetch.is_none().then_some(job.frame);
    // A job is cancelled only when the table's generation has moved past the
    // value it recorded at enqueue. An abort before the enqueue leaves this
    // job's value equal to the current word, so it is served.
    let cancelled = || cancel_generation.load(Ordering::Acquire) != job.cancel_generation;
    if job.prefetch.is_some() && setup.prefetch.is_empty() {
        return Err(Failure::Gather(
            "Engram host prefetch job arrived with no lookahead buffer".to_string(),
        ));
    }
    // A lookahead carries its own ids; the captured mailbox reads the device's
    // after the graph publishes its sequence. Borrow the host ids where they
    // exist: a 196,608-row window's ids are 1.5 MiB, and copying them per job
    // is work the gather does not need.
    let ids: std::borrow::Cow<'_, [i64]> = if let Some(ids) = &job.ids {
        // The host hashed this window from the chunk's known tokens, so the
        // worker does not wait for the graph to publish a sequence it will
        // never read. The word is still marked consumed: the next mailbox
        // launch's `begin` clears the shared ring only after the previous
        // worker has finished with it, whether that worker read the ring or
        // the host's ids.
        if let Some(frame) = staged_frame {
            setup.stats[frame].wait_ns.store(0, Ordering::Relaxed);
            setup
                .ring_consumed
                .store(u64::from(job.generation), Ordering::Release);
        }
        std::borrow::Cow::Borrowed(ids)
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
        let mut timed_out = false;
        while flag.load(Ordering::Acquire) != job.sequence {
            if cancelled() {
                timed_out = true;
                break;
            }
            if begin.elapsed() > MAILBOX_TIMEOUT {
                timed_out = true;
                break;
            }
            std::hint::spin_loop();
        }
        setup.stats[job.frame].wait_ns.store(
            u64::try_from(begin.elapsed().as_nanos()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        if timed_out {
            return Err(if cancelled() {
                Failure::Cancelled
            } else {
                Failure::Timeout {
                    sequence: job.sequence,
                }
            });
        }
        // SAFETY: `process_job` was called with `job.rows <= row_capacity`
        // (the caller checks it), and `row_capacity` is at most
        // `ring_words - 1`, so `index` addresses an in-bounds i64 word of
        // the mapped-host ring. `resolve` checked the ring's start
        // alignment; the device wrote these words and the acquire flag
        // read above orders them.
        let ring_ids: Vec<i64> = (0..job.rows)
            .map(|index| {
                // SAFETY: as above: `index < job.rows <= row_capacity <=
                // ring_words - 1`, inside the mapped-host ring.
                unsafe { AtomicI64::from_ptr((setup.ring as *mut i64).add(index)) }
                    .load(Ordering::Relaxed)
            })
            .collect();
        // The ids are the only state this launch shares with the next one
        // through the ring; let `begin` clear the sequence word now. A
        // zero-row launch has nothing to copy and still reaches this point
        // after the publication.
        setup
            .ring_consumed
            .store(u64::from(job.generation), Ordering::Release);
        std::borrow::Cow::Owned(ring_ids)
    };
    if job.rows > setup.geometry.row_capacity {
        return Err(Failure::Gather(format!(
            "Engram layer {} job has {} compact rows; the staging capacity is {}",
            setup.layer, job.rows, setup.geometry.row_capacity
        )));
    }
    let expected_weights = setup.geometry.weight_bytes(job.rows);
    let expected_scales = setup.geometry.scale_bytes(job.rows);
    let scale_offset = setup.geometry.scale_offset;
    // SAFETY: a staging frame and the lookahead buffer both hold
    // `row_capacity * (weight_row + scale_row)` bytes; `job.rows <= capacity`
    // was just checked, so each destination below is inside its allocation.
    // The two regions (`0..weights` and `scale_offset..+scales`) do not overlap
    // because `scale_offset == row_capacity * weight_row >= expected_weights`.
    let (weight_dst, scale_dst) = unsafe {
        // SAFETY: the prefetch buffer is owned exclusively by this worker
        // (`&mut WorkerSetup`), and the staging frames are pinned allocations
        // the serving thread only reads after the staging flag publishes this
        // generation.
        let base = if job.prefetch.is_some() {
            setup.prefetch.as_mut_ptr()
        } else {
            setup.staging[job.frame] as *mut u8
        };
        (
            std::slice::from_raw_parts_mut(base, expected_weights),
            std::slice::from_raw_parts_mut(base.add(scale_offset), expected_scales),
        )
    };
    let gather_start_ns = engram_now_ns();
    let gather = Instant::now();
    // The gather is the one step of this worker the SIGINT drain can be held
    // by. The split stage consults the cancel word before each 4 MiB chunk of
    // a coalesced run, so a stop lands within a chunk instead of behind a
    // multi-megabyte cold read — and the drain joins this thread, so the read
    // must be able to end. A large window is staged straight into
    // the frame, or the host lookahead buffer, by `GATHER_WORKERS` readers.
    source
        .stage_ids_parallel_into(
            ids.as_ref(),
            weight_dst,
            scale_dst,
            GATHER_WORKERS,
            &cancelled,
        )
        .map_err(|failure| {
            if cancelled() {
                Failure::Cancelled
            } else {
                Failure::Gather(format!("Engram layer {}: {failure:#}", setup.layer))
            }
        })?;
    let gather_ns = u64::try_from(gather.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let gather_end_ns = engram_now_ns();
    if let Some(prefetch) = &job.prefetch {
        prefetch.slot.publish(PrearmDone {
            generation: prefetch.generation,
            rows: job.rows,
            failure: None,
            gather_ns,
            gather_start_ns,
            gather_end_ns,
        });
    } else {
        let stats = &setup.stats[job.frame];
        stats.gather_ns.store(gather_ns, Ordering::Relaxed);
        stats
            .gather_start_ns
            .store(gather_start_ns, Ordering::Relaxed);
        stats.gather_end_ns.store(gather_end_ns, Ordering::Relaxed);
    }
    Ok(())
}

/// Release the device if the worker itself unwinds outside the per-job guard.
///
/// It copies the fields it needs instead of borrowing `WorkerSetup`: the loop
/// must hand the setup mutably to `process_job`, so the prefetch buffer's only
/// write access is derived from its exclusive owner.
struct UnwindRelease {
    geometry: MailboxGeometry,
    staging_flag: [usize; STAGING_FRAMES],
    staging: [usize; STAGING_FRAMES],
    error: Arc<Mutex<[Option<Failure>; STAGING_FRAMES]>>,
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

fn record_failure(
    error: &Mutex<[Option<Failure>; STAGING_FRAMES]>,
    frame: usize,
    failure: Failure,
) {
    // One slot per frame: two outstanding launches cannot overwrite each
    // other's failure, and `finish` reads only the frame it armed.
    error
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)[frame] = Some(failure);
}

/// Take the failure of the frame `finish` is reporting. A late error from an
/// aborted launch stays behind (and the next `begin` clears it), so a later
/// request cannot inherit it.
fn take_failure(error: &Mutex<[Option<Failure>; STAGING_FRAMES]>, frame: usize) -> Option<Failure> {
    error
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)[frame]
        .take()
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

#[cfg(test)]
mod fuzz885;

#[cfg(all(test, not(feature = "cuda")))]
mod prefetch_guard;

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::engram::{
        Encoding, EngramCatalog, EngramTable, HashGeometry, HashMethod, PlaneRef, SelectedSpan,
        TableBuffers,
    };
    use ember_core::manifest::{
        Backing, CudaContext, Device, Footer, Memory, Reservation, SchedulerBuffer, SchedulerLayout,
    };
    use ember_core::{Directory, LoadPlan};

    /// The receipted DSV41 geometry: two
    /// FP8 tables, 24 heads, 256 B weight row + 8 B scale row, a 4,096-token
    /// mailbox.
    const DSV41_HEADS: usize = 24;
    const DSV41_WEIGHT_ROW: usize = 256;
    const DSV41_SCALE_ROW: usize = 8;
    const DSV41_TOKENS: usize = 4096;
    const DSV41_ROWS: usize = DSV41_TOKENS * DSV41_HEADS;

    fn table(layer: u32) -> EngramTable {
        EngramTable {
            layer,
            rows: DSV41_ROWS as u64,
            width: 256,
            scale_block: 32,
            encoding: Encoding::Fp8E4m3E8m0,
            weights: PlaneRef {
                offset: 0,
                bytes: (DSV41_ROWS * DSV41_WEIGHT_ROW) as u64,
            },
            scales: PlaneRef {
                offset: (DSV41_ROWS * DSV41_WEIGHT_ROW) as u64,
                bytes: (DSV41_ROWS * DSV41_SCALE_ROW) as u64,
            },
            hash: HashGeometry {
                method: HashMethod::XorModulo,
                orders: vec![2, 3, 4]
                    .into_iter()
                    .flat_map(|order| std::iter::repeat_n(order, 8))
                    .collect(),
                multipliers: Vec::new(),
                primes: Vec::new(),
                offsets: Vec::new(),
            },
            buffers: TableBuffers {
                weight_buffer: format!("engram_{layer}_weights"),
                scale_buffer: format!("engram_{layer}_scales"),
                hash_buffer: format!("engram_{layer}_hashes"),
                request_buffer: format!("engram_{layer}_requests"),
                ready_event: format!("engram_{layer}_ready"),
            },
            selected: SelectedSpan {
                rank: 0,
                first_row: 0,
                rows: DSV41_ROWS as u64,
            },
            global_scale: 0.0,
        }
    }

    fn device(name: &str, va: u64, size: u64, memory: Memory) -> Device {
        Device {
            name: name.to_string(),
            size,
            size2: size,
            storage: String::new(),
            extents: Vec::new(),
            va,
            memory,
            relocations: 0,
        }
    }

    fn buffer(name: &str, backing: Backing, capacity: u64) -> SchedulerBuffer {
        SchedulerBuffer {
            name: name.to_string(),
            capacity,
            dtype: "u8".to_string(),
            shape: Vec::new(),
            layout: Vec::new(),
            backing,
        }
    }

    /// One rank's signed directory: its own `host-0`/`host-1` rings, its own
    /// weights and scales, and the scheduler buffers that name them. The host
    /// base carries the 1 TiB rank stride records.
    fn rank_plan(rank: u64) -> (Directory, LoadPlan) {
        let host_base = 0xc000_0000_0000 + rank * 0x100_0000_0000;
        let device_base = 0x1000_0000_0000 + rank * 0x1000_0000_0000;
        let ring_bytes = ((DSV41_ROWS + 1) * 8) as u64;
        // A mapped-host allocation is page-granular (`LoadPlan` refuses
        // anything else); the ring is the buffer inside it, not its size.
        let host_bytes = ring_bytes.div_ceil(4096) * 4096;
        let weight_bytes = (DSV41_ROWS * DSV41_WEIGHT_ROW) as u64;
        let scale_bytes = (DSV41_ROWS * DSV41_SCALE_ROW) as u64;
        let devices = vec![
            device("host-0", host_base, host_bytes, Memory::MappedHost),
            device(
                "host-1",
                host_base + host_bytes,
                host_bytes,
                Memory::MappedHost,
            ),
            device("device-1", device_base, weight_bytes, Memory::Device),
            device(
                "device-2",
                device_base + weight_bytes,
                scale_bytes,
                Memory::Device,
            ),
            device(
                "device-14",
                device_base + weight_bytes + scale_bytes,
                weight_bytes,
                Memory::Device,
            ),
            device(
                "device-15",
                device_base + 2 * weight_bytes + scale_bytes,
                scale_bytes,
                Memory::Device,
            ),
        ];
        let scheduler = SchedulerLayout {
            abi_version: 1,
            concurrency: 32,
            state_pool_bytes: 0,
            buffers: vec![
                buffer(
                    "engram_1_requests",
                    Backing::Device {
                        device: "host-0".to_string(),
                        offset: 0,
                    },
                    ring_bytes,
                ),
                buffer(
                    "engram_14_requests",
                    Backing::Device {
                        device: "host-1".to_string(),
                        offset: 0,
                    },
                    ring_bytes,
                ),
                buffer(
                    "engram_1_weights",
                    Backing::Device {
                        device: "device-1".to_string(),
                        offset: 0,
                    },
                    weight_bytes,
                ),
                buffer(
                    "engram_1_scales",
                    Backing::Device {
                        device: "device-2".to_string(),
                        offset: 0,
                    },
                    scale_bytes,
                ),
                buffer(
                    "engram_14_weights",
                    Backing::Device {
                        device: "device-14".to_string(),
                        offset: 0,
                    },
                    weight_bytes,
                ),
                buffer(
                    "engram_14_scales",
                    Backing::Device {
                        device: "device-15".to_string(),
                        offset: 0,
                    },
                    scale_bytes,
                ),
            ],
            graphs: Vec::new(),
            tuning_graphs: Vec::new(),
        };
        let dir = Directory {
            magic: Vec::new(),
            reservations: vec![Reservation {
                base: device_base,
                size: 0x1000_0000_0000,
            }],
            scheduler: Some(scheduler),
            context: CudaContext::default(),
            devices,
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs: Vec::new(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };
        let plan = LoadPlan::build(&dir).expect("synthetic rank plan");
        assert!(plan.violations.is_empty(), "{:?}", plan.violations);
        (dir, plan)
    }

    /// Deterministic plane bytes: row `r`, byte `b` is `(r * 17 + b) as u8`.
    fn plane(rows: usize, row_bytes: usize) -> Vec<u8> {
        (0..rows * row_bytes)
            .map(|index| (index / row_bytes * 17 + index % row_bytes) as u8)
            .collect()
    }

    fn small_geometry(heads: usize, row_capacity: usize) -> MailboxGeometry {
        MailboxGeometry::checked(
            heads,
            8,
            2,
            row_capacity * 8,
            row_capacity * 2,
            0x2000,
            0x3000,
            0x4000,
            row_capacity + 1,
        )
        .expect("geometry")
    }

    /// The B1 arithmetic in one place: a `prefill4096` launch fits the plane
    /// and uploads every compact row.
    #[test]
    fn a_prefill4096_launch_fits_and_uploads_every_compact_row() {
        let (dir, plan) = rank_plan(0);
        let geometry = MailboxGeometry::resolve(&dir, &plan, &table(1)).expect("geometry");
        assert_eq!(geometry.row_capacity, DSV41_ROWS);
        assert_eq!(geometry.row_capacity / geometry.heads, DSV41_TOKENS);
        assert_eq!(
            geometry.staging_bytes,
            DSV41_ROWS * (DSV41_WEIGHT_ROW + DSV41_SCALE_ROW)
        );
        assert_eq!(geometry.staging_bytes, 25_952_256);
        assert_eq!(geometry.scale_offset, 25_165_824);

        let rows = geometry.rows_for_tokens(DSV41_TOKENS).expect("fits");
        assert_eq!(rows, DSV41_ROWS);
        assert_eq!(geometry.weight_bytes(rows), 25_165_824);
        assert_eq!(geometry.scale_bytes(rows), 786_432);
        assert_eq!(
            geometry.weight_bytes(rows) + geometry.scale_bytes(rows),
            geometry.staging_bytes
        );
        // The plane is sized for the graph's full capacity x heads, not for
        // `capacity` compact rows.
        assert_eq!(
            geometry.staging_bytes / (DSV41_WEIGHT_ROW + DSV41_SCALE_ROW),
            DSV41_ROWS
        );
        assert!(geometry.rows_for_tokens(DSV41_TOKENS + 1).is_err());
    }

    /// The piped prefill width is one launch: 8,192 prompt tokens = two
    /// 4,096-row lane groups in one captured graph. A plane signed for that
    /// width must accept the whole `8192 * 24` compact rows and refuse one
    /// token more, because the check is per launch, not per lane group.
    #[test]
    fn an_8192_token_plane_fits_the_piped_width_and_a_4096_plane_does_not() {
        let piped_tokens = 8192;
        let piped_rows = piped_tokens * DSV41_HEADS;
        assert_eq!(piped_rows, 196_608);

        let geometry = small_geometry(DSV41_HEADS, piped_rows);
        assert_eq!(
            geometry
                .rows_for_tokens(piped_tokens)
                .expect("piped launch fits"),
            piped_rows
        );
        assert!(geometry.rows_for_tokens(piped_tokens + 1).is_err());

        // The shipped 4,096-token plane must refuse the same launch before a
        // worker is armed: one 8,192-row gather does not fit a 4,096-token
        // plane.
        let current = small_geometry(DSV41_HEADS, DSV41_ROWS);
        let error = current
            .rows_for_tokens(piped_tokens)
            .expect_err("the 4,096-token plane refuses the piped launch");
        let message = format!("{error:#}");
        assert!(message.contains("196608"), "{message}");
        assert!(message.contains("4096"), "{message}");
    }

    fn frames(
        geometry: &MailboxGeometry,
    ) -> (
        [std::sync::atomic::AtomicU32; STAGING_FRAMES],
        [Vec<u8>; STAGING_FRAMES],
    ) {
        (
            std::array::from_fn(|_| std::sync::atomic::AtomicU32::new(0)),
            std::array::from_fn(|_| vec![0xAAu8; geometry.staging_bytes]),
        )
    }

    /// The worker's owned pointers for one synthetic ring/frames harness.
    #[allow(clippy::type_complexity)]
    fn setup_frames(
        layer: u32,
        geometry: MailboxGeometry,
        ring: &mut [i64],
        rows: usize,
        flags: &mut [std::sync::atomic::AtomicU32; STAGING_FRAMES],
        staging: &mut [Vec<u8>; STAGING_FRAMES],
    ) -> (
        WorkerSetup,
        Arc<AtomicU64>,
        Arc<Mutex<[Option<Failure>; STAGING_FRAMES]>>,
        Arc<[Stats; STAGING_FRAMES]>,
    ) {
        let ring_consumed = Arc::new(AtomicU64::new(0));
        let error = Arc::new(Mutex::new(std::array::from_fn(|_| None)));
        let stats: Arc<[Stats; STAGING_FRAMES]> =
            Arc::new(std::array::from_fn(|_| Stats::default()));
        let setup = WorkerSetup {
            layer,
            geometry,
            ring: ring.as_mut_ptr() as usize,
            // SAFETY: `ring` is a `Vec<i64>` of `rows + 1` initialized elements,
            // so `add(rows)` addresses its last element; the vector lives in the
            // test's `Rank` for the worker's whole life.
            ring_flag: unsafe { ring.as_mut_ptr().add(rows) } as usize,
            staging_flag: [
                (&mut flags[0] as *mut std::sync::atomic::AtomicU32) as usize,
                (&mut flags[1] as *mut std::sync::atomic::AtomicU32) as usize,
            ],
            staging: [
                staging[0].as_mut_ptr() as usize,
                staging[1].as_mut_ptr() as usize,
            ],
            ring_consumed: Arc::clone(&ring_consumed),
            error: Arc::clone(&error),
            stats: Arc::clone(&stats),
            prefetch: vec![0u8; geometry.staging_bytes],
        };
        (setup, ring_consumed, error, stats)
    }

    /// Records the transfer-stream call order instead of issuing CUDA work.
    #[derive(Default)]
    struct RecordingTransfer {
        calls: std::cell::RefCell<Vec<&'static str>>,
    }

    impl FrameTransfer for RecordingTransfer {
        fn wait_consumer(&self, _event: u64) -> Result<()> {
            self.calls.borrow_mut().push("consumer");
            Ok(())
        }

        fn wait_staging(&self, _addr: u64, _generation: u32) -> Result<()> {
            self.calls.borrow_mut().push("staging");
            Ok(())
        }

        fn upload(
            &self,
            _dst: u64,
            _src: *const u8,
            bytes: usize,
            what: &'static str,
        ) -> Result<()> {
            assert!(bytes > 0, "a zero-byte upload is not enqueued");
            self.calls.borrow_mut().push(what);
            Ok(())
        }

        fn record_ready(&self) -> Result<()> {
            self.calls.borrow_mut().push("ready");
            Ok(())
        }
    }

    /// The race the two host frames did not close: a successor's HtoD must be
    /// ordered after the previous graph's consumer-completed event. The
    /// enqueue order is the safety property, so it is pinned without CUDA.
    #[test]
    fn a_successor_copy_waits_for_the_previous_consumer_event_before_the_htod() {
        let geometry = small_geometry(4, 8);
        let frame = vec![0u8; geometry.staging_bytes];
        let transfer = RecordingTransfer::default();
        enqueue_frame_copy(
            &transfer,
            0x1000,
            7,
            Some(0x9000),
            &geometry,
            frame.as_ptr(),
            3,
            true,
        )
        .expect("enqueue");
        assert_eq!(
            *transfer.calls.borrow(),
            ["consumer", "staging", "weight", "scale", "ready"],
            "the consumer wait precedes both HtoD copies"
        );

        // The first launch has no previous consumer and keeps the old chain.
        let first = RecordingTransfer::default();
        enqueue_frame_copy(&first, 0x1000, 7, None, &geometry, frame.as_ptr(), 3, true)
            .expect("first enqueue");
        assert_eq!(
            *first.calls.borrow(),
            ["staging", "weight", "scale", "ready"]
        );

        // The deferred form's frame was filled on the serving thread, so it
        // queues no staging wait; the consumer edge still comes first.
        let deferred = RecordingTransfer::default();
        enqueue_frame_copy(
            &deferred,
            0x1000,
            7,
            Some(0x9000),
            &geometry,
            frame.as_ptr(),
            3,
            false,
        )
        .expect("deferred enqueue");
        assert_eq!(
            *deferred.calls.borrow(),
            ["consumer", "weight", "scale", "ready"],
            "a deferred frame waits for the previous consumer but not for a worker"
        );
    }

    /// A launch with no live rows records the readiness event without a copy,
    /// but still waits for the previous consumer: the zero-row launch must not
    /// race the previous graph either.
    #[test]
    fn a_zero_row_launch_still_waits_for_the_previous_consumer() {
        let geometry = small_geometry(4, 8);
        let frame = vec![0u8; geometry.staging_bytes];
        let transfer = RecordingTransfer::default();
        enqueue_frame_copy(
            &transfer,
            0x1000,
            7,
            Some(0x9000),
            &geometry,
            frame.as_ptr(),
            0,
            true,
        )
        .expect("enqueue");
        assert_eq!(*transfer.calls.borrow(), ["consumer", "staging", "ready"]);
    }

    /// A launch guard owns exactly one of `finish` and `abort`: after its
    /// ticket was finished, dropping the guard must not abort the next
    /// request's still-armed ticket; when its ticket is still armed, drop must
    /// abort it.
    #[test]
    fn a_launch_guard_finishes_or_aborts_exactly_once() {
        let mut delivery = MailboxDelivery::empty_for_test();
        let first = delivery.arm_for_test("first");
        let second = delivery.arm_for_test("second");
        assert_eq!(delivery.pending_graph_for_test().as_deref(), Some("first"));

        delivery.finish().expect("first finishes");
        drop(first);
        assert_eq!(
            delivery.pending_graph_for_test().as_deref(),
            Some("second"),
            "a finished launch's guard does not abort its successor"
        );

        drop(second);
        assert_eq!(
            delivery.pending_graph_for_test(),
            None,
            "an abandoned launch's guard clears the armed ticket"
        );
    }

    /// A 51-token prompt in the 4,096-token mailbox uploads its live prefix,
    /// not the chunk: 1,224 rows/table, 323,136 B/table, 646,272 B both. The
    /// capacity still validates against the signed bound.
    #[test]
    fn a_short_prefill_uploads_only_its_live_prefix() {
        let (dir, plan) = rank_plan(0);
        let geometry = MailboxGeometry::resolve(&dir, &plan, &table(1)).expect("geometry");
        let rows = geometry.rows_for_tokens(51).expect("51 live tokens fit");
        assert_eq!(rows, 51 * DSV41_HEADS);
        assert_eq!(geometry.weight_bytes(rows), 313_344);
        assert_eq!(geometry.scale_bytes(rows), 9_792);
        assert_eq!(
            geometry.weight_bytes(rows) + geometry.scale_bytes(rows),
            323_136
        );
        assert_eq!(2 * (313_344 + 9_792), 646_272);
        // The capacity check still uses the graph's packed extent.
        assert_eq!(
            geometry.rows_for_tokens(DSV41_TOKENS).expect("capacity"),
            DSV41_ROWS
        );
        assert!(geometry.rows_for_tokens(DSV41_TOKENS + 1).is_err());
        assert!(geometry.rows_for_tokens(0).is_err());
    }

    /// The worker copies all 24 rows of every token it is told to deliver, not
    /// position 0's share. A decode launch's whole cohort is one job: the 32
    /// lanes' rows arrive in one gather, not one job per lane.
    #[test]
    fn a_32_token_decode_job_delivers_every_positions_rows() {
        let heads = 24;
        let tokens = 32;
        let rows = tokens * heads;
        let geometry = small_geometry(heads, rows);
        let source_rows = 800;
        let weights = plane(source_rows, 8);
        let scales = plane(source_rows, 2);
        let source = ember_core::engram::RowSource::ram(
            1,
            source_rows as u64,
            8,
            2,
            weights.clone(),
            scales.clone(),
        )
        .expect("source");
        // Distinct rows per (position, head): row = 1 + packed index.
        let ids: Vec<i64> = (0..rows).map(|index| 1 + index as i64).collect();
        let reference_weights = reference_rows(&weights, 8, &ids);
        let reference_scales = reference_rows(&scales, 2, &ids);

        let mut ring = vec![0i64; rows + 1];
        ring[..rows].copy_from_slice(&ids);
        let (mut flags, mut staging) = frames(&geometry);
        let (setup, consumed, error, _stats) =
            setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
        let ring_flag = setup.ring_flag as *mut i64;
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(1);
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let worker = {
            let cancel_generation = Arc::clone(&cancel_generation);
            thread::spawn(move || {
                worker_loop(
                    source,
                    setup,
                    receiver,
                    cancel_generation,
                    Arc::new(AtomicBool::new(false)),
                )
            })
        };
        sender
            .send(Job {
                sequence: 7,
                rows,
                generation: 1,
                frame: 0,

                cancel_generation: 0,
                ids: None,
                prefetch: None,
            })
            .expect("job");
        // Publish the device sequence after the worker is waiting.
        // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
        // above, and the worker only reads that word atomically.
        unsafe { AtomicI64::from_ptr(ring_flag) }.store(7, Ordering::Release);
        wait_for_flag(&flags[0], 1);
        assert_eq!(consumed.load(Ordering::Acquire), 1);
        assert!(error.lock().unwrap()[0].is_none());
        assert_eq!(
            &staging[0][..geometry.weight_bytes(rows)],
            reference_weights.as_slice()
        );
        assert_eq!(
            &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
            reference_scales.as_slice()
        );
        assert_eq!(reference_weights.len(), rows * 8);
        assert_eq!(reference_scales.len(), rows * 2);
        drop(sender);
        worker.join().expect("worker");
    }

    /// A piped prefill launch stages 8,192 prompt tokens as one job and one
    /// mailbox generation. The two 4,096-row lane groups share that gather, so
    /// the frame must hold all `8192 * 24` compact rows before the successor's
    /// `wait_for_ring_consumed` edge can clear the shared sequence word.
    #[test]
    fn an_8192_token_job_gathers_every_compact_row() {
        let heads = DSV41_HEADS;
        let tokens = 8192;
        let rows = tokens * heads;
        assert_eq!(rows, 196_608);
        let geometry = small_geometry(heads, rows);
        // The source is the plane itself: every compact row exists exactly
        // once, and a source shorter than the gather would fail the job.
        let weights = plane(rows, 8);
        let scales = plane(rows, 2);
        let source = ember_core::engram::RowSource::ram(
            1,
            rows as u64,
            8,
            2,
            weights.clone(),
            scales.clone(),
        )
        .expect("source");
        // Reversed ids name every compact row exactly once, so a gather that
        // ignored the ring and copied the plane in order cannot pass.
        let ids: Vec<i64> = (0..rows).map(|index| (rows - 1 - index) as i64).collect();
        let reference_weights = reference_rows(&weights, 8, &ids);
        let reference_scales = reference_rows(&scales, 2, &ids);

        let mut ring = vec![0i64; rows + 1];
        ring[..rows].copy_from_slice(&ids);
        let (mut flags, mut staging) = frames(&geometry);
        let (setup, consumed, error, _stats) =
            setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
        let ring_flag = setup.ring_flag as *mut i64;
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(1);
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let worker = {
            let cancel_generation = Arc::clone(&cancel_generation);
            thread::spawn(move || {
                worker_loop(
                    source,
                    setup,
                    receiver,
                    cancel_generation,
                    Arc::new(AtomicBool::new(false)),
                )
            })
        };
        sender
            .send(Job {
                sequence: 7,
                rows,
                generation: 1,
                frame: 0,

                cancel_generation: 0,
                ids: None,
                prefetch: None,
            })
            .expect("piped job");
        // Publish the device sequence after the worker is waiting.
        // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
        // above, and the worker only reads that word atomically.
        unsafe { AtomicI64::from_ptr(ring_flag) }.store(7, Ordering::Release);
        wait_for_flag(&flags[0], 1);
        assert_eq!(consumed.load(Ordering::Acquire), 1);
        assert!(error.lock().unwrap()[0].is_none());
        assert_eq!(
            &staging[0][..geometry.weight_bytes(rows)],
            reference_weights.as_slice()
        );
        assert_eq!(
            &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
            reference_scales.as_slice()
        );
        assert_eq!(reference_weights.len(), rows * 8);
        assert_eq!(reference_scales.len(), rows * 2);
        drop(sender);
        worker.join().expect("worker");
    }

    // A second schedule oracle includes the other consumers, not just background
    // progress: two 3-window joined lanes, a captured decode, alternating host
    // frames, and one shared compact device plane per physical table. CUDA
    // copy/readiness/consumer edges execute atomically at simulated launch.
    #[test]
    fn ef885_million_join_decode_consumers() {
        const N: usize = 3;
        fn bytes(req: usize, win: usize, pos: usize, table: usize) -> (u32, u32) {
            let tag = (1 + pos + 4 * (win + 4 * (req + 4 * table))) as u32;
            (tag, tag ^ 0xe411_9abc)
        }
        let slot = [PrefetchSlot::new(0), PrefetchSlot::new(0)];
        let mut pref = [[(0, 0); N]; 2];
        let mut frames = [[[(0, 0); N]; 2]; 2];
        let mut compact = [[(0, 0); N]; 2];
        let mut state = 0x885c_d32a_66f8_123bu64;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut deliveries, mut decodes, mut busy, mut cancelled, mut aborts, mut partial) =
            (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        for schedule in 0..1_000_000u64 {
            let mut next = [0, 0];
            let mut delivered = [0u8; 2];
            let mut owner: Option<(usize, usize, u64)> = None;
            let mut written = [false; 2];
            let mut turn = 0usize;
            let mut seq = schedule * 16;
            let mut decode_index = 0;
            while next != [3, 3] {
                let r = rand();
                let who = if next[0] == 3 {
                    1
                } else if next[1] == 3 {
                    0
                } else {
                    (r & 1) as usize
                };
                let win = next[who];
                if owner.is_none() {
                    seq += 1;
                    for s in &slot {
                        assert!(s.arm(seq));
                    }
                    owner = Some((who, win, seq));
                    written = [false; 2];
                }
                let (req, w, stamp) = owner.unwrap();
                let extent = if w == 2 { 1 } else { N };
                let mut fill = |t: usize| {
                    if !written[t] {
                        for (p, cell) in pref[t][..extent].iter_mut().enumerate() {
                            *cell = bytes(req, w, p, t);
                        }
                        slot[t].publish(PrearmDone {
                            generation: stamp,
                            rows: extent,
                            failure: None,
                            gather_ns: 0,
                            gather_start_ns: 0,
                            gather_end_ns: 0,
                        });
                        written[t] = true;
                    }
                };
                if r & 2 != 0 {
                    fill(0);
                }
                if r & 4 != 0 {
                    fill(1);
                }
                // Cancel/abort may follow an early completion on just one table.
                if r % 97 == 0 || r % 41 == 0 {
                    for s in &slot {
                        s.abandon(stamp);
                    }
                    owner = None;
                    if r % 97 == 0 {
                        aborts += 1;
                        break;
                    }
                    cancelled += 1;
                    next[req] = 3;
                    continue;
                }
                let decode = (r >> 4) % 5 == 0;
                let (consumer, cwin, rows) = if decode {
                    (2, decode_index % 4, 1)
                } else {
                    (who, win, if win == 2 { 1 } else { N })
                };
                let use_pref = !decode && who == req;
                if use_pref {
                    fill(0);
                    fill(1);
                } else if !decode {
                    busy += 1;
                    for s in &slot {
                        assert!(!s.arm(stamp + 1));
                    }
                }
                let frame = turn % 2;
                for t in 0..2 {
                    if use_pref {
                        assert_eq!(slot[t].wait(stamp).unwrap().rows, rows);
                        frames[t][frame][..rows].copy_from_slice(&pref[t][..rows]);
                    } else {
                        // Captured mailbox publication for this consumer. Frame
                        // and compact plane may change while `pref` stays armed.
                        for (p, cell) in frames[t][frame][..rows].iter_mut().enumerate() {
                            *cell = bytes(consumer, cwin, p, t);
                        }
                    }
                    compact[t][..rows].copy_from_slice(&frames[t][frame][..rows]);
                    for (p, cell) in compact[t][..rows].iter().enumerate() {
                        assert_eq!(*cell, bytes(consumer, cwin, p, t),
                            "schedule={schedule} turn={turn} consumer={consumer} window={cwin} row={p} table={t}");
                    }
                }
                turn += 1;
                if decode {
                    decode_index += 1;
                    decodes += 1;
                    continue;
                }
                if use_pref {
                    owner = None;
                }
                assert_eq!(
                    delivered[who] & (1 << win),
                    0,
                    "duplicate schedule={schedule} lane={who} window={win}"
                );
                delivered[who] |= 1 << win;
                next[who] += 1;
                deliveries += 1;
                if rows < N {
                    partial += 1;
                }
            }
            assert!(slot.iter().all(|s| !s.is_armed()));
        }
        eprintln!("join-model seed=0x885cd32a66f8123b schedules=1000000 deliveries={deliveries} decodes={decodes} busy_fallbacks={busy} cancellations={cancelled} terminal_aborts={aborts} partial_windows={partial}");
    }

    #[test]
    fn ef885_window_ids_vs_pinned_graph_equation() {
        let mut catalog = lookahead_catalog();
        let mut other = catalog.tables[0].clone();
        other.layer = 14;
        other.hash.multipliers = vec![5, 9, 13, 17];
        catalog.tables.push(other);
        let mut prompt: Vec<u32> = (0..16_389).map(|i| (i * 23 % 64) as u32).collect();
        for pos in [0, 8191, 8193, 16384] {
            prompt[pos] = 64;
        }
        let mut text = 0;
        let mut image = 0;
        for t in &catalog.tables {
            let mut history = [2i64; 3];
            for (start, end) in [(0, 8192), (8192, 16384), (16384, 16389)] {
                let actual = host_prefill_rows(&catalog, t, &prompt, start, end).unwrap();
                // CPU scalar transcription of pinned flashinfer's _compress +
                // _hash. Carry committed history between launches, rather than
                // recomputing a slice of the prompt via Ember's own hasher.
                for (idx, &raw) in prompt[start..end].iter().enumerate() {
                    let current = catalog
                        .token_map
                        .get(raw as usize)
                        .map(|&v| i64::from(v))
                        .unwrap_or(-1);
                    for head in 0..24 {
                        let mut blocked = false;
                        let mut mixed = 0u64;
                        for (lag, v) in [current, history[2], history[1], history[0]]
                            .into_iter()
                            .take(2 + head / 8)
                            .enumerate()
                        {
                            blocked |= v == -1;
                            let v = if blocked {
                                catalog.token_map[2] as u64
                            } else {
                                v as u64
                            };
                            mixed ^= v * t.hash.multipliers[lag];
                        }
                        let graph = (t.hash.offsets[head] + mixed % t.hash.primes[head]) as i64;
                        let host = actual[idx * 24 + head];
                        if current >= 0 {
                            assert_eq!(
                                host,
                                graph,
                                "text pos {} layer {} head {head}",
                                start + idx,
                                t.layer
                            );
                            text += 1;
                        } else {
                            assert_eq!(host, -1);
                            assert!(graph >= 0);
                            if image == 0 {
                                eprintln!("first OOV pos={} layer={} head={head} host={host} graph={graph}",start+idx,t.layer);
                            }
                            image += 1;
                        }
                    }
                    history = [history[1], history[2], current];
                }
            }
        }
        assert_eq!(text, (prompt.len() - 4) * 48);
        assert_eq!(image, 4 * 48);
        eprintln!("text head IDs equal={text}; live OOV head IDs different={image}");
    }

    #[test]
    fn ef885_real_mailbox_interleaves_two_joins_and_decode() {
        let mut catalog = lookahead_catalog();
        let mut other = catalog.tables[0].clone();
        other.layer = 14;
        other.hash.multipliers = vec![5, 9, 13, 17];
        catalog.tables.push(other);
        // Table-specific, disjoint head buckets; independent consumer expectation
        // uses the whole prompt. An out-of-map position must zero both planes.
        for table in &mut catalog.tables {
            table.hash.primes.fill(61);
            table.hash.offsets = (0..24).map(|h| 61 * h).collect();
            table.rows = 24 * 61;
            table.selected.rows = table.rows;
        }
        let oracle = |table: &EngramTable, prompt: &[u32], pos: usize, head: usize| {
            if prompt[pos] >= 64 {
                return -1;
            }
            let mut value = 0u64;
            let mut blocked = false;
            for shift in 0..(2 + head / 8) {
                let raw = pos.checked_sub(shift).map(|i| prompt[i]).unwrap_or(64);
                blocked |= raw >= 64;
                value ^= u64::from(if blocked { 2 } else { raw }) * table.hash.multipliers[shift];
            }
            (head as u64 * 61 + value % 61) as i64
        };
        const H: usize = 24;
        const N: usize = 4 * H;
        let a = [3, 15, 19, 22, 73, 34, 61];
        let b = [19, 11, 26, 29, 7, 54, 22, 33];
        let decode = [4, 9, 13, 26, 17];
        for table in &catalog.tables {
            let g = small_geometry(H, N);
            let label = |row: usize| table.layer as u16 * 2048 + row as u16 + 1;
            let weights = (0..table.rows as usize)
                .flat_map(|row| (0x0fed_cbaa_0000_0000u64 | u64::from(label(row))).to_le_bytes())
                .collect();
            let scales = (0..table.rows as usize)
                .flat_map(|row| label(row).to_le_bytes())
                .collect();
            let mut source =
                ember_core::engram::RowSource::ram(table.layer, table.rows, 8, 2, weights, scales)
                    .unwrap();
            let mut ring = vec![0i64; N + 1];
            let (mut flags, mut staging) = frames(&g);
            let (mut setup, consumed, _, _) =
                setup_frames(table.layer, g, &mut ring, N, &mut flags, &mut staging);
            let slot = Arc::new(PrefetchSlot::new(setup.prefetch.as_ptr() as usize));
            let cancel = AtomicU64::new(0);
            let check = |buf: &[u8], prompt: &[u32], start: usize, end: usize| {
                for pos in start..end {
                    for head in 0..H {
                        let i = (pos - start) * H + head;
                        let row = oracle(table, prompt, pos, head);
                        let (w, s) = if row < 0 {
                            (0, 0)
                        } else {
                            let s = label(row as usize);
                            (0x0fed_cbaa_0000_0000 | u64::from(s), s)
                        };
                        assert_eq!(
                            &buf[i * 8..i * 8 + 8],
                            &w.to_le_bytes(),
                            "weight L{} pos={pos} h={head}",
                            table.layer
                        );
                        let k = g.scale_offset + i * 2;
                        assert_eq!(
                            &buf[k..k + 2],
                            &s.to_le_bytes(),
                            "scale L{} pos={pos} h={head}",
                            table.layer
                        );
                    }
                }
            };
            for (window, (start, end)) in [(0, 4), (4, 7)].into_iter().enumerate() {
                let stamp = window as u64 + 1;
                assert!(slot.arm(stamp));
                let ids = host_prefill_rows(&catalog, table, &a, start, end).unwrap();
                process_job(
                    &mut source,
                    &mut setup,
                    &Job {
                        generation: 0,
                        sequence: 0,
                        rows: ids.len(),
                        frame: 0,

                        cancel_generation: 0,
                        ids: Some(ids),
                        prefetch: Some(PrefetchJob {
                            generation: stamp,
                            slot: Arc::clone(&slot),
                        }),
                    },
                    &cancel,
                )
                .unwrap();
                // B's join cannot acquire A's finished-but-unconsumed slot;
                // B and decode therefore both publish their own mailbox rows.
                assert!(!slot.arm(100 + stamp));
                for (frame, (prompt, from, to)) in
                    [(&b[..], window * 4, window * 4 + 4), (&decode[..], 4, 5)]
                        .into_iter()
                        .enumerate()
                {
                    let count = (to - from) * H;
                    for (i, cell) in ring[..count].iter_mut().enumerate() {
                        *cell = oracle(table, prompt, from + i / H, i % H);
                    }
                    ring[N] = 1; // Publish identical sequence, different IDs.
                    let generation = (1 + window * 2 + frame) as u32;
                    process_job(
                        &mut source,
                        &mut setup,
                        &Job {
                            generation,
                            sequence: 1,
                            rows: count,
                            frame,
                            cancel_generation: 0,
                            ids: None,
                            prefetch: None,
                        },
                        &cancel,
                    )
                    .unwrap();
                    assert_eq!(consumed.load(Ordering::Acquire), u64::from(generation));
                    check(&staging[frame], prompt, from, to);
                    ring[N] = 0;
                }
                let done = slot.wait(stamp).unwrap();
                assert!(done.failure.is_none());
                assert_eq!(done.rows, (end - start) * H);
                check(&setup.prefetch, &a, start, end);
            }
        }
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn ef885_first_deferred_job_after_normal_abort() {
        let mut delivery = MailboxDelivery::empty_for_test();
        delivery.catalog = lookahead_catalog();
        let geometry = small_geometry(DSV41_HEADS, DSV41_HEADS);
        let mut ring = vec![0; DSV41_HEADS + 1];
        let (mut flags, mut frames) = frames(&geometry);
        let (setup, consumed, errors, stats) =
            setup_frames(1, geometry, &mut ring, DSV41_HEADS, &mut flags, &mut frames);
        let slot = Arc::new(PrefetchSlot::new(setup.prefetch.as_ptr() as usize));
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let (tx, rx) = std::sync::mpsc::sync_channel(STAGING_FRAMES);
        let worker_cancel_generation = Arc::clone(&cancel_generation);
        let source =
            ember_core::engram::RowSource::ram(1, 1000, 8, 2, plane(1000, 8), plane(1000, 2))
                .unwrap();
        let worker = thread::spawn(move || {
            worker_loop(
                source,
                setup,
                rx,
                worker_cancel_generation,
                Arc::new(AtomicBool::new(false)),
            )
        });
        delivery.tables.push(MailboxTable {
            layer: 1,
            geometry,
            ring: ring.as_ptr() as u64,
            stream: 0,
            event: 0,
            staging_flag: std::array::from_fn(|_| ember_cuda::Pinned::new_mapped(4).unwrap()),
            staging: std::array::from_fn(|_| {
                ember_cuda::Pinned::new(geometry.staging_bytes).unwrap()
            }),
            sender: Some(tx),
            worker: Some(worker),
            cancel_generation: Arc::clone(&cancel_generation),
            error: errors,
            stats,
            ring_consumed: consumed,
            prefetch: Arc::clone(&slot),
        });
        let run = |delivery: &mut MailboxDelivery, token: u32| {
            let pending = delivery
                .prefetch_prefill_rows_deferred(1, 1, &[token], 0, 1)
                .unwrap()
                .unwrap();
            slot.wait(pending.generation).unwrap().failure
        };
        assert_eq!(run(&mut delivery, 5), None);
        // The state abort_action leaves after a normal transfer drain: the
        // generation has moved and the ticket ledger is clear. No ordinary
        // consuming arm runs between that drain and this new request.
        cancel_generation.fetch_add(1, Ordering::AcqRel);
        let failure = run(&mut delivery, 6);
        drop(delivery);
        assert_eq!(
            failure, None,
            "a new request inherited the previous wave's cancellation"
        );
    }

    /// A deferred host prefetch fills the slot's buffer, publishes its timing
    /// and touches no device-visible word: the staging flag stays clear and
    /// the ring-consumed publication stays zero. That is what makes it safe
    /// across the decode launches a chunk-stepped join interleaves.
    #[test]
    fn a_host_prefetch_job_fills_its_slot_without_touching_the_device() {
        let heads = 24;
        let tokens = 8;
        let rows = tokens * heads;
        let geometry = small_geometry(heads, rows);
        let source_rows = 800;
        let weights = plane(source_rows, 8);
        let scales = plane(source_rows, 2);
        let source = ember_core::engram::RowSource::ram(
            1,
            source_rows as u64,
            8,
            2,
            weights.clone(),
            scales.clone(),
        )
        .expect("source");
        let ids: Vec<i64> = (0..rows).map(|index| 1 + index as i64).collect();
        let reference_weights = reference_rows(&weights, 8, &ids);
        let reference_scales = reference_rows(&scales, 2, &ids);
        let mut ring = vec![0i64; rows + 1];
        let (mut flags, mut staging) = frames(&geometry);
        let (setup, consumed, error, _stats) =
            setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
        let slot_generation = 11;
        let buffer_ptr = setup.prefetch.as_ptr();
        let slot = Arc::new(PrefetchSlot::new(buffer_ptr as usize));
        assert!(slot.arm(slot_generation), "an idle slot arms");
        assert!(
            !slot.arm(slot_generation + 1),
            "a slot with a gather in flight must refuse a second arm"
        );
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(1);
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let worker = {
            let cancel_generation = Arc::clone(&cancel_generation);
            thread::spawn(move || {
                worker_loop(
                    source,
                    setup,
                    receiver,
                    cancel_generation,
                    Arc::new(AtomicBool::new(false)),
                )
            })
        };
        sender
            .send(Job {
                sequence: 0,
                rows,
                generation: 0,
                frame: 0,

                cancel_generation: 0,
                ids: Some(ids),
                prefetch: Some(PrefetchJob {
                    slot: Arc::clone(&slot),
                    generation: slot_generation,
                }),
            })
            .expect("host prefetch job");
        let done = slot.wait(slot_generation).expect("the gather completes");
        assert!(done.failure.is_none(), "{:?}", done.failure);
        assert_eq!(done.rows, rows);
        assert!(
            done.gather_end_ns >= done.gather_start_ns,
            "the completion carries its host interval"
        );
        // SAFETY: the worker owns `setup.prefetch` until the join below and has
        // finished writing it (`wait` returned this generation's completion).
        let buffer = unsafe { std::slice::from_raw_parts(buffer_ptr, geometry.staging_bytes) };
        assert_eq!(
            &buffer[..geometry.weight_bytes(rows)],
            reference_weights.as_slice()
        );
        assert_eq!(
            &buffer[geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
            reference_scales.as_slice()
        );
        assert_eq!(flags[0].load(Ordering::Acquire), 0, "no staging flag");
        assert_eq!(consumed.load(Ordering::Acquire), 0, "no ring publication");
        assert!(error.lock().unwrap()[0].is_none());
        drop(sender);
        worker.join().expect("worker");
    }

    /// An abandoned arm's late completion is discarded: the next lane's arm
    /// must not read the previous lane's rows, and a waiter for the abandoned
    /// stamp must fail instead of hanging.
    #[test]
    fn an_abandoned_prefetch_discards_its_completion() {
        let slot = PrefetchSlot::new(0);
        assert!(slot.arm(5));
        slot.abandon(5);
        slot.publish(PrearmDone {
            generation: 5,
            rows: 1,
            failure: None,
            gather_ns: 1,
            gather_start_ns: 1,
            gather_end_ns: 2,
        });
        assert!(
            slot.wait(5).is_err(),
            "an abandoned generation must not be delivered"
        );
        assert!(slot.arm(6), "the slot is free after an abandonment");
        assert!(slot.is_armed());
    }

    /// Every successful deferred window owns two vectors and one slot ref per
    /// table. The old success path forgot the whole pending and leaked both
    /// windows' vectors; this runs the real completion 1,000 times and counts
    /// the live slot allocations back to their baseline each time.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn a_thousand_completed_prefetch_windows_release_their_pending_allocations() {
        fn table(layer: u32) -> (MailboxTable, Arc<PrefetchSlot>, Vec<u8>) {
            let geometry = small_geometry(1, 1);
            let mut buffer = vec![0u8; geometry.staging_bytes];
            let slot = Arc::new(PrefetchSlot::new(buffer.as_mut_ptr() as usize));
            let table = MailboxTable {
                layer,
                geometry,
                ring: 0,
                stream: 0,
                event: 0,
                staging_flag: std::array::from_fn(|_| {
                    ember_cuda::Pinned::new_mapped(4).expect("staging flag")
                }),
                staging: std::array::from_fn(|_| {
                    ember_cuda::Pinned::new(geometry.staging_bytes).expect("staging plane")
                }),
                sender: None,
                worker: None,
                cancel_generation: Arc::new(AtomicU64::new(0)),
                error: Arc::new(Mutex::new(std::array::from_fn(|_| None))),
                stats: Arc::new(std::array::from_fn(|_| Stats::default())),
                ring_consumed: Arc::new(AtomicU64::new(0)),
                prefetch: Arc::clone(&slot),
            };
            (table, slot, buffer)
        }

        let mut delivery = MailboxDelivery::empty_for_test();
        let mut buffers = Vec::new();
        let mut slots = Vec::new();
        for layer in 1..=2 {
            let (table, slot, buffer) = table(layer);
            buffers.push(buffer);
            slots.push(slot);
            delivery.tables.push(table);
        }
        let baseline: Vec<usize> = slots.iter().map(Arc::strong_count).collect();
        for window in 0..1_000u64 {
            let generation = window + 1;
            for slot in &slots {
                assert!(slot.arm(generation), "window {window} arm");
            }
            let pending = PendingPrefetch {
                generation,
                tokens: 1,
                live_tokens: 1,
                rows: vec![1; slots.len()],
                tables: slots
                    .iter()
                    .enumerate()
                    .map(|(index, slot)| (index as u32 + 1, Arc::clone(slot)))
                    .collect(),
            };
            for slot in &slots {
                slot.publish(PrearmDone {
                    generation,
                    rows: 1,
                    failure: None,
                    gather_ns: 1,
                    gather_start_ns: 1,
                    gather_end_ns: 2,
                });
            }
            let mut enqueued = 0;
            delivery
                .complete_prefetch_with(
                    "prefill",
                    1,
                    pending,
                    |_table, _generation, _frame, _consumer, rows| {
                        assert_eq!(rows, 1);
                        enqueued += 1;
                        Ok(())
                    },
                )
                .expect("completion");
            assert_eq!(enqueued, slots.len());
            // The caller's `finish` consumes the ticket; the test does not
            // launch a graph, so clear the arm it leaves here.
            delivery.state.borrow_mut().tickets.clear();
            for (index, slot) in slots.iter().enumerate() {
                assert_eq!(
                    Arc::strong_count(slot),
                    baseline[index],
                    "window {window} retained layer {index}'s pending slot ref"
                );
            }
        }
        drop(buffers);
    }

    /// A lookahead job carries its own row ids. It must not wait for the
    /// graph's mailbox publication, and it must still publish the generation
    /// word the next mailbox launch's `begin` clears the ring after.
    #[test]
    fn a_host_lookahead_job_never_waits_for_the_mailbox() {
        let heads = 24;
        let tokens = 4;
        let rows = tokens * heads;
        let geometry = small_geometry(heads, rows);
        let source_rows = 800;
        let weights = plane(source_rows, 8);
        let scales = plane(source_rows, 2);
        let source = ember_core::engram::RowSource::ram(
            1,
            source_rows as u64,
            8,
            2,
            weights.clone(),
            scales.clone(),
        )
        .expect("source");
        let ids: Vec<i64> = (0..rows).map(|index| 1 + index as i64).collect();
        let reference_weights = reference_rows(&weights, 8, &ids);
        let reference_scales = reference_rows(&scales, 2, &ids);

        // Deliberately leave the ring sequence at zero: a host job does not
        // read it, so the worker must release the staging flag anyway.
        let mut ring = vec![0i64; rows + 1];
        let (mut flags, mut staging) = frames(&geometry);
        let (setup, consumed, error, _stats) =
            setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(1);
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let worker = {
            let cancel_generation = Arc::clone(&cancel_generation);
            thread::spawn(move || {
                worker_loop(
                    source,
                    setup,
                    receiver,
                    cancel_generation,
                    Arc::new(AtomicBool::new(false)),
                )
            })
        };
        sender
            .send(Job {
                sequence: 7,
                rows,
                generation: 1,
                frame: 0,

                cancel_generation: 0,
                ids: Some(ids),
                prefetch: None,
            })
            .expect("host job");
        wait_for_flag(&flags[0], 1);
        assert_eq!(consumed.load(Ordering::Acquire), 1);
        assert!(error.lock().unwrap()[0].is_none());
        assert_eq!(
            &staging[0][..geometry.weight_bytes(rows)],
            reference_weights.as_slice()
        );
        assert_eq!(
            &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
            reference_scales.as_slice()
        );
        drop(sender);
        worker.join().expect("worker");
    }

    /// A padded cover launch (`decode16` for five live rows) hashes all 16
    /// positions, but this launch consumes only the five-position live prefix.
    /// The worker gathers `5 x heads` rows and never writes the dead tail:
    /// positions 5..16 keep whatever the frame held (the harness's 0xAA shows
    /// the bytes are untouched), and their `-1` hashes / `clear_tail` rule make
    /// the lookup mask them. In production that tail may hold a wider earlier
    /// launch's stale rows.
    #[test]
    fn a_padded_cover_job_uploads_only_the_live_prefix_and_leaves_the_dead_tail() {
        let heads = 24;
        let width = 16;
        let live = 5;
        let capacity_rows = width * heads;
        let rows = live * heads;
        let geometry = small_geometry(heads, capacity_rows);
        assert_eq!(
            geometry
                .rows_for_tokens(width)
                .expect("the launched width fits"),
            capacity_rows,
            "the capacity check is the graph's hash extent"
        );
        assert_eq!(
            geometry.rows_for_tokens(live).expect("live rows fit"),
            rows,
            "the upload is the live prefix x heads"
        );
        assert_eq!(geometry.weight_bytes(rows), 960);
        assert_eq!(geometry.scale_bytes(rows), 240);

        let source_rows = 400;
        let weights = plane(source_rows, 8);
        let scales = plane(source_rows, 2);
        let source = ember_core::engram::RowSource::ram(
            1,
            source_rows as u64,
            8,
            2,
            weights.clone(),
            scales.clone(),
        )
        .expect("source");
        let ids: Vec<i64> = (0..capacity_rows)
            .map(|index| if index < rows { 1 + index as i64 } else { -1 })
            .collect();
        let reference_weights = reference_rows(&weights, 8, &ids[..rows]);
        let reference_scales = reference_rows(&scales, 2, &ids[..rows]);

        let mut ring = vec![0i64; capacity_rows + 1];
        ring[..capacity_rows].copy_from_slice(&ids);
        let (mut flags, mut staging) = frames(&geometry);
        let (setup, _consumed, error, _stats) = setup_frames(
            1,
            geometry,
            &mut ring,
            capacity_rows,
            &mut flags,
            &mut staging,
        );
        let ring_flag = setup.ring_flag as *mut i64;
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(1);
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let worker = {
            let cancel_generation = Arc::clone(&cancel_generation);
            thread::spawn(move || {
                worker_loop(
                    source,
                    setup,
                    receiver,
                    cancel_generation,
                    Arc::new(AtomicBool::new(false)),
                )
            })
        };
        sender
            .send(Job {
                sequence: 7,
                rows,
                generation: 1,
                frame: 0,

                cancel_generation: 0,
                ids: None,
                prefetch: None,
            })
            .expect("job");
        // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
        // above, and the worker only reads that word atomically.
        unsafe { AtomicI64::from_ptr(ring_flag) }.store(7, Ordering::Release);
        wait_for_flag(&flags[0], 1);
        assert!(error.lock().unwrap()[0].is_none());
        assert_eq!(
            &staging[0][..geometry.weight_bytes(rows)],
            reference_weights.as_slice()
        );
        assert_eq!(
            &staging[0][geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
            reference_scales.as_slice()
        );
        // The dead tail is not this launch's upload: the harness pattern shows
        // the bytes are untouched. In production it may hold a wider earlier
        // launch's stale rows, which the package's -1/clear_tail rule masks.
        assert!(staging[0][rows * 8..capacity_rows * 8]
            .iter()
            .all(|byte| *byte == 0xAA));
        assert!(staging[0]
            [geometry.scale_offset + rows * 2..geometry.scale_offset + capacity_rows * 2]
            .iter()
            .all(|byte| *byte == 0xAA));
        drop(sender);
        worker.join().expect("worker");
    }

    /// Two frames are what compose with the dense successor: a second job may
    /// be armed and delivered before the first `finish`. Each job fills its
    /// own frame and publishes its own staging flag; the ring word is consumed
    /// in launch order.
    #[test]
    fn two_frames_deliver_a_successor_before_the_first_finish() {
        let heads = 4;
        let tokens = 2;
        let rows = tokens * heads;
        let geometry = small_geometry(heads, tokens * heads);
        let source_rows = 64;
        let weights = plane(source_rows, 8);
        let scales = plane(source_rows, 2);
        let source = ember_core::engram::RowSource::ram(
            1,
            source_rows as u64,
            8,
            2,
            weights.clone(),
            scales.clone(),
        )
        .expect("source");
        // The first launch's ids then the second launch's ids share one ring.
        let ids: Vec<i64> = (0..rows as i64).map(|index| 1 + index).collect();
        let ids2: Vec<i64> = (0..rows as i64)
            .map(|index| 1 + index + rows as i64)
            .collect();
        let mut ring = vec![0i64; rows * 2 + 1];
        ring[..rows].copy_from_slice(&ids);
        ring[rows..rows * 2].copy_from_slice(&ids2);
        let (mut flags, mut staging) = frames(&geometry);
        let (setup, consumed, error, _stats) =
            setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
        let ring_flag = setup.ring_flag as *mut i64;
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(2);
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let worker = {
            let cancel_generation = Arc::clone(&cancel_generation);
            thread::spawn(move || {
                worker_loop(
                    source,
                    setup,
                    receiver,
                    cancel_generation,
                    Arc::new(AtomicBool::new(false)),
                )
            })
        };
        sender
            .send(Job {
                sequence: 3,
                rows,
                generation: 1,
                frame: 0,

                cancel_generation: 0,
                ids: None,
                prefetch: None,
            })
            .expect("first job");
        // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
        // above; the worker reads that word atomically.
        unsafe { AtomicI64::from_ptr(ring_flag) }.store(3, Ordering::Release);
        wait_for_flag(&flags[0], 1);
        assert_eq!(consumed.load(Ordering::Acquire), 1);
        // The caller may now clear the ring word, write the successor's ids at
        // the ring start (one launch's ids always start at 0) and publish.
        // SAFETY: `ring_flag` is `&ring[rows]` of the live `Vec<i64>`; the
        // first worker has consumed its sequence (the wait above), so the
        // successor cannot observe a stale publication.
        unsafe { AtomicI64::from_ptr(ring_flag).store(0, Ordering::Release) };
        ring[..rows].copy_from_slice(&ids2);
        sender
            .send(Job {
                sequence: 4,
                rows,
                generation: 2,
                frame: 1,

                cancel_generation: 0,
                ids: None,
                prefetch: None,
            })
            .expect("successor job");
        // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
        // above; the worker reads that word atomically.
        unsafe { AtomicI64::from_ptr(ring_flag) }.store(4, Ordering::Release);
        wait_for_flag(&flags[1], 2);
        assert_eq!(consumed.load(Ordering::Acquire), 2);
        assert!(error.lock().unwrap().iter().all(Option::is_none));
        let want = reference_rows(&weights, 8, &ids);
        let want2 = reference_rows(&weights, 8, &ids2);
        assert_eq!(&staging[0][..geometry.weight_bytes(rows)], want.as_slice());
        assert_eq!(&staging[1][..geometry.weight_bytes(rows)], want2.as_slice());
        drop(sender);
        worker.join().expect("worker");
    }

    fn reference_rows(plane: &[u8], row_bytes: usize, ids: &[i64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * row_bytes);
        for &id in ids {
            let row = if id < 0 { 0 } else { id as usize };
            out.extend_from_slice(&plane[row * row_bytes..(row + 1) * row_bytes]);
            if id < 0 {
                let start = out.len() - row_bytes;
                out[start..].fill(0);
            }
        }
        out
    }

    fn wait_for_flag(flag: &std::sync::atomic::AtomicU32, generation: u32) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while flag.load(Ordering::Acquire) != generation {
            assert!(
                Instant::now() < deadline,
                "staging flag was never published"
            );
            std::thread::yield_now();
        }
    }

    /// A gather error (a bad id is the I/O-error shape) releases the stream
    /// with a typed failure and leaves no stale bytes.
    #[test]
    fn a_failed_gather_zeroes_the_plane_and_publishes_a_failure() {
        let heads = 4;
        let rows = 4 * heads;
        let geometry = small_geometry(heads, rows);
        let weights = plane(8, 8);
        let scales = plane(8, 2);
        let source =
            ember_core::engram::RowSource::ram(1, 8, 8, 2, weights, scales).expect("source");
        // 100 is outside the 8-row source: `stage_ids` must fail.
        let ids = vec![100i64; rows];
        let mut ring = vec![0i64; rows + 1];
        ring[..rows].copy_from_slice(&ids);
        let (mut flags, mut staging) = frames(&geometry);
        let (setup, consumed, error, _stats) =
            setup_frames(1, geometry, &mut ring, rows, &mut flags, &mut staging);
        let ring_flag = setup.ring_flag as *mut i64;
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(1);
        let cancel_generation = Arc::new(AtomicU64::new(0));
        let worker = {
            let cancel_generation = Arc::clone(&cancel_generation);
            thread::spawn(move || {
                worker_loop(
                    source,
                    setup,
                    receiver,
                    cancel_generation,
                    Arc::new(AtomicBool::new(false)),
                )
            })
        };
        sender
            .send(Job {
                sequence: 9,
                rows,
                generation: 3,
                frame: 0,

                cancel_generation: 0,
                ids: None,
                prefetch: None,
            })
            .expect("job");
        // SAFETY: `setup.ring_flag` is `&ring[rows]` of the live `Vec<i64>`
        // above; the worker reads that word atomically.
        unsafe { AtomicI64::from_ptr(ring_flag) }.store(9, Ordering::Release);
        wait_for_flag(&flags[0], 3);
        assert_eq!(consumed.load(Ordering::Acquire), 3);
        let recorded = error.lock().unwrap()[0]
            .clone()
            .expect("typed failure recorded");
        assert!(matches!(recorded, Failure::Gather(_)));
        assert!(staging[0].iter().all(|byte| *byte == 0));
        drop(sender);
        worker.join().expect("worker");
    }

    /// A panicking worker must still publish its generation and record a
    /// failure; otherwise the graph waits on an event nobody will record.
    #[test]
    fn a_panicking_worker_releases_the_device_with_a_typed_failure() {
        let geometry = small_geometry(4, 8);
        let mut staging = vec![0xAAu8; geometry.staging_bytes];
        let mut flag = std::sync::atomic::AtomicU32::new(0);
        let ring_consumed = Arc::new(AtomicU64::new(0));
        let error = Arc::new(Mutex::new(std::array::from_fn(|_| None)));
        let setup = WorkerSetup {
            layer: 1,
            geometry,
            ring: 0x1000,
            ring_flag: 0x1008,
            staging_flag: [(&mut flag as *mut std::sync::atomic::AtomicU32) as usize, 0],
            staging: [staging.as_mut_ptr() as usize, 0],
            ring_consumed: Arc::clone(&ring_consumed),
            error: Arc::clone(&error),
            stats: Arc::new(std::array::from_fn(|_| Stats::default())),
            prefetch: vec![0u8; geometry.staging_bytes],
        };
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            panic!("synthetic worker panic");
        }));
        if let Err(payload) = outcome {
            zero_staging(&setup.geometry, &setup.staging, 0, geometry.row_capacity);
            record_failure(
                &error,
                0,
                Failure::Panicked(panic_message(payload.as_ref())),
            );
            signal(setup.staging_flag[0], 4);
        }
        assert_eq!(flag.load(Ordering::Acquire), 4);
        assert!(staging.iter().all(|byte| *byte == 0));
        let recorded = error.lock().unwrap()[0].clone().expect("failure");
        assert!(recorded.to_string().contains("panicked"));
    }

    /// Failures are per frame: an aborted launch's error cannot fail the
    /// successor armed in the other frame.
    #[test]
    fn a_failed_frame_does_not_fail_its_successors_frame() {
        let error: Mutex<[Option<Failure>; STAGING_FRAMES]> =
            Mutex::new(std::array::from_fn(|_| None));
        record_failure(&error, 0, Failure::Cancelled);
        assert_eq!(take_failure(&error, 1), None);
        assert_eq!(take_failure(&error, 0), Some(Failure::Cancelled));
        assert_eq!(take_failure(&error, 0), None);
    }

    /// Four ranks, each with its own signed `host-0`/`host-1` rings: every
    /// rank resolves its own ring, and no rank's flag releases another rank's
    /// launch. The DSV41 package is not mounted in this cell, so each rank
    /// view is built from the signed-directory shape with the 1 TiB host
    /// stride records; `MailboxGeometry::resolve` receives only
    /// this rank's `Directory`/`LoadPlan`, the same inputs `Session` gets from
    /// `plan_rank`/`directory_for_rank`.
    #[test]
    fn four_ranks_deliver_independently_and_never_release_a_peers_launch() {
        let heads = 4;
        let tokens = 2;
        let rows = tokens * heads;
        let geometry = small_geometry(heads, rows);
        let mut resolutions = Vec::new();
        for rank in 0..4u64 {
            let (dir, plan) = rank_plan(rank);
            let layer_1 = MailboxGeometry::resolve(&dir, &plan, &table(1)).expect("layer 1");
            let layer_14 = MailboxGeometry::resolve(&dir, &plan, &table(14)).expect("layer 14");
            let host_base = 0xc000_0000_0000 + rank * 0x100_0000_0000;
            let ring_bytes = ((DSV41_ROWS + 1) * 8) as u64;
            let host_bytes = ring_bytes.div_ceil(4096) * 4096;
            let (device, offset) =
                ember_core::RequestFrame::address(&dir, "engram_1_requests").expect("ring buffer");
            assert_eq!(device, "host-0", "rank {rank} layer 1 ring allocation");
            let allocation = plan
                .allocations
                .iter()
                .find(|allocation| allocation.name == device)
                .expect("host-0 allocation");
            assert_eq!(
                allocation.va + offset,
                host_base,
                "rank {rank} resolves host-0 in its own plan"
            );
            assert_eq!(allocation.memory, Memory::MappedHost);
            assert_eq!(layer_1.ring_va, host_base, "rank {rank} host-0");
            assert_eq!(
                layer_14.ring_va,
                host_base + host_bytes,
                "rank {rank} host-1"
            );
            resolutions.push((layer_1.ring_va, layer_14.ring_va));
        }
        let mut distinct = std::collections::BTreeSet::new();
        for (rank, (ring_1, ring_14)) in resolutions.iter().enumerate() {
            assert_ne!(ring_1, ring_14, "rank {rank} tables must not share a ring");
            assert!(distinct.insert(*ring_1));
            assert!(distinct.insert(*ring_14));
        }
        assert_eq!(distinct.len(), 8, "four ranks x two tables are rank-local");

        // Four independent workers, one per rank, with distinct inputs. Only
        // rank 0's ring is published first.
        struct Rank {
            sender: std::sync::mpsc::SyncSender<Job>,
            worker: JoinHandle<()>,
            flags: Box<[std::sync::atomic::AtomicU32; STAGING_FRAMES]>,
            staging: Box<[Vec<u8>; STAGING_FRAMES]>,
            ring: Vec<i64>,
            ids: Vec<i64>,
            ring_flag: usize,
            weights: Vec<u8>,
            scales: Vec<u8>,
            error: Arc<Mutex<[Option<Failure>; STAGING_FRAMES]>>,
        }
        let mut ranks = Vec::new();
        for rank in 0..4usize {
            let source_rows = 128;
            let weights = plane(source_rows, 8);
            let scales = plane(source_rows, 2);
            let source = ember_core::engram::RowSource::ram(
                rank as u32,
                source_rows as u64,
                8,
                2,
                weights.clone(),
                scales.clone(),
            )
            .expect("source");
            let ids: Vec<i64> = (0..rows)
                .map(|index| 1 + rank as i64 * 16 + index as i64)
                .collect();
            let mut ring = vec![0i64; rows + 1];
            ring[..rows].copy_from_slice(&ids);
            let mut flags: Box<[std::sync::atomic::AtomicU32; STAGING_FRAMES]> =
                Box::new(std::array::from_fn(|_| {
                    std::sync::atomic::AtomicU32::new(0)
                }));
            let mut staging: Box<[Vec<u8>; STAGING_FRAMES]> =
                Box::new(std::array::from_fn(|_| vec![0u8; geometry.staging_bytes]));
            let (setup, _consumed, error, _stats) = setup_frames(
                rank as u32,
                geometry,
                &mut ring,
                rows,
                &mut flags,
                &mut staging,
            );
            let ring_flag = setup.ring_flag;
            let (sender, receiver) = std::sync::mpsc::sync_channel::<Job>(2);
            let cancel_generation = Arc::new(AtomicU64::new(0));
            let worker = {
                let cancel_generation = Arc::clone(&cancel_generation);
                thread::spawn(move || {
                    worker_loop(
                        source,
                        setup,
                        receiver,
                        cancel_generation,
                        Arc::new(AtomicBool::new(false)),
                    )
                })
            };
            ranks.push(Rank {
                sender,
                worker,
                flags,
                staging,
                ring,
                ids,
                ring_flag,
                weights,
                scales,
                error,
            });
        }
        // Arm every rank's launch.
        for (rank, slot) in ranks.iter().enumerate() {
            slot.sender
                .send(Job {
                    sequence: 40 + rank as i64,
                    rows,
                    generation: 1,
                    frame: 0,

                    cancel_generation: 0,
                    ids: None,
                    prefetch: None,
                })
                .expect("job");
        }
        // Publish only rank 0. Its flag must release; the other three must
        // stay unsignalled, so no rank's event can release a peer's launch.
        // SAFETY: rank 0's `setup.ring_flag` is `&ring[rows]` of that rank's
        // live `Vec<i64>`; only its worker reads the word.
        unsafe { AtomicI64::from_ptr(ranks[0].ring_flag as *mut i64) }.store(40, Ordering::Release);
        wait_for_flag(&ranks[0].flags[0], 1);
        for (rank, slot) in ranks.iter().enumerate().skip(1) {
            assert_eq!(
                slot.flags[0].load(Ordering::Acquire),
                0,
                "rank {rank}'s staging flag was released by rank 0's mailbox"
            );
        }
        // Publish the rest; every rank delivers its own rows.
        for (rank, slot) in ranks.iter().enumerate().skip(1) {
            // SAFETY: `slot.setup.ring_flag` is `&ring[rows]` of that rank's
            // live `Vec<i64>`; only its worker reads the word.
            unsafe { AtomicI64::from_ptr(slot.ring_flag as *mut i64) }
                .store(40 + rank as i64, Ordering::Release);
        }
        for slot in &ranks {
            wait_for_flag(&slot.flags[0], 1);
        }
        for slot in &ranks {
            let want_weights = reference_rows(&slot.weights, 8, &slot.ids);
            let want_scales = reference_rows(&slot.scales, 2, &slot.ids);
            assert_eq!(
                &slot.staging[0][..geometry.weight_bytes(rows)],
                want_weights
            );
            assert_eq!(
                &slot.staging[0]
                    [geometry.scale_offset..geometry.scale_offset + geometry.scale_bytes(rows)],
                want_scales
            );
            assert!(slot.error.lock().unwrap().iter().all(Option::is_none));
        }
        for slot in ranks {
            let Rank {
                sender,
                worker,
                ring,
                ..
            } = slot;
            drop(sender);
            worker.join().expect("worker");
            drop(ring);
        }
    }

    fn lookahead_catalog() -> EngramCatalog {
        let mut table = table(1);
        table.hash.multipliers = vec![1, 3, 7, 11];
        table.hash.primes = vec![101; DSV41_HEADS];
        table.hash.offsets = vec![0; DSV41_HEADS];
        table.selected.rows = 1000;
        table.rows = 1000;
        EngramCatalog {
            token_map: (0..64).collect(),
            pad_token_id: 2,
            compressed_vocabulary: 64,
            tables: vec![table],
        }
    }

    #[test]
    fn the_prefill_lookahead_hashes_the_same_window_as_the_reference() {
        let catalog = lookahead_catalog();
        let table = &catalog.tables[0];
        let prompt = [4, 5, 6, 7, 8, 9, 10];
        let (start, end) = (5, 7);
        let context = start - ENGRAM_LOOKBACK;
        let whole: Vec<i64> = prompt[context..end].iter().map(|&t| i64::from(t)).collect();
        let expected = table
            .hasher(&catalog)
            .expect("host hasher")
            .row_ids(&whole)
            .expect("rows");
        let from = (start - context) * table.heads();
        let to = (end - context) * table.heads();
        let got = host_prefill_rows(&catalog, table, &prompt, start, end).expect("lookahead");
        let want: Vec<i64> = expected[from..to].iter().map(|&row| row as i64).collect();
        assert_eq!(got, want);
        assert_eq!(got.len(), (end - start) * table.heads());
    }

    /// Window 0 is the first whole prefill window: the admission prefetch
    /// hashes it from token 0 with no look-back context, and it must name the
    /// same rows the device `_hash` node produces for that packed window. This
    /// is the 8,192-token piped width at the DSV41 head count, the shape the
    /// tier's receipt measures.
    #[test]
    fn the_admission_prefetch_hashes_window_zero_like_the_reference() {
        let catalog = lookahead_catalog();
        let table = &catalog.tables[0];
        let prompt: Vec<u32> = (0..8192).map(|index| (index % 64) as u32).collect();
        let whole: Vec<i64> = prompt.iter().map(|&token| i64::from(token)).collect();
        let expected = table
            .hasher(&catalog)
            .expect("host hasher")
            .row_ids(&whole)
            .expect("rows");
        let got = host_prefill_rows(&catalog, table, &prompt, 0, prompt.len()).expect("window 0");
        let want: Vec<i64> = expected.iter().map(|&row| row as i64).collect();
        assert_eq!(got.len(), 8192 * table.heads());
        assert_eq!(got, want);
    }

    #[test]
    fn a_dead_lookahead_position_is_zero_filled() {
        let catalog = lookahead_catalog();
        let table = &catalog.tables[0];
        let prompt = [4, 200, 6, 7];
        let got = host_prefill_rows(&catalog, table, &prompt, 1, 4).expect("lookahead");
        let heads = table.heads();
        assert_eq!(&got[..heads], vec![-1; heads]);
        assert_ne!(&got[heads..2 * heads], vec![-1; heads]);
    }

    #[test]
    fn only_full_opens_the_row_sources() {
        assert!(boots_row_sources(EngramMode::Full));
        assert!(!boots_row_sources(EngramMode::Skip));
    }

    #[test]
    fn full_is_the_default_and_skip_is_the_labelled_nonconformant_arm() {
        assert_eq!(EngramMode::default(), EngramMode::Full);
        assert!(EngramMode::Full.full());
        assert!(!EngramMode::Full.skip());
        assert!(EngramMode::Full.conformant());
        assert_eq!(EngramMode::Full.as_str(), "full");
        assert!(EngramMode::Full.receipt().contains("official model"));
        assert!(EngramMode::Skip.skip());
        assert!(!EngramMode::Skip.full());
        assert!(!EngramMode::Skip.conformant());
        assert_eq!(EngramMode::Skip.as_str(), "skip");
        assert!(EngramMode::Skip.receipt().contains("NON-CONFORMANT"));
    }

    /// The lookahead is on by default. Only the negative
    /// `EMBER_NO_PREFILL_ENGRAM_PREFETCH` opt-out withholds it, and that
    /// opt-out selects the captured mailbox for every rung.
    #[test]
    fn the_prefill_lookahead_is_on_by_default_and_its_opt_out_wins() {
        assert!(
            prefill_lookahead_switch(false),
            "an unset opt-out must arm the lookahead"
        );
        assert!(
            !prefill_lookahead_switch(true),
            "the opt-out must withhold the lookahead"
        );
    }

    /// The arm a rung's tail takes: a whole ladder stages the successor's
    /// frame and queues its HtoD early; a chunk-stepped continuous join
    /// interleaves decode steps between rungs, so it only gathers the rows
    /// into the host buffer and copies them at the rung's own launch. The
    /// opt-out withholds both.
    #[test]
    fn the_arm_form_follows_the_ladder_shape_and_the_opt_out() {
        assert_eq!(
            prefill_lookahead_arm(prefill_lookahead_switch(false), true),
            PrefillLookahead::Staged
        );
        assert_eq!(
            prefill_lookahead_arm(prefill_lookahead_switch(false), false),
            PrefillLookahead::Deferred
        );
        assert_eq!(
            prefill_lookahead_arm(prefill_lookahead_switch(true), true),
            PrefillLookahead::Off
        );
        assert_eq!(
            prefill_lookahead_arm(prefill_lookahead_switch(true), false),
            PrefillLookahead::Off
        );
    }

    /// The off switch must restore the pre-lookahead host footprint too: a
    /// withheld lookahead allocates no per-table host buffer.
    #[test]
    fn the_opt_out_allocates_no_lookahead_buffer() {
        assert_eq!(prefetch_buffer_bytes(false, 51_904_512), 0);
        assert_eq!(prefetch_buffer_bytes(true, 51_904_512), 51_904_512);
    }

    /// The stop's join must set the disposition every worker reads before it
    /// drops its table's `RowSource`.
    ///
    /// Without the store the workers take the normal close and unmap their
    /// 183.11 GiB of weight planes inside `join_at_stop`, which is the
    /// receipt's 4.8-9.8 s between the rank STOP lines and `Exit.`
    /// follow-up). The mapping needs a device-free witness, so the store is
    /// asserted here and the unmapped/leaked plane in
    /// `a_stop_join_leaks_the_row_source_mapping`.
    #[test]
    fn the_stop_join_sets_the_row_source_disposition() {
        let mut delivery = MailboxDelivery::empty_for_test();
        assert!(!delivery.leak_row_sources.load(Ordering::Acquire));
        delivery.join_at_stop();
        assert!(
            delivery.leak_row_sources.load(Ordering::Acquire),
            "a stop's join must tell every mailbox worker to leak its row source: \
             the process is about to _exit(0), and the unmap of the Engram weight plane \
             is seconds of the stop's own path"
        );
    }

    /// A stop's join must leave the row source's weight-plane mapping in the
    /// process; a normal close must unmap it.
    ///
    /// `worker_loop` owns its table's `RowSource`, whose `weights` backing is a
    /// real `mmap` of the engine plane: dropping the source runs
    /// `MappedPlane::drop` -> `munmap`. A joined stop worker
    /// therefore used to pay that unmap before `[ STOP ] Exit.`; the receipt
    /// that named the cost saw the mailbox workers in `__vm_munmap` at the
    /// join, and the four rank threads waited 4.8 s (`--mtp`) and 9.8 s
    /// (dense) for it. `/proc/self/maps` is the witness: the mapping is a real
    /// mapping of the temp file, so its line exists exactly while it is live.
    #[test]
    fn a_stop_join_leaks_the_row_source_mapping() {
        let (stopped, stopped_path) = mapped_source("stop");
        assert!(
            mapped_file_present(&stopped_path),
            "a mapped RowSource must map its plane file"
        );
        run_worker_once(stopped, true);
        assert!(
            mapped_file_present(&stopped_path),
            "a stop's join must forget the row source instead of unmapping its plane: \
             the mapping is process state and _exit(0) reclaims it anyway"
        );

        // The control: the same source on a normal close is unmapped, so the
        // assertion above is about the disposition, not about /proc.
        let (closed, closed_path) = mapped_source("close");
        assert!(mapped_file_present(&closed_path));
        run_worker_once(closed, false);
        assert!(
            !mapped_file_present(&closed_path),
            "a normal close must drop the row source and unmap its plane"
        );

        let _ = std::fs::remove_file(&stopped_path);
        let _ = std::fs::remove_file(&closed_path);
    }

    /// Run one mailbox worker with no jobs and the given stop disposition.
    ///
    /// The channel's sender is dropped before the call, so `recv` ends the
    /// loop at once; no job means `setup`'s raw pointers are never read.
    fn run_worker_once(source: ember_core::engram::RowSource, leak_row_source: bool) {
        let geometry = small_geometry(1, 4);
        let mut ring = vec![0i64; 1];
        let (mut flags, mut staging) = frames(&geometry);
        let (setup, _consumed, _error, _stats) =
            setup_frames(1, geometry, &mut ring, 0, &mut flags, &mut staging);
        let (sender, receiver) = std::sync::mpsc::channel::<Job>();
        drop(sender);
        worker_loop(
            source,
            setup,
            receiver,
            Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicBool::new(leak_row_source)),
        );
    }

    /// A mapped `RowSource` over a small temp file, plus the path its mapping
    /// shows in `/proc/self/maps`.
    fn mapped_source(tag: &str) -> (ember_core::engram::RowSource, std::path::PathBuf) {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ember-engram-stop-signal-{tag}-{}-{stamp}.bin",
            std::process::id()
        ));
        let rows = 4u64;
        // 8 KiB holds both planes: weights at 0 (4 x 8 B), scales on the next
        // page at 4096 (4 x 2 B).
        std::fs::write(&path, vec![0u8; 8 * 1024]).expect("temp plane file");
        let file = std::fs::File::open(&path).expect("open temp plane file");
        let source = ember_core::engram::RowSource::mapped(
            1,
            rows,
            8,
            2,
            PlaneRef {
                offset: 0,
                bytes: rows * 8,
            },
            PlaneRef {
                offset: 4096,
                bytes: rows * 2,
            },
            file,
        )
        .expect("mapped source");
        (source, path)
    }

    /// Whether `/proc/self/maps` still lists a mapping of `path`.
    fn mapped_file_present(path: &std::path::Path) -> bool {
        let maps = std::fs::read_to_string("/proc/self/maps").expect("/proc/self/maps");
        maps.contains(path.to_str().expect("utf-8 temp path"))
    }
}
