//! Bounded serving-stream drains on the admission and prefill path (#998,
//! restore hang).
//!
//! `cuStreamSynchronize` has no deadline. A prefill rung parked in a
//! device-side peer wait (a TP collective, the Engram readiness barrier, a
//! transfer stream waiting on a flag nobody writes) used to hold the rank in
//! the driver with `/health` still green until an operator sent SIGINT. The
//! sites here wait through [`ember_cuda::Cuda::stream_sync_within`] instead:
//!
//! - completion inside [`SERVING_STREAM_BOUND`] behaves exactly as before;
//! - an expired bound is a rank fault. A wedged stream cannot be cancelled in
//!   process and every later launch queues behind it, so a retryable
//!   wave-scoped 503 that keeps serving (#1125) would only move the hang to
//!   the next request. The rank requests a fault stop instead
//!   ([`super::shutdown::request_fault`]): the world aborts, clients get the
//!   typed `503 server_shutdown`, `/health` turns 503, and the process exits
//!   130 within the stop bound so the supervisor restarts it;
//! - a stop requested while the wait is pending (a peer rank faulted first)
//!   abandons the wait at once.
//!
//! Either way the rank writes one `[  STALL ] Stream.` line: where every rank
//! last entered the world launch gate, this rank's next gate ordinal, and the
//! Engram delivery's tickets, readiness events and flag words. A
//! `[  STALL ] Record.` line with the launch's completion header follows when
//! the site names one. The dump runs after the stop deadline is armed, so a
//! read that blocks cannot outlive the stop bound.

use anyhow::Result;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex};
use std::time::{Duration, Instant};

/// The longest one serving-stream drain on the admission and prefill path may
/// take. A prefill rung is well under a second on every shipped package; the
/// world launch gate and the plan board use the same 30 s.
pub(crate) const SERVING_STREAM_BOUND: Duration = Duration::from_secs(30);

/// The longest one decode-path driver wait may take (#998, the second half of
/// the restore hang).
///
/// A decode round is milliseconds, a prefill chunk under a second on every
/// shipped package, and the first launch after boot adds only the graph
/// instantiation that precedes it (`ensure_built`). 30 s is the same bound as
/// the world launch gate, the plan board and the admission/prefill drains, and
/// no legitimate decode-path wait reaches it: the largest first rung measured
/// is a 128k chunk, seconds at worst.
pub(crate) const DECODE_STREAM_BOUND: Duration = Duration::from_secs(30);

/// The longest one *offline* launch wait may take (a replay or inference
/// ladder, a checkpoint readback). Not a serving wait, so it ends in a typed
/// error instead of a fault stop; 300 s leaves room for a cold 128k prefill on
/// one card without turning a slow run into a false stall.
pub(crate) const OFFLINE_STREAM_BOUND: Duration = Duration::from_secs(300);

impl super::Serving {
    /// Drain the serving stream within [`SERVING_STREAM_BOUND`]. The bounded
    /// form of `sync_serving_stream_at` (`dense.rs`) for the admission and
    /// prefill path.
    ///
    /// `site` names the wait in the stall line; `record` is the launch's
    /// completion `(frame, slot)` when the site has one. A stall returns the
    /// typed [`ember_cuda::StreamStall`] unchanged, so callers that keep a
    /// failed wait's Engram ticket (`finish_engram_after`) still do.
    pub(crate) fn sync_stream_bounded(
        &self,
        site: &'static str,
        record: Option<(usize, i64)>,
    ) -> Result<()> {
        let waited = self.s.cuda.stream_sync_within(
            self.stream,
            SERVING_STREAM_BOUND,
            super::shutdown::requested,
        );
        let Err(error) = waited else {
            return Ok(());
        };
        let Some(stall) = error.downcast_ref::<ember_cuda::StreamStall>().copied() else {
            return Err(error);
        };
        if !stall.stopped {
            super::shutdown::request_fault(&format!("rank {} {site} stream stall", self.rank));
        }
        self.report_stall(site, stall, record);
        Err(error)
    }

    fn report_stall(
        &self,
        site: &'static str,
        stall: ember_cuda::StreamStall,
        record: Option<(usize, i64)>,
    ) {
        let gates = match self.rank_world() {
            Some(world) => world
                .gate()
                .last_entered()
                .iter()
                .enumerate()
                .map(|(rank, entry)| match entry {
                    Some(identity) => format!("r{rank} {identity}"),
                    None => format!("r{rank} none"),
                })
                .collect::<Vec<_>>()
                .join(", "),
            None => "no world gate".to_string(),
        };
        let engram = self
            .engram_delivery
            .as_ref()
            .map_or_else(|| "off".to_string(), |delivery| delivery.stall_report());
        serve_err!(
            "[  STALL ] Stream.  rank {} {site}: {stall}; next gate entry {}; gates [{gates}]; \
             engram {engram}",
            self.rank,
            self.s.cuda.next_gate_ordinal()
        );
        let Some((frame, slot)) = record else {
            return;
        };
        // Post-stall diagnostic read: `self.stream` has just timed out and is
        // wedged (`CU_STREAM_NON_BLOCKING`), so enqueueing a stream-ordered
        // readback on `self.stream` would block behind the stalled kernel.
        // Use the legacy stream-0 synchronous read bounded by the armed stop
        // deadline instead.
        match crate::session::read_record_header_at(&self.s, frame, slot) {
            Ok(header) => serve_err!(
                "[  STALL ] Record.  rank {} frame {frame} slot {slot}: {header:?}",
                self.rank
            ),
            Err(error) => serve_err!(
                "[  STALL ] Record.  rank {} frame {frame} slot {slot}: unreadable: {error:#}",
                self.rank
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// The decode path: the driver's own sync, bounded by a watchdog
//
// Replacing `cuStreamSynchronize` with the event-query poll would put the
// poll's 50 µs -> 1 ms sleep quantum inside every decode round. The waits
// microscope (docs/1148) measured that quantum as the size of the whole
// C1/C32 host gap ("a 1 ms poll quantum inside a 6.2 ms round"), and the
// card's own completion wake is 14 µs. So the decode path keeps the driver's
// sync — under `CU_CTX_SCHED_AUTO` it spins while contexts <= CPUs — and
// bounds it with one process-wide watchdog: arming is one mutex push and
// disarming is one atomic store, while the round's wait is byte-for-byte the
// driver call the round had before.
//
// The watchdog cannot touch the rank thread's `Cuda` (its gate ordinals are
// `Cell`s), `Session` or `MailboxDelivery` (`RefCell`), so a wait arms a
// `Send + Sync` snapshot: the site, the lanes' widths, the completion frame
// and rows, this rank's next gate ordinal and the world gate. That is the
// round the dump names; the record itself is still being written by the
// launch that never retired, so the dump names the row as pending instead of
// pretending to read it.

/// Inline lane capacity for [`RoundShape`]: covers C1/C4/C16/C32 without heap
/// allocations on every decode round. Larger waves spill to `Vec`.
const INLINE_LANES: usize = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
enum InlineU16 {
    Inline { len: u8, buf: [u16; INLINE_LANES] },
    Heap(Vec<u16>),
}

impl InlineU16 {
    const fn empty() -> Self {
        Self::Inline {
            len: 0,
            buf: [0; INLINE_LANES],
        }
    }

    fn splat(value: u16, count: usize) -> Self {
        if count <= INLINE_LANES {
            let mut buf = [0; INLINE_LANES];
            buf[..count].fill(value);
            Self::Inline {
                len: count as u8,
                buf,
            }
        } else {
            Self::Heap(vec![value; count])
        }
    }

    fn from_lengths(lengths: &[i64]) -> Self {
        if lengths.len() <= INLINE_LANES {
            let mut buf = [0; INLINE_LANES];
            for (dst, len) in buf.iter_mut().zip(lengths.iter()) {
                *dst = u16::try_from(*len).unwrap_or(u16::MAX);
            }
            Self::Inline {
                len: lengths.len() as u8,
                buf,
            }
        } else {
            Self::Heap(
                lengths
                    .iter()
                    .map(|len| u16::try_from(*len).unwrap_or(u16::MAX))
                    .collect(),
            )
        }
    }

    fn as_slice(&self) -> &[u16] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(values) => values.as_slice(),
        }
    }
}

impl Default for InlineU16 {
    fn default() -> Self {
        Self::empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum InlineI64 {
    Inline { len: u8, buf: [i64; INLINE_LANES] },
    Heap(Vec<i64>),
}

impl InlineI64 {
    fn from_slice(src: &[i64]) -> Self {
        if src.len() <= INLINE_LANES {
            let mut buf = [0; INLINE_LANES];
            buf[..src.len()].copy_from_slice(src);
            Self::Inline {
                len: src.len() as u8,
                buf,
            }
        } else {
            Self::Heap(src.to_vec())
        }
    }

    fn one(value: i64) -> Self {
        let mut buf = [0; INLINE_LANES];
        buf[0] = value;
        Self::Inline { len: 1, buf }
    }

    fn as_slice(&self) -> &[i64] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Heap(values) => values.as_slice(),
        }
    }
}

/// What one watched wait was waiting for, in `Send + Sync` form.
#[derive(Clone, Default)]
pub(crate) struct RoundShape {
    /// Tokens each staged lane advances (a dense step is one per lane).
    widths: InlineU16,
    /// The completion frame and its row ids, when the site names a row.
    record: Option<(usize, InlineI64)>,
}

impl RoundShape {
    const fn empty() -> Self {
        Self {
            widths: InlineU16::empty(),
            record: None,
        }
    }

    /// A dense decode step: one token per staged row.
    pub(crate) fn dense(inflight: &super::DenseInflight) -> Self {
        Self {
            widths: InlineU16::splat(1, inflight.slots.len()),
            record: Some((inflight.frame, InlineI64::from_slice(&inflight.slots))),
        }
    }

    /// A speculative round: each lane's staged draft length, and its row.
    pub(crate) fn spec(lengths: &[i64], frame: Option<(usize, i64)>) -> Self {
        Self {
            widths: InlineU16::from_lengths(lengths),
            record: frame.map(|(frame, slot)| (frame, InlineI64::one(slot))),
        }
    }

    /// A prefill or state-transfer launch: its completion frame and row, when
    /// the launch publishes one.
    pub(crate) fn prefill(frame: Option<(usize, i64)>) -> Self {
        Self {
            widths: InlineU16::empty(),
            record: frame.map(|(frame, slot)| (frame, InlineI64::one(slot))),
        }
    }

    pub(crate) fn widths(&self) -> &[u16] {
        self.widths.as_slice()
    }

    pub(crate) fn record(&self) -> Option<(usize, &[i64])> {
        self.record
            .as_ref()
            .map(|(frame, rows)| (*frame, rows.as_slice()))
    }
}

/// One armed wait. Shared with the watchdog; the waiter only flips `done`.
struct Watch {
    site: &'static str,
    rank: usize,
    shape: RoundShape,
    next_gate: u64,
    gate: Option<Arc<ember_cuda::LaunchGate>>,
    bound: Duration,
    armed: Instant,
    deadline: Instant,
    /// Set by the waiter when the driver returned; the watchdog prunes it.
    done: AtomicBool,
    /// Set once by the watchdog, so a stall is reported on one line.
    reported: AtomicBool,
    /// Unlike `reported`, set after the watchdog has finished writing the dump.
    #[cfg(test)]
    report_complete: std::sync::OnceLock<()>,
}

#[cfg(test)]
impl Watch {
    fn finish_injected_wait(&self) {
        self.report_complete.wait();
        self.done.store(true, Ordering::Release);
    }
}

/// Per-rank watch slot stored inline without heap allocation or cross-rank
/// lock contention. Each rank updates its own cache line and disarms with one
/// release store; the watchdog skips idle slots with a lock-free atomic load.
const MAX_WATCH_RANKS: usize = 16;

struct SlotWatch {
    site: &'static str,
    rank: usize,
    shape: RoundShape,
    next_gate: u64,
    gate: Option<Arc<ember_cuda::LaunchGate>>,
    bound: Duration,
    armed: Option<Instant>,
    deadline: Option<Instant>,
    reported: bool,
}

impl SlotWatch {
    const fn new() -> Self {
        Self {
            site: "",
            rank: 0,
            shape: RoundShape::empty(),
            next_gate: 0,
            gate: None,
            bound: Duration::ZERO,
            armed: None,
            deadline: None,
            reported: false,
        }
    }

    fn snapshot(&self) -> Watch {
        let now = Instant::now();
        Watch {
            site: self.site,
            rank: self.rank,
            shape: self.shape.clone(),
            next_gate: self.next_gate,
            gate: self.gate.clone(),
            bound: self.bound,
            armed: self.armed.unwrap_or(now),
            deadline: self.deadline.unwrap_or(now),
            done: AtomicBool::new(false),
            reported: AtomicBool::new(true),
            #[cfg(test)]
            report_complete: std::sync::OnceLock::new(),
        }
    }
}

/// Process-wide monotonic origin for lock-free [`RankWatchSlot::deadline_ns`].
/// `0` is strictly reserved for disarmed / already-reported slots; every armed
/// deadline maps to `>= 1` nanosecond (`u64::MAX` ns = 584 years).
static WATCH_EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

#[inline]
fn watch_monotonic_ns(instant: Instant) -> u64 {
    let ns = instant.saturating_duration_since(*WATCH_EPOCH).as_nanos();
    u64::try_from(ns).unwrap_or(u64::MAX).max(1)
}

#[repr(align(64))]
struct RankWatchSlot {
    armed: AtomicBool,
    /// Monotonic deadline in nanoseconds since [`WATCH_EPOCH`], or `0` when
    /// disarmed / already reported. Lets [`watch_loop`] skip healthy armed
    /// slots without acquiring `inner`'s mutex.
    deadline_ns: AtomicU64,
    inner: Mutex<SlotWatch>,
}

impl RankWatchSlot {
    const fn new() -> Self {
        Self {
            armed: AtomicBool::new(false),
            deadline_ns: AtomicU64::new(0),
            inner: Mutex::new(SlotWatch::new()),
        }
    }
}

static WATCH_SLOTS: [RankWatchSlot; MAX_WATCH_RANKS] =
    [const { RankWatchSlot::new() }; MAX_WATCH_RANKS];

/// Overflow list for waits that cannot take the rank's inline slot (`rank >=
/// MAX_WATCH_RANKS`, concurrent watches sharing a rank id, or injected test
/// stalls that wait on `report_complete`).
static WATCHES: LazyLock<Mutex<Vec<Arc<Watch>>>> = LazyLock::new(|| Mutex::new(Vec::new()));
static WATCH_WAKE: Condvar = Condvar::new();

/// Handle for one armed wait. Disarming an inline slot uses release stores
/// with no mutex acquisition and no heap deallocation.
enum WatchGuard {
    Slot(&'static RankWatchSlot),
    Overflow(Arc<Watch>),
}

impl WatchGuard {
    #[inline]
    fn disarm(self) {
        match self {
            Self::Slot(slot) => {
                slot.deadline_ns.store(0, Ordering::Release);
                slot.armed.store(false, Ordering::Release);
            }
            Self::Overflow(watch) => watch.done.store(true, Ordering::Release),
        }
    }

    #[cfg(test)]
    fn finish_injected_wait(self) {
        match self {
            Self::Overflow(watch) => watch.finish_injected_wait(),
            Self::Slot(slot) => {
                slot.deadline_ns.store(0, Ordering::Release);
                slot.armed.store(false, Ordering::Release);
            }
        }
    }
}

/// The watchdog's own wake: short enough that a stop's dump lands inside the
/// 10 s stop bound, long enough to cost an idle process nothing.
const WATCH_TICK: Duration = Duration::from_millis(20);

/// The process-wide watchdog, spawned on the first armed wait.
static WATCHER: LazyLock<()> = LazyLock::new(|| {
    std::thread::Builder::new()
        .name("stall-watch".into())
        .spawn(watch_loop)
        .expect("spawning the stall watchdog failed");
});

fn ensure_watcher() {
    LazyLock::force(&WATCHER);
}

/// Inspect one inline [`RankWatchSlot`] without touching its mutex on idle,
/// already-reported, or healthy non-expired ticks (`!stopped && now_ns < deadline_ns`).
#[inline]
fn scan_rank_watch_slot(
    slot: &RankWatchSlot,
    now: Instant,
    now_ns: u64,
    stopped: bool,
    wait_for: &mut Duration,
) -> Option<Watch> {
    let deadline_ns = slot.deadline_ns.load(Ordering::Acquire);
    if deadline_ns == 0 {
        return None;
    }
    if !stopped && now_ns < deadline_ns {
        *wait_for = (*wait_for).min(Duration::from_nanos(deadline_ns - now_ns));
        return None;
    }
    let mut inner = slot.inner.lock().unwrap_or_else(|p| p.into_inner());
    if !slot.armed.load(Ordering::Acquire) || inner.reported {
        return None;
    }
    if let Some(deadline) = inner.deadline {
        if stopped || now >= deadline {
            inner.reported = true;
            slot.deadline_ns.store(0, Ordering::Release);
            return Some(inner.snapshot());
        }
        *wait_for = (*wait_for).min(deadline.saturating_duration_since(now));
    }
    None
}

/// Report an armed wait whose deadline passed, or — once — every wait still
/// parked when a stop was requested, so a peer rank's dump names the round it
/// was in.
fn watch_loop() {
    LazyLock::force(&WATCH_EPOCH);
    loop {
        let mut expired: Vec<Watch> = Vec::new();
        let mut expired_overflow: Vec<Arc<Watch>> = Vec::new();
        let now = Instant::now();
        let now_ns = watch_monotonic_ns(now);
        let stopped = super::shutdown::requested();
        let mut wait_for = WATCH_TICK;
        for slot in &WATCH_SLOTS {
            if let Some(watch) = scan_rank_watch_slot(slot, now, now_ns, stopped, &mut wait_for) {
                expired.push(watch);
            }
        }
        let mut list = WATCHES.lock().unwrap_or_else(|p| p.into_inner());
        list.retain(|watch| !watch.done.load(Ordering::Acquire));
        for watch in list.iter() {
            if watch.reported.load(Ordering::Acquire) {
                continue;
            }
            if stopped || now >= watch.deadline {
                watch.reported.store(true, Ordering::Release);
                expired_overflow.push(Arc::clone(watch));
            }
        }
        list.retain(|watch| !watch.reported.load(Ordering::Acquire));
        if let Some(left) = list
            .iter()
            .map(|watch| watch.deadline.saturating_duration_since(now))
            .min()
        {
            wait_for = wait_for.min(left);
        }
        if expired.is_empty() && expired_overflow.is_empty() {
            let _ = WATCH_WAKE.wait_timeout(list, wait_for);
            continue;
        }
        drop(list);
        let stopped = super::shutdown::requested();
        for watch in &expired {
            report_watch(watch, stopped);
        }
        for watch in &expired_overflow {
            report_watch(watch, stopped);
        }
        let list = WATCHES.lock().unwrap_or_else(|p| p.into_inner());
        let _ = WATCH_WAKE.wait_timeout(list, wait_for);
    }
}

/// The one line a stalled (or stop-abandoned) driver wait writes. The record
/// row is named, not read: the launch that never retired still owns it and
/// only the parked rank thread has the context to read it.
fn report_watch(watch: &Watch, stopped: bool) {
    // Fault first: `serve_err!` is a blocking stderr write, and a wedged
    // stderr must not sit ahead of the stop deadline that bounds the drain.
    // `shutdown::request` arms that deadline before its own log line for the
    // same reason, and both sibling stall paths (`sync_stream_bounded`,
    // `fence_wait_end`) already fault before they report.
    let fault = !stopped;
    #[cfg(test)]
    let fault = fault && test_inject::fault_armed();
    if fault {
        super::shutdown::request_fault(&format!("rank {} {} stream stall", watch.rank, watch.site));
    }
    let line = watch_message(watch, stopped);
    serve_err!("{line}");
    #[cfg(test)]
    {
        if test_inject::capturing() {
            test_inject::record(line);
        }
        watch.report_complete.set(()).expect("one report per watch");
    }
}

/// [`report_watch`]'s text, split out so a unit test can assert the dump
/// without a stderr reader and without arming the process-wide fault stop.
fn watch_message(watch: &Watch, stopped: bool) -> String {
    #[cfg(not(test))]
    let waited = watch.armed.elapsed();
    #[cfg(test)]
    let waited = super::sample_clock::stamp(Instant::now()).saturating_duration_since(watch.armed);
    let gates = match &watch.gate {
        Some(gate) => gate
            .last_entered()
            .iter()
            .enumerate()
            .map(|(rank, entry)| match entry {
                Some(identity) => format!("r{rank} {identity}"),
                None => format!("r{rank} none"),
            })
            .collect::<Vec<_>>()
            .join(", "),
        None => "no world gate".to_string(),
    };
    let widths = watch
        .shape
        .widths()
        .iter()
        .map(u16::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let record = match watch.shape.record() {
        Some((frame, rows)) => {
            format!("; record frame {frame} rows {rows:?} (pending: the waiter is parked)")
        }
        None => String::new(),
    };
    let stop = if stopped {
        "; a stop was requested"
    } else {
        ""
    };
    format!(
        "[  STALL ] Stream.  rank {} {}: the driver wait had not returned within {} ms \
         (parked {} ms{stop}); lanes {} widths [{widths}]{record}; next gate entry {}; \
         gates [{gates}]",
        watch.rank,
        watch.site,
        watch.bound.as_millis(),
        waited.as_millis(),
        watch.shape.widths().len(),
        watch.next_gate
    )
}

impl super::Serving {
    /// Wait for the serving stream with the driver's own sync, bounded by the
    /// decode watchdog ([`DECODE_STREAM_BOUND`]). The decode-path form of
    /// [`Self::sync_stream_bounded`], which polls an event and therefore pays
    /// the poll's sleep quantum on every round.
    pub(crate) fn sync_stream_watched(&self, site: &'static str, shape: RoundShape) -> Result<()> {
        self.sync_stream_watched_on(site, self.stream, shape)
    }

    /// Record that `cuStreamSynchronize(self.stream)` succeeded, proving every
    /// prior asynchronous `SnapshotOverflow` write enqueued on `self.stream` has
    /// completed on GPU (~1 ns no-op when no overflow write is unsettled).
    #[inline]
    pub(in crate::serve) fn note_overflow_stream_synced(&self) {
        if let Some(tier) = self.overflow.as_ref() {
            tier.note_stream_synced();
        }
    }

    #[inline]
    fn finish_stream_sync(&self, stream: u64, res: Result<()>) -> Result<()> {
        if res.is_ok() && stream == self.stream {
            self.note_overflow_stream_synced();
        }
        res
    }

    /// Synchronize `self.stream` on the active CUDA context and, on success,
    /// settle any pending asynchronous `SnapshotOverflow` writes enqueued on
    /// `self.stream`.
    #[inline]
    pub(in crate::serve) fn sync_serving_stream(&self) -> Result<()> {
        let res = self.s.cuda.stream_sync(self.stream);
        self.finish_stream_sync(self.stream, res)
    }

    /// [`Self::sync_stream_watched`] for a chosen stream (the readback stream
    /// a pipelined speculative round waits on).
    pub(crate) fn sync_stream_watched_on(
        &self,
        site: &'static str,
        stream: u64,
        shape: RoundShape,
    ) -> Result<()> {
        let (watch, injected) = self.begin_watch(site, shape);
        if self.s.session.is_none() && injected.is_none() {
            watch.disarm();
            return self.finish_stream_sync(stream, Ok(()));
        }
        if injected.is_some() && self.s.session.is_none() {
            #[cfg(test)]
            watch.finish_injected_wait();
            return self.finish_stream_sync(
                stream,
                Err(anyhow::anyhow!("injected stream stall at {site}")),
            );
        }
        let waited = self.s.cuda.stream_sync(stream);
        watch.disarm();
        self.finish_stream_sync(stream, waited)
    }

    /// A single-lane speculative round: its reserved width and the slot-0
    /// completion row the launch writes.
    pub(crate) fn sync_stream_watched_one(
        &self,
        site: &'static str,
        width: usize,
        frame: usize,
    ) -> Result<()> {
        let width = i64::try_from(width).unwrap_or(i64::MAX);
        self.sync_stream_watched(site, RoundShape::spec(&[width], Some((frame, 0))))
    }

    /// [`Self::sync_stream_watched`] for a raw CUDA event handle (used by the
    /// pipelined split C1 midpoint to wait on `proposal_done_event` with zero
    /// poll-sleep quantum under the same decode watchdog).
    pub(crate) fn sync_raw_event_watched(
        &self,
        site: &'static str,
        event: u64,
        shape: RoundShape,
    ) -> Result<()> {
        let (watch, injected) = self.begin_watch(site, shape);
        if self.s.session.is_none() && injected.is_none() {
            watch.disarm();
            return Ok(());
        }
        if injected.is_some() && self.s.session.is_none() {
            #[cfg(test)]
            watch.finish_injected_wait();
            anyhow::bail!("injected event stall at {site}");
        }
        let waited = self.s.cuda.event_sync(event);
        watch.disarm();
        waited
    }

    /// [`Self::sync_stream_watched`] for a launch's event. The driver's own
    /// `cuEventSynchronize`, unchanged on the round, under the same watchdog.
    pub(crate) fn wait_event_watched(
        &self,
        site: &'static str,
        event: &super::DenseEvent,
        shape: RoundShape,
    ) -> Result<()> {
        let (watch, injected) = self.begin_watch(site, shape);
        if injected.is_some() && self.s.session.is_none() {
            #[cfg(test)]
            watch.finish_injected_wait();
            anyhow::bail!("injected event stall at {site}");
        }
        let waited = event.wait();
        watch.disarm();
        waited
    }

    fn begin_watch(&self, site: &'static str, shape: RoundShape) -> (WatchGuard, Option<Duration>) {
        #[cfg(test)]
        let injected = test_inject::take(site);
        #[cfg(not(test))]
        let injected = None::<Duration>;
        let (bound, force_overflow) = match injected {
            Some(bound) => (bound, true),
            None => (DECODE_STREAM_BOUND, false),
        };
        let next_gate = if self.s.session.is_some() {
            self.s.cuda.next_gate_ordinal()
        } else {
            0
        };
        #[cfg(test)]
        let test_world = self.test_world.as_deref();
        #[cfg(not(test))]
        let test_world: Option<&crate::rank_group::RankWorld> = None;
        let gate = test_world
            .or_else(|| crate::rank_group::installed_ref().map(Arc::as_ref))
            .map(crate::rank_group::RankWorld::gate_ref);
        let guard = if force_overflow {
            arm_watch_overflow(self.rank, site, bound, shape, next_gate, gate.cloned())
        } else {
            arm_watch(self.rank, site, bound, shape, next_gate, gate)
        };
        (guard, injected)
    }

    /// Turn a fence's poll end into proof of completion.
    ///
    /// `Done` is proof. `Stopped` is not, and the caller keeps the launch's
    /// staging frames and pages. `Expired` faults the rank and writes the
    /// #1155 dump from *this* thread — the poll returned, so the completion
    /// row can be read and named with its header — and is also not proof.
    pub(crate) fn fence_wait_end(
        &self,
        site: &'static str,
        end: ember_cuda::PollEnd,
        record: Option<(usize, i64)>,
    ) -> Result<bool> {
        match end {
            ember_cuda::PollEnd::Done => Ok(true),
            ember_cuda::PollEnd::Stopped(_) => Ok(false),
            ember_cuda::PollEnd::Expired(waited) => {
                let stall = ember_cuda::StreamStall {
                    waited,
                    bound: DECODE_STREAM_BOUND,
                    stopped: false,
                };
                super::shutdown::request_fault(&format!("rank {} {site} stream stall", self.rank));
                self.report_stall(site, stall, record);
                Ok(false)
            }
        }
    }
}

/// Arm one wait and return its handle. Fast path updates `WATCH_SLOTS[rank]`
/// in place with zero heap allocation, zero `Arc<LaunchGate>` atomic churn,
/// and zero cross-rank mutex contention.
fn arm_watch(
    rank: usize,
    site: &'static str,
    bound: Duration,
    shape: RoundShape,
    next_gate: u64,
    gate: Option<&Arc<ember_cuda::LaunchGate>>,
) -> WatchGuard {
    LazyLock::force(&WATCH_EPOCH);
    let armed = Instant::now();
    ensure_watcher();
    if let Some(slot) = WATCH_SLOTS.get(rank) {
        if !slot.armed.load(Ordering::Acquire) {
            let mut inner = slot.inner.lock().unwrap_or_else(|p| p.into_inner());
            if !slot.armed.load(Ordering::Acquire) {
                let deadline = armed + bound;
                inner.site = site;
                inner.rank = rank;
                inner.shape = shape;
                inner.next_gate = next_gate;
                match (&inner.gate, gate) {
                    (Some(existing), Some(wanted)) if Arc::ptr_eq(existing, wanted) => {}
                    (None, None) => {}
                    _ => inner.gate = gate.cloned(),
                }
                inner.bound = bound;
                inner.armed = Some(armed);
                inner.deadline = Some(deadline);
                inner.reported = false;
                slot.armed.store(true, Ordering::Release);
                slot.deadline_ns
                    .store(watch_monotonic_ns(deadline), Ordering::Release);
                return WatchGuard::Slot(slot);
            }
        }
    }
    arm_watch_overflow(rank, site, bound, shape, next_gate, gate.cloned())
}

fn arm_watch_overflow(
    rank: usize,
    site: &'static str,
    bound: Duration,
    shape: RoundShape,
    next_gate: u64,
    gate: Option<Arc<ember_cuda::LaunchGate>>,
) -> WatchGuard {
    let armed = Instant::now();
    // A captured injected stall is already overdue. The real watchdog still
    // has to notice it, publish its report and wake the parked test waiter.
    #[cfg(test)]
    let armed = if test_inject::capturing() {
        armed - bound
    } else {
        armed
    };
    let watch = Arc::new(Watch {
        site,
        rank,
        shape,
        next_gate,
        gate,
        bound,
        armed,
        deadline: armed + bound,
        done: AtomicBool::new(false),
        reported: AtomicBool::new(false),
        #[cfg(test)]
        report_complete: std::sync::OnceLock::new(),
    });
    ensure_watcher();
    {
        let mut list = WATCHES.lock().unwrap_or_else(|p| p.into_inner());
        list.retain(|armed| !armed.done.load(Ordering::Acquire));
        list.push(Arc::clone(&watch));
    }
    // No `notify_one`: the watchdog's own wait is capped at `WATCH_TICK`, so
    // 20 ms is already its worst-case reaction and waking it on every round
    // would turn a mutex push into a futex wake on the decode path.
    WatchGuard::Overflow(watch)
}

/// Test seam: the `nth` wait at `site` parks until its (short) bound, so the
/// watchdog fires on a CPU replay with no driver. One process, one child test.
#[cfg(test)]
pub(crate) mod test_inject {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{LazyLock, Mutex};
    use std::time::Duration;

    #[derive(Clone, Copy)]
    struct Armed {
        site: &'static str,
        remaining: usize,
        bound: Duration,
    }

    static ARMED: LazyLock<Mutex<Option<Armed>>> = LazyLock::new(|| Mutex::new(None));
    /// Watchdog reports captured instead of only written to stderr, so a
    /// same-process test can assert the dump text.
    static REPORTS: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));
    static CAPTURE: AtomicBool = AtomicBool::new(false);
    /// Whether a fired watch requests the process-wide fault stop. A child
    /// process test leaves it armed; a same-process test disarms it so the
    /// test binary survives.
    static FAULT: AtomicBool = AtomicBool::new(true);

    /// Park the `nth` (1-based) wait at `site` for `bound` before it returns,
    /// so the watchdog at that site fires.
    pub(crate) fn stall_at(site: &'static str, nth: usize, bound: Duration) {
        *ARMED.lock().unwrap_or_else(|p| p.into_inner()) = Some(Armed {
            site,
            remaining: nth.max(1),
            bound,
        });
    }

    /// Disarm the injection.
    pub(crate) fn clear() {
        *ARMED.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Capture watchdog reports and leave the fault stop disarmed, for a
    /// same-process test of the dump. The child process test never calls this:
    /// it asserts the real fault and exit 130.
    pub(crate) fn capture() {
        REPORTS.lock().unwrap_or_else(|p| p.into_inner()).clear();
        CAPTURE.store(true, Ordering::Release);
        FAULT.store(false, Ordering::Release);
    }

    /// Restore stderr-only reports and the fault stop.
    pub(crate) fn uncapture() {
        CAPTURE.store(false, Ordering::Release);
        FAULT.store(true, Ordering::Release);
        REPORTS.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    pub(crate) fn capturing() -> bool {
        CAPTURE.load(Ordering::Acquire)
    }

    pub(crate) fn fault_armed() -> bool {
        FAULT.load(Ordering::Acquire)
    }

    pub(crate) fn record(line: String) {
        REPORTS.lock().unwrap_or_else(|p| p.into_inner()).push(line);
    }

    /// Captured reports, including the watch whose injected wait just returned.
    pub(crate) fn reports() -> Vec<String> {
        REPORTS.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Park one watch at `site` for `bound` with no driver, then disarm it.
    /// The child process test uses this to enter the real watchdog with a
    /// short bound and observe the fault stop and exit 130.
    pub(crate) fn park_in_watch(site: &'static str, bound: Duration) {
        let watch = super::arm_watch_overflow(
            0,
            site,
            bound,
            super::RoundShape::default(),
            0,
            crate::rank_group::installed().map(|world| world.gate()),
        );
        watch.finish_injected_wait();
    }

    /// Consume one count of an injection for `site`, returning its bound.
    pub(crate) fn take(site: &'static str) -> Option<Duration> {
        let mut slot = ARMED.lock().unwrap_or_else(|p| p.into_inner());
        let armed = slot.as_mut()?;
        if armed.site != site {
            return None;
        }
        armed.remaining = armed.remaining.saturating_sub(1);
        let bound = armed.bound;
        if armed.remaining == 0 {
            *slot = None;
        }
        Some(bound)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn watch(shape: RoundShape, stopped: bool) -> Watch {
        Watch {
            site: "dense step event",
            rank: 2,
            shape,
            next_gate: 7,
            gate: None,
            bound: Duration::from_secs(30),
            armed: Instant::now() - Duration::from_millis(50),
            deadline: Instant::now(),
            done: AtomicBool::new(false),
            reported: AtomicBool::new(stopped),
            report_complete: std::sync::OnceLock::new(),
        }
    }

    /// The dump names the site, the round's lanes and widths, the expected
    /// completion row — marked pending, because only the parked rank thread
    /// can read it — and the next gate ordinal.
    #[test]
    fn the_watch_dump_names_the_round_and_marks_the_record_pending() {
        let watch = watch(RoundShape::spec(&[3, 1, 3], Some((41, 7))), false);
        let reported_at = watch.armed + Duration::from_millis(50);
        let _clock = crate::serve::sample_clock::install(reported_at, Duration::ZERO);
        let line = watch_message(&watch, false);
        assert!(
            line.starts_with("[  STALL ] Stream.  rank 2 dense step event:"),
            "{line}"
        );
        assert!(line.contains("within 30000 ms"), "{line}");
        assert!(line.contains("parked 50 ms"), "{line}");
        assert!(line.contains("lanes 3 widths [3 1 3]"), "{line}");
        assert!(
            line.contains("record frame 41 rows [7] (pending: the waiter is parked)"),
            "{line}"
        );
        assert!(line.contains("next gate entry 7"), "{line}");
        assert!(line.contains("gates [no world gate]"), "{line}");
        assert!(!line.contains("a stop was requested"), "{line}");
    }

    /// A wait reported because a peer's stop arrived says so instead of
    /// claiming its deadline passed.
    #[test]
    fn a_stop_report_names_the_stop() {
        let line = watch_message(&watch(RoundShape::default(), true), true);
        assert!(line.contains("a stop was requested"), "{line}");
        assert!(line.contains("lanes 0 widths []"), "{line}");
        assert!(!line.contains("record frame"), "{line}");
    }

    /// `RoundShape::spec` forwards lane widths and one record frame; `dense`
    /// copies the staged lanes' widths and the launch frame with every slot.
    #[test]
    fn round_shapes_carry_the_staged_widths_and_rows() {
        let shape = RoundShape::spec(&[2, 4], Some((9, 3)));
        assert_eq!(shape.widths(), &[2, 4]);
        assert_eq!(shape.record(), Some((9, &[3i64][..])));
        assert_eq!(RoundShape::default().widths(), &[] as &[u16]);
        assert_eq!(RoundShape::default().record(), None);

        // Verify heap spillover above INLINE_LANES (32) preserves every lane.
        let wide: Vec<i64> = (1..=40).collect();
        let wide_shape = RoundShape::spec(&wide, Some((12, 5)));
        let expected: Vec<u16> = (1..=40).collect();
        assert_eq!(wide_shape.widths(), expected.as_slice());
        assert_eq!(wide_shape.record(), Some((12, &[5i64][..])));
    }

    #[test]
    fn per_rank_slots_handle_reuse_and_concurrent_overflow() {
        let first = arm_watch(
            1,
            "first",
            DECODE_STREAM_BOUND,
            RoundShape::spec(&[4], Some((1, 0))),
            10,
            None,
        );
        assert!(matches!(first, WatchGuard::Slot(_)));
        // A concurrent watch on the same rank spills cleanly to overflow.
        let nested = arm_watch(
            1,
            "nested",
            DECODE_STREAM_BOUND,
            RoundShape::spec(&[2], Some((2, 0))),
            11,
            None,
        );
        assert!(matches!(nested, WatchGuard::Overflow(_)));
        nested.disarm();
        first.disarm();
        // After disarm, the inline slot is immediately reusable.
        let reused = arm_watch(
            1,
            "reused",
            DECODE_STREAM_BOUND,
            RoundShape::spec(&[8], Some((3, 0))),
            12,
            None,
        );
        assert!(matches!(reused, WatchGuard::Slot(_)));
        reused.disarm();
    }

    #[test]
    fn watchdog_scan_skips_healthy_and_reported_slots_without_locking_inner() {
        LazyLock::force(&WATCH_EPOCH);
        let slot = RankWatchSlot::new();
        let armed = Instant::now();
        let bound = Duration::from_secs(30);
        let deadline = armed + bound;
        {
            let mut inner = slot.inner.lock().unwrap();
            inner.site = "spec sync";
            inner.rank = 0;
            inner.bound = bound;
            inner.armed = Some(armed);
            inner.deadline = Some(deadline);
            inner.reported = false;
            slot.armed.store(true, Ordering::Release);
            slot.deadline_ns
                .store(watch_monotonic_ns(deadline), Ordering::Release);
            // Holding `slot.inner`'s mutex on this very thread proves a healthy
            // scan never tries to acquire `slot.inner.lock()` (which would deadlock).
            let mut wait_for = WATCH_TICK;
            let now = armed + Duration::from_millis(1);
            assert!(scan_rank_watch_slot(
                &slot,
                now,
                watch_monotonic_ns(now),
                false,
                &mut wait_for,
            )
            .is_none());
            assert_eq!(wait_for, WATCH_TICK);

            let near = deadline - Duration::from_millis(5);
            assert!(scan_rank_watch_slot(
                &slot,
                near,
                watch_monotonic_ns(near),
                false,
                &mut wait_for,
            )
            .is_none());
            assert_eq!(wait_for, Duration::from_millis(5));
        }

        // Expired deadline must lock, report exactly once, clear `deadline_ns`
        // while keeping `armed == true`, and skip locking on subsequent ticks.
        let past = deadline + Duration::from_millis(5);
        let mut wait_for = WATCH_TICK;
        let reported =
            scan_rank_watch_slot(&slot, past, watch_monotonic_ns(past), false, &mut wait_for)
                .expect("expired watch must report");
        assert_eq!(reported.site, "spec sync");
        assert!(slot.armed.load(Ordering::Acquire));
        assert_eq!(slot.deadline_ns.load(Ordering::Acquire), 0);
        {
            let _held = slot.inner.lock().unwrap();
            assert!(scan_rank_watch_slot(
                &slot,
                past + Duration::from_millis(20),
                watch_monotonic_ns(past + Duration::from_millis(20)),
                true,
                &mut wait_for,
            )
            .is_none());
        }

        // Stop requested before deadline must still snapshot and report once.
        let slot2 = RankWatchSlot::new();
        {
            let mut inner = slot2.inner.lock().unwrap();
            inner.site = "stop sync";
            inner.rank = 3;
            inner.bound = bound;
            inner.armed = Some(armed);
            inner.deadline = Some(deadline);
            inner.reported = false;
            slot2.armed.store(true, Ordering::Release);
            slot2
                .deadline_ns
                .store(watch_monotonic_ns(deadline), Ordering::Release);
        }
        let early = armed + Duration::from_millis(2);
        let stop_report = scan_rank_watch_slot(
            &slot2,
            early,
            watch_monotonic_ns(early),
            true,
            &mut wait_for,
        )
        .expect("stop-requested watch must report before deadline");
        assert_eq!(stop_report.site, "stop sync");
        assert_eq!(slot2.deadline_ns.load(Ordering::Acquire), 0);
    }

    #[test]
    fn sync_stream_watched_settles_overflow_writes_only_on_serving_stream_success() {
        let mut serving = crate::serve::tests::join_restore_serving(128);
        serving.stream = 0x100;
        let mut tier = crate::serve::snapshot_overflow::SnapshotOverflow::new(4, 4, 15, &[], 128)
            .expect("overflow tier")
            .with_host_rows(4)
            .expect("host rows");
        tier.attach_va(0x5000_0000);
        tier.attach_host_va(0x6000_0000);
        // Deliberately leave `write_event` unattached (simulating boot fallback
        // or failed `event_record`), where only stream sync can settle writes.
        let host_slot = 16 + 4;
        tier.mark_slot_unsettled_for_test(host_slot);
        serving.overflow = Some(tier);

        assert!(serving.overflow.as_ref().unwrap().has_unsettled_writes());
        assert!(
            serving
                .overflow
                .as_ref()
                .unwrap()
                .peer_state_row_source(host_slot)
                .is_none(),
            "unsettled host overflow slot must stay hidden from cross-rank sharing"
        );
        let epoch_before = serving.poll_wide_parked_overflow_epoch();

        // 1. Syncing a different stream (e.g. `readback_stream`) must NOT settle
        //    pending writes on `self.stream`.
        serving
            .sync_stream_watched_on("readback sync", 0x200, RoundShape::default())
            .expect("other-stream sync");
        assert!(serving.overflow.as_ref().unwrap().has_unsettled_writes());
        assert_eq!(serving.poll_wide_parked_overflow_epoch(), epoch_before);

        // 2. A failed serving-stream sync must stay fail-closed.
        assert!(serving
            .finish_stream_sync(0x100, Err(anyhow::anyhow!("simulated sync error")))
            .is_err());
        assert!(serving.overflow.as_ref().unwrap().has_unsettled_writes());
        assert_eq!(serving.poll_wide_parked_overflow_epoch(), epoch_before);

        // 3. A successful `sync_stream_watched` on `self.stream` settles all
        //    unsettled writes, bumps `settled_epoch`, and unblocks sharing.
        serving
            .sync_stream_watched("serving sync", RoundShape::default())
            .expect("serving-stream sync");
        assert!(!serving.overflow.as_ref().unwrap().has_unsettled_writes());
        assert_eq!(
            serving.poll_wide_parked_overflow_epoch(),
            epoch_before.wrapping_add(1)
        );
        assert!(
            serving
                .overflow
                .as_ref()
                .unwrap()
                .peer_state_row_source(host_slot)
                .is_some(),
            "serving-stream sync must make settled host overflow row shareable"
        );

        // 4. Re-arming an unsettled slot and reporting a failed sync via
        //    `finish_stream_sync` stays fail-closed, while a subsequent
        //    `note_overflow_stream_synced()` (matching peer-backend
        //    `stream_sync(rank, self.stream)` success) settles it and bumps
        //    `settled_epoch`.
        serving
            .overflow
            .as_ref()
            .unwrap()
            .mark_slot_unsettled_for_test(host_slot);
        let epoch_rearmed = serving.poll_wide_parked_overflow_epoch();
        assert!(serving
            .finish_stream_sync(0x100, Err(anyhow::anyhow!("simulated sync error")))
            .is_err());
        assert!(serving.overflow.as_ref().unwrap().has_unsettled_writes());
        assert_eq!(serving.poll_wide_parked_overflow_epoch(), epoch_rearmed);
        serving.note_overflow_stream_synced();
        assert!(!serving.overflow.as_ref().unwrap().has_unsettled_writes());
        assert_eq!(
            serving.poll_wide_parked_overflow_epoch(),
            epoch_rearmed.wrapping_add(1)
        );
    }
}

/// Micro-benchmark for the round's added host cost: arming one watch and
/// clearing it. Run explicitly:
/// `cargo test -p ember-cli --bin ember -- --ignored --nocapture watch_arm`
#[test]
#[ignore = "micro-benchmark: reports the watchdog's per-wait host cost"]
fn watch_arm_and_disarm_cost() {
    let shape = RoundShape::spec(&[1, 1, 1, 1], Some((3, 1)));
    for _ in 0..2_000 {
        let watch = arm_watch(0, "bench", DECODE_STREAM_BOUND, shape.clone(), 0, None);
        watch.disarm();
    }
    const N: u32 = 50_000;
    let start = Instant::now();
    for _ in 0..N {
        let watch = arm_watch(0, "bench", DECODE_STREAM_BOUND, shape.clone(), 0, None);
        watch.disarm();
    }
    let elapsed = start.elapsed();
    println!(
        "watch arm+disarm: {:.1} ns/wait ({N} waits in {elapsed:?}); \
         docs/1148's poll quantum is 1 ms and the card wake 14 us",
        elapsed.as_nanos() as f64 / f64::from(N)
    );
}
