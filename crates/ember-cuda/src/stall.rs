//! A bounded host wait for a serving stream.
//!
//! `cuStreamSynchronize` has no deadline: a graph parked in a device-side
//! peer wait (a collective, a readiness barrier, a stream wait on a flag that
//! is never written) keeps the host thread in the driver until the process is
//! killed (#998, restore hang). [`crate::Cuda::stream_sync_within`] is the
//! bounded replacement: it polls `cuStreamQuery` directly ([`poll_within`])
//! with the fences' 25 µs spin + 50 µs -> 125 µs back-off (zero driver event
//! create/record/destroy traffic), so a stall ends in a typed [`StreamStall`]
//! the serving layer can act on instead of a silent hang.

use std::time::{Duration, Instant};

/// How a bounded poll ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PollEnd {
    /// The probe reported completion.
    Done,
    /// The bound elapsed first; the work is still pending.
    Expired(Duration),
    /// `stop` was requested first; the work is still pending.
    Stopped(Duration),
}

/// Bounded tight-spin window before parking in `thread::sleep`.
///
/// Short CUDA events and peer-copy streams (for example
/// `CopyOrder::wait_copy_stream` and short prefill/state/restore launches)
/// often retire in 5-20 µs, whereas Linux `nanosleep(50 µs)` overshoots to
/// ~100-120 µs due to timer slack and scheduler wake latency. Spinning tightly
/// for up to `TIGHT_SPIN_BUDGET` catches sub-25 µs completions without a
/// syscall while keeping the 50 µs -> 1 ms sleep back-off for longer waits
/// and stalls.
const TIGHT_SPIN_BUDGET: Duration = Duration::from_micros(25);

/// Minimum predicted graph duration (µs) before [`poll_within_predicted`]
/// switches from the short-wait backoff path to sleep-then-spin landing.
#[cfg(any(feature = "cuda", test))]
const PREDICTED_MIN_FLOOR_US: u64 = 500;

/// Wake margin (µs) before the predicted completion time so Linux `nanosleep`
/// timer slack (~50–100 µs) and minor GPU jitter never overshoot completion.
#[cfg(any(feature = "cuda", test))]
const PREDICTED_WAKE_MARGIN_US: u64 = 250;

/// Tight `spin_loop` window (µs) right across predicted completion to catch
/// `cuStreamQuery == CUDA_SUCCESS` within ~1–5 µs instead of a 1 ms sleep tail.
#[cfg(any(feature = "cuda", test))]
const PREDICTED_TIGHT_SPIN_US: u64 = 150;

/// Bounded `yield_now` tail (µs) after the tight spin window before falling
/// smoothly back to `50 µs -> 125 µs` bounded backoff on overruns/stalls.
#[cfg(any(feature = "cuda", test))]
const PREDICTED_YIELD_SPIN_US: u64 = 350;

/// Maximum single sleep slice inside the predicted sleep body so `stop()`
/// (`gate.is_aborted()`) and `bound` are checked at least every 1 ms.
#[cfg(any(feature = "cuda", test))]
const PREDICTED_MAX_SLEEP_CHUNK: Duration = Duration::from_millis(1);

/// Minimum sleep duration before switching into the landing spin instead of
/// issuing a sub-50 µs `nanosleep` that timer slack would overshoot.
#[cfg(any(feature = "cuda", test))]
const PREDICTED_MIN_SLEEP_SLICE: Duration = Duration::from_micros(50);

/// Number of recent peer-copy graph executions tracked inline per context.
#[cfg(any(feature = "cuda", test))]
const PEER_PREDICTOR_SLOTS: usize = 16;

/// Rolling sample window per `CUgraphExec` inside [`PeerGraphWaitPredictor`].
#[cfg(any(feature = "cuda", test))]
const PEER_PREDICTOR_WINDOW: usize = 4;

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Default)]
struct PeerGraphWaitSlot {
    exec: u64,
    samples_us: [u64; PEER_PREDICTOR_WINDOW],
    len: u8,
    cursor: u8,
}

#[cfg(any(feature = "cuda", test))]
impl PeerGraphWaitSlot {
    #[inline]
    fn record(&mut self, elapsed_us: u64) {
        let idx = usize::from(self.cursor) % PEER_PREDICTOR_WINDOW;
        self.samples_us[idx] = elapsed_us;
        self.cursor = ((idx + 1) % PEER_PREDICTOR_WINDOW) as u8;
        if usize::from(self.len) < PEER_PREDICTOR_WINDOW {
            self.len += 1;
        }
    }

    /// Conservative lower-bound completion forecast (µs): the minimum of the
    /// recent window so transient stalls or tail outliers never cause an
    /// oversleep on steady decode rounds.
    #[inline]
    fn min_us(&self) -> Option<u64> {
        let n = usize::from(self.len);
        if n == 0 {
            return None;
        }
        self.samples_us[..n].iter().copied().min()
    }
}

/// Per-context inline duration predictor for `#1236` peer-copy graph drains.
///
/// Tracks the recent completion floor of up to 16 active `CUgraphExec` handles
/// with zero heap allocations so [`poll_within_predicted`] sleeps cleanly
/// through the graph body (checking abort/timeout every `<= 1 ms`) and wakes
/// right before completion to land in `< 10 µs` instead of paying the 4-rank
/// `E[max_4] ≈ 840 µs` 1 ms sleep-quantum tail.
#[cfg(any(feature = "cuda", test))]
#[derive(Default)]
pub(crate) struct PeerGraphWaitPredictor {
    slots: [PeerGraphWaitSlot; PEER_PREDICTOR_SLOTS],
    len: usize,
    next_evict: usize,
}

#[cfg(any(feature = "cuda", test))]
impl PeerGraphWaitPredictor {
    #[inline]
    pub(crate) fn predict_us(&self, exec: u64) -> Option<u64> {
        if exec == 0 {
            return None;
        }
        for slot in &self.slots[..self.len] {
            if slot.exec == exec {
                return slot.min_us().filter(|&us| us >= PREDICTED_MIN_FLOOR_US);
            }
        }
        None
    }

    #[inline]
    pub(crate) fn record_us(&mut self, exec: u64, elapsed_us: u64) {
        if exec == 0 {
            return;
        }
        for slot in &mut self.slots[..self.len] {
            if slot.exec == exec {
                slot.record(elapsed_us);
                return;
            }
        }
        let idx = if self.len < PEER_PREDICTOR_SLOTS {
            let idx = self.len;
            self.len += 1;
            idx
        } else {
            let idx = self.next_evict;
            self.next_evict = (self.next_evict + 1) % PEER_PREDICTOR_SLOTS;
            idx
        };
        let mut slot = PeerGraphWaitSlot {
            exec,
            samples_us: [0; PEER_PREDICTOR_WINDOW],
            len: 0,
            cursor: 0,
        };
        slot.record(elapsed_us);
        self.slots[idx] = slot;
    }

    #[inline]
    pub(crate) fn remove_exec(&mut self, exec: u64) {
        if exec == 0 {
            return;
        }
        if let Some(pos) = self.slots[..self.len].iter().position(|s| s.exec == exec) {
            self.len -= 1;
            self.slots[pos] = self.slots[self.len];
            self.slots[self.len] = PeerGraphWaitSlot::default();
            if self.next_evict >= self.len && self.len > 0 {
                self.next_evict %= self.len;
            } else if self.len == 0 {
                self.next_evict = 0;
            }
        }
    }
}

#[inline]
fn wait_elapsed(started: Instant) -> Duration {
    #[cfg(test)]
    if let Some(elapsed) = stall_tests::test_elapsed() {
        return elapsed;
    }
    started.elapsed()
}

#[inline]
fn wait_sleep(dur: Duration) {
    #[cfg(test)]
    if stall_tests::test_sleep(dur) {
        return;
    }
    std::thread::sleep(dur);
}

#[inline]
fn wait_spin() {
    #[cfg(test)]
    if stall_tests::test_spin() {
        return;
    }
    std::hint::spin_loop();
}

#[cfg(any(feature = "cuda", test))]
#[inline]
fn wait_yield() {
    #[cfg(test)]
    if stall_tests::test_yield() {
        return;
    }
    std::thread::yield_now();
}

/// Poll `probe` until completion, `bound` elapses, or `stop` holds, using an
/// optional completion forecast `predicted_us` to avoid the 1 ms sleep-quantum
/// overshoot on multi-millisecond graphs (`#1236` `CopyOrder::wait_copy_stream`).
///
/// When `predicted_us` is `None` or below [`PREDICTED_MIN_FLOOR_US`], behavior
/// is identical to [`poll_within`]. Otherwise the wait sleeps in `<= 1 ms`
/// chunks (still checking `probe`, `stop`, and `bound` on every chunk) until
/// `predicted_us - 250 µs`, enters a bounded tight-spin + yield landing window
/// (`150 µs + 350 µs`) to catch device completion within microseconds, and
/// falls smoothly back to `50 µs -> 125 µs` bounded backoff on overruns or
/// stalls.
#[cfg(any(feature = "cuda", test))]
pub fn poll_within_predicted(
    mut probe: impl FnMut() -> anyhow::Result<bool>,
    bound: Duration,
    stop: impl Fn() -> bool,
    predicted_us: Option<u64>,
) -> anyhow::Result<PollEnd> {
    let Some(target_us) = predicted_us
        .filter(|&us| us >= PREDICTED_MIN_FLOOR_US)
        .and_then(|us| us.checked_sub(PREDICTED_WAKE_MARGIN_US))
        .filter(|&us| us >= PREDICTED_MIN_SLEEP_SLICE.as_micros() as u64)
    else {
        return poll_within(probe, bound, stop);
    };
    if probe()? {
        return Ok(PollEnd::Done);
    }
    let started = Instant::now();
    let target = Duration::from_micros(target_us).min(bound);
    let tight_end = target.saturating_add(Duration::from_micros(PREDICTED_TIGHT_SPIN_US));
    let yield_end = tight_end.saturating_add(Duration::from_micros(PREDICTED_YIELD_SPIN_US));
    let mut pause = Duration::from_micros(50);
    loop {
        let waited = wait_elapsed(started);
        if stop() {
            return Ok(PollEnd::Stopped(waited));
        }
        if waited >= bound {
            return Ok(PollEnd::Expired(waited));
        }
        if waited < target {
            let to_target = target.saturating_sub(waited);
            let to_bound = bound.saturating_sub(waited);
            let slice = to_target.min(to_bound).min(PREDICTED_MAX_SLEEP_CHUNK);
            if slice < PREDICTED_MIN_SLEEP_SLICE {
                wait_spin();
            } else {
                wait_sleep(slice);
            }
        } else if waited < tight_end {
            wait_spin();
        } else if waited < yield_end {
            wait_yield();
        } else {
            wait_sleep(pause.min(bound.saturating_sub(waited)));
            pause = poll_backoff_step(pause);
        }
        if probe()? {
            return Ok(PollEnd::Done);
        }
    }
}

/// Poll `probe` until it reports completion, `bound` elapses, or `stop` holds.
///
/// The probe runs first on every iteration, so work that completed before the
/// bound or the stop was observed is still reported [`PollEnd::Done`]. For the
/// first 25 µs the loop spins tightly with [`std::hint::spin_loop`] to catch
/// short device completions without `nanosleep` wake overshoot; after that it
/// sleeps 50 µs doubling to 125 µs ([`MAX_POLL_SLEEP`]). A probe error ends the
/// poll.
pub fn poll_within(
    mut probe: impl FnMut() -> anyhow::Result<bool>,
    bound: Duration,
    stop: impl Fn() -> bool,
) -> anyhow::Result<PollEnd> {
    if probe()? {
        return Ok(PollEnd::Done);
    }
    let started = Instant::now();
    let mut pause = Duration::from_micros(50);
    loop {
        let waited = wait_elapsed(started);
        if stop() {
            return Ok(PollEnd::Stopped(waited));
        }
        if waited >= bound {
            return Ok(PollEnd::Expired(waited));
        }
        if waited < TIGHT_SPIN_BUDGET {
            wait_spin();
        } else {
            wait_sleep(pause.min(bound - waited));
            pause = poll_backoff_step(pause);
        }
        if probe()? {
            return Ok(PollEnd::Done);
        }
    }
}

/// Longest sleep between probes after the tight-spin window.
///
/// A 1 ms sleep makes a sub-millisecond stream/copy completion wait up to an
/// extra ~1 ms of timer-slack wake latency on the serving thread (the C=1
/// ~12% host idle gap and the Wide round-stream-sync bubble). Capping the
/// quantum at 125 µs bounds that overshoot while still parking the thread for
/// waiting streams.
const MAX_POLL_SLEEP: Duration = Duration::from_micros(125);

/// Next sleep quantum after `pause`: double up to the [`MAX_POLL_SLEEP`] cap.
#[inline]
fn poll_backoff_step(pause: Duration) -> Duration {
    (pause * 2).min(MAX_POLL_SLEEP)
}

/// A stream whose queued work did not complete within its bound.
///
/// `stopped` means a process stop was requested while the work was still
/// pending (a peer rank's stall already faulted the world); otherwise the
/// bound expired on this rank. Either way the stream still holds the pending
/// work: the caller must not reuse anything the work reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamStall {
    pub waited: Duration,
    pub bound: Duration,
    pub stopped: bool,
}

impl std::fmt::Display for StreamStall {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.stopped {
            write!(
                f,
                "stream wait abandoned for a stop after {} ms (bound {} ms); the stream is still busy",
                self.waited.as_millis(),
                self.bound.as_millis()
            )
        } else {
            write!(
                f,
                "stream did not drain within {} ms (waited {} ms); the stream is wedged",
                self.bound.as_millis(),
                self.waited.as_millis()
            )
        }
    }
}

impl std::error::Error for StreamStall {}

impl StreamStall {
    /// The typed stall for a poll that did not end [`PollEnd::Done`].
    pub fn from_end(end: PollEnd, bound: Duration) -> Option<Self> {
        match end {
            PollEnd::Done => None,
            PollEnd::Expired(waited) => Some(Self {
                waited,
                bound,
                stopped: false,
            }),
            PollEnd::Stopped(waited) => Some(Self {
                waited,
                bound,
                stopped: true,
            }),
        }
    }
}

impl crate::Cuda {
    /// [`Self::stream_sync`] with a deadline: poll `cuStreamQuery` directly
    /// until the stream is idle, `bound` elapses, or `stop` holds, avoiding
    /// per-sync driver event creation, recording, and destruction. A pending
    /// stream ends in a typed [`StreamStall`]; the work stays queued, so the
    /// caller must treat the stream as wedged.
    ///
    /// Once `stream_query` reports idle, the closing `stream_sync` returns at
    /// once and keeps `stream_sync`'s error reporting and the capture sink's
    /// `after_sync` hook exactly as before.
    pub fn stream_sync_within(
        &self,
        stream: u64,
        bound: Duration,
        stop: impl Fn() -> bool,
    ) -> anyhow::Result<()> {
        let end = poll_within(|| self.stream_query(stream), bound, stop)?;
        match StreamStall::from_end(end, bound) {
            None => self.stream_sync(stream),
            Some(stall) => Err(stall.into()),
        }
    }
}

#[cfg(test)]
mod stall_tests {
    use super::{
        poll_within, poll_within_predicted, PeerGraphWaitPredictor, PollEnd, StreamStall,
        PREDICTED_MAX_SLEEP_CHUNK, PREDICTED_MIN_SLEEP_SLICE, PREDICTED_TIGHT_SPIN_US,
        PREDICTED_WAKE_MARGIN_US, PREDICTED_YIELD_SPIN_US,
    };
    use std::cell::{Cell, RefCell};
    use std::time::Duration;

    const GENEROUS: Duration = Duration::from_secs(5);
    const MAX_VIRTUAL_STEPS: usize = 10_000;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum WaitAction {
        Sleep(Duration),
        Spin,
        Yield,
    }

    #[derive(Debug)]
    struct VirtualClock {
        elapsed: Duration,
        sleep_slack: Duration,
        spin_step: Duration,
        yield_step: Duration,
        actions: Vec<(Duration, WaitAction)>,
    }

    impl VirtualClock {
        fn record(&mut self, action: WaitAction, advance: Duration) {
            assert!(
                self.actions.len() < MAX_VIRTUAL_STEPS,
                "virtual wait exceeded {MAX_VIRTUAL_STEPS} steps without finishing"
            );
            self.actions.push((self.elapsed, action));
            self.elapsed = self.elapsed.saturating_add(advance);
        }

        fn sleeps(&self) -> Vec<(Duration, Duration)> {
            self.actions
                .iter()
                .filter_map(|&(at, action)| match action {
                    WaitAction::Sleep(dur) => Some((at, dur)),
                    _ => None,
                })
                .collect()
        }
    }

    struct VirtualClockGuard {
        previous: Option<VirtualClock>,
    }

    impl Drop for VirtualClockGuard {
        fn drop(&mut self) {
            VIRTUAL_CLOCK.with(|cell| {
                *cell.borrow_mut() = self.previous.take();
            });
        }
    }

    // A pending probe can supply the exact elapsed time for its decision, or a
    // test can install a thread-local virtual clock that advances strictly with
    // the poll loop's own sleep/spin/yield calls. Other threads and callers
    // that install neither use the real clock.
    thread_local! {
        static PROBE_ELAPSED: Cell<Option<Duration>> = const { Cell::new(None) };
        static VIRTUAL_CLOCK: RefCell<Option<VirtualClock>> = const { RefCell::new(None) };
    }

    pub(super) fn test_elapsed() -> Option<Duration> {
        if let Some(elapsed) = PROBE_ELAPSED.take() {
            return Some(elapsed);
        }
        VIRTUAL_CLOCK.with(|cell| cell.borrow().as_ref().map(|clock| clock.elapsed))
    }

    pub(super) fn test_sleep(dur: Duration) -> bool {
        VIRTUAL_CLOCK.with(|cell| {
            let mut slot = cell.borrow_mut();
            let Some(clock) = slot.as_mut() else {
                return false;
            };
            let advance = dur.saturating_add(clock.sleep_slack);
            clock.record(WaitAction::Sleep(dur), advance);
            true
        })
    }

    pub(super) fn test_spin() -> bool {
        VIRTUAL_CLOCK.with(|cell| {
            let mut slot = cell.borrow_mut();
            let Some(clock) = slot.as_mut() else {
                return false;
            };
            let step = clock.spin_step;
            clock.record(WaitAction::Spin, step);
            true
        })
    }

    pub(super) fn test_yield() -> bool {
        VIRTUAL_CLOCK.with(|cell| {
            let mut slot = cell.borrow_mut();
            let Some(clock) = slot.as_mut() else {
                return false;
            };
            let step = clock.yield_step;
            clock.record(WaitAction::Yield, step);
            true
        })
    }

    fn virtual_elapsed() -> Duration {
        VIRTUAL_CLOCK.with(|cell| {
            cell.borrow()
                .as_ref()
                .expect("virtual_elapsed requires an active virtual clock")
                .elapsed
        })
    }

    fn run_with_virtual_clock<T>(
        sleep_slack: Duration,
        spin_step: Duration,
        yield_step: Duration,
        run: impl FnOnce() -> T,
    ) -> (T, VirtualClock) {
        let previous = VIRTUAL_CLOCK.with(|cell| {
            cell.borrow_mut().replace(VirtualClock {
                elapsed: Duration::ZERO,
                sleep_slack,
                spin_step,
                yield_step,
                actions: Vec::new(),
            })
        });
        let guard = VirtualClockGuard { previous };
        let value = run();
        let clock = VIRTUAL_CLOCK
            .with(|cell| cell.borrow_mut().take())
            .expect("virtual clock must remain installed for the run");
        drop(guard);
        (value, clock)
    }

    fn pending_at(elapsed: Duration) -> anyhow::Result<bool> {
        PROBE_ELAPSED.set(Some(elapsed));
        Ok(false)
    }

    #[test]
    fn completed_work_is_done_on_the_first_probe() {
        let probes = Cell::new(0);
        let end = poll_within(
            || {
                probes.set(probes.get() + 1);
                Ok(true)
            },
            GENEROUS,
            || false,
        )
        .unwrap();
        assert_eq!(end, PollEnd::Done);
        assert_eq!(probes.get(), 1);
    }

    #[test]
    fn pending_work_is_done_once_the_probe_reports_it() {
        let probes = Cell::new(0);
        let end = poll_within(
            || {
                probes.set(probes.get() + 1);
                assert!(probes.get() <= 4, "completed work must not be probed again");
                if probes.get() == 4 {
                    Ok(true)
                } else {
                    pending_at(Duration::ZERO)
                }
            },
            GENEROUS,
            || false,
        )
        .unwrap();
        assert_eq!(end, PollEnd::Done);
        assert_eq!(probes.get(), 4);
    }

    #[test]
    fn work_that_never_completes_expires_at_the_bound() {
        let bound = Duration::from_millis(20);
        let mut samples = [bound - Duration::from_nanos(1), bound].into_iter();
        let end = poll_within(
            || pending_at(samples.next().expect("must expire at the bound")),
            bound,
            || false,
        )
        .unwrap();
        assert_eq!(samples.len(), 0, "must not expire before the bound");
        assert_eq!(end, PollEnd::Expired(bound));
        let stall = StreamStall::from_end(end, bound).unwrap();
        assert!(!stall.stopped);
        assert!(stall.to_string().contains("wedged"), "{stall}");
    }

    #[test]
    fn a_stop_ends_the_wait_before_the_bound() {
        let probes = Cell::new(0);
        let end = poll_within(
            || {
                probes.set(probes.get() + 1);
                assert!(probes.get() <= 3, "a stopped poll must not probe again");
                pending_at(Duration::from_millis(probes.get()))
            },
            GENEROUS,
            || probes.get() >= 3,
        )
        .unwrap();
        assert_eq!(end, PollEnd::Stopped(Duration::from_millis(3)));
        assert!(StreamStall::from_end(end, GENEROUS).unwrap().stopped);
    }

    #[test]
    fn completion_seen_with_a_stop_pending_is_still_done() {
        let end = poll_within(|| Ok(true), GENEROUS, || true).unwrap();
        assert_eq!(end, PollEnd::Done);
        assert_eq!(StreamStall::from_end(end, GENEROUS), None);
    }

    #[test]
    fn a_probe_error_ends_the_wait() {
        let error =
            poll_within(|| anyhow::bail!("cuEventQuery failed"), GENEROUS, || false).unwrap_err();
        assert!(error.to_string().contains("cuEventQuery"), "{error}");
    }

    #[test]
    fn poll_backoff_caps_sleep_quantum_at_125us() {
        assert_eq!(super::MAX_POLL_SLEEP, Duration::from_micros(125));
        let mut pause = Duration::from_micros(50);
        let mut seen = Vec::new();
        for _ in 0..6 {
            seen.push(pause);
            pause = super::poll_backoff_step(pause);
        }
        assert_eq!(
            seen,
            vec![
                Duration::from_micros(50),
                Duration::from_micros(100),
                Duration::from_micros(125),
                Duration::from_micros(125),
                Duration::from_micros(125),
                Duration::from_micros(125),
            ]
        );
    }

    #[test]
    fn tight_spin_window_still_honors_shorter_bounds_and_stops() {
        let bound = Duration::from_micros(5);
        let mut samples = [Duration::from_micros(4), bound].into_iter();
        let end = poll_within(
            || pending_at(samples.next().expect("must expire at short bound")),
            bound,
            || false,
        )
        .unwrap();
        assert_eq!(samples.len(), 0);
        assert_eq!(end, PollEnd::Expired(bound));

        let probes = Cell::new(0);
        let end = poll_within(
            || {
                probes.set(probes.get() + 1);
                pending_at(Duration::from_micros(probes.get()))
            },
            GENEROUS,
            || probes.get() >= 2,
        )
        .unwrap();
        assert_eq!(end, PollEnd::Stopped(Duration::from_micros(2)));
    }

    #[test]
    fn peer_graph_wait_predictor_tracks_window_min_evicts_and_removes() {
        let mut pred = PeerGraphWaitPredictor::default();
        assert_eq!(pred.predict_us(0), None);
        assert_eq!(pred.predict_us(0x100), None);

        // Sub-floor durations stay None so short waits keep the fast backoff path.
        pred.record_us(0x100, 300);
        assert_eq!(pred.predict_us(0x100), None);

        // Rolling min ignores transient tail outliers.
        pred.record_us(0x200, 4_600);
        pred.record_us(0x200, 4_400);
        pred.record_us(0x200, 9_900);
        pred.record_us(0x200, 4_500);
        assert_eq!(pred.predict_us(0x200), Some(4_400));

        // Once the older minimum rotates out of the 4-sample window, the floor updates.
        pred.record_us(0x200, 4_800);
        pred.record_us(0x200, 4_700);
        assert_eq!(pred.predict_us(0x200), Some(4_500));

        // Removing a destroyed graph exec clears its stale prediction.
        pred.remove_exec(0x200);
        assert_eq!(pred.predict_us(0x200), None);

        // Fill past 16 slots and verify round-robin eviction keeps newest execs warm.
        for i in 1..=20u64 {
            pred.record_us(0x1000 + i, 2_000 + i * 100);
        }
        assert_eq!(pred.predict_us(0x1000 + 20), Some(4_000));
        assert_eq!(pred.predict_us(0x1000 + 1), None);
    }

    #[test]
    fn poll_within_predicted_honors_stop_bound_and_overrun_without_hanging() {
        // Immediate completion returns on probe 1 without sleeping.
        let probes = Cell::new(0);
        let end = poll_within_predicted(
            || {
                probes.set(probes.get() + 1);
                Ok(true)
            },
            GENEROUS,
            || false,
            Some(5_000),
        )
        .unwrap();
        assert_eq!(end, PollEnd::Done);
        assert_eq!(probes.get(), 1);

        // Stop requested during sleep body ends immediately with `PollEnd::Stopped`.
        let probes = Cell::new(0);
        let end = poll_within_predicted(
            || {
                probes.set(probes.get() + 1);
                pending_at(Duration::from_micros(1_000 * probes.get()))
            },
            GENEROUS,
            || probes.get() >= 2,
            Some(10_000),
        )
        .unwrap();
        assert_eq!(end, PollEnd::Stopped(Duration::from_micros(2_000)));

        // Bound expiration inside the landing/overrun phase returns `PollEnd::Expired(bound)`.
        let bound = Duration::from_micros(5_000);
        let mut samples = [
            Duration::from_micros(4_800), // tight-spin landing window
            Duration::from_micros(4_950), // yield landing window
            bound,
        ]
        .into_iter();
        let end = poll_within_predicted(
            || pending_at(samples.next().expect("must expire at bound")),
            bound,
            || false,
            Some(5_000),
        )
        .unwrap();
        assert_eq!(samples.len(), 0);
        assert_eq!(end, PollEnd::Expired(bound));
    }

    #[test]
    fn poll_within_predicted_reduces_multi_ms_completion_overshoot() {
        let completion = Duration::from_micros(3_500);
        let wake_target = Duration::from_micros(3_500 - PREDICTED_WAKE_MARGIN_US);
        let tight_end = wake_target + Duration::from_micros(PREDICTED_TIGHT_SPIN_US);
        let step = Duration::from_micros(5);

        // 1. Ideal timer: sleeps in <= 1 ms chunks up to `predicted - 250 us`,
        // then transitions cleanly through tight-spin and yield with zero sleeps
        // across the landing window and zero completion overshoot.
        let (end, exact) = run_with_virtual_clock(Duration::ZERO, step, step, || {
            poll_within_predicted(
                || Ok(virtual_elapsed() >= completion),
                Duration::from_secs(2),
                || false,
                Some(3_500),
            )
            .unwrap()
        });
        assert_eq!(end, PollEnd::Done);
        let exact_sleeps = exact.sleeps();
        assert_eq!(
            exact_sleeps,
            vec![
                (Duration::ZERO, PREDICTED_MAX_SLEEP_CHUNK),
                (Duration::from_micros(1_000), PREDICTED_MAX_SLEEP_CHUNK),
                (Duration::from_micros(2_000), PREDICTED_MAX_SLEEP_CHUNK),
                (Duration::from_micros(3_000), Duration::from_micros(250)),
            ],
            "body sleeps must stay <= 1 ms and stop at predicted - wake_margin"
        );
        assert!(exact_sleeps
            .iter()
            .all(|&(_, dur)| dur >= PREDICTED_MIN_SLEEP_SLICE && dur <= PREDICTED_MAX_SLEEP_CHUNK));
        assert!(exact.actions.iter().any(|&(at, action)| at >= wake_target
            && at < tight_end
            && action == WaitAction::Spin));
        assert!(exact.actions.iter().any(|&(at, action)| at >= tight_end
            && at < completion
            && action == WaitAction::Yield));
        assert!(
            exact
                .actions
                .iter()
                .all(|&(at, action)| at < wake_target || !matches!(action, WaitAction::Sleep(_))),
            "predicted wait must not sleep inside the landing window: {:?}",
            exact.actions
        );
        assert_eq!(exact.elapsed.saturating_sub(completion), Duration::ZERO);

        // 2. Realistic Linux `nanosleep` timer slack (+80 us/sleep): predicted
        // wait still wakes before completion, skips a sub-50 us final sleep in
        // favor of spinning, and beats unpredicted `poll_within` on both
        // completion overshoot and sleep syscall count.
        let slack = Duration::from_micros(80);
        let (pred_end, pred_slack) = run_with_virtual_clock(slack, step, step, || {
            poll_within_predicted(
                || Ok(virtual_elapsed() >= completion),
                Duration::from_secs(2),
                || false,
                Some(3_500),
            )
            .unwrap()
        });
        assert_eq!(pred_end, PollEnd::Done);
        let pred_sleeps = pred_slack.sleeps();
        assert_eq!(
            pred_sleeps,
            vec![
                (Duration::ZERO, PREDICTED_MAX_SLEEP_CHUNK),
                (Duration::from_micros(1_080), PREDICTED_MAX_SLEEP_CHUNK),
                (Duration::from_micros(2_160), PREDICTED_MAX_SLEEP_CHUNK),
            ],
            "sub-50 us residual before wake_target must spin rather than nanosleep"
        );
        assert_eq!(
            pred_slack.actions[3],
            (Duration::from_micros(3_240), WaitAction::Spin)
        );
        let pred_overshoot = pred_slack.elapsed.saturating_sub(completion);
        assert_eq!(pred_overshoot, Duration::ZERO);

        let (unpred_end, unpred_slack) = run_with_virtual_clock(slack, step, step, || {
            poll_within_predicted(
                || Ok(virtual_elapsed() >= completion),
                Duration::from_secs(2),
                || false,
                None,
            )
            .unwrap()
        });
        assert_eq!(unpred_end, PollEnd::Done);
        let unpred_sleeps = unpred_slack.sleeps();
        let unpred_overshoot = unpred_slack.elapsed.saturating_sub(completion);
        assert!(
            pred_overshoot < unpred_overshoot,
            "predicted overshoot {pred_overshoot:?} must be strictly below unpredicted {unpred_overshoot:?}"
        );
        assert!(
            pred_sleeps.len() < unpred_sleeps.len(),
            "predicted wait should issue fewer sleeps ({}) than unpredicted backoff ({})",
            pred_sleeps.len(),
            unpred_sleeps.len()
        );

        // 3. Real-clock causal liveness check (no scheduler-jitter upper bound):
        // exercises real `Instant::now` / `sleep` / `spin_loop` / `yield_now`.
        let real_target = Duration::from_micros(2_000);
        let started = std::time::Instant::now();
        let real_end = poll_within_predicted(
            || Ok(started.elapsed() >= real_target),
            Duration::from_secs(30),
            || false,
            Some(2_000),
        )
        .unwrap();
        assert_eq!(real_end, PollEnd::Done);
        assert!(started.elapsed() >= real_target);
    }

    #[test]
    fn poll_within_predicted_overrun_subfloor_and_short_bound_schedule() {
        let step = Duration::from_micros(25);
        let wake_target = Duration::from_micros(3_500 - PREDICTED_WAKE_MARGIN_US);
        let tight_end = wake_target + Duration::from_micros(PREDICTED_TIGHT_SPIN_US);
        let yield_end = tight_end + Duration::from_micros(PREDICTED_YIELD_SPIN_US);

        // Overrun past `yield_end`: exits spin/yield cleanly into 50 -> 100 -> 125 us
        // capped backoff rather than spinning forever or regressing to 1 ms sleeps.
        let overrun_target = Duration::from_micros(4_200);
        let (end, overrun) = run_with_virtual_clock(Duration::ZERO, step, step, || {
            poll_within_predicted(
                || Ok(virtual_elapsed() >= overrun_target),
                Duration::from_secs(2),
                || false,
                Some(3_500),
            )
            .unwrap()
        });
        assert_eq!(end, PollEnd::Done);
        let post_yield_sleeps: Vec<Duration> = overrun
            .sleeps()
            .into_iter()
            .filter(|&(at, _)| at >= yield_end)
            .map(|(_, dur)| dur)
            .collect();
        assert_eq!(
            post_yield_sleeps,
            vec![
                Duration::from_micros(50),
                Duration::from_micros(100),
                Duration::from_micros(125),
                Duration::from_micros(125),
                Duration::from_micros(125),
            ]
        );
        assert!(overrun.actions.iter().any(|&(at, action)| at >= wake_target
            && at < tight_end
            && action == WaitAction::Spin));
        assert!(overrun
            .actions
            .iter()
            .any(|&(at, action)| at >= tight_end && at < yield_end && action == WaitAction::Yield));

        // Sub-floor prediction delegates to `poll_within` (25 us spin + 50/100/125 us
        // backoff, never 1 ms chunks or yield landing).
        let short_target = Duration::from_micros(300);
        let (end, subfloor) = run_with_virtual_clock(
            Duration::ZERO,
            Duration::from_micros(5),
            Duration::from_micros(5),
            || {
                poll_within_predicted(
                    || Ok(virtual_elapsed() >= short_target),
                    Duration::from_secs(2),
                    || false,
                    Some(400),
                )
                .unwrap()
            },
        );
        assert_eq!(end, PollEnd::Done);
        assert_eq!(
            subfloor
                .sleeps()
                .into_iter()
                .map(|(_, dur)| dur)
                .collect::<Vec<_>>(),
            vec![
                Duration::from_micros(50),
                Duration::from_micros(100),
                Duration::from_micros(125),
            ]
        );
        assert!(subfloor
            .actions
            .iter()
            .all(|&(_, action)| action != WaitAction::Yield));

        // Bound shorter than predicted wake target clamps the final sleep slice
        // and expires right at `bound`.
        let short_bound = Duration::from_micros(1_500);
        let (end, bounded) = run_with_virtual_clock(Duration::ZERO, step, step, || {
            poll_within_predicted(|| Ok(false), short_bound, || false, Some(5_000)).unwrap()
        });
        assert_eq!(end, PollEnd::Expired(short_bound));
        assert_eq!(
            bounded.sleeps(),
            vec![
                (Duration::ZERO, PREDICTED_MAX_SLEEP_CHUNK),
                (Duration::from_micros(1_000), Duration::from_micros(500)),
            ]
        );
    }
}
