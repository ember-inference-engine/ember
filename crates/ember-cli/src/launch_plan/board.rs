//! The launch-plan board: the one rendezvous per step and the liveness clock.
use super::*;
use ember_cuda::SpinBudget;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Two-stage bounded adaptive spin before parking on the condvar, shaped by
/// the board's [`ember_cuda::SpinBudget`] (`EMBER_BARRIER_TIGHT_US` /
/// `EMBER_BARRIER_SPIN_US`, 25 µs / 200 µs by default):
/// 1. Tight `spin_loop` up to `spin.tight` catches lockstep arrivals on
///    dedicated TP cores in nanoseconds with zero syscalls.
/// 2. Cooperative `yield_now` up to `spin.total` avoids burning CPU on
///    oversubscribed cores while re-syncing cleanly after a brief preemption
///    instead of falling into a sustained futex-convoy loop.
///
/// The tight phase reads the clock once every `SPIN_CHECK_STRIDE` iterations.
const SPIN_CHECK_STRIDE: u32 = 32;
const INLINE_WATCH_CAP: usize = 16;

/// Cache-line padded per-rank liveness epoch preventing false sharing across
/// concurrent TP ranks calling [`ProgressClock::note`].
#[repr(align(64))]
struct PaddedEpoch(AtomicU64);

/// Cache-line padded per-rank delivery and timing slot for [`PlanBoard`].
/// Each rank owns its own 64-byte line for lock-free wake observation,
/// uncontended plan hand-off, and wait/wake microsecond recording.
#[repr(align(64))]
struct RankSlot<P> {
    delivered: Mutex<Option<(u64, Arc<P>, Instant)>>,
    ready_seq: AtomicU64,
    wait_us: AtomicU64,
    wake_us: AtomicU64,
    /// How many times this rank fell through to the board's condvar.
    /// Spin-only waits never count.
    parks: AtomicU64,
}

/// Board-level atomic fast-path counters placed on their own cache line so
/// spinning arrivals and departures avoid contending on `PlanBoard::state`.
#[repr(align(64))]
struct BoardFastState {
    /// Incremented whenever the board aborts, fails a round, or a test forces
    /// a clock/deadline event so spinning waiters re-acquire `state` at once.
    event_seq: AtomicU64,
    /// Number of ranks that have consumed the currently published round's plan.
    round_readers: AtomicUsize,
    /// Number of fast ranks currently parked on `cv` waiting for the departure
    /// barrier (`key + 1`).
    departure_parked: AtomicUsize,
}

enum WatchSlots {
    Inline([Option<(u64, Instant)>; INLINE_WATCH_CAP]),
    Heap(Vec<Option<(u64, Instant)>>),
}

impl WatchSlots {
    fn new(degree: usize) -> Self {
        if degree <= INLINE_WATCH_CAP {
            Self::Inline([None; INLINE_WATCH_CAP])
        } else {
            Self::Heap(vec![None; degree])
        }
    }

    fn as_mut_slice(&mut self, degree: usize) -> &mut [Option<(u64, Instant)>] {
        match self {
            Self::Inline(buf) => &mut buf[..degree],
            Self::Heap(buf) => buf.as_mut_slice(),
        }
    }
}

/// Per-rank liveness epochs for a plan-boundary wait.
///
/// A rank that is inside a legitimate launch (a 164k-token prefill is tens of
/// seconds of ladder work) cannot submit a report. The boundary used to treat
/// that as a 30 s wall-clock failure, so every big wave answered 500 and the
/// continuous front spent its window failing cohorts. The clock is the
/// *progress* the wait is allowed to observe instead: every rank publishes an
/// epoch at its admission, prefill and decode seams, and a waiter resets its
/// bound whenever a rank that has not reported yet advances.
///
/// A dead rank is the only rank that never advances, and the bound is only a
/// dead-rank detector: it is not a step limit. The clock is per rank, not one
/// global counter, so a busy peer cannot hide a silent one.
pub(crate) struct ProgressClock {
    epochs: Box<[PaddedEpoch]>,
}

impl ProgressClock {
    pub(crate) fn new(degree: usize) -> Arc<Self> {
        Arc::new(Self {
            epochs: (0..degree)
                .map(|_| PaddedEpoch(AtomicU64::new(0)))
                .collect(),
        })
    }

    /// Publish one unit of progress for `rank`. Out-of-range ranks are ignored
    /// (a test world can ask about a rank it no longer owns).
    pub(crate) fn note(&self, rank: usize) {
        if let Some(epoch) = self.epochs.get(rank) {
            epoch.0.fetch_add(1, Ordering::Release);
        }
    }

    /// This rank's monotonic progress epoch.
    pub(crate) fn epoch(&self, rank: usize) -> u64 {
        self.epochs
            .get(rank)
            .map_or(0, |epoch| epoch.0.load(Ordering::Acquire))
    }
}

/// One rendezvous per step for the plan. Every rank submits its report for the
/// same step and receives the same `Arc<StepPlan>`; the decision is computed
/// once, when the last report arrives, and the round is removed only after
/// every rank has read it. A rank may not start step N+1 until every rank has
/// consumed step N, which is the same departure barrier the admission
/// boundary uses.
pub(crate) struct PlanBoard<R, P> {
    degree: usize,
    timeout: Duration,
    decide: fn(&[R]) -> P,
    /// `None` keeps the historical wall-clock submission bound (the pure
    /// planner and its tests). A serving world supplies the per-rank clock, so
    /// a rank that is still admitting or prefilling resets the bound instead
    /// of being called dead.
    progress: Option<Arc<ProgressClock>>,
    /// The spin before a submission or departure wait parks.
    spin: SpinBudget,
    /// Cache-line padded per-rank delivery and wait-split slots: each rank
    /// receives its plan and writes `(wait_us, wake_us)` on its own line.
    slots: Box<[RankSlot<P>]>,
    fast: BoardFastState,
    state: Mutex<BoardState<R, P>>,
    cv: Condvar,
    #[cfg(test)]
    observed: Condvar,
}

struct BoardState<R, P> {
    aborted: Option<String>,
    /// The last round that timed out before every rank submitted. A report
    /// for this key (or an older one) gets the same typed failure; a newer key
    /// starts a fresh round. This is not `aborted`: the board stays usable.
    failed: Option<BoardFailure>,
    /// Monotonic round sequence number (`1, 2, ...`) distinguishing plan
    /// deliveries across rounds without key collisions.
    round_seq: u64,
    /// Number of waiters currently parked on `cv` waiting for the current
    /// round's plan (or for `deciding` to finish).
    parked_waiters: usize,
    /// Reusable report-slot buffer (`len == 0`, capacity `degree`) recycled
    /// between rounds to avoid per-step heap allocations.
    slots_buf: Vec<Option<R>>,
    /// Reusable decider input buffer (capacity `degree`) recycled between
    /// rounds to avoid per-step heap allocations.
    decide_buf: Vec<R>,
    /// Manual timestamps for receipts and missing-rank progress; never used
    /// as the clock for a real condvar timeout.
    #[cfg(test)]
    test_time: Option<Instant>,
    #[cfg(test)]
    progress_sample: Option<(u64, Instant)>,
    #[cfg(test)]
    expire_progress_deadline_at: Option<u64>,
    /// Make one wall-clock submission wait for this key read its deadline as
    /// passed, the way a real expiry does. Only the tests that need the
    /// expired-while-deciding window use it; a wall clock cannot express that
    /// window without racing the peers' own thread start-up.
    #[cfg(test)]
    expire_wall_deadline_at: Option<u64>,
    /// How many wall-clock submission waits the forced expiry sent through
    /// `fail_round`. A test reads it to know the waiter took that path before
    /// it lets the decider publish.
    #[cfg(test)]
    wall_deadline_expiries: usize,
    round: Option<BoardRound<R, P>>,
}

/// One timed-out round. Kept after the round's reports are dropped so every
/// rank that reaches the key late fails the same wave instead of waiting.
#[derive(Clone, Copy, Debug)]
struct BoardFailure {
    key: u64,
}

struct BoardRound<R, P> {
    seq: u64,
    key: u64,
    reports: Vec<Option<R>>,
    arrived: usize,
    /// Every rank has submitted for this round and the last arriver is running
    /// `(self.decide)(&reports)` outside the mutex. A waiter whose deadline
    /// expires while `deciding` is true must wait for the published plan rather
    /// than failing a round that has already collected all reports.
    deciding: bool,
    plan: Option<Arc<P>>,
    /// When the last report arrived and the decider produced the plan. The
    /// wait split reads it: submission -> here, and here -> the reader's wake.
    decided_at: Option<Instant>,
}

/// Ensures `round.deciding` is never left stuck if `(self.decide)(&reports)`
/// unwinds while the board mutex is unlocked.
struct DecidingGuard<'a, R, P> {
    board: &'a PlanBoard<R, P>,
    key: u64,
    armed: bool,
}

impl<R, P> Drop for DecidingGuard<'_, R, P> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.board.lock();
            if let Some(round) = state.round.as_mut().filter(|round| round.key == self.key) {
                round.deciding = false;
            }
            state
                .aborted
                .get_or_insert_with(|| "the launch plan decider panicked".to_string());
            self.board.signal_event();
            self.board.cv.notify_all();
        }
    }
}

impl<R, P> PlanBoard<R, P> {
    /// The historical wall-clock board, used by the pure planner's tests. A
    /// serving world installs [`PlanBoard::with_progress`] instead, so a rank
    /// inside a legitimate prefill is not called dead.
    #[cfg(test)]
    pub(crate) fn new(degree: usize, timeout: Duration, decide: fn(&[R]) -> P) -> Arc<Self> {
        Self::with_progress(degree, timeout, decide, None)
    }

    /// A board whose submission wait is a **no-progress** bound: a missing
    /// rank's advancing epoch resets the deadline, so a legitimate long
    /// admission or prefill is never mistaken for a dead rank. The consume
    /// (departure) wait stays wall-clock: no rank has work left to explain a
    /// late departure.
    pub(crate) fn with_progress(
        degree: usize,
        timeout: Duration,
        decide: fn(&[R]) -> P,
        progress: Option<Arc<ProgressClock>>,
    ) -> Arc<Self> {
        Self::with_spin(degree, timeout, decide, progress, SpinBudget::barrier())
    }

    /// [`Self::with_progress`] with an explicit spin budget instead of the
    /// process's `EMBER_BARRIER_*` switches.
    pub(crate) fn with_spin(
        degree: usize,
        timeout: Duration,
        decide: fn(&[R]) -> P,
        progress: Option<Arc<ProgressClock>>,
        spin: SpinBudget,
    ) -> Arc<Self> {
        Arc::new(Self {
            degree,
            timeout,
            decide,
            progress,
            spin,
            slots: (0..degree)
                .map(|_| RankSlot {
                    delivered: Mutex::new(None),
                    ready_seq: AtomicU64::new(0),
                    wait_us: AtomicU64::new(0),
                    wake_us: AtomicU64::new(0),
                    parks: AtomicU64::new(0),
                })
                .collect(),
            fast: BoardFastState {
                event_seq: AtomicU64::new(0),
                round_readers: AtomicUsize::new(0),
                departure_parked: AtomicUsize::new(0),
            },
            state: Mutex::new(BoardState {
                aborted: None,
                failed: None,
                round_seq: 0,
                parked_waiters: 0,
                slots_buf: Vec::with_capacity(degree),
                decide_buf: Vec::with_capacity(degree),
                #[cfg(test)]
                test_time: None,
                #[cfg(test)]
                progress_sample: None,
                #[cfg(test)]
                expire_progress_deadline_at: None,
                #[cfg(test)]
                expire_wall_deadline_at: None,
                #[cfg(test)]
                wall_deadline_expiries: 0,
                round: None,
            }),
            cv: Condvar::new(),
            #[cfg(test)]
            observed: Condvar::new(),
        })
    }

    #[inline]
    fn signal_event(&self) {
        self.fast.event_seq.fetch_add(1, Ordering::Release);
    }

    #[inline]
    fn record_split(&self, rank: usize, entered: Instant, decided: Instant, now: Instant) {
        if let Some(slot) = self.slots.get(rank) {
            slot.wait_us.store(
                u64::try_from(decided.saturating_duration_since(entered).as_micros())
                    .unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            slot.wake_us.store(
                u64::try_from(now.saturating_duration_since(decided).as_micros())
                    .unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
        }
    }

    fn recycle_round(&self, state: &mut BoardState<R, P>) {
        if let Some(mut old) = state.round.take() {
            old.reports.clear();
            if old.reports.capacity() >= state.slots_buf.capacity() {
                state.slots_buf = old.reports;
            }
        }
    }

    /// `rank`'s last successful report split, `(to the last rank's arrival,
    /// from that arrival to this rank's wake)`, in microseconds.
    pub(crate) fn last_wait_us(&self, rank: usize) -> (u64, u64) {
        self.slots
            .get(rank)
            .map(|slot| {
                (
                    slot.wait_us.load(Ordering::Relaxed),
                    slot.wake_us.load(Ordering::Relaxed),
                )
            })
            .unwrap_or((0, 0))
    }

    /// How many times `rank` has parked on this board's condvar since the
    /// board was built; an out-of-range rank reads 0.
    pub(crate) fn parks(&self, rank: usize) -> u64 {
        self.slots
            .get(rank)
            .map_or(0, |slot| slot.parks.load(Ordering::Relaxed))
    }

    #[inline]
    fn note_park(&self, rank: usize) {
        if let Some(slot) = self.slots.get(rank) {
            slot.parks.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn abort(&self, reason: impl Into<String>) {
        if let Ok(mut state) = self.state.lock() {
            state.aborted.get_or_insert_with(|| reason.into());
            self.signal_event();
            self.cv.notify_all();
        }
    }

    #[cfg(test)]
    pub(crate) fn is_aborted(&self) -> bool {
        self.state
            .lock()
            .map(|state| state.aborted.is_some())
            .unwrap_or(true)
    }

    #[cfg(test)]
    pub(crate) fn set_test_time(&self, now: Instant) {
        let mut state = self.lock();
        assert!(state.test_time.is_none_or(|previous| now >= previous));
        state.test_time = Some(now);
        self.signal_event();
        self.cv.notify_all();
    }

    #[cfg(test)]
    fn wait_for_observation(
        &self,
        key: u64,
        what: &str,
        observed: impl Fn(&BoardState<R, P>) -> bool,
    ) {
        let (state, _) = self
            .observed
            .wait_timeout_while(self.lock(), Duration::from_secs(30), |state| {
                !observed(state)
                    && state.aborted.is_none()
                    && state.failed.is_none_or(|failure| failure.key < key)
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert!(
            observed(&state),
            "round {key}: waiting for {what}; (key, arrivals)={:?}, failed={:?}, aborted={:?}",
            state.round.as_ref().map(|r| (r.key, r.arrived)),
            state.failed,
            state.aborted,
        );
    }

    #[cfg(test)]
    pub(crate) fn wait_for_arrivals(&self, key: u64, count: usize) {
        self.wait_for_observation(key, "rank submissions", |state| {
            state
                .round
                .as_ref()
                .is_some_and(|round| round.key == key && round.arrived >= count)
        });
    }

    /// Wait until `count` submissions of `key` are parked on the condvar.
    #[cfg(test)]
    pub(crate) fn wait_for_parked(&self, key: u64, count: usize) {
        self.wait_for_observation(key, "parked submissions", |state| {
            state.parked_waiters >= count
        });
    }

    #[cfg(test)]
    pub(crate) fn wait_for_progress_sample(&self, key: u64, now: Instant) {
        self.wait_for_observation(key, "a live missing-rank sample", |state| {
            state.progress_sample == Some((key, now))
        });
    }

    /// Make the first no-progress deadline check for `key` see an expired clock.
    #[cfg(test)]
    pub(crate) fn expire_progress_deadline_at(&self, key: u64) {
        self.lock().expire_progress_deadline_at = Some(key);
        self.signal_event();
        self.cv.notify_all();
    }

    /// Make the next wall-clock submission wait for `key` read its deadline as
    /// passed, so it enters `fail_round` exactly as a real expiry does. Wakes
    /// the wait in case it is already parked on the condvar.
    #[cfg(test)]
    pub(crate) fn expire_wall_deadline_at(&self, key: u64) {
        self.lock().expire_wall_deadline_at = Some(key);
        self.signal_event();
        self.cv.notify_all();
    }

    /// How many wall-clock submission waits the forced expiry has moved into
    /// `fail_round`.
    #[cfg(test)]
    pub(crate) fn wall_deadline_expiries(&self) -> usize {
        self.lock().wall_deadline_expiries
    }

    /// The round a stuck world is waiting on: its key and the ranks whose
    /// report it has not received yet. `None` when no round is installed.
    /// SIM4's hang watchdog prints this next to each rank's last gate entry, so
    /// a bounded failure names the ranks that never arrived.
    #[cfg(test)]
    pub(crate) fn pending_round(&self) -> Option<(u64, Vec<usize>)> {
        let state = self.lock();
        let round = state.round.as_ref()?;
        if round.deciding || round.plan.is_some() {
            return Some((round.key, Vec::new()));
        }
        let missing = round
            .reports
            .iter()
            .enumerate()
            .filter(|(_, report)| report.is_none())
            .map(|(rank, _)| rank)
            .collect();
        Some((round.key, missing))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BoardState<R, P>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn aborted(&self, state: &BoardState<R, P>) -> Option<anyhow::Error> {
        state
            .aborted
            .as_ref()
            .map(|reason| anyhow::anyhow!("the launch plan aborted: {reason}"))
    }

    /// The one typed failure every rank answers for a timed-out round.
    fn timed_out(failure: BoardFailure) -> anyhow::Error {
        anyhow::Error::new(PlanTimeout { key: failure.key })
    }

    /// Submit `report` for `key` and return the plan every rank receives.
    pub(crate) fn report(&self, rank: usize, key: u64, report: R) -> anyhow::Result<Arc<P>> {
        if rank >= self.degree {
            anyhow::bail!("rank {rank} is outside the {}-rank plan board", self.degree);
        }
        let entered = Instant::now();
        let deadline = entered + self.timeout;
        let mut state = self.lock();
        #[cfg(test)]
        let entered = state.test_time.unwrap_or(entered);
        // The logical stall window may be tiny. Keep the real departure
        // barrier bounded by a hang watchdog, not by that fixture duration.
        #[cfg(test)]
        let deadline = if state.test_time.is_some() {
            Instant::now() + Duration::from_secs(30)
        } else {
            deadline
        };
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            // A round that timed out stays failed: a rank that reaches the key
            // late (or is one wave behind) fails that wave typed instead of
            // waiting out a second timeout. A newer key is a fresh round; the
            // record is a high-water mark and is not cleared, so ranks that
            // are several waves behind keep converging one key at a time.
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            match state.round.as_ref().map(|round| round.key) {
                Some(current) if current == key => break,
                Some(current) if key == current.saturating_add(1) => {
                    let drained = state.round.as_ref().is_some_and(|round| {
                        round.plan.is_some()
                            && self.fast.round_readers.load(Ordering::Acquire) >= self.degree
                    });
                    if drained {
                        self.recycle_round(&mut state);
                        continue;
                    }
                    let can_spin = state.round.as_ref().is_some_and(|r| r.plan.is_some())
                        && !self.timeout.is_zero()
                        && !self.spin.is_zero();
                    #[cfg(test)]
                    let can_spin = can_spin && state.test_time.is_none();
                    if can_spin {
                        let start_event = self.fast.event_seq.load(Ordering::Acquire);
                        drop(state);
                        let now = Instant::now();
                        let tight_until = (now + self.spin.tight).min(deadline);
                        let spin_until = (now + self.spin.total).min(deadline);
                        let mut iter = 0u32;
                        let mut yielding = false;
                        while self.fast.round_readers.load(Ordering::Acquire) < self.degree
                            && self.fast.event_seq.load(Ordering::Acquire) == start_event
                        {
                            if yielding {
                                if Instant::now() >= spin_until {
                                    break;
                                }
                                std::thread::yield_now();
                            } else {
                                iter = iter.wrapping_add(1);
                                if (iter & (SPIN_CHECK_STRIDE - 1)) == 0 {
                                    let t = Instant::now();
                                    if t >= spin_until {
                                        break;
                                    }
                                    if t >= tight_until {
                                        yielding = true;
                                        std::thread::yield_now();
                                        continue;
                                    }
                                }
                                std::hint::spin_loop();
                            }
                        }
                        state = self.lock();
                        let drained = state.round.as_ref().is_some_and(|round| {
                            round.key == current
                                && round.plan.is_some()
                                && self.fast.round_readers.load(Ordering::Acquire) >= self.degree
                        });
                        if drained {
                            self.recycle_round(&mut state);
                            continue;
                        }
                        if self.aborted(&state).is_some()
                            || state.round.as_ref().map(|r| r.key) != Some(current)
                        {
                            continue;
                        }
                    }
                    self.fast.departure_parked.fetch_add(1, Ordering::SeqCst);
                    let drained_now = state.round.as_ref().is_some_and(|round| {
                        round.key == current
                            && round.plan.is_some()
                            && self.fast.round_readers.load(Ordering::SeqCst) >= self.degree
                    });
                    if drained_now {
                        self.fast.departure_parked.fetch_sub(1, Ordering::SeqCst);
                        self.recycle_round(&mut state);
                        continue;
                    }
                    let waited =
                        self.wait(state, rank, deadline, "every rank to consume the step plan");
                    self.fast.departure_parked.fetch_sub(1, Ordering::SeqCst);
                    state = waited?;
                }
                Some(current) if key < current => {
                    // A plan is a per-step decision: a rank that asks for a
                    // consumed step has left the lockstep the serving loop
                    // guarantees. Fail typed instead of handing it a plan for
                    // another step.
                    let reason = format!(
                        "rank {rank} asked for plan step {key} after the world consumed it; \
                         a rank fell behind a consumed step"
                    );
                    state.aborted.get_or_insert(reason.clone());
                    self.signal_event();
                    self.cv.notify_all();
                    anyhow::bail!(reason);
                }
                Some(current) => {
                    let reason = format!(
                        "rank {rank} called the plan board step {key} while the world was at \
                         step {current}; a rank skipped a plan boundary"
                    );
                    state.aborted.get_or_insert(reason.clone());
                    self.signal_event();
                    self.cv.notify_all();
                    anyhow::bail!(reason);
                }
                None => {
                    let mut reports = std::mem::take(&mut state.slots_buf);
                    reports.clear();
                    reports.resize_with(self.degree, || None);
                    state.round_seq = state.round_seq.wrapping_add(1).max(1);
                    let seq = state.round_seq;
                    self.fast.round_readers.store(0, Ordering::Release);
                    state.round = Some(BoardRound {
                        seq,
                        key,
                        reports,
                        arrived: 0,
                        deciding: false,
                        plan: None,
                        decided_at: None,
                    });
                    break;
                }
            }
        }
        let round_seq: u64;
        let to_decide: Option<Vec<R>> = {
            let mut decide_buf = std::mem::take(&mut state.decide_buf);
            let round = state.round.as_mut().expect("a round for this key");
            round_seq = round.seq;
            if round.plan.is_some() || round.deciding {
                state.decide_buf = decide_buf;
                let reason =
                    format!("rank {rank} submitted plan step {key} after the world decided it");
                state.aborted.get_or_insert(reason.clone());
                self.signal_event();
                self.cv.notify_all();
                anyhow::bail!(reason);
            }
            if round.reports[rank].is_some() {
                state.decide_buf = decide_buf;
                // A second submission would double-count the arrival and leave
                // another slot empty, so the decision would panic on a missing
                // report. Refuse it while the plan is still undecided.
                let reason = format!(
                    "rank {rank} submitted plan step {key} twice before the world decided it"
                );
                state.aborted.get_or_insert(reason.clone());
                self.signal_event();
                self.cv.notify_all();
                anyhow::bail!(reason);
            }
            round.reports[rank] = Some(report);
            round.arrived += 1;
            if round.arrived == self.degree {
                round.deciding = true;
                decide_buf.clear();
                decide_buf.reserve(self.degree);
                for slot in &mut round.reports {
                    decide_buf.push(slot.take().expect("every rank reported"));
                }
                round.reports.clear();
                Some(decide_buf)
            } else {
                state.decide_buf = decide_buf;
                None
            }
        };
        #[cfg(test)]
        self.observed.notify_all();
        #[cfg(test)]
        let mut sim4_prechecked = false;
        if let Some(mut reports) = to_decide {
            drop(state);
            let mut guard = DecidingGuard {
                board: self,
                key,
                armed: true,
            };
            let plan = Arc::new((self.decide)(&reports));
            reports.clear();
            state = self.lock();
            guard.armed = false;
            state.decide_buf = reports;
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            let decided = Instant::now();
            #[cfg(test)]
            let decided = state.test_time.unwrap_or(decided);
            let mut published = false;
            if let Some(round) = state.round.as_mut().filter(|round| round.key == key) {
                round.decided_at = Some(decided);
                round.plan = Some(Arc::clone(&plan));
                round.deciding = false;
                published = true;
            }
            if published {
                // Count this decider rank before delivering to peers so a
                // spinning peer that completes immediately sees the true count.
                self.fast.round_readers.store(1, Ordering::Release);
                for r in 0..self.degree {
                    if r != rank {
                        *self.slots[r]
                            .delivered
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) =
                            Some((key, Arc::clone(&plan), decided));
                    }
                }
                let wake_cv = state.parked_waiters > 0
                    || (self.degree <= 1 && self.fast.departure_parked.load(Ordering::SeqCst) > 0);
                let now = Instant::now();
                #[cfg(test)]
                let now = state.test_time.unwrap_or(now);
                drop(state);
                // Publish `ready_seq` after releasing `state` so spinning peers
                // wake into an already-unlocked board for `key + 1`.
                for r in 0..self.degree {
                    if r != rank {
                        self.slots[r].ready_seq.store(round_seq, Ordering::Release);
                    }
                }
                if wake_cv {
                    self.cv.notify_all();
                }
                self.record_split(rank, entered, decided, now);
                return Ok(plan);
            }
            self.cv.notify_all();
        } else {
            let allow_spin = !self.timeout.is_zero();
            #[cfg(test)]
            let allow_spin = allow_spin && state.test_time.is_none();
            #[cfg(test)]
            if allow_spin && self.progress.is_some() {
                sim4_prechecked = true;
                if crate::serve::sim4::clock_deadline_passed(entered, deadline) {
                    state = self.fail_round(state, rank, key)?;
                }
            }
            if allow_spin
                && !self.spin.is_zero()
                && state
                    .round
                    .as_ref()
                    .is_some_and(|round| round.key == key && round.plan.is_none())
            {
                let start_event = self.fast.event_seq.load(Ordering::Acquire);
                drop(state);
                let now = Instant::now();
                let tight_until = (now + self.spin.tight).min(deadline);
                let spin_until = (now + self.spin.total).min(deadline);
                let mut iter = 0u32;
                let mut yielding = false;
                loop {
                    if self.slots[rank].ready_seq.load(Ordering::Acquire) == round_seq {
                        let delivered = self.slots[rank]
                            .delivered
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .take();
                        if let Some((dkey, plan, decided)) = delivered {
                            debug_assert_eq!(dkey, key);
                            let now = Instant::now();
                            let prev = self.fast.round_readers.fetch_add(1, Ordering::SeqCst);
                            if prev + 1 >= self.degree
                                && self.fast.departure_parked.load(Ordering::SeqCst) > 0
                            {
                                let _guard = self.lock();
                                self.cv.notify_all();
                            }
                            self.record_split(rank, entered, decided, now);
                            return Ok(plan);
                        }
                    }
                    if self.fast.event_seq.load(Ordering::Acquire) != start_event {
                        break;
                    }
                    if yielding {
                        if Instant::now() >= spin_until {
                            break;
                        }
                        std::thread::yield_now();
                    } else {
                        iter = iter.wrapping_add(1);
                        if (iter & (SPIN_CHECK_STRIDE - 1)) == 0 {
                            let t = Instant::now();
                            if t >= spin_until {
                                break;
                            }
                            if t >= tight_until {
                                yielding = true;
                                std::thread::yield_now();
                                continue;
                            }
                        }
                        std::hint::spin_loop();
                    }
                }
                state = self.lock();
            }
        }
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            // A decided round is never failed (see `fail_round`), so this
            // test must come first: a rank whose deadline expired while the
            // decider ran reacquires the mutex with the plan already
            // published and must read the plan like every peer, not the
            // failure record a stale waiter could have left for the key.
            let ready = state
                .round
                .as_ref()
                .filter(|round| round.key == key)
                .and_then(|round| {
                    round
                        .plan
                        .as_ref()
                        .map(|p| (Arc::clone(p), round.decided_at))
                });
            if let Some((plan, decided_at)) = ready {
                // Drain the per-rank delivery slot so no stale Arc lingers.
                let delivered = self.slots[rank]
                    .delivered
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .take();
                let (plan, decided) = match delivered {
                    Some((dkey, p, d)) if dkey == key => (p, d),
                    _ => {
                        let now = Instant::now();
                        #[cfg(test)]
                        let now = state.test_time.unwrap_or(now);
                        (plan, decided_at.unwrap_or(now))
                    }
                };
                let now = Instant::now();
                #[cfg(test)]
                let now = state.test_time.unwrap_or(now);
                let prev = self.fast.round_readers.fetch_add(1, Ordering::SeqCst);
                if prev + 1 >= self.degree && self.fast.departure_parked.load(Ordering::SeqCst) > 0
                {
                    self.cv.notify_all();
                }
                drop(state);
                self.record_split(rank, entered, decided, now);
                return Ok(plan);
            }
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            // This rank has submitted; the only thing left is another rank's
            // report. A deadline here is a wave-scoped failure: drop the
            // undecided round so it cannot be planned from a partial set, then
            // answer this round's timeout to every rank that reaches it.
            #[cfg(test)]
            {
                state = self.wait_for_plan(state, rank, deadline, key, &mut sim4_prechecked)?;
            }
            #[cfg(not(test))]
            {
                state = self.wait_for_plan(state, rank, deadline, key)?;
            }
        }
    }

    /// Wait for the last report of an undecided round.
    ///
    /// Unlike [`PlanBoard::wait`], a deadline here does not abort the board:
    /// the round is a wave decision, and a wave may fail without taking the
    /// world with it. The next key is a fresh round.
    ///
    /// With a [`ProgressClock`] the bound is a **no-progress** bound, not a
    /// wall clock. A rank that has not reported yet is expected to be doing
    /// real work (parsing a 164k-token cohort, admitting its lanes, running a
    /// prefill ladder); every epoch it publishes resets its own deadline. Only
    /// a rank that publishes nothing for `timeout` is dead. The watch is per
    /// rank, so a busy missing rank cannot hide a silent one. Without a clock
    /// the historical wall-clock deadline is kept, which is what the pure
    /// planner and its tests use.
    fn wait_for_plan<'a>(
        &self,
        guard: std::sync::MutexGuard<'a, BoardState<R, P>>,
        rank: usize,
        deadline: Instant,
        key: u64,
        #[cfg(test)] sim4_prechecked: &mut bool,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        if self.progress.is_some() {
            #[cfg(test)]
            {
                self.wait_for_progress_plan(guard, rank, key, sim4_prechecked)
            }
            #[cfg(not(test))]
            {
                self.wait_for_progress_plan(guard, rank, key)
            }
        } else {
            self.wait_for_wall_plan(guard, rank, deadline, key)
        }
    }

    /// The historical submission wait: one wall-clock deadline for the whole
    /// round. Used only by a board with no [`ProgressClock`].
    fn wait_for_wall_plan<'a>(
        &self,
        mut state: std::sync::MutexGuard<'a, BoardState<R, P>>,
        rank: usize,
        deadline: Instant,
        key: u64,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            if state
                .round
                .as_ref()
                .is_some_and(|round| round.key == key && round.plan.is_some())
            {
                return Ok(state);
            }
            // The forced expiry is the test-side stand-in for `now >= deadline`:
            // same `fail_round`, no dependence on how late a peer thread starts.
            #[cfg(test)]
            if state
                .expire_wall_deadline_at
                .take_if(|target| *target == key)
                .is_some()
            {
                state.wall_deadline_expiries += 1;
                self.observed.notify_all();
                return self.fail_round(state, rank, key);
            }
            let now = Instant::now();
            if now >= deadline {
                return self.fail_round(state, rank, key);
            }
            state.parked_waiters += 1;
            self.note_park(rank);
            #[cfg(test)]
            self.observed.notify_all();
            let (mut next, timed) = self
                .cv
                .wait_timeout(state, deadline - now)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            next.parked_waiters -= 1;
            state = next;
            if timed.timed_out() && Instant::now() >= deadline {
                return self.fail_round(state, rank, key);
            }
        }
    }

    /// A submission wait bounded by each missing rank's own progress.
    ///
    /// A rank is watched only while its report is missing. Its first observed
    /// epoch starts a full stall window; every later epoch restarts that rank's
    /// window. Any watched rank whose window expires is a dead rank and fails
    /// the wave typed. Ranks that arrive are dropped from the watch, so their
    /// continued work cannot extend a peer's window.
    fn wait_for_progress_plan<'a>(
        &self,
        mut state: std::sync::MutexGuard<'a, BoardState<R, P>>,
        rank: usize,
        key: u64,
        #[cfg(test)] sim4_prechecked: &mut bool,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        /// How often a progress-aware wait samples the missing ranks. A dead
        /// rank is therefore detected within one poll of the stall bound; the
        /// poll adds no latency to a report arrival (the condvar wakes first).
        const PROGRESS_POLL: Duration = Duration::from_millis(50);
        let mut watch_slots = WatchSlots::new(self.degree);
        let watched = watch_slots.as_mut_slice(self.degree);
        loop {
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            if state
                .round
                .as_ref()
                .is_some_and(|round| round.key == key && round.plan.is_some())
            {
                return Ok(state);
            }
            // The round this call is waiting for is gone (dropped by a failure
            // record this waiter has not read) or a newer key took its place.
            // Failing this key typed is the same answer `fail_round` would have
            // recorded; it never drops the newer round.
            if state.round.as_ref().is_none_or(|round| round.key != key) {
                return self.fail_round(state, rank, key);
            }
            let now = Instant::now();
            #[cfg(test)]
            let now = state.test_time.unwrap_or(now);
            let mut next: Option<Instant> = None;
            if let (Some(clock), Some(round)) = (
                self.progress.as_ref(),
                state.round.as_ref().filter(|round| round.key == key),
            ) {
                if round.reports.is_empty() {
                    for slot in watched.iter_mut() {
                        *slot = None;
                    }
                } else {
                    for (rank, report) in round.reports.iter().enumerate() {
                        if report.is_some() {
                            watched[rank] = None;
                            continue;
                        }
                        let epoch = clock.epoch(rank);
                        let deadline = match watched[rank] {
                            Some((observed, dl)) if observed == epoch => {
                                if now >= dl {
                                    return self.fail_round(state, rank, key);
                                }
                                dl
                            }
                            _ => {
                                let dl = now + self.timeout;
                                watched[rank] = Some((epoch, dl));
                                dl
                            }
                        };
                        next = Some(match next {
                            Some(cur) => cur.min(deadline),
                            None => deadline,
                        });
                    }
                }
            }
            // A round with no missing rank is decided by the time the caller
            // re-reads it; a short wait keeps this loop from spinning when the
            // decision arrives through the condvar.
            let Some(next) = next else {
                state.parked_waiters += 1;
                self.note_park(rank);
                let (mut next_state, _) = self
                    .cv
                    .wait_timeout(state, PROGRESS_POLL)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                next_state.parked_waiters -= 1;
                state = next_state;
                continue;
            };
            // SIM4 can make one rank read its own settle deadline as passed;
            // the stored deadlines stay on the real clock and the wave still
            // fails typed through `fail_round`.
            #[cfg(test)]
            let deadline_passed = state
                .expire_progress_deadline_at
                .take_if(|target| *target == key)
                .is_some()
                || if std::mem::take(sim4_prechecked) {
                    now >= next
                } else {
                    crate::serve::sim4::clock_deadline_passed(now, next)
                };
            #[cfg(not(test))]
            let deadline_passed = now >= next;
            if deadline_passed {
                return self.fail_round(state, rank, key);
            }
            #[cfg(test)]
            if state.test_time.is_some() {
                state.progress_sample = Some((key, now));
                self.observed.notify_all();
                state.parked_waiters += 1;
                self.note_park(rank);
                let (mut next_state, stalled) = self
                    .cv
                    .wait_timeout(state, Duration::from_secs(30))
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                next_state.parked_waiters -= 1;
                assert!(
                    !stalled.timed_out(),
                    "round {key}: manual clock stalled; watched={watched:?}"
                );
                state = next_state;
                continue;
            }
            state.parked_waiters += 1;
            self.note_park(rank);
            let (mut next_state, _) = self
                .cv
                .wait_timeout(state, (next - now).min(PROGRESS_POLL))
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            next_state.parked_waiters -= 1;
            state = next_state;
        }
    }

    /// Fail one undecided round without poisoning the board.
    ///
    /// A round the decider published while this waiter's deadline expired is
    /// **decided**: the guard is returned so the caller's read loop takes the
    /// same plan every peer takes. Failing it would make one rank answer
    /// `PlanTimeout` for a key another rank launches, which is the per-key
    /// desync the board exists to prevent. Only an undecided round is dropped
    /// (a plan from partial reports would be a decision missing a rank), the
    /// failure is recorded for this key so late arrivals fail the same wave,
    /// and every waiter is woken. The board keeps serving the next key;
    /// `aborted` is reserved for a rank that dies or a decision that was
    /// consumed by only part of the world.
    fn fail_round<'a>(
        &self,
        mut state: std::sync::MutexGuard<'a, BoardState<R, P>>,
        rank: usize,
        key: u64,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        // Once every rank has submitted, `round.deciding` stays true while the
        // decider runs outside the mutex and turns into `round.plan.is_some()`
        // before notifying. A waiter whose deadline expired in that window
        // waits for the decision to publish instead of failing a collected
        // round, so every rank reads the same plan.
        while state.aborted.is_none()
            && state
                .round
                .as_ref()
                .is_some_and(|round| round.key == key && round.deciding)
        {
            state.parked_waiters += 1;
            self.note_park(rank);
            state = self
                .cv
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.parked_waiters -= 1;
        }
        if let Some(error) = self.aborted(&state) {
            return Err(error);
        }
        if state
            .round
            .as_ref()
            .is_some_and(|round| round.key == key && round.plan.is_some())
        {
            return Ok(state);
        }
        if state.round.as_ref().is_some_and(|round| round.key == key) {
            self.recycle_round(&mut state);
        }
        // Keep the record monotone: a waiter starved across a newer key's
        // failure must not reopen an older key that an earlier peer already
        // failed (the peers advanced their per-rank keys, so that round could
        // never complete). The record is a high-water mark.
        state.failed = Some(match state.failed {
            Some(previous) if previous.key > key => previous,
            _ => BoardFailure { key },
        });
        #[cfg(test)]
        self.observed.notify_all();
        self.signal_event();
        self.cv.notify_all();
        Err(Self::timed_out(BoardFailure { key }))
    }

    fn wait<'a>(
        &self,
        guard: std::sync::MutexGuard<'a, BoardState<R, P>>,
        rank: usize,
        deadline: Instant,
        what: &str,
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        let now = Instant::now();
        if now >= deadline {
            let reason = format!(
                "the launch plan board timed out after {:?} waiting for {what}",
                self.timeout
            );
            let mut state = guard;
            state.aborted.get_or_insert_with(|| reason.clone());
            self.signal_event();
            self.cv.notify_all();
            anyhow::bail!(reason);
        }
        self.note_park(rank);
        let (state, timed) = self
            .cv
            .wait_timeout(guard, deadline - now)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if timed.timed_out() {
            let reason = format!(
                "the launch plan board timed out after {:?} waiting for {what}",
                self.timeout
            );
            let mut state = state;
            state.aborted.get_or_insert_with(|| reason.clone());
            self.signal_event();
            self.cv.notify_all();
            anyhow::bail!(reason);
        }
        Ok(state)
    }
}

/// The step board: one rendezvous per decode step, carrying the wave's
/// admission decision on step 0 and every later step's lane decision.
pub(crate) type StepBoard = PlanBoard<StepReport, StepPlan>;

#[cfg(test)]
mod board_tests {
    use super::*;
    use std::sync::{Barrier, LazyLock, OnceLock};

    /// Running `(self.decide)(&reports)` outside the board mutex must allow
    /// concurrent board state inspection without blocking on the decider.
    #[test]
    fn board_runs_decider_outside_mutex() {
        static ENTERED: OnceLock<Barrier> = OnceLock::new();
        static RELEASE: OnceLock<Barrier> = OnceLock::new();
        let entered = ENTERED.get_or_init(|| Barrier::new(2));
        let release = RELEASE.get_or_init(|| Barrier::new(2));
        fn gated_decide(reports: &[u64]) -> u64 {
            ENTERED.get().expect("barrier").wait();
            RELEASE.get().expect("barrier").wait();
            reports.iter().sum()
        }
        let board: Arc<PlanBoard<u64, u64>> =
            PlanBoard::new(2, Duration::from_secs(5), gated_decide);
        let t0 = {
            let b = Arc::clone(&board);
            std::thread::spawn(move || b.report(0, 1, 10))
        };
        let t1 = {
            let b = Arc::clone(&board);
            std::thread::spawn(move || b.report(1, 1, 20))
        };
        entered.wait();
        assert!(!board.is_aborted());
        assert_eq!(board.pending_round(), Some((1, Vec::new())));
        release.wait();
        assert_eq!(*t0.join().unwrap().unwrap(), 30);
        assert_eq!(*t1.join().unwrap().unwrap(), 30);
    }

    /// A waiter whose wall-clock deadline expires while `(self.decide)` is
    /// running outside the mutex must wait for the published plan rather than
    /// failing a round that already collected every rank's report.
    ///
    #[test]
    fn board_does_not_fail_round_whose_decider_is_in_flight() {
        static ENTERED: LazyLock<Barrier> = LazyLock::new(|| Barrier::new(2));
        static RELEASE: LazyLock<Barrier> = LazyLock::new(|| Barrier::new(2));
        fn gated_decide(reports: &[u64]) -> u64 {
            if reports == [11, 19] {
                ENTERED.wait();
                RELEASE.wait();
            }
            reports.iter().sum()
        }
        let board: Arc<PlanBoard<u64, u64>> =
            PlanBoard::new(2, Duration::from_secs(30), gated_decide);
        let t0 = {
            let b = Arc::clone(&board);
            std::thread::spawn(move || b.report(0, 1, 11))
        };
        let t1 = {
            let b = Arc::clone(&board);
            std::thread::spawn(move || b.report(1, 1, 19))
        };
        // Both reports are in and the last arriver is inside `decide`.
        ENTERED.wait();
        assert_eq!(board.pending_round(), Some((1, Vec::new())));
        // Expire the waiting rank's deadline. It must take the `fail_round`
        // path and park on `deciding`; dropping the collected round here is
        // what would answer `PlanTimeout` while the peer launches the step.
        board.expire_wall_deadline_at(1);
        board.wait_for_observation(1, "the waiter's forced expiry", |state| {
            state.wall_deadline_expiries == 1
        });
        // The waiter is inside `fail_round`; now let the decision publish.
        RELEASE.wait();
        assert_eq!(*t0.join().unwrap().unwrap(), 30);
        assert_eq!(*t1.join().unwrap().unwrap(), 30);
        assert!(!board.is_aborted());

        // Reading the collected round after expiry counts as a departure:
        // both ranks can consume the next key without stranding a reader.
        let peer = {
            let b = Arc::clone(&board);
            std::thread::spawn(move || b.report(0, 2, 23))
        };
        let next = board.report(1, 2, 17).expect("round 2 plans");
        assert_eq!(*next, 40);
        assert!(Arc::ptr_eq(&next, &peer.join().unwrap().unwrap()));
    }

    /// If `(self.decide)` unwinds while the board mutex is unlocked, the guard
    /// aborts the board and wakes waiting peers instead of stranding them.
    #[test]
    fn board_decider_panic_aborts_and_wakes_peers() {
        fn panicking_decide(_reports: &[u64]) -> u64 {
            panic!("intentional test panic");
        }
        let board: Arc<PlanBoard<u64, u64>> =
            PlanBoard::new(2, Duration::from_secs(5), panicking_decide);
        let t0 = {
            let b = Arc::clone(&board);
            std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.report(0, 1, 10)))
            })
        };
        let t1 = {
            let b = Arc::clone(&board);
            std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.report(1, 1, 20)))
            })
        };
        let r0 = t0.join().unwrap();
        let r1 = t1.join().unwrap();
        let (panicked, peer_err) = match (r0, r1) {
            (Err(_), Ok(Err(err))) | (Ok(Err(err)), Err(_)) => (true, err),
            other => panic!("expected one decider panic and one aborted peer, got {other:?}"),
        };
        assert!(panicked);
        assert!(
            peer_err.to_string().contains("decider panicked"),
            "{peer_err}"
        );
        assert!(board.is_aborted());
    }

    /// Exercises the lock-free spin path, buffer reuse across rounds,
    /// pre-lock departure spin, condvar fallback past the 200 µs default budget
    /// with `ProgressClock`, and the `WatchSlots::Heap` path (`degree > 16`).
    #[test]
    fn four_rank_spin_departure_and_parked_fallback_preserve_exact_parity() {
        fn sum_reports(reports: &[u64]) -> u64 {
            reports.iter().sum()
        }
        let clock = ProgressClock::new(4);
        let board = PlanBoard::with_progress(
            4,
            Duration::from_secs(5),
            sum_reports,
            Some(Arc::clone(&clock)),
        );
        // 1. Lockstep fast path across 500 rounds (spin + buffer reuse + departure hint).
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let b = Arc::clone(&board);
                let c = Arc::clone(&clock);
                s.spawn(move || {
                    for step in 1..=500u64 {
                        c.note(rank);
                        let plan = b.report(rank, step, step * 10 + rank as u64).unwrap();
                        assert_eq!(*plan, step * 40 + 6);
                    }
                });
            }
        });
        // 2. Delayed arrival past the 200 µs default budget forces `wait_for_progress_plan`
        //    condvar park + wake across all waiting peers.
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let b = Arc::clone(&board);
                let c = Arc::clone(&clock);
                s.spawn(move || {
                    if rank == 3 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    c.note(rank);
                    let plan = b.report(rank, 501, 100 + rank as u64).unwrap();
                    assert_eq!(*plan, 406);
                });
            }
        });
        let (wait_us, _) = board.last_wait_us(0);
        assert!(
            wait_us >= 500,
            "expected >= 500 us wait on delayed rank, got {wait_us}"
        );

        // 3. `degree > INLINE_WATCH_CAP` exercises `WatchSlots::Heap` fallback.
        let wide_clock = ProgressClock::new(20);
        let wide_board = PlanBoard::with_progress(
            20,
            Duration::from_secs(5),
            sum_reports,
            Some(Arc::clone(&wide_clock)),
        );
        std::thread::scope(|s| {
            for rank in 0..20usize {
                let b = Arc::clone(&wide_board);
                let c = Arc::clone(&wide_clock);
                s.spawn(move || {
                    if rank == 19 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    c.note(rank);
                    let plan = b.report(rank, 1, rank as u64).unwrap();
                    assert_eq!(*plan, (0..20u64).sum::<u64>());
                });
            }
        });
    }

    /// A late peer inside an explicit spin budget never parks the early
    /// submitter; with a zero budget the early submitter parks at once. The
    /// budget is a constructor argument, so the test reads no environment.
    #[test]
    fn a_spin_budget_decides_whether_an_early_submitter_parks() {
        fn sum_reports(reports: &[u64]) -> u64 {
            reports.iter().sum()
        }
        let long = SpinBudget::from_us(25, 30_000_000);
        let board = PlanBoard::with_spin(2, Duration::from_secs(5), sum_reports, None, long);
        std::thread::scope(|s| {
            let early = s.spawn(|| board.report(0, 1, 1));
            std::thread::sleep(Duration::from_millis(2));
            assert_eq!(*board.report(1, 1, 2).unwrap(), 3);
            assert_eq!(*early.join().unwrap().unwrap(), 3);
        });
        assert_eq!((board.parks(0), board.parks(1)), (0, 0));

        let zero = SpinBudget::from_us(25, 0);
        let board = PlanBoard::with_spin(2, Duration::from_secs(5), sum_reports, None, zero);
        std::thread::scope(|s| {
            let early = s.spawn(|| board.report(0, 1, 1));
            board.wait_for_parked(1, 1);
            assert_eq!(*board.report(1, 1, 2).unwrap(), 3);
            assert_eq!(*early.join().unwrap().unwrap(), 3);
        });
        // At least one park: a spurious futex wake re-parks and counts again.
        assert!(board.parks(0) >= 1, "the early submitter parked");
        assert_eq!(board.parks(1), 0, "the last arrival never parks");
        assert_eq!(board.parks(9), 0, "an out-of-range rank reads 0");
    }
}
