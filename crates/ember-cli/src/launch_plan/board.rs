//! The launch-plan board: the one rendezvous per step and the liveness clock.
use super::*;
use ember_cuda::SpinBudget;
use std::cell::UnsafeCell;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Two-stage bounded adaptive spin before parking on the condvar, shaped by
/// the board's [`ember_cuda::SpinBudget`] (200 µs tight / 1 ms total):
/// 1. Tight `spin_loop` up to `spin.tight` catches lockstep arrivals on
///    dedicated TP cores in nanoseconds with zero syscalls.
/// 2. Cooperative `yield_now` up to `spin.total` avoids burning CPU on
///    oversubscribed cores while re-syncing cleanly after a brief preemption
///    instead of falling into a sustained futex-convoy loop.
///
/// The tight phase reads the clock once every `SPIN_CHECK_STRIDE` iterations.
const SPIN_CHECK_STRIDE: u32 = 32;
const INLINE_WATCH_CAP: usize = 16;

/// Lock-free 2-bank fast-path word layout (`BoardFastState::word`):
/// - `0`: slow path (`PlanBoard::state` owns all rounds).
/// - Non-zero: active lock-free fast path for `key = word & FAST_KEY_MASK`
///   using bank `(key & 1) as usize`:
///   - bit 63: `FAST_FLAG_RELEASING` (last reader is resetting the finished bank)
///   - bit 62: `FAST_FLAG_SEALED` (`seal_fast_locked` is harvesting the bank)
///   - bit 61: `FAST_FLAG_ACTIVE` (always 1 when active)
///   - bits `[60:0]`: active round key (`0..=MAX_FAST_KEY`).
const FAST_KEY_MASK: u64 = (1u64 << 61) - 1;
const MAX_FAST_KEY: u64 = FAST_KEY_MASK - 1;
const FAST_FLAG_ACTIVE: u64 = 1u64 << 61;
const FAST_FLAG_SEALED: u64 = 1u64 << 62;
const FAST_FLAG_RELEASING: u64 = 1u64 << 63;

const BANK_SEALED: usize = 1usize << (usize::BITS - 1);
const BANK_COUNT_MASK: usize = !BANK_SEALED;

const SLOT_EMPTY: u8 = 0;
const SLOT_WRITING: u8 = 1;
const SLOT_READY: u8 = 2;
const SLOT_SEALED: u8 = 3;

const PLAN_PENDING: u8 = 0;
const PLAN_FAST_READY: u8 = 1;
const PLAN_ESCALATED: u8 = 2;

#[inline]
const fn encode_fast_key(key: u64) -> u64 {
    FAST_FLAG_ACTIVE | (key & FAST_KEY_MASK)
}

/// Wraps an atomic on its own 64-byte cache line so hot polling variables do
/// not false-share with arrival counters.
#[repr(align(64))]
struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

/// Cache-line padded per-rank liveness epoch preventing false sharing across
/// concurrent TP ranks calling [`ProgressClock::note`].
#[repr(align(64))]
struct PaddedEpoch(AtomicU64);

/// Cache-line padded per-rank wake/timing slot for [`PlanBoard`].
/// Each rank owns its own 64-byte line for slow-path wake observation and
/// wait/wake microsecond recording.
#[repr(align(64))]
struct RankSlot {
    ready_seq: AtomicU64,
    wait_us: AtomicU64,
    wake_us: AtomicU64,
    /// How many times this rank fell through to the board's condvar.
    /// Spin-only waits never count.
    parks: AtomicU64,
}

/// One lock-free rendezvous bank for steady-state lockstep rounds, double-
/// buffered by `(key & 1)`.
#[repr(align(64))]
struct FastBank<R, P> {
    /// `(BANK_SEALED | count)` — counts submitted ranks; `BANK_SEALED` stops
    /// any new fast decider from starting during slow escalation.
    arrived: CachePadded<AtomicUsize>,
    /// `PLAN_PENDING` -> `PLAN_FAST_READY` (fast decider published) or
    /// `PLAN_ESCALATED` (`seal_fast_locked` escalated while decider ran).
    /// Isolated on its own cache line so spinning peers do not contend with
    /// late submitters updating `arrived`.
    plan_ready: CachePadded<AtomicU8>,
    /// Cache-line padded per-rank submission state machine
    /// (`SLOT_EMPTY -> SLOT_WRITING -> SLOT_READY`, or `-> SLOT_SEALED`),
    /// eliminating false sharing when all TP ranks arrive concurrently.
    slot_state: Box<[CachePadded<AtomicU8>]>,
    /// Contiguous per-rank report slots. Both `UnsafeCell` and `MaybeUninit`
    /// are `#[repr(transparent)]`, so once every rank publishes `SLOT_READY`
    /// the decider passes `&reports[0..degree]` directly as `&[R]` with zero
    /// copies.
    reports: Box<[UnsafeCell<std::mem::MaybeUninit<R>>]>,
    /// Published `(Arc<P>, decided_at)` written once by the decider before
    /// `plan_ready` transitions to `PLAN_FAST_READY`.
    plan: UnsafeCell<Option<(Arc<P>, Instant)>>,
    /// Recycled `Arc<P>` retained from this bank's prior completed round
    /// (`key - 2`). Once every rank has installed the opposite bank's plan
    /// (`key - 1`), its strong count drops to 1 and the next decider writes
    /// the new plan in place via `Arc::get_mut` with zero heap allocations.
    plan_pool: UnsafeCell<Option<Arc<P>>>,
}

impl<R, P> FastBank<R, P> {
    fn new(degree: usize) -> Self {
        Self {
            arrived: CachePadded::new(AtomicUsize::new(0)),
            plan_ready: CachePadded::new(AtomicU8::new(PLAN_PENDING)),
            slot_state: (0..degree)
                .map(|_| CachePadded::new(AtomicU8::new(SLOT_EMPTY)))
                .collect(),
            reports: (0..degree)
                .map(|_| UnsafeCell::new(std::mem::MaybeUninit::uninit()))
                .collect(),
            plan: UnsafeCell::new(None),
            plan_pool: UnsafeCell::new(None),
        }
    }

    /// Reuse this bank's cached `Arc<P>` allocation in place when its prior
    /// consumers have already released it; otherwise allocate a fresh `Arc<P>`.
    ///
    /// # Safety
    /// Caller must have exclusive access to `self.plan_pool`.
    #[inline]
    unsafe fn recycle_or_alloc_plan(&self, decided: P) -> Arc<P> {
        // SAFETY: Caller guarantees exclusive access to `self.plan_pool`.
        let pool = unsafe { &mut *self.plan_pool.get() };
        if let Some(mut recycled) = pool.take() {
            if let Some(slot) = Arc::get_mut(&mut recycled) {
                *slot = decided;
                return recycled;
            }
        }
        Arc::new(decided)
    }
}

impl<R, P> Drop for FastBank<R, P> {
    fn drop(&mut self) {
        for (state, slot) in self.slot_state.iter_mut().zip(self.reports.iter_mut()) {
            if *state.0.get_mut() == SLOT_READY {
                // SAFETY: `SLOT_READY` proves `slot` holds an initialized `R`
                // that was neither harvested by `seal_fast_locked` nor dropped
                // by `FastReportsGuard`.
                unsafe {
                    slot.get_mut().assume_init_drop();
                }
            }
        }
    }
}

/// Ensures every initialized `FastBank::reports[0..degree]` slot is dropped
/// (and marked `SLOT_SEALED` so neither `arm_fast_locked` nor `FastBank::drop`
/// can double-drop it) even if `(self.decide)` unwinds.
struct FastReportsGuard<'a, R, P> {
    bank: &'a FastBank<R, P>,
}

impl<R, P> Drop for FastReportsGuard<'_, R, P> {
    fn drop(&mut self) {
        for (state, slot) in self.bank.slot_state.iter().zip(self.bank.reports.iter()) {
            state.store(SLOT_SEALED, Ordering::Relaxed);
            // SAFETY: The exclusive fast decider owns all `degree` initialized
            // reports `0..degree` once `arrived` reached `degree` unsealed.
            unsafe {
                (*slot.get()).assume_init_drop();
            }
        }
    }
}

// SAFETY: `FastBank` enforces disjoint access to every `UnsafeCell` through
// atomic state transitions:
// - `reports[r]`: written exclusively by rank `r` after winning
//   `slot_state[r]` CAS `SLOT_EMPTY -> SLOT_WRITING` and before
//   `store(SLOT_READY, Release)`. Read/dropped exclusively by either the
//   single decider (which observed `arrived` reach `degree` unsealed after
//   every rank published `SLOT_READY`) or harvested by `seal_fast_locked`
//   under `PlanBoard::state` (after `BANK_SEALED` and `Acquire` load of
//   `SLOT_READY`, transitioning to `SLOT_SEALED`), never both.
// - `plan`: written once by that decider before `plan_ready` `AcqRel`
//   `PLAN_PENDING -> PLAN_FAST_READY`, read via shared `&` by peers after
//   `Acquire` observation of `PLAN_FAST_READY` (requiring `P: Sync`), and
//   moved to `plan_pool` only under exclusive `FAST_FLAG_RELEASING` (after all
//   `degree` readers incremented `round_readers`) or cleared under
//   `PlanBoard::state` once `word == 0`.
// - `plan_pool`: written only under `FAST_FLAG_RELEASING` (before `fast.word`
//   advances past `key + 1`) or cleared under `arm_fast_locked` (`word == 0`),
//   and read/taken exclusively by the next round's single fast decider on the
//   same bank (`key + 2`), never concurrently.
unsafe impl<R: Send, P: Send + Sync> Sync for FastBank<R, P> {}

enum FastAttempt<R, P> {
    /// Completed lock-free and received the round's plan.
    Done(Arc<P>),
    /// Escalated to the slow path after this rank already deposited its report
    /// into the fast bank.
    EscalatedSubmitted,
    /// Did not deposit into the fast bank; caller still owns `report` and
    /// must run the slow path.
    Fallback(R),
}

/// Board-level atomic fast-path state placed on its own cache lines so
/// lockstep arrivals and departures avoid contending on `PlanBoard::state`.
#[repr(align(64))]
struct BoardFastState {
    /// Packed fast-path state (`0` = slow, else `FAST_FLAG_ACTIVE | flags | key`).
    word: CachePadded<AtomicU64>,
    /// Number of ranks that have consumed the currently published round's plan.
    /// Placed on its own cache line so peer departures do not invalidate
    /// `word` or `event_seq` in spinning waiters' L1 caches.
    round_readers: CachePadded<AtomicUsize>,
    /// Incremented whenever the board aborts, fails a round, or a test forces
    /// a clock/deadline event so spinning waiters re-acquire `state` at once.
    event_seq: AtomicU64,
    /// Number of fast ranks currently parked on `cv` waiting for the departure
    /// barrier (`key + 1`).
    departure_parked: AtomicUsize,
    /// Test-only count of active test observation/clock hooks that keep rounds
    /// on the mutex path.
    #[cfg(test)]
    test_hooks: AtomicUsize,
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
    /// Cache-line padded per-rank wake/timing slots: each rank writes
    /// `(wait_us, wake_us)` and `parks` on its own cache line.
    slots: Box<[RankSlot]>,
    /// Double-buffered lock-free fast-path banks indexed by `(key & 1)`.
    banks: [FastBank<R, P>; 2],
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
    /// Last round key completed by every rank (cleared by `fail_round`),
    /// preserving out-of-order/duplicate step checks across fast-path transitions.
    last_completed_key: Option<u64>,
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
    expire_progress_deadline_at: Option<ProgressDeadlineExpiry>,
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

#[cfg(test)]
struct ProgressDeadlineExpiry {
    key: u64,
    /// SIM4 names the rank that must observe the expiry and records its read.
    /// Other board tests can expire the first waiter's deadline.
    observer: Option<(usize, Arc<AtomicBool>)>,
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
            self.board.seal_fast_locked(&mut state);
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

/// Ensures `fast.word` is cleared and the board aborts cleanly if a `degree == 1`
/// fast-path `(self.decide)` unwinds while holding `FAST_FLAG_RELEASING`.
struct SingleFastDecidingGuard<'a, R, P> {
    board: &'a PlanBoard<R, P>,
    armed: bool,
}

impl<R, P> Drop for SingleFastDecidingGuard<'_, R, P> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.board.lock();
            self.board.fast.word.store(0, Ordering::Release);
            state
                .aborted
                .get_or_insert_with(|| "the launch plan decider panicked".to_string());
            self.board.signal_event();
            self.board.cv.notify_all();
        }
    }
}

#[cfg(test)]
struct TestHookGuard<'a>(&'a AtomicUsize);

#[cfg(test)]
impl Drop for TestHookGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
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
                    ready_seq: AtomicU64::new(0),
                    wait_us: AtomicU64::new(0),
                    wake_us: AtomicU64::new(0),
                    parks: AtomicU64::new(0),
                })
                .collect(),
            banks: [FastBank::new(degree), FastBank::new(degree)],
            fast: BoardFastState {
                word: CachePadded::new(AtomicU64::new(0)),
                round_readers: CachePadded::new(AtomicUsize::new(0)),
                event_seq: AtomicU64::new(0),
                departure_parked: AtomicUsize::new(0),
                #[cfg(test)]
                test_hooks: AtomicUsize::new(0),
            },
            state: Mutex::new(BoardState {
                aborted: None,
                failed: None,
                last_completed_key: None,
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
            if old.plan.is_some() {
                state.last_completed_key = Some(old.key);
            }
            old.reports.clear();
            if old.reports.capacity() >= state.slots_buf.capacity() {
                state.slots_buf = old.reports;
            }
        }
    }

    /// Whether the board is eligible to run the next lockstep round on the
    /// lock-free 2-bank fast path. Caller holds `self.state`.
    fn can_arm_fast_locked(&self, state: &BoardState<R, P>) -> bool {
        if state.aborted.is_some()
            || state.parked_waiters != 0
            || self.timeout.is_zero()
            || (self.degree > 1 && self.spin.is_zero())
        {
            return false;
        }
        #[cfg(test)]
        if state.test_time.is_some()
            || state.expire_wall_deadline_at.is_some()
            || state.expire_progress_deadline_at.is_some()
            || self.fast.test_hooks.load(Ordering::Acquire) != 0
        {
            return false;
        }
        true
    }

    /// Reset both fast banks and publish `next_key` as the active lock-free
    /// round. Caller holds `self.state` with `fast.word == 0` and all ranks
    /// departed from the prior round.
    fn arm_fast_locked(&self, state: &mut BoardState<R, P>, next_key: u64) {
        if next_key >= MAX_FAST_KEY || !self.can_arm_fast_locked(state) {
            return;
        }
        debug_assert_eq!(self.fast.word.load(Ordering::Relaxed), 0);
        for bank in &self.banks {
            // SAFETY: Caller holds `self.state` with `fast.word == 0`, and
            // every rank has already departed the completed round (`round_readers
            // >= degree`), so no thread is reading or writing either bank.
            unsafe {
                *bank.plan.get() = None;
                *bank.plan_pool.get() = None;
                for (state, slot) in bank.slot_state.iter().zip(bank.reports.iter()) {
                    if state.swap(SLOT_EMPTY, Ordering::Relaxed) == SLOT_READY {
                        (*slot.get()).assume_init_drop();
                    }
                }
            }
            bank.plan_ready.store(PLAN_PENDING, Ordering::Relaxed);
            bank.arrived.store(0, Ordering::Relaxed);
        }
        // Leave `round_readers` at `>= degree` so any peer already spinning in
        // the slow departure loop observes completion immediately; the next
        // fast decider resets `round_readers` to `1` before `PLAN_FAST_READY`.
        self.fast
            .word
            .store(encode_fast_key(next_key), Ordering::Release);
    }

    /// Atomically seal the lock-free fast path (if active) and materialize any
    /// in-flight fast round back into `state.round` / `state.last_completed_key`.
    /// Caller holds `self.state`.
    fn seal_fast_locked(&self, state: &mut BoardState<R, P>) {
        let word = loop {
            let w = self.fast.word.load(Ordering::Acquire);
            if w == 0 {
                return;
            }
            if (w & FAST_FLAG_RELEASING) != 0 {
                std::hint::spin_loop();
                continue;
            }
            if (w & FAST_FLAG_SEALED) != 0 {
                return;
            }
            if self
                .fast
                .word
                .compare_exchange_weak(w, w | FAST_FLAG_SEALED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break w;
            }
        };

        let key = word & FAST_KEY_MASK;
        if key > 0 {
            let prev_key = key - 1;
            if state.last_completed_key.is_none_or(|last| prev_key > last) {
                state.last_completed_key = Some(prev_key);
            }
        }

        if self.degree <= 1 {
            self.fast.word.store(0, Ordering::Release);
            return;
        }

        let bank = &self.banks[(key & 1) as usize];
        let prev_arrived = bank.arrived.fetch_or(BANK_SEALED, Ordering::AcqRel);
        let arrived_count = prev_arrived & BANK_COUNT_MASK;

        if arrived_count == self.degree {
            state.round_seq = state.round_seq.wrapping_add(1).max(1);
            let seq = state.round_seq;
            match bank.plan_ready.compare_exchange(
                PLAN_PENDING,
                PLAN_ESCALATED,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    state.round = Some(BoardRound {
                        seq,
                        key,
                        reports: Vec::new(),
                        arrived: self.degree,
                        deciding: true,
                        plan: None,
                        decided_at: None,
                    });
                }
                Err(PLAN_FAST_READY) => {
                    // SAFETY: `Acquire` observation of `PLAN_FAST_READY`
                    // synchronizes with the decider's `Release` publish of
                    // `bank.plan`, and `FAST_FLAG_SEALED` in `fast.word`
                    // prevents any fast reader from entering `FAST_FLAG_RELEASING`
                    // to clear `bank.plan`.
                    let (plan, decided) = unsafe {
                        (*bank.plan.get())
                            .as_ref()
                            .map(|(p, d)| (Arc::clone(p), *d))
                            .expect("fast plan published")
                    };
                    state.round = Some(BoardRound {
                        seq,
                        key,
                        reports: Vec::new(),
                        arrived: self.degree,
                        deciding: false,
                        plan: Some(plan),
                        decided_at: Some(decided),
                    });
                }
                Err(_) => {}
            }
            self.fast.word.store(0, Ordering::Release);
            self.signal_event();
            return;
        }

        let mut reports = std::mem::take(&mut state.slots_buf);
        reports.clear();
        reports.resize_with(self.degree, || None);
        let mut harvested = 0usize;
        for (r, dst) in reports.iter_mut().enumerate() {
            loop {
                match bank.slot_state[r].compare_exchange(
                    SLOT_EMPTY,
                    SLOT_SEALED,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(SLOT_WRITING) => std::hint::spin_loop(),
                    Err(SLOT_READY) => {
                        bank.slot_state[r].store(SLOT_SEALED, Ordering::Relaxed);
                        // SAFETY: `BANK_SEALED` prevented any fast decider
                        // (`arrived_count < degree`), `Acquire` on `SLOT_READY`
                        // synchronizes with rank `r`'s write, and setting
                        // `SLOT_SEALED` under `self.state` ensures `reports[r]`
                        // is taken at most once.
                        let rep = unsafe { (*bank.reports[r].get()).assume_init_read() };
                        *dst = Some(rep);
                        harvested += 1;
                        break;
                    }
                    Err(SLOT_SEALED) => break,
                    Err(_) => unreachable!("invalid fast-bank slot_state"),
                }
            }
        }
        if harvested > 0 {
            state.round_seq = state.round_seq.wrapping_add(1).max(1);
            let seq = state.round_seq;
            self.fast.round_readers.store(0, Ordering::Release);
            state.round = Some(BoardRound {
                seq,
                key,
                reports,
                arrived: harvested,
                deciding: false,
                plan: None,
                decided_at: None,
            });
            #[cfg(test)]
            self.observed.notify_all();
        } else {
            reports.clear();
            state.slots_buf = reports;
        }
        // Leave `slot_state == SLOT_SEALED` and `BANK_SEALED` set until the
        // next full-round `arm_fast_locked`, so any paused fast submitter that
        // observed `word` before sealing fails its `SLOT_EMPTY -> SLOT_WRITING`
        // CAS cleanly.
        self.fast.word.store(0, Ordering::Release);
        self.signal_event();
    }

    /// Lock-free steady-state rendezvous on the active 2-bank fast path.
    fn try_fast_report(
        &self,
        rank: usize,
        key: u64,
        report: R,
        entered: Instant,
        deadline: Instant,
    ) -> anyhow::Result<FastAttempt<R, P>> {
        if key >= MAX_FAST_KEY {
            return Ok(FastAttempt::Fallback(report));
        }
        #[cfg(test)]
        if self.fast.test_hooks.load(Ordering::Acquire) != 0 {
            return Ok(FastAttempt::Fallback(report));
        }

        let mut spin_started = false;
        let mut tight_until = entered;
        let mut spin_until = entered;
        let mut iter = 0u32;
        let mut yielding = false;
        let mut start_event = 0u64;
        let word = loop {
            let w = self.fast.word.load(Ordering::Acquire);
            if w == 0 || (w & FAST_FLAG_SEALED) != 0 {
                return Ok(FastAttempt::Fallback(report));
            }
            if (w & FAST_FLAG_RELEASING) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let active_key = w & FAST_KEY_MASK;
            if active_key == key {
                break w;
            }
            if key == active_key.saturating_add(1)
                && !self.spin.is_zero()
                && !self.timeout.is_zero()
            {
                if !spin_started {
                    spin_started = true;
                    start_event = self.fast.event_seq.load(Ordering::Acquire);
                    tight_until = (entered + self.spin.tight).min(deadline);
                    spin_until = (entered + self.spin.total).min(deadline);
                }
                if self.fast.event_seq.load(Ordering::Acquire) != start_event {
                    return Ok(FastAttempt::Fallback(report));
                }
                if yielding {
                    if Instant::now() >= spin_until {
                        return Ok(FastAttempt::Fallback(report));
                    }
                    std::thread::yield_now();
                } else {
                    iter = iter.wrapping_add(1);
                    if (iter & (SPIN_CHECK_STRIDE - 1)) == 0 {
                        let t = Instant::now();
                        if t >= spin_until {
                            return Ok(FastAttempt::Fallback(report));
                        }
                        if t >= tight_until {
                            yielding = true;
                            std::thread::yield_now();
                            continue;
                        }
                    }
                    std::hint::spin_loop();
                }
                continue;
            }
            return Ok(FastAttempt::Fallback(report));
        };

        if self.degree == 1 {
            if self
                .fast
                .word
                .compare_exchange(
                    word,
                    word | FAST_FLAG_RELEASING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                return Ok(FastAttempt::Fallback(report));
            }
            let mut guard = SingleFastDecidingGuard {
                board: self,
                armed: true,
            };
            let decided_plan = (self.decide)(std::slice::from_ref(&report));
            let bank = &self.banks[(key & 1) as usize];
            // SAFETY: `FAST_FLAG_RELEASING` excludes every concurrent access to
            // `bank.plan_pool` on this single-rank fast path.
            let plan = unsafe {
                let plan = bank.recycle_or_alloc_plan(decided_plan);
                *bank.plan_pool.get() = Some(Arc::clone(&plan));
                plan
            };
            guard.armed = false;
            let decided = Instant::now();
            let next_word = encode_fast_key(key + 1);
            self.fast.word.store(next_word, Ordering::Release);
            self.record_split(rank, entered, decided, decided);
            return Ok(FastAttempt::Done(plan));
        }

        let bank = &self.banks[(key & 1) as usize];
        if bank.slot_state[rank]
            .compare_exchange(
                SLOT_EMPTY,
                SLOT_WRITING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return Ok(FastAttempt::Fallback(report));
        }
        // SAFETY: This rank won `slot_state[rank]` `SLOT_EMPTY -> SLOT_WRITING`;
        // neither the decider nor `seal_fast_locked` reads `reports[rank]`
        // until `SLOT_READY` is stored with `Release`.
        unsafe {
            (*bank.reports[rank].get()).write(report);
        }
        bank.slot_state[rank].store(SLOT_READY, Ordering::Release);

        let prev = bank.arrived.fetch_add(1, Ordering::AcqRel);
        if (prev & BANK_SEALED) != 0 {
            return Ok(FastAttempt::EscalatedSubmitted);
        }

        if prev + 1 == self.degree {
            let mut guard = DecidingGuard {
                board: self,
                key,
                armed: true,
            };
            let reports_guard = FastReportsGuard { bank };
            debug_assert_eq!(
                std::mem::size_of::<UnsafeCell<std::mem::MaybeUninit<R>>>(),
                std::mem::size_of::<R>()
            );
            debug_assert_eq!(
                std::mem::align_of::<UnsafeCell<std::mem::MaybeUninit<R>>>(),
                std::mem::align_of::<R>()
            );
            let decided_plan = {
                // SAFETY: This rank observed the unsealed `arrived` transition
                // `(degree - 1) -> degree`, synchronizing with every rank's
                // `SLOT_READY` `Release` write into `bank.reports[0..degree]`.
                // `UnsafeCell<MaybeUninit<R>>` is `#[repr(transparent)]` over
                // `R`, so `bank.reports` is a contiguous initialized `[R]`
                // slice of length `degree`. `seal_fast_locked` never touches
                // `bank.reports` once `arrived_count == degree`, and
                // `reports_guard` drops every element even if `self.decide`
                // unwinds.
                let reports_slice: &[R] = unsafe {
                    std::slice::from_raw_parts(bank.reports.as_ptr().cast::<R>(), self.degree)
                };
                (self.decide)(reports_slice)
            };
            drop(reports_guard);
            // SAFETY: Exclusive decider owns `bank.plan_pool` while
            // `plan_ready == PLAN_PENDING`; no peer or `seal_fast_locked`
            // reads or writes `plan_pool`.
            let plan = unsafe { bank.recycle_or_alloc_plan(decided_plan) };
            let decided = Instant::now();
            if bank.plan_ready.load(Ordering::Acquire) == PLAN_PENDING {
                // SAFETY: Exclusive decider for this round; `plan_ready` is
                // still `PLAN_PENDING`, so no peer reads `bank.plan` until the
                // `AcqRel` CAS to `PLAN_FAST_READY` succeeds. If
                // `seal_fast_locked` concurrently transitions `plan_ready` to
                // `PLAN_ESCALATED`, it never reads `bank.plan`, and we clear it
                // under `self.state` below before unlocking.
                unsafe {
                    *bank.plan.get() = Some((Arc::clone(&plan), decided));
                }
                self.fast.round_readers.store(1, Ordering::Relaxed);
                if bank
                    .plan_ready
                    .compare_exchange(
                        PLAN_PENDING,
                        PLAN_FAST_READY,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    guard.armed = false;
                    self.record_split(rank, entered, decided, decided);
                    return Ok(FastAttempt::Done(plan));
                }
            }
            let mut state = self.lock();
            guard.armed = false;
            // SAFETY: `seal_fast_locked` won `PLAN_ESCALATED` so no peer reads
            // `bank.plan`; clearing under `self.state` drops the extra ref now.
            unsafe {
                *bank.plan.get() = None;
            }
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            #[cfg(test)]
            let decided = state.test_time.unwrap_or(decided);
            if let Some(round) = state.round.as_mut().filter(|r| r.key == key) {
                round.decided_at = Some(decided);
                round.plan = Some(Arc::clone(&plan));
                round.deciding = false;
            }
            self.fast.round_readers.store(1, Ordering::Release);
            let wake_cv = state.parked_waiters > 0;
            let now = Instant::now();
            #[cfg(test)]
            let now = state.test_time.unwrap_or(now);
            drop(state);
            if wake_cv {
                self.cv.notify_all();
            }
            self.record_split(rank, entered, decided, now);
            return Ok(FastAttempt::Done(plan));
        }

        let start_event = self.fast.event_seq.load(Ordering::Acquire);
        let tight_until = (entered + self.spin.tight).min(deadline);
        let spin_until = (entered + self.spin.total).min(deadline);
        let mut iter = 0u32;
        let mut yielding = false;
        loop {
            let ready = bank.plan_ready.load(Ordering::Acquire);
            if ready == PLAN_FAST_READY {
                // SAFETY: `Acquire` load of `PLAN_FAST_READY` synchronizes
                // with the decider's publish of `bank.plan`, which remains
                // immutable until all `degree` readers increment `round_readers`
                // (this rank has not incremented `round_readers` yet).
                let (plan, decided) = unsafe {
                    (*bank.plan.get())
                        .as_ref()
                        .map(|(p, d)| (Arc::clone(p), *d))
                        .expect("fast plan published")
                };
                let now = Instant::now();
                let prev_readers = self.fast.round_readers.fetch_add(1, Ordering::AcqRel);
                if prev_readers + 1 == self.degree {
                    if self
                        .fast
                        .word
                        .compare_exchange(
                            word,
                            word | FAST_FLAG_RELEASING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        // SAFETY: All `degree` readers finished cloning
                        // `bank.plan` before incrementing `round_readers`
                        // (`AcqRel`), `FAST_FLAG_RELEASING` excludes
                        // `seal_fast_locked`, and no rank can enter this bank
                        // until `fast.word` advances past `key + 1`. Stash the
                        // bank's `Arc<P>` handle in `plan_pool` so round
                        // `key + 2` can reuse its allocation in place once
                        // every rank has dropped this round's plan.
                        unsafe {
                            if let Some((plan, _)) = (*bank.plan.get()).take() {
                                *bank.plan_pool.get() = Some(plan);
                            }
                        }
                        bank.plan_ready.store(PLAN_PENDING, Ordering::Relaxed);
                        for s in &bank.slot_state {
                            s.store(SLOT_EMPTY, Ordering::Relaxed);
                        }
                        bank.arrived.store(0, Ordering::Relaxed);
                        self.fast.round_readers.store(0, Ordering::Relaxed);
                        self.fast
                            .word
                            .store(encode_fast_key(key + 1), Ordering::Release);
                    }
                    std::sync::atomic::fence(Ordering::SeqCst);
                    if self.fast.departure_parked.load(Ordering::SeqCst) > 0 {
                        let _guard = self.lock();
                        self.cv.notify_all();
                    }
                }
                self.record_split(rank, entered, decided, now);
                return Ok(FastAttempt::Done(plan));
            }
            if ready == PLAN_ESCALATED || self.fast.event_seq.load(Ordering::Acquire) != start_event
            {
                return Ok(FastAttempt::EscalatedSubmitted);
            }
            if yielding {
                if Instant::now() >= spin_until {
                    return Ok(FastAttempt::EscalatedSubmitted);
                }
                std::thread::yield_now();
            } else {
                iter = iter.wrapping_add(1);
                if (iter & (SPIN_CHECK_STRIDE - 1)) == 0 {
                    let t = Instant::now();
                    if t >= spin_until {
                        return Ok(FastAttempt::EscalatedSubmitted);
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
            self.seal_fast_locked(&mut state);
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
        self.seal_fast_locked(&mut state);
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
        self.fast.test_hooks.fetch_add(1, Ordering::AcqRel);
        let _hook_guard = TestHookGuard(&self.fast.test_hooks);
        let mut state = self.lock();
        self.seal_fast_locked(&mut state);
        let (state, _) = self
            .observed
            .wait_timeout_while(state, Duration::from_secs(30), |state| {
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

    /// Expire `key` at a missing-rank deadline check, on the named observer
    /// for SIM4, or the first waiter when no rank is specified.
    #[cfg(test)]
    pub(crate) fn expire_progress_deadline_at(
        &self,
        key: u64,
        observer: Option<(usize, Arc<AtomicBool>)>,
    ) {
        let mut state = self.lock();
        self.seal_fast_locked(&mut state);
        state.expire_progress_deadline_at = Some(ProgressDeadlineExpiry { key, observer });
        self.signal_event();
        self.cv.notify_all();
    }

    /// Make the next wall-clock submission wait for `key` read its deadline as
    /// passed, so it enters `fail_round` exactly as a real expiry does. Wakes
    /// the wait in case it is already parked on the condvar.
    #[cfg(test)]
    pub(crate) fn expire_wall_deadline_at(&self, key: u64) {
        let mut state = self.lock();
        self.seal_fast_locked(&mut state);
        state.expire_wall_deadline_at = Some(key);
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
        if let Some(round) = state.round.as_ref() {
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
            return Some((round.key, missing));
        }
        let w = self.fast.word.load(Ordering::Acquire);
        if w != 0 && (w & (FAST_FLAG_SEALED | FAST_FLAG_RELEASING)) == 0 && self.degree > 1 {
            let key = w & FAST_KEY_MASK;
            let bank = &self.banks[(key & 1) as usize];
            let arrived = bank.arrived.load(Ordering::Acquire) & BANK_COUNT_MASK;
            if arrived == 0 {
                return None;
            }
            if arrived >= self.degree {
                return Some((key, Vec::new()));
            }
            let missing = bank
                .slot_state
                .iter()
                .enumerate()
                .filter(|(_, s)| s.load(Ordering::Acquire) != SLOT_READY)
                .map(|(rank, _)| rank)
                .collect();
            return Some((key, missing));
        }
        None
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
        let (pending_report, escalated_submitted) =
            match self.try_fast_report(rank, key, report, entered, deadline)? {
                FastAttempt::Done(plan) => return Ok(plan),
                FastAttempt::EscalatedSubmitted => (None, true),
                FastAttempt::Fallback(rep) => (Some(rep), false),
            };

        let mut state = self.lock();
        // A SIM4 clock jump needs a real missing report, even if the selected
        // observer arrives last. Keep one peer out of this round until the
        // observer reads its deadline under this mutex and fails the round.
        // Arming the expiry has already sealed the fast bank.
        #[cfg(test)]
        if state
            .expire_progress_deadline_at
            .as_ref()
            .is_some_and(|expiry| {
                expiry.key == key
                    && expiry
                        .observer
                        .as_ref()
                        .is_some_and(|(observer, _)| rank == (*observer + 1) % self.degree)
            })
        {
            state.parked_waiters += 1;
            self.observed.notify_all();
            let (mut next, _) = self
                .cv
                .wait_timeout_while(state, Duration::from_secs(30), |s| {
                    s.aborted.is_none() && s.failed.is_none_or(|failure| failure.key < key)
                })
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            next.parked_waiters -= 1;
            assert!(
                next.aborted.is_some() || next.failed.is_some_and(|failure| failure.key >= key),
                "round {key}: rank {rank} never saw the observer's clock expiry"
            );
            state = next;
        }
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

        let mut pending_report = pending_report;
        let mut escalated_submitted = escalated_submitted;
        let mut retried_fast = false;

        let (round_seq, to_decide) = if escalated_submitted {
            self.seal_fast_locked(&mut state);
            if let Some(error) = self.aborted(&state) {
                return Err(error);
            }
            if let Some(failure) = state.failed {
                if key <= failure.key {
                    return Err(Self::timed_out(failure));
                }
            }
            let mut decide_buf = std::mem::take(&mut state.decide_buf);
            let (seq, maybe_decide) =
                if let Some(round) = state.round.as_mut().filter(|round| round.key == key) {
                    let seq = round.seq;
                    if round.arrived == self.degree && !round.deciding && round.plan.is_none() {
                        round.deciding = true;
                        decide_buf.clear();
                        decide_buf.reserve(self.degree);
                        for slot in &mut round.reports {
                            decide_buf.push(slot.take().expect("every rank reported"));
                        }
                        round.reports.clear();
                        (seq, Some(decide_buf))
                    } else {
                        state.decide_buf = decide_buf;
                        (seq, None)
                    }
                } else {
                    state.decide_buf = decide_buf;
                    (0, None)
                };
            (seq, maybe_decide)
        } else {
            loop {
                // If the final reader of `key - 1` armed the fast path for this
                // exact `key` while we waited to enter or drain `key - 1`, hand
                // off directly to `try_fast_report` instead of sealing it back
                // into slow mode.
                if !retried_fast
                    && key < MAX_FAST_KEY
                    && self.fast.word.load(Ordering::Acquire) == encode_fast_key(key)
                {
                    retried_fast = true;
                    drop(state);
                    let rep = pending_report.take().expect("fallback carries report");
                    match self.try_fast_report(rank, key, rep, entered, deadline)? {
                        FastAttempt::Done(plan) => return Ok(plan),
                        FastAttempt::EscalatedSubmitted => {
                            escalated_submitted = true;
                            state = self.lock();
                            break;
                        }
                        FastAttempt::Fallback(rep) => {
                            pending_report = Some(rep);
                            state = self.lock();
                        }
                    }
                }
                self.seal_fast_locked(&mut state);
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
                            let target_fast = if key < MAX_FAST_KEY {
                                encode_fast_key(key)
                            } else {
                                0
                            };
                            while self.fast.round_readers.load(Ordering::Acquire) < self.degree
                                && (target_fast == 0
                                    || self.fast.word.load(Ordering::Acquire) != target_fast)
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
                            if !retried_fast
                                && target_fast != 0
                                && self.fast.word.load(Ordering::Acquire) == target_fast
                            {
                                retried_fast = true;
                                let rep = pending_report.take().expect("fallback carries report");
                                match self.try_fast_report(rank, key, rep, entered, deadline)? {
                                    FastAttempt::Done(plan) => return Ok(plan),
                                    FastAttempt::EscalatedSubmitted => {
                                        escalated_submitted = true;
                                        state = self.lock();
                                        break;
                                    }
                                    FastAttempt::Fallback(rep) => {
                                        pending_report = Some(rep);
                                    }
                                }
                            }
                            state = self.lock();
                            let drained = state.round.as_ref().is_some_and(|round| {
                                round.key == current
                                    && round.plan.is_some()
                                    && self.fast.round_readers.load(Ordering::Acquire)
                                        >= self.degree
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
                        if let Some(last) = state.last_completed_key {
                            if key == last {
                                let reason = format!(
                                    "rank {rank} submitted plan step {key} after the world decided it"
                                );
                                state.aborted.get_or_insert(reason.clone());
                                self.signal_event();
                                self.cv.notify_all();
                                anyhow::bail!(reason);
                            }
                            if key < last {
                                let reason = format!(
                                    "rank {rank} asked for plan step {key} after the world consumed it; \
                                     a rank fell behind a consumed step"
                                );
                                state.aborted.get_or_insert(reason.clone());
                                self.signal_event();
                                self.cv.notify_all();
                                anyhow::bail!(reason);
                            }
                            if key > last.saturating_add(1) {
                                let reason = format!(
                                    "rank {rank} called the plan board step {key} while the world was at \
                                     step {last}; a rank skipped a plan boundary"
                                );
                                state.aborted.get_or_insert(reason.clone());
                                self.signal_event();
                                self.cv.notify_all();
                                anyhow::bail!(reason);
                            }
                        }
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
            if escalated_submitted {
                self.seal_fast_locked(&mut state);
                if let Some(error) = self.aborted(&state) {
                    return Err(error);
                }
                if let Some(failure) = state.failed {
                    if key <= failure.key {
                        return Err(Self::timed_out(failure));
                    }
                }
                let mut decide_buf = std::mem::take(&mut state.decide_buf);
                let (seq, maybe_decide) =
                    if let Some(round) = state.round.as_mut().filter(|round| round.key == key) {
                        let seq = round.seq;
                        if round.arrived == self.degree && !round.deciding && round.plan.is_none() {
                            round.deciding = true;
                            decide_buf.clear();
                            decide_buf.reserve(self.degree);
                            for slot in &mut round.reports {
                                decide_buf.push(slot.take().expect("every rank reported"));
                            }
                            round.reports.clear();
                            (seq, Some(decide_buf))
                        } else {
                            state.decide_buf = decide_buf;
                            (seq, None)
                        }
                    } else {
                        state.decide_buf = decide_buf;
                        (0, None)
                    };
                (seq, maybe_decide)
            } else {
                let report = pending_report.take().expect("fallback carries report");
                let mut decide_buf = std::mem::take(&mut state.decide_buf);
                let round = state.round.as_mut().expect("a round for this key");
                let seq = round.seq;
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
                let maybe_decide = if round.arrived == self.degree {
                    // After all reports arrive, release the mutex before invoking
                    // `(self.decide)(&reports)` so peers never wait behind a mutex
                    // convoy (docs/1148-round-waits.md §4). `deciding = true`
                    // prevents any expired waiter from failing the collected round.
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
                };
                (seq, maybe_decide)
            }
        };
        #[cfg(test)]
        self.observed.notify_all();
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
                // Count this decider rank before waking peers so a spinning
                // peer that completes immediately sees the true count.
                self.fast.round_readers.store(1, Ordering::Release);
                if self.degree <= 1 {
                    state.last_completed_key = Some(key);
                    if self.can_arm_fast_locked(&state)
                        && self.fast.departure_parked.load(Ordering::Acquire) == 0
                    {
                        if let Some(next_key) = key.checked_add(1) {
                            self.recycle_round(&mut state);
                            self.arm_fast_locked(&mut state, next_key);
                        }
                    }
                }
                let wake_cv = state.parked_waiters > 0
                    || (self.degree <= 1 && self.fast.departure_parked.load(Ordering::SeqCst) > 0);
                let now = Instant::now();
                #[cfg(test)]
                let now = state.test_time.unwrap_or(now);
                drop(state);
                // Publish `ready_seq` after releasing `state` so spinning peers
                // wake into an already-unlocked board.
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
            let allow_spin = !self.timeout.is_zero() && !escalated_submitted;
            #[cfg(test)]
            let allow_spin = allow_spin && state.test_time.is_none();
            if allow_spin
                && !self.spin.is_zero()
                && state
                    .round
                    .as_ref()
                    .is_some_and(|round| round.key == key && round.plan.is_none())
            {
                let start_event = self.fast.event_seq.load(Ordering::Acquire);
                drop(state);
                let tight_until = (entered + self.spin.tight).min(deadline);
                let spin_until = (entered + self.spin.total).min(deadline);
                let mut iter = 0u32;
                let mut yielding = false;
                loop {
                    if self.slots[rank].ready_seq.load(Ordering::Acquire) == round_seq
                        || self.fast.event_seq.load(Ordering::Acquire) != start_event
                    {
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
                let now = Instant::now();
                #[cfg(test)]
                let now = state.test_time.unwrap_or(now);
                let decided = decided_at.unwrap_or(now);
                let prev = self.fast.round_readers.fetch_add(1, Ordering::AcqRel);
                if prev + 1 >= self.degree {
                    state.last_completed_key = Some(key);
                    if self.can_arm_fast_locked(&state)
                        && self.fast.departure_parked.load(Ordering::Acquire) == 0
                    {
                        if let Some(next_key) = key.checked_add(1) {
                            self.recycle_round(&mut state);
                            self.arm_fast_locked(&mut state, next_key);
                        }
                    }
                    std::sync::atomic::fence(Ordering::SeqCst);
                    if self.fast.departure_parked.load(Ordering::SeqCst) > 0 {
                        self.cv.notify_all();
                    }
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
            state = self.wait_for_plan(state, rank, deadline, key)?;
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
    ) -> anyhow::Result<std::sync::MutexGuard<'a, BoardState<R, P>>> {
        if self.progress.is_some() {
            self.wait_for_progress_plan(guard, rank, key)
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
            let deadline_passed = now >= next;
            #[cfg(test)]
            let deadline_passed = if let Some(expiry) =
                state.expire_progress_deadline_at.take_if(|expiry| {
                    expiry.key == key && expiry.observer.as_ref().is_none_or(|(r, _)| *r == rank)
                }) {
                if let Some((_, fired)) = expiry.observer {
                    fired.store(true, Ordering::SeqCst);
                }
                true
            } else {
                deadline_passed
            };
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
        state.last_completed_key = None;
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

    /// The selected clock observer reaches the board *after* its peer. It
    /// must still read a missing report's deadline, not decide the round.
    #[test]
    fn rank_local_deadline_fires_when_the_observer_arrives_last() {
        let board = PlanBoard::with_progress(
            2,
            Duration::from_secs(30),
            |reports: &[u64]| reports.iter().sum::<u64>(),
            Some(ProgressClock::new(2)),
        );
        let fired = Arc::new(AtomicBool::new(false));
        board.expire_progress_deadline_at(1, Some((0, Arc::clone(&fired))));
        std::thread::scope(|scope| {
            let peer = scope.spawn(|| board.report(1, 1, 20));
            board.wait_for_parked(1, 1);
            assert!(!fired.load(Ordering::SeqCst));
            let observer = board.report(0, 1, 10).unwrap_err();
            assert!(fired.load(Ordering::SeqCst));
            assert!(observer.is::<PlanTimeout>());
            assert!(peer.join().unwrap().unwrap_err().is::<PlanTimeout>());
        });
        assert!(!board.is_aborted());
    }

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
    /// The expiry is forced at the submission wait instead of raced with a
    /// short millisecond deadline. A second rank's thread can miss a 20 ms
    /// window on a loaded CI runner before the decider is in flight at all;
    /// the round then times out for the real reason, which is not the
    /// behaviour under test (main `850bc74a`, run 4719).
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
    /// pre-lock departure spin, condvar fallback past the default budget
    /// with `ProgressClock`, and the `WatchSlots::Heap` path (`degree > 16`).
    #[test]
    fn four_rank_spin_departure_and_parked_fallback_preserve_exact_parity() {
        fn sum_reports(reports: &[u64]) -> u64 {
            reports.iter().sum()
        }
        // Observe the production park counters without sealing the fast path.
        // The deadline diagnoses a stuck board; it does not order the reports.
        fn await_parks(board: &PlanBoard<u64, u64>, before: &[u64]) {
            let deadline = Instant::now() + Duration::from_secs(5);
            while before.iter().enumerate().any(|(r, &n)| board.parks(r) == n) {
                assert!(Instant::now() < deadline, "early ranks did not park");
                std::thread::yield_now();
            }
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
        // 2. Hold the last report until every earlier rank has exhausted its
        // spin budget and parked. Sleeping can let rank 3 beat rank 0 on CI.
        let prior_parks = [board.parks(0), board.parks(1), board.parks(2)];
        std::thread::scope(|s| {
            for rank in 0..4usize {
                let b = Arc::clone(&board);
                let c = Arc::clone(&clock);
                s.spawn(move || {
                    if rank == 3 {
                        await_parks(&b, &prior_parks);
                    }
                    c.note(rank);
                    let plan = b.report(rank, 501, 100 + rank as u64).unwrap();
                    assert_eq!(*plan, 406);
                });
            }
        });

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
                        await_parks(&b, &[0]);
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

    #[test]
    fn fast_two_bank_runs_tp4_burst_rearms_after_park_and_handles_escalations() {
        fn sum_reports(reports: &[u64]) -> u64 {
            reports.iter().sum()
        }
        // 1. TP4 burst across 1,000 lock-free rounds + parked fallback + automatic re-arm.
        let board = PlanBoard::with_spin(
            4,
            Duration::from_secs(5),
            sum_reports,
            None,
            SpinBudget::from_us(200, 1_000),
        );
        std::thread::scope(|s| {
            let hs: Vec<_> = (0..4usize)
                .map(|r| {
                    let b = Arc::clone(&board);
                    s.spawn(move || b.report(r, 1, 10 + r as u64).unwrap())
                })
                .collect();
            let mut iter = hs.into_iter();
            let first = iter.next().unwrap().join().unwrap();
            assert_eq!(*first, 46);
            for h in iter {
                assert!(Arc::ptr_eq(&first, &h.join().unwrap()));
            }
        });
        assert_eq!(
            board.fast.word.load(Ordering::Acquire),
            encode_fast_key(2),
            "fast 2-bank path should arm for key 2 right after round 1 drains"
        );
        std::thread::scope(|s| {
            for r in 0..4usize {
                let b = Arc::clone(&board);
                s.spawn(move || {
                    for key in 2..=1001u64 {
                        let p = b.report(r, key, key * 10 + r as u64).unwrap();
                        assert_eq!(*p, key * 40 + 6);
                    }
                });
            }
        });
        assert_eq!(
            board.fast.word.load(Ordering::Acquire),
            encode_fast_key(1002)
        );
        // Force a slow escalation on key 1002 (delayed rank past 1 ms spin budget),
        // then verify key 1003 automatically re-arms fast mode.
        std::thread::scope(|s| {
            for r in 0..4usize {
                let b = Arc::clone(&board);
                s.spawn(move || {
                    if r == 3 {
                        std::thread::sleep(Duration::from_millis(3));
                    }
                    let p = b.report(r, 1002, 100 + r as u64).unwrap();
                    assert_eq!(*p, 406);
                });
            }
        });
        assert_eq!(
            board.fast.word.load(Ordering::Acquire),
            encode_fast_key(1003),
            "fast path should re-arm after a parked slow round drains"
        );
        // Protocol fault checks after fast rounds: skipped step must abort with exact message.
        let err = board.report(0, 1005, 0).unwrap_err().to_string();
        assert!(err.contains("skipped a plan boundary"), "{err}");
        assert!(board.is_aborted());

        // 2. Single-rank (`degree == 1`) fast path.
        let single = PlanBoard::new(1, Duration::from_secs(5), sum_reports);
        for key in 1..=50u64 {
            assert_eq!(*single.report(0, key, key * 7).unwrap(), key * 7);
        }
        assert_eq!(
            single.fast.word.load(Ordering::Acquire),
            encode_fast_key(51)
        );

        // 3. Fast-path decider panic on round 2 aborts board and wakes peer.
        fn panic_on_two(reports: &[u64]) -> u64 {
            if reports[0] == 200 {
                panic!("fast-path test panic");
            }
            reports.iter().sum()
        }
        let pboard = PlanBoard::new(2, Duration::from_secs(5), panic_on_two);
        std::thread::scope(|s| {
            let b = Arc::clone(&pboard);
            let t0 = s.spawn(move || b.report(0, 1, 10).unwrap());
            assert_eq!(*pboard.report(1, 1, 20).unwrap(), 30);
            assert_eq!(*t0.join().unwrap(), 30);
        });
        assert_eq!(pboard.fast.word.load(Ordering::Acquire), encode_fast_key(2));
        let t0 = {
            let b = Arc::clone(&pboard);
            std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.report(0, 2, 200)))
            })
        };
        let t1 = {
            let b = Arc::clone(&pboard);
            std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.report(1, 2, 201)))
            })
        };
        let (r0, r1) = (t0.join().unwrap(), t1.join().unwrap());
        let peer_err = match (r0, r1) {
            (Err(_), Ok(Err(err))) | (Ok(Err(err)), Err(_)) => err,
            other => panic!("expected one decider panic and one aborted peer, got {other:?}"),
        };
        assert!(
            peer_err.to_string().contains("decider panicked"),
            "{peer_err}"
        );
        assert!(pboard.is_aborted());

        // 4. `expire_wall_deadline_at` mid-decide on round 2 (fast path `PLAN_ESCALATED` CAS).
        static FAST_ENTERED: LazyLock<Barrier> = LazyLock::new(|| Barrier::new(2));
        static FAST_RELEASE: LazyLock<Barrier> = LazyLock::new(|| Barrier::new(2));
        fn gated_on_two(reports: &[u64]) -> u64 {
            if reports == [21, 29] {
                FAST_ENTERED.wait();
                FAST_RELEASE.wait();
            }
            reports.iter().sum()
        }
        let eboard = PlanBoard::new(2, Duration::from_secs(30), gated_on_two);
        std::thread::scope(|s| {
            let b = Arc::clone(&eboard);
            let t0 = s.spawn(move || b.report(0, 1, 1).unwrap());
            assert_eq!(*eboard.report(1, 1, 2).unwrap(), 3);
            assert_eq!(*t0.join().unwrap(), 3);
        });
        assert_eq!(eboard.fast.word.load(Ordering::Acquire), encode_fast_key(2));
        let t0 = {
            let b = Arc::clone(&eboard);
            std::thread::spawn(move || b.report(0, 2, 21))
        };
        let t1 = {
            let b = Arc::clone(&eboard);
            std::thread::spawn(move || b.report(1, 2, 29))
        };
        FAST_ENTERED.wait();
        assert_eq!(eboard.pending_round(), Some((2, Vec::new())));
        eboard.expire_wall_deadline_at(2);
        eboard.wait_for_observation(2, "fast-path waiter forced expiry", |state| {
            state.wall_deadline_expiries == 1
        });
        FAST_RELEASE.wait();
        let p0 = t0.join().unwrap().unwrap();
        let p1 = t1.join().unwrap().unwrap();
        assert_eq!(*p0, 50);
        assert!(Arc::ptr_eq(&p0, &p1));
        assert!(!eboard.is_aborted());
    }

    #[test]
    fn fast_bank_recycles_arc_plan_and_drops_reports_once_across_all_paths() {
        struct TrackedReport {
            value: u64,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for TrackedReport {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }
        #[derive(Debug)]
        struct TrackedPlan {
            sum: u64,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for TrackedPlan {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }
        fn decide_tracked(reports: &[TrackedReport]) -> TrackedPlan {
            let sum = reports.iter().map(|r| r.value).sum();
            TrackedPlan {
                sum,
                drops: Arc::clone(&reports[0].drops),
            }
        }
        fn decide_panic_on_two(reports: &[TrackedReport]) -> TrackedPlan {
            if reports[0].value == 200 {
                panic!("tracked fast-path decider panic");
            }
            decide_tracked(reports)
        }

        // 1. TP4 steady fast path: `Arc<P>` pointer is recycled every 2 rounds
        //    (same bank `key & 1`) when callers release prior rounds, and never
        //    reused/mutated while a caller retains an earlier `Arc<P>`.
        let report_drops = Arc::new(AtomicUsize::new(0));
        let board = PlanBoard::with_spin(
            4,
            Duration::from_secs(5),
            decide_tracked,
            None,
            SpinBudget::from_us(500, 20_000),
        );
        // Round 1 warms and arms the fast path at key 2.
        let warm_bar = Arc::new(Barrier::new(4));
        std::thread::scope(|s| {
            for r in 0..4usize {
                let b = Arc::clone(&board);
                let drops = Arc::clone(&report_drops);
                let bar = Arc::clone(&warm_bar);
                s.spawn(move || {
                    bar.wait();
                    let p = b
                        .report(
                            r,
                            1,
                            TrackedReport {
                                value: 10 + r as u64,
                                drops,
                            },
                        )
                        .unwrap();
                    assert_eq!(p.sum, 46);
                });
            }
        });
        assert_eq!(board.fast.word.load(Ordering::Acquire), encode_fast_key(2));

        let run_round = |key: u64| -> Arc<TrackedPlan> {
            let mut out = Vec::with_capacity(4);
            let bar = Arc::new(Barrier::new(4));
            std::thread::scope(|s| {
                let hs: Vec<_> = (0..4usize)
                    .map(|r| {
                        let b = Arc::clone(&board);
                        let drops = Arc::clone(&report_drops);
                        let bar = Arc::clone(&bar);
                        s.spawn(move || {
                            bar.wait();
                            b.report(
                                r,
                                key,
                                TrackedReport {
                                    value: key * 10 + r as u64,
                                    drops,
                                },
                            )
                            .unwrap()
                        })
                    })
                    .collect();
                for h in hs {
                    out.push(h.join().unwrap());
                }
            });
            for p in &out[1..] {
                assert!(Arc::ptr_eq(&out[0], p));
            }
            out.into_iter().next().unwrap()
        };

        let p2 = run_round(2);
        let p2_ptr = Arc::as_ptr(&p2);
        assert_eq!(p2.sum, 86);
        drop(p2);
        let p3 = run_round(3);
        let p3_ptr = Arc::as_ptr(&p3);
        assert_eq!(p3.sum, 126);
        drop(p3);
        // Round 4 reuses bank 0 (`p2`'s `Arc`), round 5 reuses bank 1 (`p3`'s `Arc`).
        let p4 = run_round(4);
        assert_eq!(p4.sum, 166);
        assert_eq!(
            Arc::as_ptr(&p4),
            p2_ptr,
            "round 4 should recycle bank 0's Arc<P> allocation in place"
        );
        // Retain `p4` across rounds 5 and 6: round 6 must allocate a fresh Arc<P>
        // and leave the retained `p4` untouched.
        let p5 = run_round(5);
        assert_eq!(p5.sum, 206);
        assert_eq!(
            Arc::as_ptr(&p5),
            p3_ptr,
            "round 5 should recycle bank 1's Arc<P> allocation in place"
        );
        drop(p5);
        let p6 = run_round(6);
        assert_eq!(p6.sum, 246);
        assert_ne!(
            Arc::as_ptr(&p6),
            Arc::as_ptr(&p4),
            "retained Arc<P> must not be overwritten in place"
        );
        assert_eq!(p4.sum, 166, "retained Arc<P> value must remain immutable");
        drop(p4);
        drop(p6);

        // Escalate round 7 with partial arrivals (rank 3 delayed past 20 ms spin budget), then re-arm.
        std::thread::scope(|s| {
            for r in 0..4usize {
                let b = Arc::clone(&board);
                let drops = Arc::clone(&report_drops);
                s.spawn(move || {
                    if r == 3 {
                        std::thread::sleep(Duration::from_millis(30));
                    }
                    let p = b
                        .report(
                            r,
                            7,
                            TrackedReport {
                                value: 70 + r as u64,
                                drops,
                            },
                        )
                        .unwrap();
                    assert_eq!(p.sum, 286);
                });
            }
        });
        drop(board);
        // 7 rounds * 4 reports = 28 reports + 7 plans = 35 drops total.
        assert_eq!(
            report_drops.load(Ordering::Acquire),
            7 * 4 + 7,
            "every report and plan must drop exactly once across fast + escalated rounds"
        );

        // 2. Single-rank (`degree == 1`) fast path recycling + immutability on retain.
        let single_drops = Arc::new(AtomicUsize::new(0));
        let single = PlanBoard::new(1, Duration::from_secs(5), decide_tracked);
        let s1 = single
            .report(
                0,
                1,
                TrackedReport {
                    value: 1,
                    drops: Arc::clone(&single_drops),
                },
            )
            .unwrap();
        drop(s1);
        let s2 = single
            .report(
                0,
                2,
                TrackedReport {
                    value: 2,
                    drops: Arc::clone(&single_drops),
                },
            )
            .unwrap();
        let s2_ptr = Arc::as_ptr(&s2);
        drop(s2);
        let s3 = single
            .report(
                0,
                3,
                TrackedReport {
                    value: 3,
                    drops: Arc::clone(&single_drops),
                },
            )
            .unwrap();
        drop(s3);
        let s4 = single
            .report(
                0,
                4,
                TrackedReport {
                    value: 4,
                    drops: Arc::clone(&single_drops),
                },
            )
            .unwrap();
        assert_eq!(Arc::as_ptr(&s4), s2_ptr);
        assert_eq!(s4.sum, 4);
        // Retain `s4` through round 6 -> must allocate fresh without mutating `s4`.
        let s5 = single
            .report(
                0,
                5,
                TrackedReport {
                    value: 5,
                    drops: Arc::clone(&single_drops),
                },
            )
            .unwrap();
        drop(s5);
        let s6 = single
            .report(
                0,
                6,
                TrackedReport {
                    value: 6,
                    drops: Arc::clone(&single_drops),
                },
            )
            .unwrap();
        assert_ne!(Arc::as_ptr(&s6), Arc::as_ptr(&s4));
        assert_eq!(s4.sum, 4);
        assert_eq!(s6.sum, 6);
        drop(s4);
        drop(s6);
        drop(single);
        assert_eq!(single_drops.load(Ordering::Acquire), 6 + 6);

        // 3. Fast-path decider panic: `FastReportsGuard` drops every report once.
        let panic_drops = Arc::new(AtomicUsize::new(0));
        let pboard = PlanBoard::new(2, Duration::from_secs(5), decide_panic_on_two);
        std::thread::scope(|s| {
            let b = Arc::clone(&pboard);
            let d = Arc::clone(&panic_drops);
            let t0 = s.spawn(move || {
                b.report(
                    0,
                    1,
                    TrackedReport {
                        value: 10,
                        drops: d,
                    },
                )
                .unwrap()
            });
            let _ = pboard
                .report(
                    1,
                    1,
                    TrackedReport {
                        value: 20,
                        drops: Arc::clone(&panic_drops),
                    },
                )
                .unwrap();
            let _ = t0.join().unwrap();
        });
        assert_eq!(pboard.fast.word.load(Ordering::Acquire), encode_fast_key(2));
        let t0 = {
            let b = Arc::clone(&pboard);
            let d = Arc::clone(&panic_drops);
            std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    b.report(
                        0,
                        2,
                        TrackedReport {
                            value: 200,
                            drops: d,
                        },
                    )
                }))
            })
        };
        let t1 = {
            let b = Arc::clone(&pboard);
            let d = Arc::clone(&panic_drops);
            std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    b.report(
                        1,
                        2,
                        TrackedReport {
                            value: 201,
                            drops: d,
                        },
                    )
                }))
            })
        };
        let _ = (t0.join().unwrap(), t1.join().unwrap());
        drop(pboard);
        // Round 1 (2 reports + 1 plan) + Round 2 (2 reports, 0 plans due to panic) = 5.
        assert_eq!(
            panic_drops.load(Ordering::Acquire),
            5,
            "FastReportsGuard must drop every report exactly once on decider unwind"
        );

        // 4. `FastBank::drop` drops any `SLOT_READY` report left in an incomplete
        //    bank without double-dropping empty or sealed slots.
        let drop_only = Arc::new(AtomicUsize::new(0));
        {
            let bank: FastBank<TrackedReport, TrackedPlan> = FastBank::new(3);
            // SAFETY: Test has exclusive ownership of `bank` and initializes
            // slots 0 and 2 before marking them `SLOT_READY`.
            unsafe {
                (*bank.reports[0].get()).write(TrackedReport {
                    value: 1,
                    drops: Arc::clone(&drop_only),
                });
                (*bank.reports[2].get()).write(TrackedReport {
                    value: 2,
                    drops: Arc::clone(&drop_only),
                });
            }
            bank.slot_state[0].store(SLOT_READY, Ordering::Release);
            bank.slot_state[1].store(SLOT_EMPTY, Ordering::Release);
            bank.slot_state[2].store(SLOT_READY, Ordering::Release);
        }
        assert_eq!(
            drop_only.load(Ordering::Acquire),
            2,
            "FastBank::drop must drop exactly the SLOT_READY slots"
        );
    }
}
