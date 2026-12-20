//! Bounded admission fill and hold (`docs/61-admission-fill-hold.md`,
//! `docs/62-admission-gate-preconditions.md`).
//!
//! The dispatch loop used to take one blocking `recv` and a non-blocking
//! `try_iter` snapshot, so a barrier-released burst formed its first wave from
//! whichever connections had won the parse race. This queue fills a wave up to
//! `max_batch` immediately when it can, otherwise waits a small settle window
//! after the last arrival for companions, capped by a no-starvation hold from the
//! oldest job's arrival. In the default adaptive mode a ready dispatch loop takes
//! immediately and the window applies only while another wave is in flight;
//! fixed mode keeps the pre-adaptive wait as the measurement control.
//!
//! Pure and clock-injected: the tests drive it with a fake clock.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// Behaviour of a settle window.
///
/// The window's meaning belongs to its consumer: the rank admission queue
/// takes a ready job immediately in `Adaptive` and applies the window only
/// while another wave is in flight, while the world front follows head
/// arrivals. `Fixed` is the pre-adaptive test control arm:
/// wait up to `settle`, bounded by `hold` on the rank queue and measured from
/// the first arrival on the wave front.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum SettleMode {
    /// Default. No wait where the consumer has nothing to overlap; each flag's
    /// help states the exact rule.
    #[default]
    Adaptive,
    /// Pre-adaptive control arm: always wait up to the settle window.
    Fixed,
}

/// The admission window. `settle == 0` is the legacy snapshot behaviour (take
/// whatever is already queued, never wait); the control arm for measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    pub settle: Duration,
    pub hold: Duration,
    pub mode: SettleMode,
}

impl Policy {
    /// The gate's derived hold for a settle window:
    /// `hold = max(settle, min(2 * settle, 10 ms))`.
    ///
    /// The inner `min` alone would fall below settle once the measured spread
    /// (and therefore settle) exceeds 5 ms; the outer `max` keeps the
    /// no-starvation bound at or above the settle window in every case.
    pub fn derived(settle_us: u64) -> Self {
        let settle = Duration::from_micros(settle_us);
        let doubled = settle_us.saturating_mul(2).min(10_000);
        Self {
            settle,
            hold: Duration::from_micros(doubled).max(settle),
            mode: SettleMode::Adaptive,
        }
    }

    /// The adaptive default: `hold_us == 0` derives the hold from the settle
    /// rule above; an explicit hold is raised to at least `settle`, so the
    /// settle window can never extend past the no-starvation bound.
    pub fn new(settle_us: u64, hold_us: u64) -> Self {
        if hold_us == 0 {
            return Self::derived(settle_us);
        }
        let settle = Duration::from_micros(settle_us);
        Self {
            settle,
            hold: Duration::from_micros(hold_us).max(settle),
            mode: SettleMode::Adaptive,
        }
    }

    /// The pre-adaptive control arm: always wait up to `settle` from the last
    /// arrival, bounded by the same hold rule as [`Policy::new`].
    pub fn fixed(settle_us: u64, hold_us: u64) -> Self {
        Self {
            mode: SettleMode::Fixed,
            ..Self::new(settle_us, hold_us)
        }
    }

    /// [`Policy::new`] with an explicit settle mode.
    pub fn with_mode(settle_us: u64, hold_us: u64, mode: SettleMode) -> Self {
        match mode {
            SettleMode::Adaptive => Self::new(settle_us, hold_us),
            SettleMode::Fixed => Self::fixed(settle_us, hold_us),
        }
    }
}

/// What the dispatch loop should do next.
#[derive(Debug, PartialEq, Eq)]
pub enum Launch<T> {
    /// Launch these jobs now. `queued` is what remains after the take and
    /// `waited` is the oldest item's wait (the R2.5 witness).
    Now {
        items: Vec<T>,
        queued: usize,
        waited: Duration,
    },
    /// Nothing queued: block on the channel until a job arrives.
    Idle,
    /// Wait at most until this instant, then ask again.
    WaitUntil(Instant),
}

/// Arrival-ordered pending jobs. One queue per dispatch loop.
pub struct Queue<T> {
    pending: VecDeque<(Instant, T)>,
}

/// Whether `lanes` names every integer in `0..expected` exactly once.
fn complete_lane_set(lanes: &mut [usize], expected: usize) -> bool {
    if expected == 0 || lanes.len() != expected {
        return false;
    }
    if lanes.iter().any(|&lane| lane >= expected) {
        return false;
    }
    lanes.sort_unstable();
    lanes.windows(2).all(|pair| pair[0] != pair[1])
}

impl<T> Default for Queue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Queue<T> {
    pub fn new() -> Self {
        Self {
            pending: VecDeque::new(),
        }
    }

    /// Insert keeping the queue ordered by arrival stamp (stable for equal
    /// stamps). Concurrent pipelined reader threads stamp `enqueued_at` before
    /// sending, so their sends can reach the dispatch loop out of stamp order;
    /// appending blindly would put a newer job at the head, letting it launch
    /// ahead of an older arrival and extending or shortening the settle/hold
    /// deadlines from the wrong stamps.
    pub fn push(&mut self, at: Instant, item: T) {
        let pos = self
            .pending
            .iter()
            .rposition(|(existing, _)| *existing <= at)
            .map_or(0, |index| index + 1);
        self.pending.insert(pos, (at, item));
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    pub fn len(&self) -> usize {
        self.pending.len()
    }

    /// The oldest queued item whose key is present, and its arrival stamp,
    /// without removing it. The wave dispatcher scans for a tagged job instead
    /// of looking only at the queue head: an untagged row (a direct client, or
    /// a diagnostic probe on a path the front does not answer) may be queued in
    /// front of a wave, and ordinary admission must never consume a tagged
    /// lane. `None` means no item matched, so the ordinary settle policy cannot
    /// split a wave.
    pub fn oldest_matching<U>(&self, key: impl Fn(&T) -> Option<U>) -> Option<(Instant, U)> {
        self.pending
            .iter()
            .find_map(|(at, item)| key(item).map(|matched| (*at, matched)))
    }

    /// Remove every item whose group key is `id`, but only when the queue
    /// already holds exactly `expected` of them and every lane in
    /// `0..expected` appears once. Leaving the queue untouched on a short wave
    /// is what lets the dispatcher wait for the rest without re-stamping
    /// arrivals.
    ///
    /// A group larger than `expected` is not a wave this build formed (two
    /// fronts sharing one id, or a duplicate lane), and a group whose full
    /// count still repeats one lane (or names one outside `0..expected`) is
    /// equally malformed: it is left queued so the caller can fail closed
    /// instead of slicing a lane set by luck.
    pub fn take_group(
        &mut self,
        id: u64,
        expected: usize,
        key: impl Fn(&T) -> Option<(u64, usize)>,
    ) -> Option<Vec<(Instant, T)>> {
        if expected == 0 {
            return None;
        }
        let mut lanes = Vec::new();
        for (_, item) in &self.pending {
            if let Some((item_id, lane)) = key(item) {
                if item_id == id {
                    lanes.push(lane);
                }
            }
        }
        if !complete_lane_set(&mut lanes, expected) {
            return None;
        }
        let mut taken = Vec::with_capacity(expected);
        let mut rest = VecDeque::with_capacity(self.pending.len() - expected);
        for (at, item) in self.pending.drain(..) {
            if key(&item).is_some_and(|(item_id, _)| item_id == id) {
                taken.push((at, item));
            } else {
                rest.push_back((at, item));
            }
        }
        self.pending = rest;
        Some(taken)
    }

    /// Whether `id`'s queued items are exactly the announced lane set: one
    /// item for every lane in `0..expected`, with no duplicate or out-of-range
    /// lane id. `take_group` remains the atomic removal seam.
    pub fn group_lanes_valid(
        &self,
        id: u64,
        expected: usize,
        key: impl Fn(&T) -> Option<(u64, usize)>,
    ) -> bool {
        if expected == 0 {
            return false;
        }
        let mut lanes = Vec::new();
        for (_, item) in &self.pending {
            if let Some((item_id, lane)) = key(item) {
                if item_id == id {
                    lanes.push(lane);
                }
            }
        }
        complete_lane_set(&mut lanes, expected)
    }

    /// How many queued items belong to `id`. Diagnostic only; `take_group`
    /// remains the atomic seam.
    pub fn group_len(&self, id: u64, key: impl Fn(&T) -> Option<u64>) -> usize {
        self.pending
            .iter()
            .filter(|(_, item)| key(item) == Some(id))
            .count()
    }

    /// Remove the oldest queued job. Used by an active batch to admit work that
    /// was waiting when a lane completed, without waiting for the whole wave to
    /// drain.
    pub fn pop_front(&mut self) -> Option<(Instant, T)> {
        self.pending.pop_front()
    }

    /// Remove and return every queued item satisfying `pred` in FIFO order,
    /// leaving all non-matching items in place.
    pub fn take_matching(&mut self, mut pred: impl FnMut(&T) -> bool) -> Vec<(Instant, T)> {
        if !self.pending.iter().any(|(_, item)| pred(item)) {
            return Vec::new();
        }
        let mut taken = Vec::new();
        let mut rest = VecDeque::with_capacity(self.pending.len());
        for (at, item) in self.pending.drain(..) {
            if pred(&item) {
                taken.push((at, item));
            } else {
                rest.push_back((at, item));
            }
        }
        self.pending = rest;
        taken
    }

    /// Decide the next action. `now` is the caller's clock; `busy` reports
    /// whether another wave is already in flight.
    ///
    /// - queue empty: `Idle` (the caller blocks on its channel);
    /// - `max_batch <= 1`, `settle == 0`, or at least `max_batch` queued: take
    ///   up to `max_batch` immediately;
    /// - adaptive and not busy: take immediately (a ready dispatch loop has
    ///   nothing to coalesce with, so the settle window would only add latency);
    /// - otherwise (adaptive while busy, or fixed in either state) wait until
    ///   `min(last_arrival + settle, oldest + hold)`.
    pub fn next(
        &mut self,
        now: Instant,
        max_batch: usize,
        policy: Policy,
        busy: bool,
    ) -> Launch<T> {
        if self.pending.is_empty() {
            return Launch::Idle;
        }
        if max_batch <= 1 || policy.settle.is_zero() || self.pending.len() >= max_batch {
            return self.take(now, max_batch);
        }
        if policy.mode == SettleMode::Adaptive && !busy {
            return self.take(now, max_batch);
        }
        let oldest = self.pending.front().map(|(at, _)| *at).unwrap_or(now);
        let last = self.pending.back().map(|(at, _)| *at).unwrap_or(now);
        let deadline = (last + policy.settle).min(oldest + policy.hold);
        if now >= deadline {
            self.take(now, max_batch)
        } else {
            Launch::WaitUntil(deadline)
        }
    }

    fn take(&mut self, now: Instant, max_batch: usize) -> Launch<T> {
        let count = self.pending.len().min(max_batch.max(1));
        let oldest = self.pending.front().map(|(at, _)| *at).unwrap_or(now);
        let items: Vec<T> = self.pending.drain(..count).map(|(_, item)| item).collect();
        Launch::Now {
            items,
            queued: self.pending.len(),
            waited: now.saturating_duration_since(oldest),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(base: Instant, us: u64) -> Instant {
        base + Duration::from_micros(us)
    }

    /// Drive the queue with a fake clock: arrivals are absolute microseconds,
    /// dispatch is instantaneous unless `dispatch_us` is given. Returns
    /// `(launch_us, lanes)` so tests can pin the timing, not only the shape.
    fn waves(
        arrivals: &[u64],
        max_batch: usize,
        settle_us: u64,
        hold_us: u64,
        dispatch_us: u64,
    ) -> Vec<(u64, usize)> {
        let policy = Policy::fixed(settle_us, hold_us);
        let base = Instant::now();
        let mut queue = Queue::new();
        let mut next_arrival = 0usize;
        let mut now = 0u64;
        let mut out = Vec::new();
        loop {
            while next_arrival < arrivals.len() && arrivals[next_arrival] <= now {
                queue.push(at(base, arrivals[next_arrival]), next_arrival);
                next_arrival += 1;
            }
            match queue.next(at(base, now), max_batch, policy, true) {
                Launch::Now { items, waited, .. } => {
                    assert!(
                        waited <= Duration::from_micros(hold_us),
                        "no starvation: {waited:?} > hold {hold_us}us"
                    );
                    out.push((now, items.len()));
                    now = now.saturating_add(dispatch_us);
                }
                Launch::WaitUntil(deadline) => {
                    let deadline_us = (deadline - base).as_micros() as u64;
                    // Advance to the next arrival or the deadline, whichever is
                    // first: an arrival extends the settle window exactly as it
                    // does in the server.
                    now = match arrivals.get(next_arrival) {
                        Some(at) => (*at).min(deadline_us),
                        None => deadline_us,
                    };
                }
                Launch::Idle => {
                    if next_arrival >= arrivals.len() {
                        break;
                    }
                    now = arrivals[next_arrival];
                }
            }
        }
        out
    }

    fn lens(waves: &[(u64, usize)]) -> Vec<usize> {
        waves.iter().map(|(_, n)| *n).collect()
    }

    /// Eight barrier-released requests with a sub-millisecond spread form two
    /// full waves, which is the gate rule (`[4,4]`).
    #[test]
    fn eight_simultaneous_requests_form_four_and_four() {
        let arrivals: Vec<u64> = (0..8).map(|i| i * 10).collect();
        assert_eq!(lens(&waves(&arrivals, 4, 2_000, 10_000, 0)), vec![4, 4]);
    }

    /// A lone request under the fixed control arm waits the settle window for
    /// companions, then goes alone. Adaptive mode takes it immediately (see
    /// `an_idle_lone_request_launches_with_zero_wait`).
    #[test]
    fn a_lone_request_waits_settle_then_launches() {
        assert_eq!(waves(&[0], 4, 2_000, 10_000, 0), vec![(2_000, 1)]);
    }

    /// Below `max_batch`, a fixed-mode wave does not leave the queue before the
    /// settle window: the decision is `WaitUntil` and both jobs are still
    /// queued. At the deadline the full wave leaves.
    #[test]
    fn a_wave_does_not_leave_the_queue_before_the_settle_window() {
        let base = Instant::now();
        let policy = Policy::fixed(2_000, 10_000);
        let mut queue = Queue::new();
        queue.push(base, 1);
        queue.push(base, 2);
        match queue.next(base, 4, policy, true) {
            Launch::WaitUntil(deadline) => {
                assert_eq!(
                    deadline,
                    at(base, 2_000),
                    "settle is measured from the last arrival"
                )
            }
            other => panic!("expected a settle wait, got {other:?}"),
        }
        assert_eq!(queue.len(), 2, "nothing is taken before the settle window");
        match queue.next(at(base, 2_000), 4, policy, true) {
            Launch::Now { items, queued, .. } => {
                assert_eq!(items, vec![1, 2]);
                assert_eq!(queued, 0);
            }
            other => panic!("expected the wave at the settle deadline, got {other:?}"),
        }
        assert_eq!(queue.len(), 0, "the wave has left the queue");
    }

    /// Adaptive mode on an idle dispatch loop has nothing to coalesce with: a
    /// lone request launches at once, with zero recorded wait. This is the
    /// latency the front hold used to add.
    #[test]
    fn an_idle_lone_request_launches_with_zero_wait() {
        let policy = Policy::new(2_000, 10_000);
        assert_eq!(policy.mode, SettleMode::Adaptive);
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(base, 1);
        match queue.next(base, 4, policy, false) {
            Launch::Now {
                items,
                queued,
                waited,
            } => {
                assert_eq!(items, vec![1]);
                assert_eq!(queued, 0);
                assert_eq!(
                    waited,
                    Duration::ZERO,
                    "adaptive takes immediately when idle"
                );
            }
            other => panic!("expected an immediate lone launch, got {other:?}"),
        }
        assert!(queue.is_empty());
    }

    /// While a wave is in flight the adaptive window still applies: the queue
    /// waits until `last + settle`, and the boundary call takes the whole
    /// cohort.
    #[test]
    fn a_busy_queue_waits_the_settle_window() {
        let policy = Policy::new(2_000, 10_000);
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(base, 1);
        queue.push(at(base, 100), 2);
        queue.push(at(base, 100), 3);
        match queue.next(base, 4, policy, true) {
            Launch::WaitUntil(deadline) => {
                assert_eq!(deadline, at(base, 2_100), "settle from the last arrival")
            }
            other => panic!("expected a settle wait while busy, got {other:?}"),
        }
        assert_eq!(queue.len(), 3, "nothing is taken while the wave runs");
        match queue.next(at(base, 2_099), 4, policy, true) {
            Launch::WaitUntil(deadline) => assert_eq!(deadline, at(base, 2_100)),
            other => panic!("expected the window to hold just before it ends, got {other:?}"),
        }
        match queue.next(at(base, 2_100), 4, policy, true) {
            Launch::Now {
                items,
                queued,
                waited,
            } => {
                assert_eq!(items, vec![1, 2, 3]);
                assert_eq!(queued, 0);
                assert_eq!(waited, Duration::from_micros(2_100));
            }
            other => panic!("expected the cohort at the boundary, got {other:?}"),
        }
    }

    /// A boundary call that finds the dispatch loop idle takes immediately, and
    /// `waited` is measured from arrival, not from the old settle deadline.
    #[test]
    fn an_idle_boundary_call_takes_immediately_after_the_window() {
        let policy = Policy::new(2_000, 10_000);
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(base, 1);
        queue.push(at(base, 1_500), 2);
        // The pre-adaptive shape would wait until last + settle = 3.5 ms.
        match queue.next(at(base, 2_000), 4, policy, false) {
            Launch::Now {
                items,
                queued,
                waited,
            } => {
                assert_eq!(items, vec![1, 2]);
                assert_eq!(queued, 0);
                assert_eq!(
                    waited,
                    Duration::from_micros(2_000),
                    "the wait is attributed to the oldest arrival"
                );
            }
            other => panic!("expected an immediate idle launch, got {other:?}"),
        }
    }

    /// The fixed control arm keeps the old lone-request behaviour: it waits the
    /// settle window even though the dispatch loop is idle.
    #[test]
    fn fixed_keeps_the_old_lone_request_settle() {
        let policy = Policy::fixed(2_000, 10_000);
        assert_eq!(policy.mode, SettleMode::Fixed);
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(base, 1);
        match queue.next(base, 4, policy, false) {
            Launch::WaitUntil(deadline) => assert_eq!(deadline, at(base, 2_000)),
            other => panic!("expected the fixed control to wait, got {other:?}"),
        }
        assert_eq!(queue.len(), 1, "the lone request is still queued");
        match queue.next(at(base, 2_000), 4, policy, false) {
            Launch::Now { items, waited, .. } => {
                assert_eq!(items, vec![1]);
                assert_eq!(waited, Duration::from_micros(2_000));
            }
            other => panic!("expected the lone launch at the deadline, got {other:?}"),
        }
    }

    /// The no-starvation hold still bounds an adaptive busy wait: the settle
    /// window never extends the take past the oldest arrival plus hold, and an
    /// explicit hold below settle is still raised.
    #[test]
    fn the_hold_floor_still_bounds_adaptive_waits() {
        let d = |us: u64| Duration::from_micros(us);
        let policy = Policy::new(2_000, 4_000);
        assert_eq!(policy.mode, SettleMode::Adaptive);
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(base, 1);
        queue.push(at(base, 1_000), 2);
        queue.push(at(base, 2_500), 3);
        // last + settle = 4.5 ms but oldest + hold = 4 ms, so the hold wins.
        match queue.next(at(base, 3_000), 4, policy, true) {
            Launch::WaitUntil(deadline) => assert_eq!(deadline, at(base, 4_000)),
            other => panic!("expected the hold to bound the wait, got {other:?}"),
        }
        match queue.next(at(base, 4_000), 4, policy, true) {
            Launch::Now { items, waited, .. } => {
                assert_eq!(items, vec![1, 2, 3]);
                assert_eq!(waited, d(4_000));
                assert!(waited <= policy.hold, "the hold is a hard bound");
            }
            other => panic!("expected the hold-bounded launch, got {other:?}"),
        }
        assert_eq!(
            Policy::new(5_000, 1_000).hold,
            d(5_000),
            "an explicit hold below settle is raised to settle"
        );
    }

    /// Five simultaneous requests: a full wave, then the remainder after settle.

    #[test]
    fn the_hold_bounds_the_oldest_arrival() {
        let arrivals: Vec<u64> = (0..20).map(|i| i * 1_900).collect();
        let got = waves(&arrivals, 8, 2_000, 5_000, 0);
        assert!(got.iter().all(|(_, n)| *n >= 1 && *n <= 8), "{got:?}");
        assert_eq!(got.iter().map(|(_, n)| *n).sum::<usize>(), 20);
    }

    /// The hold rule never falls below settle: derived is
    /// max(settle, min(2*settle, 10 ms)), and an explicit hold is raised to at
    /// least settle rather than silently starving the settle window.
    #[test]
    fn the_hold_never_falls_below_settle() {
        let d = |us: u64| Duration::from_micros(us);
        assert_eq!(Policy::derived(2_000).hold, d(4_000));
        assert_eq!(Policy::derived(5_000).hold, d(10_000));
        assert_eq!(Policy::derived(6_000).hold, d(10_000));
        assert_eq!(Policy::derived(12_000).hold, d(12_000));
        assert_eq!(Policy::new(6_000, 0).hold, d(10_000));
        assert_eq!(Policy::new(3_000, 2_000).hold, d(3_000));
        assert_eq!(Policy::new(2_000, 2_000).hold, d(2_000));
        assert_eq!(Policy::derived(2_000).mode, SettleMode::Adaptive);
        assert_eq!(Policy::new(2_000, 0).mode, SettleMode::Adaptive);
        assert_eq!(Policy::fixed(2_000, 0).mode, SettleMode::Fixed);
        assert_eq!(
            Policy::with_mode(2_000, 0, SettleMode::Fixed).hold,
            d(4_000),
            "with_mode keeps the hold floor"
        );
        assert_eq!(
            Policy::with_mode(2_000, 0, SettleMode::Fixed).settle,
            d(2_000)
        );
    }

    /// The historical settle=0 control shapes: mode A `[3,4]` and mode B
    /// `[2,4,2]`. They are recorded only and are not a gate pass condition;
    /// the M3R control passes on a short first outer wave with truthful
    /// arrival attribution. This pins the policy half for the observed wave
    /// partitions (a lone trailing lane is not a step-0 line and is filtered,
    /// as the rule does).
    #[test]
    fn settle_zero_reproduces_the_exact_control_shapes() {
        fn legacy_step0(partition: &[usize]) -> Vec<usize> {
            let policy = Policy::fixed(0, 0);
            let base = Instant::now();
            let mut queue = Queue::new();
            let mut waves = Vec::new();
            for (wave, count) in partition.iter().enumerate() {
                for i in 0..*count {
                    queue.push(at(base, wave as u64), i);
                }
                match queue.next(at(base, wave as u64), 4, policy, false) {
                    Launch::Now { items, .. } => waves.push(items.len()),
                    other => panic!("expected a launch, got {other:?}"),
                }
            }
            waves.into_iter().filter(|n| *n >= 2).collect()
        }
        assert_eq!(legacy_step0(&[3, 4, 1]), vec![3, 4]);
        assert_eq!(legacy_step0(&[2, 4, 2]), vec![2, 4, 2]);
    }

    /// The control arm's defining property is "no wait", not a replay of a
    /// partition that was handed to the test: with settle 0, whatever is
    /// already queued launches at the same instant, even below max_batch.
    #[test]
    fn settle_zero_launches_without_waiting() {
        let policy = Policy::fixed(0, 10_000);
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(base, 1);
        queue.push(base, 2);
        match queue.next(base, 4, policy, false) {
            Launch::Now {
                items,
                queued,
                waited,
            } => {
                assert_eq!(items, vec![1, 2]);
                assert_eq!(queued, 0);
                assert_eq!(waited, Duration::ZERO, "settle=0 is the legacy snapshot");
            }
            other => panic!("expected an immediate launch, got {other:?}"),
        }
    }

    /// Ported from the duplicate PR47 policy suite: pin the launch instant, not
    /// only the wave shape. A full wave launches as soon as the fourth arrival is
    /// queued; the second fills from the backlog.
    #[test]
    fn fill_launches_at_max_batch_without_waiting() {
        let arrivals = [0, 10, 20, 30, 40, 50, 60, 70];
        assert_eq!(
            waves(&arrivals, 4, 2_000, 10_000, 0),
            vec![(30, 4), (70, 4)]
        );
    }

    /// Eight arrivals 0.5 ms apart fill the wave from the backlog: the fourth
    /// arrival trips the fill rule at 1.5 ms, before the 2 ms settle expires.
    /// This is the row that separates "backlog fills" from "settle coalesces".
    #[test]
    fn eight_half_ms_apart_fill_the_backlog() {
        let arrivals: Vec<u64> = (0..8).map(|i| i * 500).collect();
        assert_eq!(
            waves(&arrivals, 4, 2_000, 10_000, 0),
            vec![(1_500, 4), (3_500, 4)]
        );
    }

    #[test]
    fn three_arrivals_inside_settle_coalesce() {
        assert_eq!(
            waves(&[0, 500, 1_000], 4, 2_000, 10_000, 0),
            vec![(3_000, 3)]
        );
    }

    /// Five simultaneous: full wave now, remainder after settle.
    #[test]
    fn five_simultaneous_are_four_then_one() {
        assert_eq!(
            waves(&[0, 0, 0, 0, 0], 4, 2_000, 10_000, 0),
            vec![(0, 4), (2_000, 1)]
        );
    }

    /// max_batch 1 never waits, whatever the settle.
    #[test]
    fn max_batch_one_never_waits() {
        assert_eq!(
            waves(&[0, 500, 1_000], 1, 2_000, 10_000, 0),
            vec![(0, 1), (500, 1), (1_000, 1)]
        );
    }

    /// A trickle slower than settle keeps extending the window; the oldest job's
    /// hold launches the first wave (21 arrivals inside 10 ms).
    #[test]
    fn hold_caps_a_trickle_that_keeps_extending_settle() {
        let arrivals: Vec<u64> = (0..40).map(|i| i * 500).collect();
        let got = waves(&arrivals, 64, 2_000, 10_000, 0);
        assert_eq!(got[0], (10_000, 21), "the hold bound launches the wave");
        assert!(got.iter().all(|(_, lanes)| *lanes > 0));
    }

    /// Skew beyond settle but inside hold is the defined short-wave failure.
    /// Every arrival is 3 ms after the previous one, so each settle window
    /// expires alone: the exact shape is eight one-lane waves, not merely
    /// "some wave is short".
    #[test]
    fn skew_beyond_settle_yields_short_waves() {
        let arrivals: Vec<u64> = (0..8).map(|i| i * 3_000).collect();
        let expected: Vec<(u64, usize)> = (0..8).map(|i| (2_000 + i * 3_000, 1)).collect();
        assert_eq!(waves(&arrivals, 4, 2_000, 10_000, 0), expected);
    }

    /// Arrivals queued while a decode wave ran already have an expired hold; the
    /// next decision launches at once and does not wait another settle (Q2).
    #[test]
    fn an_expired_hold_launches_immediately_after_a_decode_wave() {
        let policy = Policy::fixed(2_000, 10_000);
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(at(base, 0), "a");
        queue.push(at(base, 100), "b");
        queue.push(at(base, 200), "c");
        match queue.next(at(base, 20_000), 4, policy, false) {
            Launch::Now { items, waited, .. } => {
                assert_eq!(items.len(), 3);
                assert!(waited >= Duration::from_micros(19_800));
            }
            other => panic!("expected a launch, got {other:?}"),
        }
    }

    /// The derived default: hold 0 at settle 2 ms is 4 ms (max(settle,
    /// min(2*settle, 10 ms))), and a 1.5 ms trickle is launched by that hold
    /// with three lanes rather than waiting for a fourth.
    #[test]
    fn a_derived_hold_launches_a_slow_trickle() {
        let policy = Policy::new(2_000, 0);
        assert_eq!(policy.hold, Duration::from_micros(4_000));
        let arrivals: Vec<u64> = (0..8).map(|i| i * 1_500).collect();
        let got = waves(&arrivals, 8, 2_000, 4_000, 0);
        assert_eq!(
            got[0],
            (4_000, 3),
            "hold from the oldest, not settle: {got:?}"
        );
    }

    /// Two concurrent pipelined readers can stamp `enqueued_at` in one order
    /// and reach the queue in the other. The queue must still order by arrival
    /// stamp: the older job launches first, and the settle/hold deadlines use
    /// the true oldest and newest stamps.
    #[test]
    fn out_of_order_enqueue_keeps_arrival_order_and_oldest_wait() {
        let policy = Policy::fixed(2_000, 10_000);
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(at(base, 100), "newer");
        queue.push(at(base, 0), "older");
        match queue.next(at(base, 2_050), 4, policy, true) {
            Launch::WaitUntil(deadline) => {
                assert_eq!(
                    deadline,
                    at(base, 2_100),
                    "settle is measured from the newest stamp, not the queue back"
                );
            }
            other => panic!("expected the queue to wait for the settle window, got {other:?}"),
        }
        match queue.next(at(base, 2_100), 4, policy, true) {
            Launch::Now {
                items,
                queued,
                waited,
            } => {
                assert_eq!(items, vec!["older", "newer"], "arrival order is FIFO");
                assert_eq!(queued, 0);
                assert_eq!(
                    waited,
                    Duration::from_micros(2_100),
                    "the wait belongs to the oldest arrival, not the queue head"
                );
            }
            other => panic!("expected the cohort at the settle deadline, got {other:?}"),
        }
    }

    /// Equal arrival stamps keep their insertion order; the sorted push must
    /// not reorder a same-instant cohort.
    #[test]
    fn equal_arrival_stamps_preserve_insertion_order() {
        let policy = Policy::fixed(0, 0);
        let base = Instant::now();
        let mut queue = Queue::new();
        for item in ["a", "b", "c"] {
            queue.push(base, item);
        }
        match queue.next(base, 3, policy, false) {
            Launch::Now { items, .. } => assert_eq!(items, vec!["a", "b", "c"]),
            other => panic!("expected an immediate launch, got {other:?}"),
        }
    }

    /// Admission is content-blind: a full wave launches even when one job will be
    /// refused later by handle_batch; splitting to avoid a refusal is not allowed.
    #[test]
    fn a_wave_is_not_split_to_avoid_a_request_that_would_be_refused() {
        let policy = Policy::fixed(2_000, 10_000);
        let base = Instant::now();
        let mut queue = Queue::new();
        for i in 0..4 {
            queue.push(at(base, 0), (i, i == 2));
        }
        match queue.next(at(base, 0), 4, policy, true) {
            Launch::Now { items, .. } => {
                assert_eq!(items.len(), 4);
                assert!(items.iter().any(|(_, refused)| *refused));
            }
            other => panic!("expected a launch, got {other:?}"),
        }
    }

    /// A full-count group with a repeated lane (or a lane outside the announced
    /// range) is still not a wave this build formed. It must not be taken, and
    /// `group_lanes_valid` must report it invalid even though the count matches.
    #[test]
    fn take_group_refuses_duplicate_or_out_of_range_lanes_with_a_full_count() {
        let base = Instant::now();
        let key = |job: &(u64, usize)| Some((job.0, job.1));
        let mut queue = Queue::new();
        queue.push(at(base, 0), (9u64, 0usize));
        queue.push(at(base, 10), (9u64, 0usize));
        assert!(
            queue.take_group(9, 2, key).is_none(),
            "lane 0 twice must not stand in for lanes 0 and 1"
        );
        assert!(!queue.group_lanes_valid(9, 2, key));
        assert_eq!(queue.len(), 2, "the malformed group stays queued");

        let mut queue = Queue::new();
        queue.push(at(base, 0), (10u64, 0usize));
        queue.push(at(base, 10), (10u64, 2usize));
        assert!(
            queue.take_group(10, 2, key).is_none(),
            "lane 2 is outside the announced two-lane range"
        );
        assert!(!queue.group_lanes_valid(10, 2, key));
        assert_eq!(queue.len(), 2, "the malformed group stays queued");
    }

    /// A wave is removed atomically only when every lane is queued; a short
    /// wave leaves the queue byte-for-byte untouched so the dispatcher can wait
    /// without re-stamping arrivals.
    #[test]
    fn take_group_removes_only_a_complete_wave() {
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(at(base, 0), (7u64, 0usize));
        queue.push(at(base, 10), (8u64, 0usize));
        queue.push(at(base, 20), (7u64, 1usize));
        let key = |job: &(u64, usize)| Some(job.0);
        let lane_key = |job: &(u64, usize)| Some((job.0, job.1));
        assert!(
            queue.take_group(7, 3, lane_key).is_none(),
            "two of three lanes"
        );
        assert_eq!(queue.group_len(7, key), 2);
        assert_eq!(queue.len(), 3, "a short wave is left untouched");
        let taken = queue
            .take_group(7, 2, lane_key)
            .expect("exactly the queued count is a complete group");
        assert_eq!(
            taken.iter().map(|(_, job)| job.1).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert_eq!(taken[0].0, at(base, 0), "arrival stamps survive");
        assert_eq!(queue.len(), 1, "the other wave stays queued");
        assert_eq!(queue.oldest_matching(|job| Some(job.0)).unwrap().1, 8);
        for lane in 0..3 {
            queue.push(at(base, 30 + lane as u64), (9u64, lane));
        }
        let taken = queue.take_group(9, 3, lane_key).expect("the full wave");
        let lanes: Vec<usize> = taken.iter().map(|(_, job)| job.1).collect();
        assert_eq!(lanes, vec![0, 1, 2]);
        assert_eq!(queue.len(), 1);
    }

    /// An untagged job in front does not hide a tagged group behind it: the
    /// wave scan must find the group, take it whole, and leave the untagged job
    /// for ordinary admission. Otherwise a health probe can split a wave.
    #[test]
    fn oldest_matching_sees_a_group_behind_an_untagged_head() {
        let base = Instant::now();
        let mut queue = Queue::new();
        queue.push(at(base, 0), (0u64, 99usize));
        queue.push(at(base, 10), (7u64, 1usize));
        queue.push(at(base, 20), (7u64, 0usize));
        // Wave ids start at 1; 0 is this test's untagged marker. The same key
        // shape serves the scan and `take_group`.
        let key = |job: &(u64, usize)| (job.0 != 0).then_some(job.0);
        let lane_key = |job: &(u64, usize)| (job.0 != 0).then_some((job.0, job.1));
        assert_eq!(
            queue.oldest_matching(key),
            Some((at(base, 10), 7)),
            "the scan skips the untagged head, not the group"
        );
        let taken = queue
            .take_group(7, 2, lane_key)
            .expect("the complete group");
        assert_eq!(
            taken.iter().map(|(_, job)| job.1).collect::<Vec<_>>(),
            vec![1, 0],
            "the group is taken atomically; the dispatcher sorts lanes"
        );
        assert!(
            queue.oldest_matching(key).is_none(),
            "no tagged job remains"
        );
        match queue.next(at(base, 30), 4, Policy::fixed(0, 0), false) {
            Launch::Now { items, .. } => {
                assert_eq!(items, vec![(0, 99)], "only the untagged job is left");
            }
            other => panic!("expected an ordinary launch, got {other:?}"),
        }
    }

    /// An over-full group is not sliced: a duplicate lane means the wave was
    /// formed by two writers, and the dispatcher must fail closed rather than
    /// launch a lane set chosen by queue order.
    #[test]
    fn take_group_refuses_a_group_wider_than_the_wave() {
        let base = Instant::now();
        let mut queue = Queue::new();
        for lane in 0..4 {
            queue.push(at(base, 0), (9u64, lane));
        }
        let key = |job: &(u64, usize)| Some((job.0, job.1));
        assert!(queue.take_group(9, 3, key).is_none());
        assert_eq!(queue.len(), 4);
    }
}
