//! Spin budgets for the host waits that park on a condvar: the launch gate,
//! the launch-plan boards and the admission boundary (#998).
//!
//! A wait spins in two stages before it parks:
//! 1. Tight `spin_loop` up to [`SpinBudget::tight`] catches lockstep arrivals
//!    on dedicated TP cores in nanoseconds with zero syscalls.
//! 2. Cooperative `yield_now` up to [`SpinBudget::total`] avoids burning CPU
//!    on oversubscribed cores while still re-syncing after a brief preemption
//!    instead of falling into a sustained futex-convoy loop.
//!
//! Barriers spin for up to 1 ms, including a 200 µs tight phase. Admission
//! waits spin up to 200 µs. Zero parks immediately.

use std::time::{Duration, Instant};

/// Tight polling before switching to cooperative yields, in µs.
pub const DEFAULT_TIGHT_US: u64 = 200;
/// Total barrier spin budget (tight + yield), in µs.
pub const DEFAULT_BARRIER_US: u64 = 1_000;
/// Total admission protocol spin budget, in µs.
pub const DEFAULT_ADMIT_US: u64 = 200;
/// The largest budget a caller can ask for, in µs (one minute). Every wait's
/// own deadline cuts a spin shorter; the cap keeps `Instant + total` finite.
pub const MAX_SPIN_US: u64 = 60_000_000;

/// Poll readiness every time; sample the clock and cooperate once per stride.
const SPIN_CHECK_STRIDE: u32 = 32;

/// One wait's spin shape: tight up to `tight`, then yield up to `total`.
/// `tight <= total` always; `total == 0` parks at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpinBudget {
    pub tight: Duration,
    pub total: Duration,
}

impl SpinBudget {
    /// A budget of `min(total_us, MAX_SPIN_US)` whose tight phase is at most
    /// that total.
    pub const fn from_us(tight_us: u64, total_us: u64) -> Self {
        let total_us = if total_us < MAX_SPIN_US {
            total_us
        } else {
            MAX_SPIN_US
        };
        let tight_us = if tight_us < total_us {
            tight_us
        } else {
            total_us
        };
        Self {
            tight: Duration::from_micros(tight_us),
            total: Duration::from_micros(total_us),
        }
    }

    /// The launch gate's and the launch-plan boards' budget: 200 µs tight,
    /// 1 ms total (#998).
    pub const fn barrier() -> Self {
        Self::from_us(DEFAULT_TIGHT_US, DEFAULT_BARRIER_US)
    }

    /// The admission boundary's budget: 200 µs tight / total (#998).
    pub const fn admit() -> Self {
        Self::from_us(DEFAULT_TIGHT_US, DEFAULT_ADMIT_US)
    }

    /// Whether this budget parks at once.
    pub fn is_zero(&self) -> bool {
        self.total.is_zero()
    }

    /// One wait's backoff. Call after each unsuccessful poll; `false`
    /// transfers control to the caller's existing slow path. Keep polling
    /// the release and abort flags even between clock checks.
    #[inline]
    pub fn backoff(self, start: Instant, deadline: Instant) -> impl FnMut() -> bool {
        self.backoff_with(start, deadline, Instant::now, std::thread::yield_now)
    }

    #[inline]
    fn backoff_with(
        self,
        start: Instant,
        deadline: Instant,
        mut now: impl FnMut() -> Instant,
        mut cooperate: impl FnMut(),
    ) -> impl FnMut() -> bool {
        let tight_until = (start + self.tight).min(deadline);
        let spin_until = (start + self.total).min(deadline);
        let mut iter = 0u32;
        move || {
            iter = iter.wrapping_add(1);
            if iter & (SPIN_CHECK_STRIDE - 1) == 0 {
                let t = now();
                if t >= spin_until {
                    return false;
                }
                if t >= tight_until {
                    cooperate();
                    return true;
                }
            }
            std::hint::spin_loop();
            true
        }
    }

    /// Spin from `start` until `done` holds, the budget runs out or
    /// `deadline` passes, whichever is first. Returns whether `done` held.
    pub fn spin(&self, start: Instant, deadline: Instant, mut done: impl FnMut() -> bool) -> bool {
        let mut backoff = self.backoff(start, deadline);
        while !done() {
            if !backoff() {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_serving_budgets_match_the_measured_defaults() {
        assert_eq!(
            SpinBudget::barrier(),
            SpinBudget {
                tight: Duration::from_micros(200),
                total: Duration::from_micros(1_000),
            }
        );
        assert_eq!(
            SpinBudget::admit(),
            SpinBudget {
                tight: Duration::from_micros(200),
                total: Duration::from_micros(200),
            }
        );
    }

    #[test]
    fn the_tight_phase_never_exceeds_the_budget() {
        assert_eq!(
            SpinBudget::from_us(DEFAULT_TIGHT_US, DEFAULT_BARRIER_US),
            SpinBudget {
                tight: Duration::from_micros(200),
                total: Duration::from_micros(1_000),
            }
        );
        let pure = SpinBudget::from_us(1_000, 300);
        assert_eq!(pure.tight, pure.total);
        assert_eq!(pure.total, Duration::from_micros(300));
        assert!(SpinBudget::from_us(25, 0).is_zero());
        assert_eq!(SpinBudget::from_us(25, 0).tight, Duration::ZERO);
        let huge = SpinBudget::from_us(u64::MAX, u64::MAX);
        assert_eq!(huge.total, Duration::from_micros(MAX_SPIN_US));
        assert_eq!(huge.tight, huge.total);
    }

    #[test]
    fn cooperative_backoff_samples_once_per_stride_and_stops_before_yielding() {
        use std::cell::Cell;
        let start = Instant::now();
        for (total, deadline) in [(40, 100), (100, 40)] {
            let us = |n| start + Duration::from_micros(n);
            let mut times = [us(9), us(10), us(39), us(40)].into_iter();
            let yields = Cell::new(0);
            let mut backoff = SpinBudget::from_us(10, total).backoff_with(
                start,
                us(deadline),
                || times.next().expect("extra clock read"),
                || yields.set(yields.get() + 1),
            );
            for (before, after, keep_waiting) in
                [(0, 0, true), (0, 1, true), (1, 2, true), (2, 2, false)]
            {
                for _ in 1..SPIN_CHECK_STRIDE {
                    assert!(backoff());
                    assert_eq!(yields.get(), before);
                }
                assert_eq!(backoff(), keep_waiting);
                assert_eq!(yields.get(), after);
            }
        }
    }

    #[test]
    fn a_spin_returns_once_done_holds_and_gives_up_at_the_budget() {
        let budget = SpinBudget::from_us(25, 200);
        let start = Instant::now();
        let mut calls = 0;
        assert!(budget.spin(start, start + Duration::from_secs(5), || {
            calls += 1;
            calls == 3
        }));
        let start = Instant::now();
        assert!(!budget.spin(start, start + Duration::from_secs(5), || false));
        assert!(start.elapsed() >= Duration::from_micros(200));
        // A deadline before the budget ends the spin first.
        let start = Instant::now();
        let long = SpinBudget::from_us(25, 10_000_000);
        assert!(!long.spin(start, start + Duration::from_millis(1), || false));
        assert!(start.elapsed() < Duration::from_secs(5));
    }
}
