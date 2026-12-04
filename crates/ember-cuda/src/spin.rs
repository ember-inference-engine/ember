//! Spin budgets for the host waits that park on a condvar: the launch gate,
//! the launch-plan boards and the admission boundary.
//!
//! A wait spins in two stages before it parks:
//! 1. Tight `spin_loop` up to [`SpinBudget::tight`] catches lockstep arrivals
//!    on dedicated TP cores in nanoseconds with zero syscalls.
//! 2. Cooperative `yield_now` up to [`SpinBudget::total`] avoids burning CPU
//!    on oversubscribed cores while still re-syncing after a brief preemption
//!    instead of falling into a sustained futex-convoy loop.
//!
//! The defaults are the historical constants (25 µs tight, 200 µs total for
//! the barriers, no admission spin). The switches exist so a card A/B can
//! move them; each is read once per process.

use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// The historical tight-spin phase, in µs.
pub const DEFAULT_TIGHT_US: u64 = 25;
/// The historical barrier spin budget (tight + yield), in µs.
pub const DEFAULT_BARRIER_US: u64 = 200;
/// The historical admission spin: none, park at once.
pub const DEFAULT_ADMIT_US: u64 = 0;
/// The largest budget a switch can ask for, in µs (one minute). Every wait's
/// own deadline cuts a spin shorter; the cap keeps `Instant + total` finite.
pub const MAX_SPIN_US: u64 = 60_000_000;

/// How often the tight phase reads the clock.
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

    /// The launch gate's and the launch-plan boards' budget:
    /// `EMBER_BARRIER_TIGHT_US` / `EMBER_BARRIER_SPIN_US`, read once.
    pub fn barrier() -> Self {
        static BARRIER: LazyLock<SpinBudget> =
            LazyLock::new(|| SpinBudget::from_us(tight_us(), barrier_us()));
        *BARRIER
    }

    /// The admission boundary's budget: `EMBER_ADMIT_SPIN_US` with the
    /// barriers' tight phase, read once.
    pub fn admit() -> Self {
        static ADMIT: LazyLock<SpinBudget> = LazyLock::new(|| {
            let total = parse_us(
                std::env::var("EMBER_ADMIT_SPIN_US").ok().as_deref(),
                DEFAULT_ADMIT_US,
            );
            SpinBudget::from_us(tight_us(), total)
        });
        *ADMIT
    }

    /// Whether this budget parks at once.
    pub fn is_zero(&self) -> bool {
        self.total.is_zero()
    }

    /// Spin from `start` until `done` holds, the budget runs out or
    /// `deadline` passes, whichever is first. Returns whether `done` held.
    pub fn spin(&self, start: Instant, deadline: Instant, mut done: impl FnMut() -> bool) -> bool {
        let tight_until = (start + self.tight).min(deadline);
        let spin_until = (start + self.total).min(deadline);
        let mut iter = 0u32;
        let mut yielding = false;
        loop {
            if done() {
                return true;
            }
            if yielding {
                if Instant::now() >= spin_until {
                    return false;
                }
                std::thread::yield_now();
            } else {
                iter = iter.wrapping_add(1);
                if (iter & (SPIN_CHECK_STRIDE - 1)) == 0 {
                    let now = Instant::now();
                    if now >= spin_until {
                        return false;
                    }
                    if now >= tight_until {
                        yielding = true;
                        std::thread::yield_now();
                        continue;
                    }
                }
                std::hint::spin_loop();
            }
        }
    }
}

fn tight_us() -> u64 {
    parse_us(
        std::env::var("EMBER_BARRIER_TIGHT_US").ok().as_deref(),
        DEFAULT_TIGHT_US,
    )
}

fn barrier_us() -> u64 {
    parse_us(
        std::env::var("EMBER_BARRIER_SPIN_US").ok().as_deref(),
        DEFAULT_BARRIER_US,
    )
}

/// A µs switch value: a decimal `u64`, surrounding whitespace allowed.
/// Unset, empty or anything else is `default`.
pub fn parse_us(raw: Option<&str>, default: u64) -> u64 {
    raw.and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_or_invalid_values_keep_the_historical_defaults() {
        for default in [DEFAULT_BARRIER_US, DEFAULT_ADMIT_US, DEFAULT_TIGHT_US] {
            assert_eq!(parse_us(None, default), default);
            assert_eq!(parse_us(Some(""), default), default);
            assert_eq!(parse_us(Some("-5"), default), default);
            assert_eq!(parse_us(Some("2ms"), default), default);
            assert_eq!(parse_us(Some("1.5"), default), default);
        }
        assert_eq!(parse_us(None, DEFAULT_BARRIER_US), 200);
        assert_eq!(parse_us(None, DEFAULT_ADMIT_US), 0);
        assert_eq!(parse_us(None, DEFAULT_TIGHT_US), 25);
    }

    #[test]
    fn explicit_values_are_honoured() {
        for default in [DEFAULT_BARRIER_US, DEFAULT_ADMIT_US, DEFAULT_TIGHT_US] {
            assert_eq!(parse_us(Some("0"), default), 0);
            assert_eq!(parse_us(Some("1000"), default), 1000);
            assert_eq!(parse_us(Some(" 1000\n"), default), 1000);
        }
    }

    #[test]
    fn the_tight_phase_never_exceeds_the_budget() {
        assert_eq!(
            SpinBudget::from_us(DEFAULT_TIGHT_US, DEFAULT_BARRIER_US),
            SpinBudget {
                tight: Duration::from_micros(25),
                total: Duration::from_micros(200),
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
