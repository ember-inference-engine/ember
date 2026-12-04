//! Manual time for stop/drain tests. Only an isolated child installs a process
//! clock; ordinary unit tests can freeze their own thread without affecting peers.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant as RealInstant};

static ORIGIN: OnceLock<RealInstant> = OnceLock::new();
static TICKS: AtomicU64 = AtomicU64::new(1); // zero is the deadline's unarmed sentinel

pub(super) fn freeze_process() {
    ORIGIN.set(RealInstant::now()).expect("one clock per child");
}

/// The admin route starts a monitor that can stop the whole process. Run
/// it in a child and hold time fixed across both the front and the monitor.
pub(crate) fn isolated_drain_test() -> bool {
    if !crate::serve::run_isolated_test() {
        return false;
    }
    freeze_process();
    true
}

pub(super) fn now_ns() -> Option<u64> {
    ORIGIN.get().map(|_| TICKS.load(Ordering::Acquire))
}

pub(super) fn advance(nanos: u64) {
    assert!(ORIGIN.get().is_some(), "not a clock-controlled child");
    TICKS.fetch_add(nanos, Ordering::AcqRel);
    super::deadline::wake_for_test();
}

thread_local! {
    static LOCAL: Cell<Option<RealInstant>> = const { Cell::new(None) };
}

/// A drain timestamp. Without an installed clock this is ordinary monotonic time.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Instant(RealInstant);

impl Instant {
    pub(crate) fn now() -> Self {
        Self(LOCAL.get().unwrap_or_else(|| match ORIGIN.get() {
            Some(origin) => *origin + Duration::from_nanos(TICKS.load(Ordering::Acquire)),
            None => RealInstant::now(),
        }))
    }

    pub(crate) fn elapsed(self) -> Duration {
        Self::now().0.duration_since(self.0)
    }
}

pub(crate) struct FrozenThread;

impl FrozenThread {
    pub(crate) fn new() -> Self {
        assert!(LOCAL.replace(Some(RealInstant::now())).is_none());
        Self
    }

    pub(crate) fn advance(&self, by: Duration) {
        LOCAL.set(Some(LOCAL.get().expect("thread clock installed") + by));
    }
}

impl Drop for FrozenThread {
    fn drop(&mut self) {
        LOCAL.set(None);
    }
}
