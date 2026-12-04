//! A rank's scripted monotonic clock. Only the thread running `with` sees it;
//! peer ranks and socket watchdogs keep their real clocks.

use super::tensor_transport::FramePhase;
use std::cell::Cell;
use std::time::{Duration, Instant};

pub(super) enum Event {
    StepStart,
    Read(FramePhase, usize), // phase and bytes already filled in this buffer
}

#[derive(Clone, Copy)]
struct Clock {
    now: Instant,
    step: usize,
    advance: fn(usize, Event) -> Duration,
}

thread_local! {
    static CLOCK: Cell<Option<Clock>> = const { Cell::new(None) };
}

pub(super) fn with<T>(advance: fn(usize, Event) -> Duration, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Clock>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CLOCK.set(self.0);
        }
    }
    let _restore = Restore(CLOCK.replace(Some(Clock {
        now: Instant::now(),
        step: 0,
        advance,
    })));
    run()
}

pub(super) fn now() -> Instant {
    CLOCK.get().map_or_else(Instant::now, |clock| clock.now)
}

pub(super) fn enter_step(step: usize) {
    if let Some(mut clock) = CLOCK.get() {
        clock.step = step;
        clock.now += (clock.advance)(step, Event::StepStart);
        CLOCK.set(Some(clock));
    }
}

pub(super) fn before_read(phase: FramePhase, filled: usize) {
    if let Some(mut clock) = CLOCK.get() {
        clock.now += (clock.advance)(clock.step, Event::Read(phase, filled));
        CLOCK.set(Some(clock));
    }
}

pub(super) fn assert_not_scripted(operation: &str) {
    assert!(
        CLOCK.get().is_none(),
        "real {operation} watchdog expired under the scripted clock"
    );
}
