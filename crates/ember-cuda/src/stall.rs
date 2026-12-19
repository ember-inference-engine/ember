//! A bounded host wait for a serving stream.
//!
//! `cuStreamSynchronize` has no deadline: a graph parked in a device-side
//! peer wait (a collective, a readiness barrier, a stream wait on a flag that
//! is never written) keeps the host thread in the driver until the process is
//! killed (#998, restore hang). [`crate::Cuda::stream_sync_within`] is the
//! bounded replacement: it polls `cuStreamQuery` directly ([`poll_within`])
//! with the fences' 25 µs spin + 50 µs -> 1 ms back-off (zero driver event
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

/// Poll `probe` until it reports completion, `bound` elapses, or `stop` holds.
///
/// The probe runs first on every iteration, so work that completed before the
/// bound or the stop was observed is still reported [`PollEnd::Done`]. For the
/// first 25 µs the loop spins tightly with [`std::hint::spin_loop`] to catch
/// short device completions without `nanosleep` wake overshoot; after that it
/// sleeps 50 µs doubling to 1 ms, the stop-wakeable fences' back-off
/// (`serve/lanes.rs` `poll_until_stop`). A probe error ends the poll.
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
        let waited = started.elapsed();
        #[cfg(test)]
        let waited = stall_tests::PROBE_ELAPSED.take().unwrap_or(waited);
        if stop() {
            return Ok(PollEnd::Stopped(waited));
        }
        if waited >= bound {
            return Ok(PollEnd::Expired(waited));
        }
        if waited < TIGHT_SPIN_BUDGET {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(pause.min(bound - waited));
            pause = (pause * 2).min(Duration::from_millis(1));
        }
        if probe()? {
            return Ok(PollEnd::Done);
        }
    }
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
    use super::{poll_within, PollEnd, StreamStall};
    use std::cell::Cell;
    use std::time::Duration;

    const GENEROUS: Duration = Duration::from_secs(5);

    // A pending probe can supply the exact elapsed time for its decision.
    // Other threads and callers that do not supply a sample use the real clock.
    thread_local! {
        pub(super) static PROBE_ELAPSED: Cell<Option<Duration>> = const { Cell::new(None) };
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
}
