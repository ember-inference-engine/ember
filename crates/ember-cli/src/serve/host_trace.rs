//! Opt-in host-side timing for the serving path (`EMBER_TRACE_HOST=1`).
//!
//! A decode "round" is one batch step: plan, stage, gated launch, device wait,
//! readback, and the per-lane commit/publication tail. `EMBER_PROFILE_STEPS`
//! already records the device-side phases of a dense round; this module records
//! the same round with the *publication* split (visible-token decode, SSE
//! render, writer enqueue) and a `host_us` that excludes the device wait.
//!
//! The dense step, the speculative group, the split-verifier and the narrow
//! speculative decode rounds are all traced: a dense step times its own
//! phases, while the others open with [`begin_round`], report each device wait
//! with [`note_sync`], and close with [`record_wall`].
//! The switch alone therefore yields one line per round on a DP4-EP4 boot,
//! whose decode runs the speculative and narrow arms rather than dense steps.
//! The CPU front-load cell drives the production front and protocol path with
//! a stubbed device, so `sync_us` is the stub and `host_us` is what the host
//! actually paid.
//!
//! Off by default. Disabled, [`record`] does nothing, and the only cost on a
//! publication is one atomic load in [`enabled`] before a clock is read.
//!
//! The line is deliberately one flat `key value` record so the ladder tool and
//! a shell reader can both parse it:
//!
//! ```text
//! [ host ] round rank 0 lanes 32 host_us 812 total_us 33680 plan_us 0 ...
//! ```

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

/// One measured decode round. Sub-phases stay separate so a caller can report
/// both the whole host share and the component that grew.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RoundSample {
    pub rank: usize,
    pub lanes: usize,
    /// Frame derivation / step planning.
    pub plan_us: u64,
    /// Frame extraction and H2D staging.
    pub stage_us: u64,
    /// Graph lookup and build.
    pub build_us: u64,
    /// The world launch gate wait (ordering, not device work).
    pub gate_us: u64,
    /// The device wait as the round observed it.
    pub sync_us: u64,
    /// Completion-table readback.
    pub read_us: u64,
    /// The per-lane commit and publication tail.
    pub commit_us: u64,
    /// The subset of `commit_us` spent decoding visible text and rendering the
    /// lane's frames.
    pub publication_us: u64,
    /// The subset of `publication_us` spent handing a frame to a lane writer
    /// (or writing it inline).
    pub sink_us: u64,
    /// Whole-process CPU microseconds at the instant this round was recorded.
    /// The difference between two samples is the host CPU every thread (all
    /// ranks, both fronts, the writer tasks) burned between them; it is not
    /// printed on the trace line.
    pub cpu_us: u64,
}

impl RoundSample {
    /// Host time: every phase except the device wait. Publication and sink are
    /// subsets of `commit_us`, so they are not added again.
    pub(crate) fn host_us(&self) -> u64 {
        self.plan_us
            .saturating_add(self.stage_us)
            .saturating_add(self.build_us)
            .saturating_add(self.gate_us)
            .saturating_add(self.read_us)
            .saturating_add(self.commit_us)
    }

    /// Wall time of the round: host time plus the device wait.
    pub(crate) fn total_us(&self) -> u64 {
        self.host_us().saturating_add(self.sync_us)
    }

    /// Host time per streaming lane. A flat host does not grow with cohort
    /// width; a serialised per-lane loop grows this number. Test-only: the
    /// production trace line carries totals and the load cell divides.
    #[cfg(test)]
    pub(crate) fn host_per_lane_us(&self) -> f64 {
        if self.lanes == 0 {
            0.0
        } else {
            self.host_us() as f64 / self.lanes as f64
        }
    }
}

/// One wave's admission band: render, tokenize, prefix admission, staging and
/// the first plan. These happen once per turn, not once per round, so the load
/// test amortises them over the round count it measures.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TurnSample {
    pub rank: usize,
    pub lanes: usize,
    /// Parse, render, tokenize and prefix admission for the cohort.
    pub admit_us: u64,
    /// Frame/page/pending staging before the first step.
    pub stage_us: u64,
    /// The step plan and its vote.
    pub prepare_us: u64,
    /// The wave's whole decode span.
    pub decode_us: u64,
}

fn enabled() -> bool {
    static ENABLED: AtomicU8 = AtomicU8::new(0);
    match ENABLED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var("EMBER_TRACE_HOST").is_ok_and(|value| {
                let value = value.trim();
                !value.is_empty() && value != "0"
            });
            ENABLED.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// Whether host timing is armed: the environment switch is on, or a test cell
/// has asked for a capture. Callers read this once before taking a clock.
pub(crate) fn armed() -> bool {
    enabled() || capturing()
}

thread_local! {
    /// Visible-token decode plus frame render for the round this thread served.
    static PUBLICATION_US: Cell<u64> = const { Cell::new(0) };
    /// Frame handoff inside the round's publication.
    static SINK_US: Cell<u64> = const { Cell::new(0) };
    /// Device-stream waits inside the round this thread served.
    static SYNC_US: Cell<u64> = const { Cell::new(0) };
}

/// Reset this thread's round accumulators before a round's device waits and
/// publication tail.
///
/// A dense step times its phases inline and opens with [`begin_publication`].
/// A speculative or narrow round waits for the device inside helpers that do
/// not return their spans to the caller, so those seams report every wait with
/// [`note_sync`] and the round opens here instead.
pub(crate) fn begin_round() {
    if !armed() {
        return;
    }
    PUBLICATION_US.with(|value| value.set(0));
    SINK_US.with(|value| value.set(0));
    SYNC_US.with(|value| value.set(0));
}

/// Account one device-stream wait of the open round.
pub(crate) fn note_sync(us: u64) {
    if !armed() {
        return;
    }
    SYNC_US.with(|value| value.set(value.get().saturating_add(us)));
}

/// The device wait accumulated since [`begin_round`].
pub(crate) fn sync_totals() -> u64 {
    if !armed() {
        return 0;
    }
    SYNC_US.with(Cell::get)
}

/// Record a round from its whole span and its accumulated device wait.
///
/// The host components the caller measured keep their names; host time they do
/// not cover is charged to `plan_us`, so `host_us() + sync_us == wall_us` for
/// every round that opens with [`begin_round`] and closes here. A caller that
/// can split its own plan/stage/gate/read/commit passes them and leaves
/// `plan_us` zero.
pub(crate) fn record_wall(mut sample: RoundSample, wall_us: u64) {
    let measured = sample
        .stage_us
        .saturating_add(sample.build_us)
        .saturating_add(sample.gate_us)
        .saturating_add(sample.read_us)
        .saturating_add(sample.commit_us);
    sample.plan_us = wall_us.saturating_sub(sample.sync_us.saturating_add(measured));
    record(sample);
}

/// Reset the publication counters before a round's commit tail.
pub(crate) fn begin_publication() {
    if !armed() {
        return;
    }
    PUBLICATION_US.with(|value| value.set(0));
    SINK_US.with(|value| value.set(0));
}

/// Account one lane's visible decode and frame render.
pub(crate) fn note_publication(us: u64) {
    if !armed() {
        return;
    }
    PUBLICATION_US.with(|value| value.set(value.get().saturating_add(us)));
}

/// Account one lane writer handoff.
pub(crate) fn note_sink(us: u64) {
    if !armed() {
        return;
    }
    SINK_US.with(|value| value.set(value.get().saturating_add(us)));
}

/// The publication and sink microseconds accumulated since
/// [`begin_publication`].
pub(crate) fn publication_totals() -> (u64, u64) {
    if !armed() {
        return (0, 0);
    }
    (PUBLICATION_US.with(Cell::get), SINK_US.with(Cell::get))
}

/// Process user+system CPU in microseconds, all threads. Used by the
/// front-load cell to price the poll front and relay threads, which the
/// serving thread's own phase clocks cannot see.
pub(crate) fn process_cpu_us() -> u64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `getrusage` writes one `libc::rusage` for RUSAGE_SELF into the
    // valid `usage` local; the return value is checked before it is assumed.
    let code = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if code != 0 {
        return 0;
    }
    // SAFETY: `getrusage` returned 0, so it initialised the whole struct.
    let usage = unsafe { usage.assume_init() };
    let micros =
        |time: libc::timeval| time.tv_sec.saturating_mul(1_000_000) as u64 + time.tv_usec as u64;
    micros(usage.ru_utime).saturating_add(micros(usage.ru_stime))
}

/// Emit one round line and, in a test build, keep it for the cell.
pub(crate) fn record(mut sample: RoundSample) {
    if !enabled() && !capturing() {
        return;
    }
    sample.cpu_us = process_cpu_us();
    if enabled() {
        serve_out!(
            "[ host ] round rank {} lanes {} host_us {} total_us {} plan_us {} stage_us {} \
             build_us {} gate_us {} sync_us {} read_us {} commit_us {} publication_us {} \
             sink_us {}",
            sample.rank,
            sample.lanes,
            sample.host_us(),
            sample.total_us(),
            sample.plan_us,
            sample.stage_us,
            sample.build_us,
            sample.gate_us,
            sample.sync_us,
            sample.read_us,
            sample.commit_us,
            sample.publication_us,
            sample.sink_us,
        );
    }
    #[cfg(test)]
    capture::push_round(sample);
}

/// Emit one wave-admission line.
pub(crate) fn record_turn(sample: TurnSample) {
    if !enabled() && !capturing() {
        return;
    }
    if enabled() {
        serve_out!(
            "[ host ] turn rank {} lanes {} admit_us {} stage_us {} prepare_us {} decode_us {}",
            sample.rank,
            sample.lanes,
            sample.admit_us,
            sample.stage_us,
            sample.prepare_us,
            sample.decode_us,
        );
    }
    #[cfg(test)]
    capture::push_turn(sample);
}

#[cfg(test)]
fn capturing() -> bool {
    capture::is_capturing()
}

#[cfg(not(test))]
fn capturing() -> bool {
    false
}

#[cfg(test)]
mod capture {
    use super::{RoundSample, TurnSample};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    static CAPTURING: AtomicBool = AtomicBool::new(false);
    static ROUNDS: Mutex<Vec<RoundSample>> = Mutex::new(Vec::new());
    static TURNS: Mutex<Vec<TurnSample>> = Mutex::new(Vec::new());

    pub(super) fn is_capturing() -> bool {
        CAPTURING.load(Ordering::Relaxed)
    }

    pub(super) fn push_round(sample: RoundSample) {
        if !is_capturing() {
            return;
        }
        if let Ok(mut samples) = ROUNDS.lock() {
            samples.push(sample);
        }
    }

    pub(super) fn push_turn(sample: TurnSample) {
        if !is_capturing() {
            return;
        }
        if let Ok(mut samples) = TURNS.lock() {
            samples.push(sample);
        }
    }

    pub(crate) fn start() {
        if let Ok(mut samples) = ROUNDS.lock() {
            samples.clear();
        }
        if let Ok(mut samples) = TURNS.lock() {
            samples.clear();
        }
        CAPTURING.store(true, Ordering::SeqCst);
    }

    pub(crate) fn stop() -> (Vec<RoundSample>, Vec<TurnSample>) {
        CAPTURING.store(false, Ordering::SeqCst);
        let rounds = ROUNDS
            .lock()
            .map(|mut samples| std::mem::take(&mut *samples))
            .unwrap_or_default();
        let turns = TURNS
            .lock()
            .map(|mut samples| std::mem::take(&mut *samples))
            .unwrap_or_default();
        (rounds, turns)
    }
}

#[cfg(test)]
pub(crate) use capture::{start as start_capture, stop as take_capture};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_host_share_excludes_the_device_wait_and_a_subset_is_not_counted_twice() {
        let sample = RoundSample {
            rank: 2,
            lanes: 32,
            plan_us: 10,
            stage_us: 20,
            build_us: 5,
            gate_us: 7,
            sync_us: 30_000,
            read_us: 3,
            commit_us: 100,
            publication_us: 80,
            sink_us: 40,
            cpu_us: 0,
        };
        assert_eq!(sample.host_us(), 145);
        assert_eq!(sample.total_us(), 30_145);
        assert_eq!(sample.host_per_lane_us(), 145.0 / 32.0);
    }

    #[test]
    fn an_empty_round_has_no_per_lane_cost_and_no_divide_by_zero() {
        let sample = RoundSample::default();
        assert_eq!(sample.host_per_lane_us(), 0.0);
        assert_eq!(sample.host_us(), 0);
    }

    #[test]
    fn a_captured_round_is_taken_once_and_a_disabled_clock_does_not_arm() {
        // The capture flag and both queues are process-wide. A sibling test
        // driving a real publication records a round or turn on its writer
        // thread while this cell's capture is armed. Run this exact read in a
        // child with no other tests, so "one round, no turn" is this cell's
        // own samples rather than its neighbours'.
        if !crate::serve::tests::run_isolated_test() {
            return;
        }
        start_capture();
        record(RoundSample {
            rank: 0,
            lanes: 4,
            gate_us: 3,
            ..RoundSample::default()
        });
        let (rounds, turns) = take_capture();
        assert_eq!(rounds.len(), 1, "one captured round");
        assert_eq!(turns.len(), 0, "no turn was recorded");
        let (again, _) = take_capture();
        assert!(again.is_empty(), "take drains the capture");
    }

    #[test]
    fn a_wall_round_charges_every_unmeasured_host_microsecond_to_the_plan() {
        // Both the accumulators and the capture queue are process-wide, so run
        // this read in a child with no sibling test recording on the thread.
        if !crate::serve::tests::run_isolated_test() {
            return;
        }
        start_capture();
        begin_round();
        note_sync(700);
        note_sync(100);
        record_wall(
            RoundSample {
                rank: 1,
                lanes: 4,
                stage_us: 100,
                sync_us: sync_totals(),
                read_us: 50,
                commit_us: 40,
                ..RoundSample::default()
            },
            1_000,
        );
        let (rounds, _) = take_capture();
        assert_eq!(rounds.len(), 1, "one captured round");
        let sample = &rounds[0];
        assert_eq!(sample.sync_us, 800, "both waits belong to the round");
        assert_eq!(sample.plan_us, 10, "the host remainder is the plan");
        assert_eq!(sample.host_us(), 200);
        assert_eq!(
            sample.total_us(),
            1_000,
            "host plus wait is the round's own span"
        );
    }
}
