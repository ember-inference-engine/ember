//! The sampled per-step device timeline (`EMBER_STEP_TIMELINE=N`).
//!
//! The per-request layer (`serve_log::RequestRecord`) says what a turn paid.
//! This module is the layer below it: on every Nth dense decode step it reads
//! two CUDA-event pairs the launch path recorded and turns them into the three
//! numbers a scrape could not see before:
//!
//! * `device_ns` — the graph's own execution time, read from a begin event
//!   recorded after the world launch gate releases.
//! * `idle_ns` — the device stream's idle gap between the previous step's
//!   completion and this step's begin event. The launch-gate wait is part of it
//!   only where the previous step's device work did not overlap it. With the
//!   lookahead prefetch on, this is the only part of the step where the device
//!   is not executing a graph; see `docs/572-step-timeline.md`.
//! * `gate_ns` — the host time this step's launch waited at the world launch
//!   gate for its peers. That gate is the per-step rank collective; a
//!   single-rank boot never installs one and reports zero.
//!
//! The in-graph collectives (the logits all-gather series, the prefill b12x
//! comm kernels) are *not* separable from a whole-graph event pair: the
//! prefetched successor runs before the host drains the current step, so a
//! graph-internal event would be overwritten before it could be read. The
//! CUPTI activity design that reads them is in the same document and is the
//! next slice; this module deliberately measures only what survives overlap.
//!
//! Off by default and inert when off: `Serving` holds an `Option`, the launch
//! path takes one branch, and no clock, event or allocation is created. On, the
//! cost is two event creates/destroys and two event records per dense step,
//! plus the sampled reads below; `README` in the entry states the measured CPU
//! part and the GPU ticket that prices the driver part.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// The sampling stride, as an integer number of dense steps. Unset, empty,
/// `0`, `off` and `false` are off; any other non-integer is an operator error
/// that is reported once and resolves to off (a diagnostic switch must never
/// stop serving).
pub(crate) const STRIDE_ENV: &str = "EMBER_STEP_TIMELINE";

/// One sampled step, all durations in nanoseconds. `device_ns` is the graph's
/// event window; `idle_ns` is the gap before it (the part of the gate wait the
/// device was idle for is inside it).
/// `idle_ns` is `None` when the previous step's completion event is not
/// comparable (the first sample after a boot, or a launch that was armed and
/// then fenced, whose end event no longer exists).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StepSample {
    /// One-based ordinal of the drained dense step this boot.
    pub step: u64,
    pub lanes: usize,
    pub device_ns: u64,
    pub idle_ns: Option<u64>,
    pub gate_ns: u64,
}

impl StepSample {
    /// The step's interval: previous completion -> this completion. The idle
    /// gap (which contains the launch-gate wait, because the begin event is
    /// recorded after the gate releases) plus the graph execution.
    pub fn interval_ns(&self) -> u64 {
        self.idle_ns.unwrap_or(0).saturating_add(self.device_ns)
    }

    /// Gate wait over interval: the share of the sampled step that was spent
    /// waiting for the other ranks at the launch gate. With `idle_ns` missing
    /// the interval is not complete, so this is an upper bound; the `/metrics`
    /// gauge and the raw line's `share` are only set for a complete interval.
    pub fn gate_share(&self) -> f64 {
        let interval = self.interval_ns();
        if interval == 0 {
            0.0
        } else {
            self.gate_ns as f64 / interval as f64
        }
    }
}

/// Parsed configuration. Kept separate from [`StepTimeline`] so every branch of
/// the environment parse is testable without touching the process environment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Config {
    pub stride: u64,
}

impl Config {
    /// Resolve the stride. `Err` carries the operator error (a stride that is
    /// not a positive integer); the caller logs it once and disables the
    /// switch. `Ok(None)` is off.
    pub fn resolve(stride: Option<&str>) -> Result<Option<Self>, String> {
        let raw = stride.map(str::trim).unwrap_or("");
        if raw.is_empty() || raw.eq_ignore_ascii_case("off") || raw == "0" || raw == "false" {
            return Ok(None);
        }
        let stride: u64 = raw
            .parse()
            .map_err(|_| format!("{STRIDE_ENV}={raw:?} is not a positive integer"))?;
        if stride == 0 {
            return Ok(None);
        }
        Ok(Some(Config { stride }))
    }
}

/// The sampler's state for one serving rank: stride, step ordinal, and the
/// flag a fenced/dropped launch sets so the next idle observation is skipped
/// instead of spanning the dropped step.
pub(crate) struct StepTimeline {
    config: Config,
    steps: u64,
    warned_events: bool,
    gap: Arc<AtomicBool>,
}

impl StepTimeline {
    /// A sampler with a chosen stride for tests that must reach the sampled
    /// branch without a device or process environment mutation.
    #[cfg(test)]
    pub(crate) fn for_test(stride: u64) -> Self {
        Self {
            config: Config { stride },
            steps: 0,
            warned_events: false,
            gap: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Read the environment once per serving boot. A bad stride disables only
    /// the sampler: serving keeps running and `/metrics` keeps its zero-valued
    /// series.
    pub fn detect() -> Option<Self> {
        let stride = std::env::var(STRIDE_ENV).ok();
        let config = match Config::resolve(stride.as_deref()) {
            Ok(Some(config)) => config,
            Ok(None) => return None,
            Err(error) => {
                serve_err!("[  warn  ] Step timeline. {error}; disabled");
                return None;
            }
        };
        serve_out!(
            "[ metrics ] Step timeline. sample every {} step(s)",
            config.stride
        );
        Some(StepTimeline {
            config,
            steps: 0,
            warned_events: false,
            gap: Arc::new(AtomicBool::new(false)),
        })
    }

    /// The shared "a launch was armed but never drained" flag. The owned launch
    /// record sets it when it is dropped without [`Self::finish`] having taken
    /// its events; the next sampled step then suppresses `idle_ns` rather than
    /// reporting a gap that spans an unobserved step.
    pub fn gap_flag(&self) -> Arc<AtomicBool> {
        self.gap.clone()
    }

    /// Report once that the event pair could not be created or recorded. The
    /// sample is skipped; the driver error is already visible on the launch
    /// path, so this only says the timeline is blind.
    pub fn note_event_error(&mut self) {
        if !self.warned_events {
            self.warned_events = true;
            serve_err!(
                "[  warn  ] Step timeline. a step's event pair is unavailable; \
                 that step is not sampled"
            );
        }
    }

    /// Advance the step ordinal and say whether this step is sampled. Called
    /// once per drained dense launch, sampled or not, so `N` means every Nth
    /// step rather than every Nth scrape.
    pub fn next_step(&mut self) -> Option<u64> {
        self.steps = self.steps.saturating_add(1);
        self.steps
            .is_multiple_of(self.config.stride)
            .then_some(self.steps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stride_parse_accepts_only_a_positive_integer_and_off_spellings() {
        for raw in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some(" OFF "),
            Some("false"),
        ] {
            assert_eq!(
                Config::resolve(raw).expect("off is not an error"),
                None,
                "{raw:?} must be off"
            );
        }
        let on = Config::resolve(Some("16"))
            .expect("an integer stride")
            .expect("on");
        assert_eq!(on.stride, 16);
        let error = Config::resolve(Some("sixteen")).expect_err("a word is not a stride");
        assert!(error.contains("sixteen"), "{error}");
    }

    #[test]
    fn the_stride_samples_every_nth_step_and_counts_unsampled_ones() {
        let mut timeline = StepTimeline {
            config: Config { stride: 4 },
            steps: 0,
            warned_events: false,
            gap: Arc::new(AtomicBool::new(false)),
        };
        let sampled: Vec<u64> = (0..12).filter_map(|_| timeline.next_step()).collect();
        assert_eq!(sampled, vec![4, 8, 12], "the ordinal is the step number");
    }

    #[test]
    fn the_sample_interval_is_idle_plus_graph_and_the_share_divides_by_it() {
        let sample = StepSample {
            step: 8,
            lanes: 4,
            device_ns: 12_000_000,
            idle_ns: Some(300_000),
            gate_ns: 100_000,
        };
        assert_eq!(sample.interval_ns(), 12_300_000);
        assert!((sample.gate_share() - 100_000.0 / 12_300_000.0).abs() < 1e-12);
        let missing = StepSample {
            idle_ns: None,
            ..sample
        };
        assert_eq!(missing.interval_ns(), 12_000_000);
        assert_eq!(
            StepSample {
                device_ns: 0,
                idle_ns: Some(0),
                gate_ns: 0,
                ..sample
            }
            .gate_share(),
            0.0
        );
    }

    /// Host-side bookkeeping only: no driver call is made. Run with
    /// `cargo test --release -p ember-cli step_timeline_bookkeeping -- --ignored --nocapture`.
    /// The driver half of the on-cost (event create/record/elapsed) is priced by
    /// the <=15 min GPU ticket in `docs/572-step-timeline.md`.
    #[test]
    #[ignore = "bench: measures the sampler's host bookkeeping"]
    fn step_timeline_bookkeeping_cost() {
        use std::hint::black_box;
        use std::time::Instant;
        const N: u64 = 2_000_000;

        // Off: the launch path's one `Option`/`Cell` decision.
        let off = std::cell::Cell::new(None::<(u64, u64)>);
        let t = Instant::now();
        for _ in 0..N {
            black_box(off.get().is_some());
        }
        let off_ns = t.elapsed().as_nanos() as f64 / N as f64;

        // On, unsampled: the ordinal advance and the modulo.
        let mut timeline = StepTimeline {
            config: Config { stride: 64 },
            steps: 0,
            warned_events: false,
            gap: Arc::new(AtomicBool::new(false)),
        };
        let t = Instant::now();
        for _ in 0..N {
            black_box(timeline.next_step());
        }
        let stride_ns = t.elapsed().as_nanos() as f64 / N as f64;

        // On, sampled: the three observations, the gauge and the sample struct.
        let mut metrics = crate::serve::Metrics::default();
        let sample = StepSample {
            step: 64,
            lanes: 8,
            device_ns: 12_000_000,
            idle_ns: Some(5_000),
            gate_ns: 2_000,
        };
        let t = Instant::now();
        for _ in 0..N {
            crate::serve::record_step_sample(&mut metrics, black_box(&sample));
        }
        let observe_ns = t.elapsed().as_nanos() as f64 / N as f64;
        eprintln!(
            "step-timeline bookkeeping: off {off_ns:.1} ns/launch, \
             on-unsampled {stride_ns:.1} ns/step, sampled {observe_ns:.1} ns/sample \
             ({N} iterations each)"
        );
    }
}
