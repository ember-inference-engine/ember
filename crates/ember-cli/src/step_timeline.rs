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
//!   is not executing a graph;.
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

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// The sampling stride, as an integer number of dense steps. Unset, empty,
/// `0`, `off` and `false` are off; any other non-integer is an operator error
/// that is reported once and resolves to off (a diagnostic switch must never
/// stop serving).
pub(crate) const STRIDE_ENV: &str = "EMBER_STEP_TIMELINE";
/// Optional path for the raw sampled records, one JSON object per line. The
/// `/metrics` histograms are always observed; this file is for a per-step
/// timeline (the reader's exact percentiles) and is appended, shared by ranks.
pub(crate) const OUT_ENV: &str = "EMBER_STEP_TIMELINE_OUT";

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
    pub out: Option<PathBuf>,
}

impl Config {
    /// Resolve the two variables. `Err` carries the operator error (a stride
    /// that is not a positive integer); the caller logs it once and disables
    /// the switch. `Ok(None)` is off.
    pub fn resolve(stride: Option<&str>, out: Option<&str>) -> Result<Option<Self>, String> {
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
        let out = out
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .map(PathBuf::from);
        Ok(Some(Config { stride, out }))
    }
}

/// The sampler's state for one serving rank: stride, step ordinal, optional raw
/// file, and the flag a fenced/dropped launch sets so the next idle observation
/// is skipped instead of spanning the dropped step.
pub(crate) struct StepTimeline {
    config: Config,
    steps: u64,
    rank: usize,
    out: Option<std::fs::File>,
    warned_write: bool,
    warned_events: bool,
    gap: Arc<AtomicBool>,
}

impl StepTimeline {
    /// Read the environment once per serving boot. A bad stride or an
    /// unopenable output file disables only the part it names: serving keeps
    /// running and `/metrics` keeps its zero-valued series.
    pub fn detect(rank: usize) -> Option<Self> {
        let stride = std::env::var(STRIDE_ENV).ok();
        let out = std::env::var(OUT_ENV).ok();
        let config = match Config::resolve(stride.as_deref(), out.as_deref()) {
            Ok(Some(config)) => config,
            Ok(None) => return None,
            Err(error) => {
                serve_err!("[  warn  ] Step timeline. {error}; disabled");
                return None;
            }
        };
        let file = config.out.as_ref().and_then(|path| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|error| {
                    serve_err!(
                        "[  warn  ] Step timeline. cannot open {}: {error}; \
                         /metrics series stay on",
                        path.display()
                    );
                    error
                })
                .ok()
        });
        serve_out!(
            "[ metrics ] Step timeline. sample every {} step(s){}",
            config.stride,
            config
                .out
                .as_ref()
                .filter(|_| file.is_some())
                .map(|path| format!(", raw lines -> {}", path.display()))
                .unwrap_or_default()
        );
        Some(StepTimeline {
            config,
            steps: 0,
            rank,
            out: file,
            warned_write: false,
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

    /// Append one sampled step to `EMBER_STEP_TIMELINE_OUT`. A write failure
    /// disables the file (never the step) and warns once.
    pub fn write(&mut self, sample: &StepSample) {
        let Some(file) = self.out.as_mut() else {
            return;
        };
        let line = serde_json::json!({
            "profile": "step_timeline",
            "rank": self.rank,
            "step": sample.step,
            "lanes": sample.lanes,
            "device_ns": sample.device_ns,
            "idle_ns": sample.idle_ns,
            "gate_ns": sample.gate_ns,
            "interval_ns": sample.interval_ns(),
            "share": sample.idle_ns.map(|_| sample.gate_share()),
        });
        let mut text = line.to_string();
        text.push('\n');
        // Four in-process ranks append to one file; one lock keeps every line
        // whole (a torn line is not a timeline), the same rule `StepLog` uses.
        static WRITE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let mut written = false;
        if let Ok(_guard) = WRITE.lock() {
            written = file.write_all(text.as_bytes()).is_ok();
        }
        if !written && !self.warned_write {
            self.warned_write = true;
            serve_err!("[  warn  ] Step timeline. raw line write failed; file disabled");
            self.out = None;
        }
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
                Config::resolve(raw, None).expect("off is not an error"),
                None,
                "{raw:?} must be off"
            );
        }
        let on = Config::resolve(Some("16"), Some(" /tmp/steps.jsonl "))
            .expect("an integer stride")
            .expect("on");
        assert_eq!(on.stride, 16);
        assert_eq!(on.out, Some(PathBuf::from("/tmp/steps.jsonl")));
        let error = Config::resolve(Some("sixteen"), None).expect_err("a word is not a stride");
        assert!(error.contains("sixteen"), "{error}");
        assert_eq!(
            Config::resolve(Some("8"), Some("   "))
                .unwrap()
                .unwrap()
                .out,
            None,
            "an empty path means metrics only"
        );
    }

    #[test]
    fn the_stride_samples_every_nth_step_and_counts_unsampled_ones() {
        let mut timeline = StepTimeline {
            config: Config {
                stride: 4,
                out: None,
            },
            steps: 0,
            rank: 1,
            out: None,
            warned_write: false,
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

    #[test]
    fn the_raw_line_is_one_json_object_with_the_null_idle_and_the_share() {
        let path = std::env::temp_dir().join(format!(
            "ember-step-timeline-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let mut timeline = StepTimeline {
            config: Config {
                stride: 1,
                out: Some(path.clone()),
            },
            steps: 0,
            rank: 3,
            out: Some(
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)
                    .expect("timeline file"),
            ),
            warned_write: false,
            warned_events: false,
            gap: Arc::new(AtomicBool::new(false)),
        };
        let first = StepSample {
            step: 1,
            lanes: 2,
            device_ns: 6_000_000,
            idle_ns: None,
            gate_ns: 0,
        };
        let second = StepSample {
            step: 2,
            lanes: 2,
            device_ns: 6_500_000,
            idle_ns: Some(40_000),
            gate_ns: 10_000,
        };
        timeline.write(&first);
        timeline.write(&second);
        let text = std::fs::read_to_string(&path).expect("timeline read");
        let _ = std::fs::remove_file(&path);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        let one: serde_json::Value = serde_json::from_str(lines[0]).expect("JSON");
        assert_eq!(one["profile"], "step_timeline");
        assert_eq!(one["rank"], 3);
        assert_eq!(one["step"], 1);
        assert_eq!(one["lanes"], 2);
        assert_eq!(one["device_ns"], 6_000_000);
        assert_eq!(one["idle_ns"], serde_json::Value::Null);
        assert_eq!(one["interval_ns"], 6_000_000);
        assert_eq!(one["share"], serde_json::Value::Null);
        let two: serde_json::Value = serde_json::from_str(lines[1]).expect("JSON");
        assert_eq!(two["idle_ns"], 40_000);
        assert_eq!(two["interval_ns"], 6_540_000);
        assert!((two["share"].as_f64().unwrap() - 10_000.0 / 6_540_000.0).abs() < 1e-12);
    }

    /// Host-side bookkeeping only: no driver call is made. Run with
    /// `cargo test --release -p ember-cli step_timeline_bookkeeping -- --ignored --nocapture`.
    /// The driver half of the on-cost (event create/record/elapsed) is priced by
    /// the <=15 min GPU ticket.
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
            config: Config {
                stride: 64,
                out: None,
            },
            steps: 0,
            rank: 0,
            out: None,
            warned_write: false,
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
