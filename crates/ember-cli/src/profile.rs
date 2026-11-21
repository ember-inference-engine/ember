//! Opt-in per-request profiling of the serving path (`EMBER_PROFILE=1`).
//!
//! The correctness traces (`EMBER_TRACE_*`) answer "what was staged"; nothing
//! answered "where does the time go". This module is that instrument: one JSON
//! line per request on stderr, with wall-clock stage timings, host copy counts,
//! and a per-launch split of staging / launch+sync / readback / token-sink, plus
//! a CUDA-event GPU time per launch so decode steps can be separated into GPU
//! work and host overhead.
//!
//! Off by default and inert when off: `Profile::detect()` reads the environment
//! once per request, and a disabled profile's methods are no-ops that build no
//! strings and write nothing. When on, it is still observation only - it never
//! changes what a request stages, launches or answers.

use std::time::Instant;

/// One graph launch as the profile saw it. Times are microseconds.
///
/// `gpu_us` is the CUDA-event elapsed time between an event recorded just
/// before the launch and one recorded just after it on the same stream; with
/// the serving loop's one-sync-per-launch it is the graph's own execution time.
/// `-1.0` means events were unavailable (or profiling was off when the record
/// was taken), not zero.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct LaunchRec {
    pub graph: String,
    pub pre_us: u64,
    pub htod_calls: u32,
    pub htod_bytes: u64,
    /// Wall time of `graph_launch` + `stream_sync`.
    pub exec_sync_us: u64,
    pub gpu_us: f64,
    /// Synchronous device-to-host reads after the sync (record header, record
    /// tokens, pending token).
    pub read_us: u64,
    pub dtoh_calls: u32,
    /// `extend_answer` + the on-token sink (tokenize-visible decode + SSE write).
    pub sink_us: u64,
}

impl LaunchRec {
    fn is_decode(&self) -> bool {
        self.graph.starts_with("decode")
    }
}

/// Cumulative per-request profile.
#[derive(Debug, Default)]
pub struct Profile {
    enabled: bool,
    started: Option<Instant>,
    request: u64,
    stages: Vec<(&'static str, u64)>,
    launches: Vec<LaunchRec>,
    prompt_tokens: usize,
    completion_tokens: usize,
}

impl Profile {
    /// Read `EMBER_PROFILE` from the environment. Any non-empty value other
    /// than `0` enables profiling.
    pub fn detect() -> Self {
        let on = std::env::var("EMBER_PROFILE")
            .map(|v| {
                let v = v.trim();
                !v.is_empty() && v != "0"
            })
            .unwrap_or(false);
        Self::from_enabled(on)
    }

    pub fn from_enabled(enabled: bool) -> Self {
        if enabled {
            Profile {
                enabled: true,
                started: Some(Instant::now()),
                ..Profile::default()
            }
        } else {
            Profile::default()
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Give this request an ordinal for lining profile lines up with rows.
    pub fn assign(&mut self, request: u64) {
        if self.enabled {
            self.request = request;
        }
    }

    /// Accumulate `us` under `stage`. First touch fixes the emission order.
    pub fn add(&mut self, stage: &'static str, us: u64) {
        if !self.enabled {
            return;
        }
        match self.stages.iter_mut().find(|(n, _)| *n == stage) {
            Some((_, v)) => *v += us,
            None => self.stages.push((stage, us)),
        }
    }

    pub fn push_launch(&mut self, rec: LaunchRec) {
        if self.enabled {
            self.launches.push(rec);
        }
    }

    pub fn set_counts(&mut self, prompt_tokens: usize, completion_tokens: usize) {
        if self.enabled {
            self.prompt_tokens = prompt_tokens;
            self.completion_tokens = completion_tokens;
        }
    }

    /// The JSON line for this request, or `None` when profiling is off.
    pub fn line(&self) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let wall_us = self
            .started
            .map(|t| t.elapsed().as_micros() as u64)
            .unwrap_or(0);
        let sum = |f: fn(&LaunchRec) -> u64, p: fn(&LaunchRec) -> bool| -> u64 {
            self.launches.iter().filter(|l| p(l)).map(f).sum()
        };
        let decode: Vec<&LaunchRec> = self.launches.iter().filter(|l| l.is_decode()).collect();
        let prefill = self.launches.iter().filter(|l| !l.is_decode()).count();
        let mean = |v: &[u64]| {
            if v.is_empty() {
                0.0
            } else {
                v.iter().sum::<u64>() as f64 / v.len() as f64
            }
        };
        let step_us: Vec<u64> = decode
            .iter()
            .map(|l| l.pre_us + l.exec_sync_us + l.read_us + l.sink_us)
            .collect();
        let gpu: Vec<f64> = decode
            .iter()
            .map(|l| l.gpu_us)
            .filter(|g| *g >= 0.0)
            .collect();
        let stages: serde_json::Map<String, serde_json::Value> = self
            .stages
            .iter()
            .map(|(n, v)| (format!("{n}_us"), serde_json::json!(v)))
            .collect();
        Some(
            serde_json::json!({
                "profile": "request",
                "request": self.request,
                "wall_us": wall_us,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "stages": stages,
                "launches": self.launches,
                "sum": {
                    "prefill_launches": prefill,
                    "decode_launches": decode.len(),
                    "pre_us": sum(|l| l.pre_us, |_| true),
                    "htod_calls": sum(|l| l.htod_calls as u64, |_| true),
                    "htod_bytes": sum(|l| l.htod_bytes, |_| true),
                    "exec_sync_us": sum(|l| l.exec_sync_us, |_| true),
                    "read_us": sum(|l| l.read_us, |_| true),
                    "sink_us": sum(|l| l.sink_us, |_| true),
                    "decode_step_us_mean": mean(&step_us),
                    "decode_gpu_us_mean": if gpu.is_empty() { -1.0 } else { gpu.iter().sum::<f64>() / gpu.len() as f64 },
                },
            })
            .to_string(),
        )
    }

    /// Print the request's line to stderr, if profiling is on.
    pub fn emit(&self) {
        if let Some(line) = self.line() {
            serve_err!("{line}");
        }
    }
}

/// One decode step, split into the phases a step actually pays: the host plan
/// (frame derivation), staging (address resolution + `cuMemcpyHtoD`), the graph
/// lookup/build, the gated launch, the stream drain, and the readback.
///
/// Written as one JSON object per line by [`StepLog`]; `total_us` is the sum of
/// the measured phases, not a wall clock around them, so the split adds up.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct StepRec {
    pub step: u64,
    pub lanes: usize,
    pub plan_us: u64,
    pub stage_us: u64,
    pub build_us: u64,
    pub launch_us: u64,
    pub sync_us: u64,
    pub read_us: u64,
    /// The per-lane commit and publication tail.
    pub commit_us: u64,
    pub total_us: u64,
}

impl StepRec {
    pub fn close(mut self) -> Self {
        self.total_us = self.plan_us
            + self.stage_us
            + self.build_us
            + self.launch_us
            + self.sync_us
            + self.read_us
            + self.commit_us;
        self
    }
}

/// The opt-in per-step timeline (`EMBER_PROFILE_STEPS=<path>`): one JSON line
/// per decode step, per rank, appended to `path`.
///
/// Separate from [`Profile`] because a batch step belongs to several requests
/// at once and outlives any one of them. Inert when the variable is unset:
/// callers check `Option::is_some` and take no clock reads on the hot path.
pub struct StepLog {
    file: std::fs::File,
    rank: usize,
    steps: u64,
}

impl StepLog {
    /// `EMBER_PROFILE_STEPS` holds the timeline path; `--gpus` passes each rank
    /// its own ordinal so four in-process ranks write four distinguishable lines.
    pub fn detect(rank: usize) -> Option<Self> {
        let path = std::env::var("EMBER_PROFILE_STEPS").ok()?;
        let path = path.trim();
        if path.is_empty() {
            return None;
        }
        Self::open(std::path::Path::new(path), rank)
    }

    /// Append to `path`, creating it. `None` when the file cannot be opened:
    /// a missing timeline must not stop serving.
    pub fn open(path: &std::path::Path, rank: usize) -> Option<Self> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .ok()?;
        Some(StepLog {
            file,
            rank,
            steps: 0,
        })
    }

    /// Append one step to the timeline. Observation only; a write error drops
    /// the line rather than failing the step it was measuring.
    pub fn record(&mut self, rec: &StepRec) {
        use std::io::Write;
        // Four in-process ranks share one timeline file; one lock keeps every
        // line whole (a torn line is not a timeline).
        static WRITE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        self.steps += 1;
        let line = serde_json::json!({
            "profile": "step",
            "rank": self.rank,
            "step": self.steps,
            "lanes": rec.lanes,
            "plan_us": rec.plan_us,
            "stage_us": rec.stage_us,
            "build_us": rec.build_us,
            "launch_us": rec.launch_us,
            "sync_us": rec.sync_us,
            "read_us": rec.read_us,
            "commit_us": rec.commit_us,
            "total_us": rec.total_us,
        });
        // One `write_all` per line: `writeln!` formats through `write_fmt`,
        // which may issue several writes, so four rank threads sharing the
        // file could splice two lines into one unparseable record.
        let mut text = line.to_string();
        text.push('\n');
        if let Ok(_guard) = WRITE.lock() {
            let _ = self.file.write_all(text.as_bytes());
        }
    }
}

/// One prefill launch on the same opt-in timeline as [`StepRec`]. The batch
/// prefill loop is per lane, so `lanes: 1` and the prompt window identify the
/// record; a receiver groups by its own request/slot trace.
pub struct PrefillRec<'a> {
    pub graph: &'a str,
    pub prompt_start: usize,
    pub prompt_end: usize,
    pub total_us: u64,
    pub frame_us: u64,
    pub copy_us: u64,
    pub build_us: u64,
    pub exec_us: u64,
    /// Host time spent assembling the next chunk's Engram staging while this
    /// launch executed. It is inside `total_us` and deliberately outside
    /// `exec_us`.
    pub engram_us: u64,
}

impl StepLog {
    /// Append one prefill launch to the timeline.
    pub fn record_prefill(&mut self, rec: &PrefillRec<'_>) {
        self.write_line(&serde_json::json!({
            "profile": "prefill",
            "rank": self.rank,
            "graph": rec.graph,
            "prompt_start": rec.prompt_start,
            "prompt_end": rec.prompt_end,
            "total_us": rec.total_us,
            "frame_us": rec.frame_us,
            "copy_us": rec.copy_us,
            "build_us": rec.build_us,
            "exec_us": rec.exec_us,
            "engram_us": rec.engram_us,
        }));
    }

    fn write_line(&mut self, line: &serde_json::Value) {
        use std::io::Write;
        static WRITE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let mut text = line.to_string();
        text.push('\n');
        if let Ok(_guard) = WRITE.lock() {
            let _ = self.file.write_all(text.as_bytes());
        }
    }
}

#[cfg(test)]
mod step_tests {
    use super::*;

    fn rec(lanes: usize) -> StepRec {
        StepRec {
            step: 0,
            lanes,
            plan_us: 1,
            stage_us: 2,
            build_us: 3,
            launch_us: 4,
            sync_us: 5,
            read_us: 6,
            commit_us: 4,
            total_us: 0,
        }
        .close()
    }

    #[test]
    fn the_total_is_the_sum_of_the_measured_phases() {
        let rec = rec(3);
        assert_eq!(rec.total_us, 25);
    }

    #[test]
    fn the_timeline_writes_one_json_object_per_step() {
        let path = std::env::temp_dir().join(format!(
            "ember-profile-steps-{}-{}.jsonl",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let mut log = StepLog::open(&path, 2).expect("timeline file");
        log.record(&rec(1));
        log.record(&rec(4));
        let text = std::fs::read_to_string(&path).expect("timeline read");
        let _ = std::fs::remove_file(&path);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "one line per step");
        let first: serde_json::Value = serde_json::from_str(lines[0]).expect("JSON line");
        assert_eq!(first["profile"], "step");
        assert_eq!(first["rank"], 2);
        assert_eq!(first["lanes"], 1);
        assert_eq!(first["total_us"], 25);
        let second: serde_json::Value = serde_json::from_str(lines[1]).expect("JSON line");
        assert_eq!(second["lanes"], 4);
        assert_eq!(second["step"], 2, "the log numbers its own steps");
    }
}

/// One-shot measurement of the package-tail read+parse that `contracts()` in
/// `contract_stage.rs` pays on every call: same 8 MiB tail, same parser. Used at
/// boot under `EMBER_PROFILE` to attribute request time without adding timers to
/// the shared planner. Returns `(read_us, parse_us, tail_bytes)`.
pub fn time_contract_parse(package: &std::path::Path) -> Option<(u64, u64, u64)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(package).ok()?;
    let size = f.metadata().ok()?.len();
    let tail = size.min(8 << 20);
    f.seek(SeekFrom::Start(size - tail)).ok()?;
    let mut buf = vec![0u8; tail as usize];
    let t = Instant::now();
    f.read_exact(&mut buf).ok()?;
    let read = t.elapsed().as_micros() as u64;
    let t = Instant::now();
    ember_core::parse_model_contract(&buf)?;
    let parse = t.elapsed().as_micros() as u64;
    Some((read, parse, tail))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disabled_profile_produces_nothing_and_accepts_every_call() {
        let mut p = Profile::from_enabled(false);
        assert!(!p.enabled());
        p.add("plan_ladder", 1234);
        p.push_launch(LaunchRec {
            graph: "decode1".into(),
            ..LaunchRec::default()
        });
        p.set_counts(10, 5);
        p.emit();
        assert!(p.line().is_none());
    }

    #[test]
    fn stages_accumulate_in_first_touch_order() {
        let mut p = Profile::from_enabled(true);
        p.add("plan_ladder", 100);
        p.add("ladder_build", 50);
        p.add("plan_ladder", 25);
        let line = p.line().expect("enabled profile has a line");
        let v: serde_json::Value = serde_json::from_str(&line).expect("the line is JSON");
        let st = &v["stages"];
        assert_eq!(st["plan_ladder_us"], serde_json::json!(125));
        assert_eq!(st["ladder_build_us"], serde_json::json!(50));
        // First-touch order is preserved in the object.
        let keys: Vec<&str> = st.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        assert_eq!(keys, vec!["plan_ladder_us", "ladder_build_us"]);
    }

    #[test]
    fn decode_sums_exclude_prefill_launches_and_mean_step_excludes_host_gap_twice() {
        let mut p = Profile::from_enabled(true);
        p.push_launch(LaunchRec {
            graph: "prefill512".into(),
            pre_us: 1000,
            exec_sync_us: 5000,
            gpu_us: 4800.0,
            read_us: 300,
            htod_calls: 6,
            htod_bytes: 4096,
            ..LaunchRec::default()
        });
        for _ in 0..3 {
            p.push_launch(LaunchRec {
                graph: "decode1".into(),
                pre_us: 100,
                exec_sync_us: 3000,
                gpu_us: 2500.0,
                read_us: 150,
                sink_us: 50,
                dtoh_calls: 3,
                ..LaunchRec::default()
            });
        }
        let v: serde_json::Value = serde_json::from_str(&p.line().expect("line")).expect("JSON");
        let sum = &v["sum"];
        assert_eq!(sum["prefill_launches"], serde_json::json!(1));
        assert_eq!(sum["decode_launches"], serde_json::json!(3));
        assert_eq!(sum["exec_sync_us"], serde_json::json!(5000 + 3 * 3000));
        assert_eq!(sum["read_us"], serde_json::json!(300 + 3 * 150));
        // A decode step is pre + exec_sync + read + sink; its mean over 3 steps.
        assert_eq!(sum["decode_step_us_mean"], serde_json::json!(3300.0));
        assert_eq!(sum["decode_gpu_us_mean"], serde_json::json!(2500.0));
        // The per-launch records keep the raw split.
        let launches = v["launches"].as_array().expect("array");
        assert_eq!(launches.len(), 4);
        assert_eq!(launches[1]["graph"], serde_json::json!("decode1"));
    }

    #[test]
    fn mean_of_empty_is_zero_not_nan() {
        let p = Profile::from_enabled(true);
        let v: serde_json::Value = serde_json::from_str(&p.line().expect("line")).expect("JSON");
        assert_eq!(v["sum"]["decode_step_us_mean"], serde_json::json!(0.0));
        assert_eq!(v["sum"]["decode_gpu_us_mean"], serde_json::json!(-1.0));
    }
}
