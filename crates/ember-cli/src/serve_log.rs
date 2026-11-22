//! Whole-line serving diagnostics and the frozen M3R enqueue trace.
//!
//! Every serving-path line goes through [`out`] or [`err`], which format the
//! whole line first and then write it under one process-wide lock
//! ([`ember_core::log`]). This keeps the `[ batch ]` trace parseable when the
//! driver merges stdout and stderr onto one pipe.
//!
//! The trace text is frozen: `[ batch ] enqueue offset_us <digits>` is matched
//! by the concurrent-gate parser's `TRACE_ENQUEUE_RE`. Do not add fields to
//! this line; the driver's fields are part of the pre-registration.

use std::fmt;

pub(crate) use ember_core::log::Stream;

/// Write one whole line to stdout.
pub(crate) fn out(args: fmt::Arguments<'_>) {
    ember_core::log::line(Stream::Out, args);
}

/// Write one whole line to stderr.
pub(crate) fn err(args: fmt::Arguments<'_>) {
    ember_core::log::line(Stream::Err, args);
}

/// The frozen gate's per-request enqueue trace.
pub(crate) fn trace_batch_enqueue(offset_us: u128) {
    if std::env::var("EMBER_TRACE_BATCH").is_ok() {
        out(format_args!("[ batch ] enqueue offset_us {offset_us}"));
    }
}

/// Whether the dense step trace is enabled. A caller that must measure the
/// step for the line skips the clock when the boot is untraced.
pub(crate) fn trace_batch_enabled() -> bool {
    std::env::var_os("EMBER_TRACE_BATCH").is_some()
}

/// Whether a lane's prefill arm decision is printed.
///
/// `EMBER_TRACE_TOKENS` carries the per-token records and is too large for a
/// ladder; a measurement that needs the arm counts (which lane ran dense and
/// why) enables `EMBER_TRACE_BATCH`, so the arm line follows that switch too.
/// The line is one per admission, not one per token.
pub(crate) fn trace_arms_enabled() -> bool {
    std::env::var_os("EMBER_TRACE_TOKENS").is_some() || trace_batch_enabled()
}

/// One dense decode step's width and duration, for replay attribution.
///
/// the replay anatomy tool pairs this line with the plan's lane count so a
/// replay can price a step by cover width. For a step `decode_dense_wave`
/// launches, the duration is the one that path already measures for the cost
/// policy. A prefetched step times its drain for this trace or for opt-in
/// calibration; tracing alone never adds a sample to the policy.
pub(crate) fn trace_dense_step(rank: usize, wave: u64, step: i64, lanes: usize, us: u64) {
    if trace_batch_enabled() {
        out(format_args!(
            "[ step ] rank {rank} wave {wave} step {step} lanes {lanes} us {us}"
        ));
    }
}

/// One session-cache store a completed full prefill suppressed, for replay
/// attribution.
///
/// the replay anatomy tool groups the four ranks' lines by
/// `(wave, reason)` inside one 50 ms window and reports the unique events next
/// to the hit share, so a replay can attribute a drop to the gate that caused
/// it. `reason` is the stable label behind
/// `ember_session_store_suppressed_total{reason}`. Behind `EMBER_TRACE_PLAN`:
/// the default boot stays silent and pays only the environment lookup on a
/// store that a session cache already suppressed.
pub(crate) fn trace_store_suppressed(rank: usize, wave: u64, snapshot: i64, reason: &str) {
    if std::env::var("EMBER_TRACE_PLAN").is_ok() {
        out(format_args!(
            "[ store ] rank {rank} wave {wave} snapshot {snapshot} suppressed reason {reason}"
        ));
    }
}

/// One join the world demoted from a cache hit to a full prefill.
///
/// Emitted where the demotion actually runs, so the line count is one per join
/// per rank. `total` is that rank's [`crate::serve::Metrics::session_world_misses`]
/// after this event. the replay anatomy tool groups the ranks' lines by
/// `(wave, slot)` inside one 50 ms window. Behind `EMBER_TRACE_PLAN`; the
/// periodic default summary line is unchanged.
pub(crate) fn trace_world_miss(rank: usize, wave: u64, slot: i64, total: u64) {
    if std::env::var("EMBER_TRACE_PLAN").is_ok() {
        out(format_args!(
            "[ session ] rank {rank} wave {wave} slot {slot} world miss total {total}"
        ));
    }
}

/// One MTP prefill rung's launch.
///
/// An MTP join's publisher ladder is plan-owned: one rung per step boundary
/// (`--admission-prefill-chunk` wide), never a synchronous drain. The line
/// therefore always says one launch, so a trace between two `[ batch ] cohort`
/// lines shows the ladder advancing a rung at a time instead of one line with
/// the whole ladder. The last suffix prefill carries the admission record the
/// acceptance parser reads; the earlier rungs name their position. Behind
/// `EMBER_TRACE_LADDER`.
pub(crate) fn trace_mtp_prefill(
    slot: i64,
    rung: usize,
    rungs: usize,
    admission: Option<&ember_core::mtp::Record>,
) {
    // The default boot must not format a line it will not write. A test that
    // asserts the per-boundary shape asks for the capture explicitly, so an
    // unopted test (and the default browser/test thread) allocates nothing and
    // no line crosses tests.
    let enabled = std::env::var_os("EMBER_TRACE_LADDER").is_some();
    #[cfg(not(test))]
    if !enabled {
        return;
    }
    #[cfg(test)]
    if !enabled && !MTP_PREFILL_CAPTURE.with(|capture| capture.get()) {
        return;
    }
    let line = match admission {
        Some(record) => {
            format!("[ mtp ] prefill 1 launches, slot={slot}, admission=Some({record:?})")
        }
        None => format!("[ mtp ] prefill 1 launches, slot={slot}, rung={rung}/{rungs}"),
    };
    #[cfg(test)]
    MTP_PREFILL_LINES.with(|lines| lines.borrow_mut().push(line.clone()));
    if enabled {
        err(format_args!("{line}"));
    }
}

#[cfg(test)]
thread_local! {
    /// The lines this thread emitted through [`trace_mtp_prefill`]. A
    /// four-rank test has one thread per rank, so each rank can count its own
    /// per-boundary rungs without a global capture or a log pipe.
    static MTP_PREFILL_LINES: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
    /// Whether this thread asked [`trace_mtp_prefill`] to format its line even
    /// with `EMBER_TRACE_LADDER` unset. Off by default: the capture must not
    /// allocate on a boot that writes nothing.
    static MTP_PREFILL_CAPTURE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Ask [`trace_mtp_prefill`] to capture this thread's lines without the log
/// switch. One test opts in; [`take_mtp_prefill_lines`] clears it again.
#[cfg(test)]
pub(crate) fn capture_mtp_prefill_lines() {
    MTP_PREFILL_CAPTURE.with(|capture| capture.set(true));
}

/// Take the MTP prefill lines this thread emitted.
#[cfg(test)]
pub(crate) fn take_mtp_prefill_lines() -> Vec<String> {
    MTP_PREFILL_CAPTURE.with(|capture| capture.set(false));
    MTP_PREFILL_LINES.with(|lines| std::mem::take(&mut *lines.borrow_mut()))
}

/// The request-rejection warning written by the serving path.
pub(crate) fn log_request_rejected(message: impl fmt::Display) {
    err(format_args!("[  warn  ] request rejected: {message}"));
}

/// One finished request's server-side numbers.
///
/// This is the single record the `[ request ]` line and the per-request
/// `/metrics` histograms are both derived from, so a scrape and the log cannot
/// report different numbers for the same request. Counts are tokens, durations
/// are microseconds, and every field is rank-local: the four ranks agree on the
/// counts and not on the clocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RequestRecord<'a> {
    pub(crate) rank: usize,
    /// The front's request identity ([`crate::serve::ChunkMeta::id`]).
    pub(crate) id: &'a str,
    pub(crate) prompt: u64,
    /// Prompt tokens restored from the session cache.
    pub(crate) cached: u64,
    /// Prompt tokens actually prefilled (`prompt - cached`).
    pub(crate) prefill: u64,
    /// Wall time of the whole prefill ladder, from its first rung's start.
    pub(crate) prefill_us: u64,
    /// Arrival to admission: time spent queued behind an earlier wave.
    pub(crate) queue_us: u64,
    /// Admission to the first published token. The client-visible first-token
    /// wait is `queue_us + ttft_us`.
    pub(crate) ttft_us: u64,
    pub(crate) out: u64,
    /// First to last published token. The first token is the TTFT, so the
    /// decode rate is `(out - 1) / decode_us`.
    pub(crate) decode_us: u64,
    /// Dense step widths this request ran in; `0` when it never decoded.
    pub(crate) width_min: u16,
    pub(crate) width_max: u16,
    pub(crate) finish: &'a str,
}

impl RequestRecord<'_> {
    /// Decode throughput, tokens per second after the first token. `None` when
    /// the request published no second token or the clock did not advance.
    pub(crate) fn decode_tokens_per_second(&self) -> Option<f64> {
        let decoded = self.out.saturating_sub(1);
        (decoded > 0 && self.decode_us > 0)
            .then(|| decoded as f64 * 1_000_000.0 / self.decode_us as f64)
    }

    /// Prefill throughput, tokens per second over the whole ladder.
    pub(crate) fn prefill_tokens_per_second(&self) -> Option<f64> {
        (self.prefill > 0 && self.prefill_us > 0)
            .then(|| self.prefill as f64 * 1_000_000.0 / self.prefill_us as f64)
    }

    /// The one line per finished request, default on.
    ///
    /// the request-metrics parser parses this exact text and the unit fixture
    /// pins it: change both together. Every field is a `key value` pair so a
    /// reader can ignore a future field it does not know.
    pub(crate) fn line(&self) -> String {
        format!(
            "[ request ] rank {} id {} prompt {} cached {} prefill {} prefill_us {} \
             queue_us {} ttft_us {} out {} decode_us {} widths {}-{} finish {}",
            self.rank,
            self.id,
            self.prompt,
            self.cached,
            self.prefill,
            self.prefill_us,
            self.queue_us,
            self.ttft_us,
            self.out,
            self.decode_us,
            self.width_min,
            self.width_max,
            self.finish,
        )
    }
}

/// Emit one finished request's `[ request ]` line.
///
/// Default on: one line per request is negligible beside the request itself, and
/// the line is the only server-side record of a turn's split. A rank thread
/// keeps its own last line for a test (see [`last_request_line`]).
pub(crate) fn request_done(record: &RequestRecord<'_>) {
    let line = record.line();
    #[cfg(test)]
    last_request_line(|slot| *slot = Some(line.clone()));
    out(format_args!("{line}"));
}

#[cfg(test)]
thread_local! {
    /// The last `[ request ]` line this thread emitted. A rank runs on its own
    /// thread, so a four-rank test reads each rank's own line.
    static LAST_REQUEST_LINE: std::cell::RefCell<Option<String>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn last_request_line<R>(body: impl FnOnce(&mut Option<String>) -> R) -> R {
    LAST_REQUEST_LINE.with(|slot| body(&mut slot.borrow_mut()))
}

/// Take the last `[ request ]` line this thread emitted, if any.
#[cfg(test)]
pub(crate) fn take_last_request_line() -> Option<String> {
    last_request_line(Option::take)
}

macro_rules! serve_out {
    ($($arg:tt)*) => {
        $crate::serve_log::out(format_args!($($arg)*))
    };
}

macro_rules! serve_err {
    ($($arg:tt)*) => {
        $crate::serve_log::err(format_args!($($arg)*))
    };
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    const THREADS: usize = 4;
    const PER_THREAD: usize = 2_000;

    /// Child side: real production emit functions, many threads, both streams.
    fn child_body() {
        serve_out!("F2-BEGIN");
        let mut handles = Vec::new();
        for thread in 0..THREADS {
            handles.push(std::thread::spawn(move || {
                for index in 0..PER_THREAD {
                    let offset = thread * PER_THREAD + index + 1;
                    super::trace_batch_enqueue(offset as u128);
                }
            }));
        }
        for thread in 0..THREADS {
            handles.push(std::thread::spawn(move || {
                for index in 0..PER_THREAD {
                    super::log_request_rejected(format!(
                        "capacity wait slot={} reason=page_lease_busy ctx={thread}",
                        index % 7
                    ));
                }
            }));
        }
        for handle in handles {
            handle.join().expect("emitter thread");
        }
        serve_out!("F2-END");
    }

    /// The regression that fails at the old head: with `println!`/`eprintln!`
    /// bodies, stderr's piecewise writes split the enqueue lines and the
    /// line-anchored gate parser loses them. The child is the crate's own test
    /// binary, so this exercises the production emitters, not a copy.
    #[test]
    fn concurrent_rejections_do_not_break_enqueue_lines() {
        if std::env::var_os("EMBER_SERVE_LOG_ATOMICITY_CHILD").is_some() {
            child_body();
            return;
        }

        let (mut reader, writer) = UnixStream::pair().expect("socket pair");
        let writer_err = writer.try_clone().expect("clone write end");
        let mut command = std::process::Command::new(std::env::current_exe().expect("test exe"));
        command
            .args([
                "--exact",
                "serve_log::tests::concurrent_rejections_do_not_break_enqueue_lines",
                "--nocapture",
            ])
            .env("EMBER_SERVE_LOG_ATOMICITY_CHILD", "1")
            .env("EMBER_TRACE_BATCH", "1")
            .stdout(std::process::Stdio::from(OwnedFd::from(writer)))
            .stderr(std::process::Stdio::from(OwnedFd::from(writer_err)));
        let mut child = command.spawn().expect("spawn test child");
        // The parent must not keep a write end: read_to_end needs EOF.
        drop(command);

        reader
            .set_read_timeout(Some(Duration::from_secs(30)))
            .expect("read timeout");
        let mut data = Vec::new();
        reader.read_to_end(&mut data).expect("drain child output");
        let status = child.wait().expect("wait for test child");
        assert!(status.success(), "test child failed: {status}");

        let text = String::from_utf8_lossy(&data);
        let begin = text.find("F2-BEGIN\n").expect("F2-BEGIN sentinel");
        let end = text.find("F2-END\n").expect("F2-END sentinel");
        let body = &text[begin + "F2-BEGIN\n".len()..end];

        let mut enqueues = 0;
        let mut anchored = 0;
        let mut warnings = 0;
        let mut offsets = Vec::new();
        let mut bad = Vec::new();
        for line in body.split('\n') {
            if line.contains("[ batch ] enqueue offset_us") {
                enqueues += 1;
                let ok = line
                    .strip_prefix("[ batch ] enqueue offset_us ")
                    .is_some_and(|rest| {
                        !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit())
                    });
                if ok {
                    anchored += 1;
                    offsets.push(
                        line.strip_prefix("[ batch ] enqueue offset_us ")
                            .expect("anchored prefix")
                            .parse::<u128>()
                            .expect("numeric enqueue offset"),
                    );
                } else if bad.len() < 5 {
                    bad.push(line.to_string());
                }
            }
            if line.starts_with("[  warn  ] request rejected: ") {
                warnings += 1;
                assert!(
                    !line.contains("[ batch ]"),
                    "a rejection line swallowed an enqueue line: {line}"
                );
            }
        }

        let expected = THREADS * PER_THREAD;
        assert_eq!(enqueues, expected, "enqueue lines lost or duplicated");
        assert_eq!(anchored, enqueues, "merged enqueue lines: {bad:#?}");
        assert_eq!(offsets.len(), expected, "enqueue offsets lost");
        let mut unique = offsets.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), expected, "duplicate enqueue offsets");
        assert_eq!(unique.first(), Some(&1), "first enqueue offset");
        assert_eq!(
            unique.last(),
            Some(&(expected as u128)),
            "last enqueue offset"
        );
        assert_eq!(warnings, expected, "rejection lines lost or duplicated");
    }

    /// The step trace is a new observable only when `EMBER_TRACE_BATCH` is on:
    /// the default boot must not gain a line. The child is the crate's own
    /// test binary, so it runs the production emitter and format string.
    #[test]
    fn the_step_trace_is_silent_without_the_switch() {
        if std::env::var_os("EMBER_STEP_TRACE_CHILD").is_some() {
            super::trace_dense_step(0, 7, 3, 2, 1_234);
            return;
        }
        let exe = std::env::current_exe().expect("test exe");
        let run = |trace: bool| {
            let mut command = std::process::Command::new(&exe);
            command
                .args([
                    "--exact",
                    "serve_log::tests::the_step_trace_is_silent_without_the_switch",
                    "--nocapture",
                ])
                .env("EMBER_STEP_TRACE_CHILD", "1")
                .env_remove("EMBER_TRACE_BATCH");
            if trace {
                command.env("EMBER_TRACE_BATCH", "1");
            }
            command.output().expect("test child")
        };
        let quiet = run(false);
        assert!(quiet.status.success());
        let text = String::from_utf8_lossy(&quiet.stdout);
        assert!(
            !text.contains("[ step ]"),
            "the default path emitted a step trace: {text}"
        );
        let loud = run(true);
        assert!(loud.status.success());
        let text = String::from_utf8_lossy(&loud.stdout);
        assert!(
            text.contains("[ step ] rank 0 wave 7 step 3 lanes 2 us 1234"),
            "the traced path did not emit the step line: {text}"
        );
    }

    /// The light round switch enables the `[ round ]` line but not the batch
    /// trace: the child checks the resolved switches and the step emitter.
    /// Before the light flag existed `WorldRoundTrace::from_env` was `None`
    /// here, so the regression fails on the old switch logic.
    #[test]
    fn the_light_round_switch_does_not_enable_the_batch_trace() {
        if std::env::var_os("EMBER_LIGHT_ROUND_CHILD").is_some() {
            assert!(
                !super::trace_batch_enabled(),
                "EMBER_TRACE_ROUND must not enable the batch trace"
            );
            assert!(
                crate::serve::WorldRoundTrace::from_env().is_some(),
                "EMBER_TRACE_ROUND must enable the round line"
            );
            super::trace_dense_step(0, 7, 3, 2, 1234);
            return;
        }
        let exe = std::env::current_exe().expect("test exe");
        let output = std::process::Command::new(&exe)
            .args([
                "--exact",
                "serve_log::tests::the_light_round_switch_does_not_enable_the_batch_trace",
                "--nocapture",
            ])
            .env("EMBER_LIGHT_ROUND_CHILD", "1")
            .env("EMBER_TRACE_ROUND", "1")
            .env_remove("EMBER_TRACE_BATCH")
            .output()
            .expect("test child");
        assert!(
            output.status.success(),
            "test child failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            !text.contains("[ step ]"),
            "the light round switch emitted a batch step line: {text}"
        );
    }

    /// The session-cache lines are new observables only when
    /// `EMBER_TRACE_PLAN` is on: the default boot must not gain a line, and
    /// the exact field order is the contract the replay anatomy tool reads.
    /// The child runs the production emitters and format strings.
    #[test]
    fn the_session_cache_trace_is_silent_without_the_switch() {
        if std::env::var_os("EMBER_SESSION_TRACE_CHILD").is_some() {
            super::trace_store_suppressed(0, 7, 9, "equal_span");
            super::trace_world_miss(0, 7, 3, 1);
            return;
        }
        let exe = std::env::current_exe().expect("test exe");
        let run = |trace: bool| {
            let mut command = std::process::Command::new(&exe);
            command
                .args([
                    "--exact",
                    "serve_log::tests::the_session_cache_trace_is_silent_without_the_switch",
                    "--nocapture",
                ])
                .env("EMBER_SESSION_TRACE_CHILD", "1")
                .env_remove("EMBER_TRACE_PLAN");
            if trace {
                command.env("EMBER_TRACE_PLAN", "1");
            }
            command.output().expect("test child")
        };
        let quiet = run(false);
        assert!(quiet.status.success());
        let text = String::from_utf8_lossy(&quiet.stdout);
        assert!(
            !text.contains("[ store ]") && !text.contains("[ session ] rank"),
            "the default path emitted a session trace: {text}"
        );
        let loud = run(true);
        assert!(loud.status.success());
        let text = String::from_utf8_lossy(&loud.stdout);
        assert!(
            text.contains("[ store ] rank 0 wave 7 snapshot 9 suppressed reason equal_span"),
            "the traced path did not emit the store line: {text}"
        );
        assert!(
            text.contains("[ session ] rank 0 wave 7 slot 3 world miss total 1"),
            "the traced path did not emit the world-miss line: {text}"
        );
    }
}
