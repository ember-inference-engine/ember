//! The boot self-test: one internal request of every shape the first-wave
//! table names, run through the server's own public front before any client is
//! served.
//!
//! The driver is an HTTP client to the process's own listener, so the whole
//! path runs: front parsing, world tagging, the real continuous coordinator,
//! rank fronts, the ordered dispatch, publication and response writing. The
//! requests carry a per-boot nonce in [`HEADER`]; the public front refuses every
//! generation request without it while the test is pending, running or
//! finishing, so every episode in the window is internal.
//!
//! Nothing a client can observe is left behind. Every rank's dispatch thread
//! snapshots its request metrics and digest, round-cost tables, prefix-hook
//! counters, Engram gather counters and page-pool statistics at the top of the
//! window, suppresses the request log and the process-wide admission gauges,
//! and restores the snapshot when the driver has every answer. Lazy graph
//! builds and the arenas they size are boot work and are kept; the point of
//! the test is to pay them before `/health` reports ready.
//!
//! A failure is a [`crate::serve::ConfigRefusal`]: every rank's dispatch loop
//! returns it, `main` maps the marker to exit 2, and a supervisor does not
//! restart into the same deterministic failure. The one `[  FAIL  ] Self test.`
//! line is printed by the driver.
//!
//! See `docs/1119-boot-self-test.md` for the step table, the first-use rows it
//! reaches, and what is deliberately left advancing.

use crate::protocols::WireProtocol;
use crate::serve::drain::HealthAnswer;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
#[cfg(test)]
use std::sync::Condvar;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The header every internal request carries. The value is the boot's random
/// nonce, so a client that guesses the header name still cannot pass the gate
/// or the bearer-token check.
pub(crate) const HEADER: &str = "x-ember-self-test";

/// The typed code the public front answers a gated generation request with.
pub(crate) const CODE: &str = "self_test_running";

/// The typed code `/health` carries once a step failed: the process is about
/// to exit 2, so the answer neither says the test is running nor asks for a
/// retry.
pub(crate) const FAILED_CODE: &str = "self_test_failed";

/// The retry hint on the gate's 503. The window is boot work, so one second is
/// the same order as the admission-queue refusals it is shaped after.
const RETRY_AFTER_SECS: u64 = 1;

/// Wall bound for one step. The GPU shapes this test sends are a handful of
/// prefill chunks and a few hundred decode tokens; the measured CPU replay in
/// `sim4` finishes them in milliseconds.
const STEP_BOUND: Duration = Duration::from_secs(10);

/// Wall bound for the ready barrier. Each rank answers it from its dispatch
/// loop, which it enters only after the catalogue seed, so a GPU boot's seed
/// time is inside this wait. The bound is generous on purpose: a boot whose
/// seed outlasts it is refused (exit 2) rather than reported ready, and
/// `/health` answers `503 starting` until then.
const READY_BOUND: Duration = Duration::from_secs(30 * 60);

/// The driver's wait for a rank's post-window acknowledgement. The wait is
/// normally already satisfied by the wake request that precedes it; the bound
/// only keeps a bug from parking the boot forever.
const ACK_BOUND: Duration = Duration::from_secs(60);

/// The steps in run order. [`PROVOKE_ENV`] names one of them.
#[cfg(any(test, feature = "fault-injection"))]
const STEPS: [&str; 5] = ["short", "long", "join", "tool", "image"];

/// The fault-injection switch that fails the self-test at one named step.
/// Honoured only by a binary built with the `fault-injection` cargo feature,
/// so the live command cannot arm it by accident.
pub(crate) const PROVOKE_ENV: &str = "EMBER_DEBUG_SELF_TEST_FAIL";

/// The finishes a plain completion may end with. Which one is the model's
/// choice; a missing or other value is a serving defect.
const PLAIN_FINISHES: &[&str] = &["stop", "length"];

/// The finishes the tool step accepts: the model may call the tool or answer.
const TOOL_FINISHES: &[&str] = &["stop", "length", "tool_calls"];

/// The operator's explicit `--self-test` choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum Switch {
    On,
    Off,
}

/// The effective policy after resolving the switch against `--token-hashes`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum BootMode {
    #[default]
    Run,
    Off,
    SkippedTokens,
}

impl BootMode {
    pub(crate) fn resolve(
        requested: Option<Switch>,
        token_file: bool,
    ) -> Result<Self, &'static str> {
        match (requested, token_file) {
            (Some(Switch::On), true) => {
                Err("--self-test on cannot be used with --token-hashes: the self-test cannot authenticate")
            }
            (Some(Switch::Off), _) => Ok(Self::Off),
            (None, true) => Ok(Self::SkippedTokens),
            (None | Some(Switch::On), false) => Ok(Self::Run),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
enum Phase {
    #[default]
    Off = 0,
    Pending = 1,
    Running = 2,
    Finished = 3,
    Ok = 4,
    Failed = 5,
    Skipped = 6,
}

impl Phase {
    fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Pending,
            2 => Self::Running,
            3 => Self::Finished,
            4 => Self::Ok,
            5 => Self::Failed,
            6 => Self::Skipped,
            _ => Self::Off,
        }
    }

    /// The startup window during which ordinary generation is gated.
    fn gates(self) -> bool {
        matches!(self, Self::Pending | Self::Running | Self::Finished)
    }
}

/// One step's measured wall time, or the reason it was skipped.
#[derive(Clone, Debug)]
struct StepReport {
    step: &'static str,
    ms: u64,
    skipped: Option<&'static str>,
}

impl StepReport {
    fn ran(step: &'static str, ms: u64) -> Self {
        Self {
            step,
            ms,
            skipped: None,
        }
    }

    fn skipped(step: &'static str, reason: &'static str) -> Self {
        Self {
            step,
            ms: 0,
            skipped: Some(reason),
        }
    }
}

#[derive(Debug, Default)]
struct Detail {
    started: Option<Instant>,
    /// The total, frozen when the test ends, so `/health` keeps reporting the
    /// boot's cost instead of the time since it started.
    finished_ms: Option<u64>,
    steps: Vec<StepReport>,
    failed_step: Option<&'static str>,
    failed_reason: Option<String>,
}

/// One boot's self-test state. `None` on a `--self-test off` boot and on every
/// caller that does not own a boot, so a test process can run several worlds
/// without one disarming another.
#[derive(Debug)]
pub(crate) struct SelfTest {
    nonce: String,
    phase: AtomicU8,
    detail: Mutex<Detail>,
    settled: std::sync::Condvar,
    done_acks: AtomicUsize,
    capabilities: AtomicU8,
    /// The address the driver dials, set when it starts; the failure path
    /// wakes idle ranks through it.
    address: OnceLock<SocketAddr>,
    /// The process-wide admission gauges at the window's open. They are
    /// shared by every rank, so the driver restores them once after every
    /// rank acknowledged; the per-dispatch suppression is the fast path.
    admission_baseline: Mutex<Option<[u64; 4]>>,
    /// The step [`PROVOKE_ENV`] (or a test) fails on purpose.
    provoke: Mutex<Option<&'static str>>,
    #[cfg(test)]
    controls: testing::Controls,
}

impl SelfTest {
    /// An armed test, `Pending` until its driver starts.
    pub(crate) fn new() -> std::sync::Arc<Self> {
        Self::with_phase(Phase::Pending)
    }

    fn with_phase(phase: Phase) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            nonce: if phase == Phase::Pending {
                boot_nonce()
            } else {
                String::new()
            },
            phase: AtomicU8::new(phase as u8),
            detail: Mutex::new(Detail::default()),
            settled: std::sync::Condvar::new(),
            done_acks: AtomicUsize::new(0),
            capabilities: AtomicU8::new(0),
            address: OnceLock::new(),
            admission_baseline: Mutex::new(None),
            provoke: Mutex::new(None),
            #[cfg(test)]
            controls: testing::Controls::new(),
        })
    }

    fn detail(&self) -> std::sync::MutexGuard<'_, Detail> {
        self.detail
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Block until this boot's self-test leaves its active states (`Pending`,
    /// `Running`, `Finished`), `cancel()` becomes true, or `timeout` expires.
    ///
    /// Used by deferred overflow host-row pinning so gigabytes of THP
    /// `MADV_COLLAPSE` and `cuMemHostRegister_v2` do not contend with the
    /// 10-second boot self-test when the Engram warm finishes quickly from
    /// host page cache.
    pub(crate) fn wait_until_settled(
        &self,
        timeout: Duration,
        cancel: impl Fn() -> bool,
    ) -> WaitOutcome {
        let deadline = Instant::now() + timeout;
        let mut guard = self.detail();
        loop {
            match self.phase() {
                Phase::Off | Phase::Skipped | Phase::Ok => return WaitOutcome::Proceed,
                Phase::Failed => return WaitOutcome::Abort,
                Phase::Pending | Phase::Running | Phase::Finished => {}
            }
            if cancel() {
                return WaitOutcome::Abort;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return WaitOutcome::TimedOut;
            }
            let slice = left.min(Duration::from_millis(50));
            guard = self
                .settled
                .wait_timeout(guard, slice)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
    }

    #[cfg(test)]
    pub(crate) fn test_settle(&self, passed: bool) {
        if passed {
            finish_ok(self, Vec::new());
        } else {
            fail(self, "test", "injected failure");
        }
    }

    fn provoked(&self) -> Option<&'static str> {
        *self
            .provoke
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn set_provoke(&self, step: Option<&'static str>) {
        *self
            .provoke
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = step;
    }

    fn phase(&self) -> Phase {
        Phase::from_u8(self.phase.load(Ordering::Acquire))
    }

    /// Whether the driver has not finished: the public gate is closed.
    pub(crate) fn armed(&self) -> bool {
        self.phase().gates()
    }

    /// Record the process-wide admission gauges before the first internal
    /// dispatch. First rank wins; the driver restores them after the last
    /// acknowledgement.
    fn snapshot_admission_gauges(&self) {
        let mut baseline = self
            .admission_baseline
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if baseline.is_none() {
            let load = |value: &std::sync::atomic::AtomicU64| value.load(Ordering::Relaxed);
            *baseline = Some([
                load(&crate::serve::admission::ADMISSION_WAVES),
                load(&crate::serve::admission::ADMISSION_WAVE_LANES),
                load(&crate::serve::admission::ADMISSION_WAITED_US_TOTAL),
                load(&crate::serve::admission::ADMISSION_WAITED_US_MAX),
            ]);
        }
    }

    fn restore_admission_gauges(&self) {
        let baseline = self
            .admission_baseline
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let Some([waves, lanes, total, max]) = baseline else {
            return;
        };
        let store = |value: &std::sync::atomic::AtomicU64, to: u64| {
            value.store(to, Ordering::Relaxed);
        };
        store(&crate::serve::admission::ADMISSION_WAVES, waves);
        store(&crate::serve::admission::ADMISSION_WAVE_LANES, lanes);
        store(&crate::serve::admission::ADMISSION_WAITED_US_TOTAL, total);
        store(&crate::serve::admission::ADMISSION_WAITED_US_MAX, max);
    }

    /// Whether an idle dispatch loop must re-run [`dispatch_step`]: the window
    /// opened, closed, or failed. A drive that only woke on a request would
    /// leave a rank parked in `wait_for_idle_job` and its acknowledgement
    /// missing.
    pub(crate) fn needs_dispatch_poll(&self) -> bool {
        matches!(
            self.phase(),
            Phase::Running | Phase::Finished | Phase::Failed
        )
    }

    /// Whether the measured window is open: the metrics snapshot and the
    /// cache bypass apply here, not while the driver is still handshaking.
    pub(crate) fn window_active(&self) -> bool {
        matches!(self.phase(), Phase::Running | Phase::Finished)
    }

    /// Whether `headers` carries this boot's nonce. The nonce is generated per
    /// boot and only the internal driver learns it.
    pub(crate) fn internal_request(&self, headers: &str) -> bool {
        if !self.armed() {
            return false;
        }
        header_value(headers, HEADER).is_some_and(|value| value.trim() == self.nonce)
    }

    /// Whether a request's parsed header pairs carry the nonce.
    fn internal_pairs(&self, headers: &[(String, String)]) -> bool {
        self.armed()
            && headers.iter().any(|(name, value)| {
                name.eq_ignore_ascii_case(HEADER) && value.trim() == self.nonce
            })
    }

    /// The framed `503 self_test_running` for a generation request without
    /// the nonce, or `None` when the request is internal or the gate is open.
    pub(crate) fn refusal(&self, method: &str, path: &str, headers: &str) -> Option<String> {
        if !self.armed()
            || !crate::serve::generation_route(method, path)
            || self.internal_request(headers)
        {
            return None;
        }
        Some(refusal_body(path))
    }

    /// [`Self::refusal`] for the world front's parsed header pairs.
    pub(crate) fn refusal_for_pairs(
        &self,
        method: &str,
        path: &str,
        headers: &[(String, String)],
    ) -> Option<String> {
        if !self.armed()
            || !crate::serve::generation_route(method, path)
            || self.internal_pairs(headers)
        {
            return None;
        }
        Some(refusal_body(path))
    }

    /// Record whether the loaded package can serve the optional shapes. Every
    /// rank reports the same package, so the driver reads one answer; the last
    /// report wins rather than OR-ing.
    pub(crate) fn report_capabilities(&self, vision: bool, tools: bool) {
        let mut bits = 0u8;
        if vision {
            bits |= 1;
        }
        if tools {
            bits |= 2;
        }
        self.capabilities.store(bits, Ordering::Release);
    }

    fn capabilities(&self) -> (bool, bool) {
        let bits = self.capabilities.load(Ordering::Acquire);
        (bits & 1 != 0, bits & 2 != 0)
    }

    /// The `/health` view of this boot's self-test.
    pub(crate) fn health_object(&self) -> serde_json::Value {
        self.health_at(self.phase())
    }

    fn health_at(&self, phase: Phase) -> serde_json::Value {
        match phase {
            Phase::Off => return serde_json::json!({"state": "off"}),
            Phase::Skipped => return serde_json::json!({"state": "skipped"}),
            Phase::Pending | Phase::Running | Phase::Finished => {
                return serde_json::json!({"state": "running"})
            }
            Phase::Ok | Phase::Failed => {}
        }
        Self::terminal_health(phase, &self.detail())
    }

    fn terminal_health(phase: Phase, detail: &Detail) -> serde_json::Value {
        let ms = detail.finished_ms.unwrap_or_else(|| {
            detail
                .started
                .map_or(0, |started| duration_ms(started.elapsed()))
        });
        if phase == Phase::Ok {
            serde_json::json!({
                "state": "ok",
                "ms": ms,
                "steps": detail
                    .steps
                    .iter()
                    .map(step_json)
                    .collect::<Vec<_>>(),
            })
        } else {
            serde_json::json!({
                "state": "failed",
                "ms": ms,
                "step": detail.failed_step,
                "reason": detail.failed_reason,
            })
        }
    }
}

/// One policy for the whole boot: an explicit `off` has no state; a skipped
/// boot shares its terminal status with each health front but starts no driver.
/// Outcome of waiting for the boot self-test to reach a terminal state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    /// Self-test is off, skipped, or passed; deferred boot work may start.
    Proceed,
    /// Self-test failed or the caller cancelled; skip deferred boot work.
    Abort,
    /// Wait budget expired before self-test reached a terminal state.
    TimedOut,
}

#[derive(Clone, Default)]
pub(crate) struct Handle(Option<std::sync::Arc<SelfTest>>);

impl Handle {
    /// The boot's handle. A `fault-injection` build with [`PROVOKE_ENV`] set
    /// arms the named step's failure; an unknown step refuses the boot.
    pub(crate) fn new(mode: BootMode) -> anyhow::Result<Self> {
        Ok(Self(match mode {
            BootMode::Off => {
                provoke_from_boot(false)?;
                None
            }
            BootMode::SkippedTokens => {
                serve_out!(
                    "[  skip  ] Self test.  token authentication is on; \
                     the self-test cannot authenticate yet (david/ember#1194)"
                );
                Some(SelfTest::with_phase(Phase::Skipped))
            }
            BootMode::Run => {
                let provoke = provoke_from_boot(true)?;
                let state = SelfTest::new();
                state.set_provoke(provoke);
                Some(state)
            }
        }))
    }

    pub(crate) fn state(&self) -> Option<&std::sync::Arc<SelfTest>> {
        self.0.as_ref()
    }

    pub(crate) fn into_state(self) -> Option<std::sync::Arc<SelfTest>> {
        self.0
    }
}

/// The step [`PROVOKE_ENV`] names, read once per boot.
fn provoke_from_boot(enabled: bool) -> anyhow::Result<Option<&'static str>> {
    let Ok(value) = std::env::var(PROVOKE_ENV) else {
        return Ok(None);
    };
    #[cfg(feature = "fault-injection")]
    {
        let step = parse_provoke(&value)?;
        anyhow::ensure!(
            enabled,
            "{PROVOKE_ENV}={value} needs the self-test; this boot has --self-test off"
        );
        serve_err!(
            "[  warn  ] Fault injection.  {PROVOKE_ENV}: the boot self-test fails at step {step}"
        );
        Ok(Some(step))
    }
    #[cfg(not(feature = "fault-injection"))]
    {
        let _ = enabled;
        serve_err!(
            "[  warn  ] Fault injection.  {PROVOKE_ENV}={value} ignored: this binary was built \
             without the fault-injection feature"
        );
        Ok(None)
    }
}

#[cfg(any(test, feature = "fault-injection"))]
fn parse_provoke(value: &str) -> anyhow::Result<&'static str> {
    STEPS
        .iter()
        .copied()
        .find(|step| *step == value.trim())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "{PROVOKE_ENV}={value}: expected one of {}",
                STEPS.join(", ")
            )
        })
}

/// The failure a provoked step reports instead of running.
fn provoked_failure(step: &'static str) -> (&'static str, String) {
    (step, format!("provoked by {PROVOKE_ENV} (fault injection)"))
}

/// The `/health` view for an optional boot state. `None` is `"off"`.
pub(crate) fn health_object(state: Option<&SelfTest>) -> serde_json::Value {
    state.map_or_else(
        || serde_json::json!({"state": "off"}),
        SelfTest::health_object,
    )
}

/// The 503 `/health` answer a boot publishes until its self-test is `ok`.
///
/// A readiness poll must not see `200 status:ok` while the gate refuses all
/// generation traffic: a harness that waits for a 200 would otherwise fire its
/// first requests into `503 self_test_running`. While the test runs the answer
/// is `status:"starting"` with `Retry-After`; once a step failed it is
/// `status:"failed"` with [`FAILED_CODE`], the step and the reason, and no
/// `Retry-After` (the process exits 2; a retry belongs to the replacement, as
/// for a world abort). `None` when the boot is serving (`Off`) or the test
/// succeeded.
pub(crate) fn health_answer(state: Option<&SelfTest>) -> Option<HealthAnswer> {
    let state = state?;
    // The driver can finish during serialization. The HTTP status, retry
    // policy, and nested self-test must describe the same phase.
    let phase = state.phase();
    let (status, self_test, error, retry_after) = match phase {
        Phase::Off | Phase::Ok | Phase::Skipped => return None,
        Phase::Failed => {
            let detail = state.detail();
            (
                "failed",
                SelfTest::terminal_health(phase, &detail),
                failure_error(&detail),
                None,
            )
        }
        Phase::Pending | Phase::Running | Phase::Finished => (
            "starting",
            state.health_at(phase),
            serde_json::json!({
                "message": "the boot self-test is running",
                "type": "server_starting",
                "code": CODE,
            }),
            Some(RETRY_AFTER_SECS),
        ),
    };
    Some(HealthAnswer {
        status: "503 Service Unavailable",
        body: serde_json::json!({
            "status": status,
            "self_test": self_test,
            "error": error,
        })
        .to_string(),
        retry_after,
    })
}

/// The [`FAILED_CODE`] error object, naming the failed step and its reason,
/// once a step failed; `None` in every other phase. A world abort that the
/// failure caused (a rank exits 2 and the world front loses its port) reports
/// this error, the cause, rather than `rank_world_aborted`.
pub(crate) fn failed_error(state: Option<&SelfTest>) -> Option<serde_json::Value> {
    let state = state?;
    if state.phase() != Phase::Failed {
        return None;
    }
    Some(failure_error(&state.detail()))
}

fn failure_error(detail: &Detail) -> serde_json::Value {
    let step = detail.failed_step.unwrap_or("driver");
    let reason = detail
        .failed_reason
        .as_deref()
        .unwrap_or("the self-test failed");
    serde_json::json!({
        "message": format!("the boot self-test failed at step {step}: {reason}; the process exits"),
        "type": "server_error",
        "code": FAILED_CODE,
    })
}

/// Whether `state`'s measured window is open. A boot without a self-test never
/// bypasses caches or marks requests internal.
pub(crate) fn window_active(state: Option<&SelfTest>) -> bool {
    state.is_some_and(SelfTest::window_active)
}

pub(crate) fn internal_request(state: Option<&SelfTest>, headers: &str) -> bool {
    state.is_some_and(|state| state.internal_request(headers))
}

pub(crate) fn internal_request_pairs(
    state: Option<&SelfTest>,
    headers: &[(String, String)],
) -> bool {
    state.is_some_and(|state| state.internal_pairs(headers))
}

pub(crate) fn refusal(
    state: Option<&SelfTest>,
    method: &str,
    path: &str,
    headers: &str,
) -> Option<String> {
    state.and_then(|state| state.refusal(method, path, headers))
}

pub(crate) fn refusal_for_pairs(
    state: Option<&SelfTest>,
    method: &str,
    path: &str,
    headers: &[(String, String)],
) -> Option<String> {
    state.and_then(|state| state.refusal_for_pairs(method, path, headers))
}

pub(crate) fn report_capabilities(state: Option<&SelfTest>, vision: bool, tools: bool) {
    if let Some(state) = state {
        state.report_capabilities(vision, tools);
    }
}

fn header_value<'a>(headers: &'a str, name: &str) -> Option<&'a str> {
    headers.lines().find_map(|line| {
        let (field, value) = line.split_once(':')?;
        field
            .trim()
            .eq_ignore_ascii_case(name)
            .then(|| value.trim())
    })
}

fn refusal_body(path: &str) -> String {
    let protocol = WireProtocol::from_path(path.split('?').next().unwrap_or(path));
    let body = protocol
        .failure(
            503,
            CODE,
            "the boot self-test is running; retry when /health reports self_test ok",
        )
        .to_string();
    format!(
        "HTTP/1.1 503 Service Unavailable\r\nRetry-After: {RETRY_AFTER_SECS}\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    )
}

fn step_json(report: &StepReport) -> serde_json::Value {
    match report.skipped {
        Some(reason) => serde_json::json!({
            "step": report.step,
            "ms": report.ms,
            "skipped": reason,
        }),
        None => serde_json::json!({"step": report.step, "ms": report.ms}),
    }
}

fn duration_ms(elapsed: Duration) -> u64 {
    u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
}

/// The per-rank state of the measured window. One per `Serving`: the dispatch
/// thread owns it, so the admission bypass reads a field rather than a global.
#[derive(Default)]
pub(crate) struct Window {
    phase: WindowPhase,
    snapshot: Option<Box<Snapshot>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum WindowPhase {
    #[default]
    Off,
    Active,
    Restored,
}

/// The rank-local state the window restores. The live `Arc`s inside `Metrics`
/// (`active_requests`, `malformed_reads`) stay shared: assigning the snapshot
/// back puts the same objects in place, so gauges keep moving. The Engram
/// gather counters are shared with the mailbox workers, so their values are
/// copied and stored back instead.
struct Snapshot {
    metrics: crate::serve::Metrics,
    request_ready: bool,
    mtp_costs: crate::mtp_serve::DenseFallbackPolicy,
    mtp_round_costs: crate::mtp_serve::RoundCosts,
    measured_round_costs: crate::mtp_serve::RoundCosts,
    mtp_acceptance: crate::mtp_serve::AcceptanceEstimate,
    prefix_hook: crate::prefix_hook::ServingPrefixHookSnapshot,
    pool_stats: Option<ember_core::page_pool::PagePoolStats>,
    pages_cleared_on_reuse: u64,
    alias_pages_cleared: u64,
    engram_gather: Option<Vec<u64>>,
    /// The template-replay path's in-memory resume cursor and prefix. The
    /// contract path never reads them; a `--synth-template` boot does, and a
    /// client after the window must see the state its own previous request
    /// left, not the self-test's.
    legacy_cache: Option<(i64, usize, i64, i64)>,
    legacy_prefix: Vec<u32>,
}

impl Snapshot {
    fn take(serving: &crate::serve::Serving) -> Self {
        Self {
            metrics: serving.metrics.clone(),
            request_ready: serving.request_ready,
            mtp_costs: serving.mtp_costs.clone(),
            mtp_round_costs: serving.mtp_round_costs.clone(),
            measured_round_costs: serving.measured_round_costs.clone(),
            mtp_acceptance: serving.mtp_acceptance,
            prefix_hook: serving.prefix_hook.snapshot(),
            pool_stats: serving.kv_pool.as_ref().map(|pool| pool.stats()),
            pages_cleared_on_reuse: serving.pages_cleared_on_reuse,
            alias_pages_cleared: serving.alias_pages_cleared,
            engram_gather: serving
                .metrics
                .engram_gather
                .as_deref()
                .map(crate::engram_delivery::EngramGatherCounters::snapshot),
            legacy_cache: serving.cache,
            legacy_prefix: serving.prefix.clone(),
        }
    }

    fn restore(self, serving: &mut crate::serve::Serving) {
        if let (Some(counters), Some(values)) = (
            self.metrics.engram_gather.as_deref(),
            self.engram_gather.as_ref(),
        ) {
            counters.restore(values);
        }
        serving.metrics = self.metrics;
        serving.request_ready = self.request_ready;
        serving.mtp_costs = self.mtp_costs.clone();
        serving.mtp_round_costs = self.mtp_round_costs;
        serving.measured_round_costs = self.measured_round_costs;
        serving.mtp_acceptance = self.mtp_acceptance;
        serving.prefix_hook.restore(self.prefix_hook);
        if let (Some(pool), Some(stats)) = (serving.kv_pool.as_ref(), self.pool_stats.as_ref()) {
            pool.restore_statistics(stats);
        }
        serving.pages_cleared_on_reuse = self.pages_cleared_on_reuse;
        serving.alias_pages_cleared = self.alias_pages_cleared;
        serving.cache = self.legacy_cache;
        serving.prefix = self.legacy_prefix;
    }
}

/// One dispatch-loop turn of the window. Snapshot before the first internal
/// request, restore after the driver has every answer, fail the rank when the
/// driver named a step.
///
/// Called at the top of every rank dispatch loop, production and sim4 alike.
/// It is the one place the window touches `Serving`, so the state machine can
/// only move forward.
pub(crate) fn dispatch_step(serving: &mut crate::serve::Serving) -> anyhow::Result<()> {
    let Some(state) = serving.self_test.clone() else {
        return Ok(());
    };
    match state.phase() {
        Phase::Running => {
            if serving.self_test_window.phase == WindowPhase::Off {
                let snapshot = Snapshot::take(serving);
                serving.self_test_window.snapshot = Some(Box::new(snapshot));
                serving.self_test_window.phase = WindowPhase::Active;
                // Builds from here are boot work: the first client must not be
                // charged the lazy instantiation the test warmed.
                serving.request_ready = false;
                serving.metrics.request_log = None;
                serving.metrics.journal = None;
                serving.enter_shadow_self_test_window();
                state.snapshot_admission_gauges();
            }
        }
        Phase::Finished => {
            if serving.self_test_window.phase == WindowPhase::Active {
                serving.exit_shadow_self_test_window();
                if let Some(snapshot) = serving.self_test_window.snapshot.take() {
                    snapshot.restore(serving);
                }
                serving.self_test_window.phase = WindowPhase::Restored;
                serving.sync_shadow_metrics_from_state();
                serving.publish_metrics_snapshot();
                state.done_acks.fetch_add(1, Ordering::SeqCst);
            }
        }
        Phase::Failed => {
            let detail = state.detail();
            let step = detail.failed_step.unwrap_or("driver");
            let reason = detail
                .failed_reason
                .clone()
                .unwrap_or_else(|| "the self-test failed".to_string());
            return Err(crate::serve::config_refusal_message(format!(
                "self test failed at step {step}: {reason}"
            )));
        }
        Phase::Off | Phase::Skipped | Phase::Pending | Phase::Ok => {}
    }
    Ok(())
}

/// The address the driver dials for a listener bound at `bound`: the
/// listener's own, with an unspecified bind (`0.0.0.0`, `::`) mapped to its
/// family's loopback. A listener bound to one interface accepts only on that
/// interface, so a fixed loopback dial would be refused.
pub(crate) fn dial_address(bound: SocketAddr) -> SocketAddr {
    let ip = match bound.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(ip) if ip.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        ip => ip,
    };
    SocketAddr::new(ip, bound.port())
}

/// Start the driver thread against the listener bound at `bound` once the
/// state machine is armed.
pub(crate) fn start_driver(state: &std::sync::Arc<SelfTest>, bound: SocketAddr, degree: usize) {
    if state.phase() != Phase::Pending {
        return;
    }
    let address = dial_address(bound);
    let (thread_state, state) = (std::sync::Arc::clone(state), state);
    let spawned = std::thread::Builder::new()
        .name("ember-self-test".to_string())
        .spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                drive(std::sync::Arc::clone(&thread_state), address, degree)
            }));
            match outcome {
                Ok(Ok(reports)) => finish_ok(&thread_state, reports),
                Ok(Err((step, reason))) => fail(&thread_state, step, &reason),
                Err(_) => fail(&thread_state, "driver", "the self-test driver panicked"),
            }
        });
    if let Err(error) = spawned {
        fail(
            state,
            "driver",
            &format!("could not start the driver thread: {error}"),
        );
    }
}

fn fail(state: &SelfTest, step: &'static str, reason: &str) {
    {
        let mut detail = state.detail();
        if detail.failed_step.is_none() {
            detail.failed_step = Some(step);
            detail.failed_reason = Some(reason.to_string());
            detail.finished_ms = detail.started.map(|started| duration_ms(started.elapsed()));
        }
    }
    state.phase.store(Phase::Failed as u8, Ordering::Release);
    {
        let _guard = state.detail();
        state.settled.notify_all();
    }
    serve_err!("[  FAIL  ] Self test.  step={step} reason={reason}");
    // Wake every idle dispatch loop so it can return the typed refusal. The
    // ranks answer this request only if they have not seen the failure yet;
    // either way the world front sees the rank abort and ends.
    if let Some(&address) = state.address.get() {
        let _ = request(
            &state.nonce,
            address,
            "GET",
            "/api/tags",
            &[],
            Duration::from_millis(500),
        );
    }
}

fn finish_ok(state: &SelfTest, reports: Vec<StepReport>) {
    let (ms, steps) = {
        let mut detail = state.detail();
        detail.steps = reports;
        let ms = detail
            .started
            .map_or(0, |started| duration_ms(started.elapsed()));
        detail.finished_ms = Some(ms);
        (ms, detail.steps.clone())
    };
    let line = success_line(ms, &steps);
    serve_out!("{line}");
    state.phase.store(Phase::Ok as u8, Ordering::Release);
    let _guard = state.detail();
    state.settled.notify_all();
}

fn success_line(ms: u64, steps: &[StepReport]) -> String {
    let mut line = format!("[    OK    ] Self test.  ok in {ms} ms");
    for report in steps {
        match report.skipped {
            Some(reason) => {
                line.push_str(&format!(" · {} skipped:{reason}", report.step));
            }
            None => {
                line.push_str(&format!(" · {} {} ms", report.step, report.ms));
            }
        }
    }
    line
}

fn drive(
    state: std::sync::Arc<SelfTest>,
    address: SocketAddr,
    degree: usize,
) -> Result<Vec<StepReport>, (&'static str, String)> {
    let _ = state.address.set(address);
    state.phase.store(Phase::Running as u8, Ordering::Release);
    #[cfg(test)]
    state.test_hold_point();
    // The ready barrier: a non-generation request passes the gate and every
    // rank's dispatch thread snapshots its window at the loop top before it
    // answers. When this returns, every rank the request reached is in-window,
    // so no step can be admitted ahead of its snapshot. A rank reaches its loop
    // top only after its catalogue seed, so this wait is the boot warm-up, not
    // the test: it has its own bound and is not counted in the test's ms.
    let tags = request(&state.nonce, address, "GET", "/api/tags", &[], READY_BOUND)
        .map_err(|error| ("ready", format!("GET /api/tags: {error}")))?;
    if tags.status != 200 {
        return Err((
            "ready",
            format!(
                "/api/tags answered {}: {}",
                tags.status,
                snippet(&tags.body)
            ),
        ));
    }
    {
        let mut detail = state.detail();
        if detail.started.is_none() {
            detail.started = Some(Instant::now());
        }
    }
    let (vision, tools) = state.capabilities();
    let mut reports = Vec::with_capacity(5);
    // A provoked step fails where it would run, after every earlier step
    // passed; an optional step fails even on a package that would skip it.
    let provoke = state.provoked();
    let check = |step: &'static str| match provoke {
        Some(named) if named == step => Err(provoked_failure(step)),
        _ => Ok(()),
    };

    check("short")?;
    let started = Instant::now();
    step_short(&state, address).map_err(|reason| ("short", reason))?;
    reports.push(StepReport::ran("short", duration_ms(started.elapsed())));

    check("long")?;
    let (long_ms, join_ms) = step_long_and_join(&state, address, provoke == Some("join"))?;
    reports.push(StepReport::ran("long", long_ms));
    reports.push(StepReport::ran("join", join_ms));

    check("tool")?;
    if tools {
        let started = Instant::now();
        step_tool(&state, address).map_err(|reason| ("tool", reason))?;
        reports.push(StepReport::ran("tool", duration_ms(started.elapsed())));
    } else {
        reports.push(StepReport::skipped("tool", "no_tools"));
    }

    check("image")?;
    if vision {
        let started = Instant::now();
        step_image(&state, address).map_err(|reason| ("image", reason))?;
        reports.push(StepReport::ran("image", duration_ms(started.elapsed())));
    } else {
        reports.push(StepReport::skipped("image", "no_vision"));
    }

    // Close the window: every rank restores at its next loop top and
    // acknowledges. The wake request is what releases a rank idling in
    // `recv_timeout`; its answer is not required, the ack is.
    state.phase.store(Phase::Finished as u8, Ordering::Release);
    let _ = request(
        &state.nonce,
        address,
        "GET",
        "/api/tags",
        &[],
        Duration::from_secs(30),
    );
    wait_acks(&state, degree)?;
    // Every rank has restored its own counters. The admission gauges are
    // process-wide, so one restore here (before `Ok` opens the gate) makes the
    // pre-window values exact even if a dispatch seam missed the per-call
    // suppression.
    state.restore_admission_gauges();
    Ok(reports)
}

fn wait_acks(state: &SelfTest, degree: usize) -> Result<(), (&'static str, String)> {
    let deadline = Instant::now() + ACK_BOUND;
    loop {
        let done = state.done_acks.load(Ordering::SeqCst);
        if done >= degree {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err((
                "finish",
                format!("{done} of {degree} rank(s) did not acknowledge the restored window"),
            ));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

// ---------------------------------------------------------------------------
// The steps.

const FILLER: &str = "The quick brown fox jumps over the lazy dog. ";

fn filler(tokens: usize) -> String {
    // One word per token is the conservative shape across tokenizers; the
    // replay tokenizer is one id per character, so this crosses several
    // hundred ids on the CPU simulator too.
    let words = tokens.max(1);
    let mut text = String::with_capacity(words * 5);
    while text.split_whitespace().count() < words {
        text.push_str(FILLER);
    }
    text
}

/// One chat body. Every step asks for thinking off, as the fleet's structured
/// calls do: the steps prove the serving path, not a reasoning trace. A model
/// that reasons anyway still passes, because no step reads what it said.
fn chat_body(prompt: &str, max_tokens: u64, stream: bool) -> Vec<u8> {
    serde_json::json!({
        "model": "self-test",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": stream,
        "thinking": false,
    })
    .to_string()
    .into_bytes()
}

fn step_short(state: &SelfTest, address: SocketAddr) -> Result<(), String> {
    let body = chat_body("Reply with one word.", 12, false);
    let response = request(
        &state.nonce,
        address,
        "POST",
        "/v1/chat/completions",
        &body,
        STEP_BOUND,
    )?;
    expect_completion(&response, "short", PLAIN_FINISHES)
}

fn step_tool(state: &SelfTest, address: SocketAddr) -> Result<(), String> {
    let body = serde_json::json!({
        "model": "self-test",
        "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "weather",
                "description": "Return the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
        "tool_choice": "auto",
        "max_tokens": 32,
        "stream": false,
        "thinking": false,
    })
    .to_string()
    .into_bytes();
    let response = request(
        &state.nonce,
        address,
        "POST",
        "/v1/chat/completions",
        &body,
        STEP_BOUND,
    )?;
    expect_completion(&response, "tool", TOOL_FINISHES)
}

fn step_image(state: &SelfTest, address: SocketAddr) -> Result<(), String> {
    let image = png_data_url();
    let body = serde_json::json!({
        "model": "self-test",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this image in one word."},
                {"type": "image_url", "image_url": {"url": image}},
            ],
        }],
        "max_tokens": 8,
        "stream": false,
        "thinking": false,
    })
    .to_string()
    .into_bytes();
    let response = request(
        &state.nonce,
        address,
        "POST",
        "/v1/chat/completions",
        &body,
        STEP_BOUND,
    )?;
    expect_completion(&response, "image", PLAIN_FINISHES)
}

/// A 256x256 solid PNG. 256x256 is the reference Qwen processor's smallest
/// declared window, so even a package that refuses to upscale accepts it.
fn png_data_url() -> String {
    use base64::Engine as _;
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, 256, 256);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .expect("a PNG writer with in-memory output");
        let pixels = vec![128u8; 256 * 256 * 3];
        writer
            .write_image_data(&pixels)
            .expect("a solid RGB image fits the encoder");
    }
    format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

/// A plain completion passes on a 200 JSON body whose first choice finished
/// with one of `finishes`. The message itself, empty or reasoning only, is
/// the model's choice and is not read.
fn expect_completion(response: &Response, step: &str, finishes: &[&str]) -> Result<(), String> {
    if response.status != 200 {
        return Err(format!(
            "{step} answered {}: {}",
            response.status,
            snippet(&response.body)
        ));
    }
    let value: serde_json::Value = serde_json::from_slice(&response.body)
        .map_err(|error| format!("{step} body is not JSON: {error}"))?;
    let choices = value
        .get("choices")
        .and_then(|choices| choices.as_array())
        .ok_or_else(|| format!("{step} body has no choices array"))?;
    let Some(choice) = choices.first() else {
        return Err(format!("{step} body carried no choices"));
    };
    let finish = choice
        .get("finish_reason")
        .and_then(serde_json::Value::as_str);
    check_finish(finish, finishes).map_err(|reason| format!("{step} {reason}"))
}

fn check_finish(finish: Option<&str>, finishes: &[&str]) -> Result<(), String> {
    match finish {
        Some(reason) if finishes.contains(&reason) => Ok(()),
        Some(reason) => Err(format!(
            "finished with {reason:?}, expected one of {}",
            finishes.join(", ")
        )),
        None => Err("carried no finish_reason".to_string()),
    }
}

/// `long` streams a few-hundred-token prompt while `join` is sent after the
/// stream's first delta, so the second request joins beside a running lane.
/// Both are read to completion; the returned times are the two steps' wall
/// clocks.
///
/// What the model says is its own choice: a delta of any kind counts
/// (content, reasoning, a tool call, or the bare role an empty answer
/// carries). The stream fails only on what it is there to prove: no delta at
/// all, an error or malformed frame, no `[DONE]`, a finish other than `stop`
/// or `length`, or a stall past [`STEP_BOUND`]. `provoke_join` (fault
/// injection) withholds the join and fails it once the stream ended.
fn step_long_and_join(
    state: &SelfTest,
    address: SocketAddr,
    provoke_join: bool,
) -> Result<(u64, u64), (&'static str, String)> {
    let long_body = chat_body(&filler(320), 128, true);
    let mut long = Connection::open(&state.nonce, address, STEP_BOUND)
        .map_err(|error| ("long", format!("connect: {error}")))?;
    let long_started = Instant::now();
    long.send("POST", "/v1/chat/completions", &long_body)
        .map_err(|error| ("long", error))?;
    let status = long
        .read_head(STEP_BOUND)
        .map_err(|error| ("long", error))?;
    if status != 200 {
        return Err(("long", format!("stream answered {status}")));
    }
    let mut buffer = std::mem::take(&mut long.pending);
    let mut saw_delta = false;
    let mut saw_done = false;
    let mut finish: Option<String> = None;
    let mut join: Option<(Connection, Instant)> = None;
    loop {
        while let Some(frame) = take_frame(&mut buffer) {
            // A frame without `data:` is a keep-alive comment.
            let Some(data) = frame else {
                continue;
            };
            if data == b"[DONE]" {
                saw_done = true;
                continue;
            }
            let value = serde_json::from_slice::<serde_json::Value>(&data).map_err(|error| {
                (
                    "long",
                    format!("stream frame is not JSON ({error}): {}", snippet(&data)),
                )
            })?;
            if let Some(error) = value.get("error") {
                return Err((
                    "long",
                    format!(
                        "stream carried an error: {}",
                        snippet(error.to_string().as_bytes())
                    ),
                ));
            }
            let choice = value.get("choices").and_then(|choices| choices.get(0));
            if let Some(reason) = choice
                .and_then(|choice| choice.get("finish_reason"))
                .and_then(serde_json::Value::as_str)
            {
                finish = Some(reason.to_string());
            }
            let delta = choice.and_then(|choice| choice.get("delta"));
            #[cfg(test)]
            state.test_note_delta(delta);
            let delta = delta
                .and_then(serde_json::Value::as_object)
                .is_some_and(|delta| !delta.is_empty());
            if saw_delta || !delta {
                continue;
            }
            saw_delta = true;
            if !provoke_join {
                let body = chat_body(&filler(300), 16, false);
                let mut connection = Connection::open(&state.nonce, address, STEP_BOUND)
                    .map_err(|error| ("join", format!("connect: {error}")))?;
                connection
                    .send("POST", "/v1/chat/completions", &body)
                    .map_err(|error| ("join", error))?;
                join = Some((connection, Instant::now()));
            }
        }
        if saw_done {
            break;
        }
        if long_started.elapsed() > STEP_BOUND {
            return Err(("long", format!("stream exceeded {STEP_BOUND:?}")));
        }
        let mut chunk = [0u8; 8192];
        let read = long
            .stream
            .read(&mut chunk)
            .map_err(|error| ("long", format!("read: {error}")))?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let long_ms = duration_ms(long_started.elapsed());
    if !saw_done {
        return Err(("long", "stream ended without [DONE]".to_string()));
    }
    if !saw_delta {
        return Err(("long", "stream carried no delta".to_string()));
    }
    check_finish(finish.as_deref(), PLAIN_FINISHES)
        .map_err(|reason| ("long", format!("stream {reason}")))?;
    // The stream carried a delta, so the join was sent unless it was provoked.
    let Some((mut join, join_started)) = join else {
        return Err(provoked_failure("join"));
    };
    let response = join
        .read_response(STEP_BOUND)
        .map_err(|error| ("join", error))?;
    let join_ms = duration_ms(join_started.elapsed());
    expect_completion(&response, "join", PLAIN_FINISHES).map_err(|reason| ("join", reason))?;
    Ok((long_ms, join_ms))
}

// ---------------------------------------------------------------------------
// A small HTTP client to the process's own listener. It never shares a socket
// between steps.

struct Response {
    status: u16,
    body: Vec<u8>,
}

struct Connection {
    stream: TcpStream,
    /// The dialed listener, sent as `Host`.
    address: SocketAddr,
    nonce: String,
    /// Bytes read past the response header that already belong to the body.
    pending: Vec<u8>,
}

impl Connection {
    fn open(nonce: &str, address: SocketAddr, bound: Duration) -> Result<Self, String> {
        let stream = TcpStream::connect_timeout(&address, bound)
            .map_err(|error| format!("connecting to {address}: {error}"))?;
        stream
            .set_read_timeout(Some(bound))
            .map_err(|error| format!("read timeout: {error}"))?;
        stream
            .set_write_timeout(Some(bound))
            .map_err(|error| format!("write timeout: {error}"))?;
        Ok(Self {
            stream,
            address,
            nonce: nonce.to_string(),
            pending: Vec::new(),
        })
    }

    fn send(&mut self, method: &str, path: &str, body: &[u8]) -> Result<(), String> {
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\n\
             Content-Type: application/json\r\n{HEADER}: {}\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n",
            self.address,
            self.nonce,
            body.len()
        );
        self.stream
            .write_all(head.as_bytes())
            .and_then(|()| self.stream.write_all(body))
            .and_then(|()| self.stream.flush())
            .map_err(|error| format!("write: {error}"))
    }

    /// Read the status line and headers, leaving the stream positioned at the
    /// body.
    fn read_head(&mut self, bound: Duration) -> Result<u16, String> {
        let deadline = Instant::now() + bound;
        let mut head = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            if Instant::now() >= deadline {
                return Err("response header exceeded its wall bound".to_string());
            }
            let read = self
                .stream
                .read(&mut chunk)
                .map_err(|error| format!("read: {error}"))?;
            if read == 0 {
                return Err("connection closed before the response header".to_string());
            }
            head.extend_from_slice(&chunk[..read]);
            if let Some(end) = find_header_end(&head) {
                let text = String::from_utf8_lossy(&head[..end]);
                let status = text
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .and_then(|code| code.parse::<u16>().ok())
                    .ok_or_else(|| "response has no status line".to_string())?;
                // Any bytes already read past the header are part of a
                // streaming body; keep them for the caller.
                self.pending = head[end + 4..].to_vec();
                return Ok(status);
            }
        }
    }

    fn read_response(&mut self, bound: Duration) -> Result<Response, String> {
        let status = self.read_head(bound)?;
        let mut body = std::mem::take(&mut self.pending);
        let mut chunk = [0u8; 8192];
        let deadline = Instant::now() + bound;
        loop {
            if Instant::now() >= deadline {
                return Err("response body exceeded its wall bound".to_string());
            }
            match self.stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => body.extend_from_slice(&chunk[..read]),
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    return Err(format!("read: {error}"));
                }
                Err(error) => return Err(format!("read: {error}")),
            }
        }
        Ok(Response { status, body })
    }
}

fn request(
    nonce: &str,
    address: SocketAddr,
    method: &str,
    path: &str,
    body: &[u8],
    bound: Duration,
) -> Result<Response, String> {
    let mut connection = Connection::open(nonce, address, bound)?;
    connection.send(method, path, body)?;
    connection.read_response(bound)
}

fn find_header_end(bytes: &[u8]) -> Option<usize> {
    bytes.windows(4).position(|window| window == b"\r\n\r\n")
}

/// The next complete SSE frame, or `None` when the buffer holds none yet. The
/// inner value is the frame's `data:` payload; a comment-only frame (a
/// keep-alive) has none.
fn take_frame(buffer: &mut Vec<u8>) -> Option<Option<Vec<u8>>> {
    let end = buffer.windows(2).position(|window| window == b"\n\n")?;
    let frame = buffer.drain(..end + 2).collect::<Vec<_>>();
    let mut data = None;
    for line in frame.split(|byte| *byte == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if let Some(value) = line.strip_prefix(b"data: ") {
            data = Some(value.to_vec());
        }
    }
    Some(data)
}

fn snippet(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let text = text.trim();
    text.chars().take(200).collect()
}

/// A per-boot nonce from two OS-seeded `RandomState` hashers. No `rand`
/// dependency is linked, and the nonce only has to be unguessable to a client
/// that can reach the listener, not a long-term secret.
fn boot_nonce() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut first = std::collections::hash_map::RandomState::new().build_hasher();
    first.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos()),
    );
    first.write_u32(std::process::id());
    let mut second = std::collections::hash_map::RandomState::new().build_hasher();
    second.write_u64(first.finish());
    format!("{:016x}{:016x}", first.finish(), second.finish())
}

#[cfg(test)]
#[allow(dead_code)] // armed by the sim4 boot-self-test cells
impl SelfTest {
    /// Open the measured window without starting a network driver.
    pub(crate) fn test_running() -> std::sync::Arc<Self> {
        Self::with_phase(Phase::Running)
    }

    pub(crate) fn test_reset(&self) {
        self.controls.hold_running.store(false, Ordering::SeqCst);
        *self
            .controls
            .released
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = false;
        self.set_provoke(None);
    }

    /// Move the start away from the frozen finish cost, without relying on
    /// the scheduler to separate two `/health` reads.
    pub(crate) fn test_backdate_finished_start(&self) {
        let mut detail = self.detail();
        assert!(detail.finished_ms.is_some(), "the boot has not finished");
        *detail.started.as_mut().expect("boot start") -= Duration::from_secs(1);
    }

    /// Park the driver after it enters `Running` until the test releases it.
    pub(crate) fn test_hold_running(&self) {
        self.controls.hold_running.store(true, Ordering::SeqCst);
    }

    pub(crate) fn test_release_running(&self) {
        *self
            .controls
            .released
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        self.controls.release_cv.notify_all();
    }

    /// Arm the failure [`PROVOKE_ENV`] arms in a `fault-injection` build, by
    /// the same step name.
    pub(crate) fn test_provoke(&self, step: &str) {
        self.set_provoke(Some(parse_provoke(step).expect("a self-test step name")));
    }

    /// Fail `step` as the driver does, without a driver or a front to wake.
    pub(crate) fn test_fail(&self, step: &'static str, reason: &str) {
        fail(self, step, reason);
    }

    /// Append one `long` stream delta's text to the cell's record.
    fn test_note_delta(&self, delta: Option<&serde_json::Value>) {
        let Some(delta) = delta else {
            return;
        };
        let text = |key: &str| {
            delta
                .get(key)
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        let mut long = self
            .controls
            .long_text
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        long.0.push_str(&text("content"));
        long.1.push_str(&text("reasoning_content"));
    }

    /// The `long` stream's `(content, reasoning_content)` text the driver read.
    pub(crate) fn test_long_text(&self) -> (String, String) {
        self.controls
            .long_text
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn test_hold_point(&self) {
        if !self.controls.hold_running.swap(false, Ordering::SeqCst) {
            return;
        }
        let mut released = self
            .controls
            .released
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*released {
            released = self
                .controls
                .release_cv
                .wait(released)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

#[cfg(test)]
mod testing {
    //! Per-boot test controls. They live on the boot's own [`SelfTest`], so two
    //! simulator worlds in one test process never park or fail each other.

    use super::*;

    #[derive(Debug)]
    pub(super) struct Controls {
        pub(super) hold_running: std::sync::atomic::AtomicBool,
        pub(super) released: Mutex<bool>,
        pub(super) release_cv: Condvar,
        pub(super) long_text: Mutex<(String, String)>,
    }

    impl Controls {
        pub(super) fn new() -> Self {
            Self {
                hold_running: std::sync::atomic::AtomicBool::new(false),
                released: Mutex::new(false),
                release_cv: Condvar::new(),
                long_text: Mutex::new((String::new(), String::new())),
            }
        }
    }
}

#[cfg(test)]
mod address_tests {
    use super::*;

    /// An unspecified bind accepts on loopback, so the driver dials its
    /// family's loopback; a bind to one address is dialed as bound.
    #[test]
    fn the_driver_dials_the_bound_address_and_loopback_for_an_unspecified_bind() {
        let at = |ip: IpAddr| SocketAddr::new(ip, 8080);
        let cases = [
            (Ipv4Addr::UNSPECIFIED.into(), Ipv4Addr::LOCALHOST.into()),
            (Ipv6Addr::UNSPECIFIED.into(), Ipv6Addr::LOCALHOST.into()),
            (
                Ipv4Addr::new(10, 213, 14, 3).into(),
                Ipv4Addr::new(10, 213, 14, 3).into(),
            ),
            (Ipv4Addr::LOCALHOST.into(), Ipv4Addr::LOCALHOST.into()),
        ];
        for (bound, dialed) in cases {
            assert_eq!(dial_address(at(bound)), at(dialed), "bound at {bound}");
        }
    }

    /// A listener bound to one address accepts only at that address, so the
    /// driver must dial the address it was bound to rather than a fixed
    /// loopback. Linux routes all of 127.0.0.0/8 to loopback, so 127.0.0.2
    /// stands in for a non-loopback `--bind` without depending on the host's
    /// interfaces.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_driver_reaches_a_listener_bound_to_one_address() {
        let listener = crate::serve::bind_serving_listener("127.0.0.2", 0).expect("bind 127.0.0.2");
        let bound = listener.local_addr().expect("bound address");
        assert_eq!(
            bound.ip(),
            IpAddr::V4(Ipv4Addr::new(127, 0, 0, 2)),
            "the listener keeps the requested address"
        );
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut head = Vec::new();
            let mut chunk = [0u8; 1024];
            while find_header_end(&head).is_none() {
                let read = stream.read(&mut chunk).expect("read request");
                assert!(read > 0, "the client closed before its request ended");
                head.extend_from_slice(&chunk[..read]);
            }
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                .expect("write response");
            String::from_utf8(head).expect("utf-8 request head")
        });
        let response = request(
            "nonce",
            dial_address(bound),
            "GET",
            "/api/tags",
            &[],
            Duration::from_secs(5),
        )
        .expect("the driver reaches its own listener");
        assert_eq!(response.status, 200);
        assert_eq!(response.body, b"ok");
        let head = server.join().expect("server thread");
        assert!(
            head.contains(&format!("Host: {bound}\r\n")),
            "the request names the dialed listener: {head}"
        );
    }
}
