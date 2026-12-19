//! The boot self-test's simulator cells: it becomes ok and stays invisible,
//! it refuses clients until ok, it passes a reasoning-only and an empty reply,
//! a failed step ends the process with the typed configuration refusal
//! (exit 2), and a token-file boot with an omitted `--self-test` skips the
//! window while still serving authenticated clients.

use super::sim::{
    assert_replay, isolated_health_cell, run_replay, synthetic_trace, ScriptedReply, SimConfig,
};
use crate::serve::self_test::{BootMode, Handle, SelfTest};
use sha2::Digest as _;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Default, Clone)]
struct Capture {
    health_status: Option<u16>,
    health_body: Option<serde_json::Value>,
    metrics: Option<serde_json::Value>,
    digest: Option<serde_json::Value>,
    /// The ok body's `self_test.ms` after backdating the finished boot's start.
    health_ms_later: Option<u64>,
    gate_status: Option<u16>,
    gate_body: Option<serde_json::Value>,
    gate_retry_after: Option<String>,
}

static MODE: AtomicU8 = AtomicU8::new(0);
static CAPTURE: LazyLock<Mutex<Option<Capture>>> = LazyLock::new(|| Mutex::new(None));
static STATE: LazyLock<Mutex<Option<Arc<SelfTest>>>> = LazyLock::new(|| Mutex::new(None));

fn reset(mode: u8, state: Option<Arc<SelfTest>>) {
    MODE.store(mode, Ordering::SeqCst);
    *CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Capture::default());
    *STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = state;
}

fn capture() -> Capture {
    CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .unwrap_or_default()
}

fn edit<F: FnOnce(&mut Capture)>(f: F) {
    let mut slot = CAPTURE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    f(slot.as_mut().expect("capture initialised"));
}

fn state() -> Arc<SelfTest> {
    STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .expect("the cell installed its boot state")
}

fn http(
    port: u16,
    method: &str,
    path: &str,
    body: &[u8],
    headers: &str,
) -> anyhow::Result<(u16, String, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(20)))?;
    stream.set_write_timeout(Some(Duration::from_secs(20)))?;
    let head = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{headers}\
         Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw)?;
    let text = String::from_utf8_lossy(&raw).to_string();
    let (head, body) = text
        .split_once("\r\n\r\n")
        .map(|(head, body)| (head.to_string(), body.to_string()))
        .unwrap_or((text.clone(), String::new()));
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    Ok((status, head, body))
}

fn json(body: &str) -> serde_json::Value {
    serde_json::from_str(body).unwrap_or(serde_json::Value::Null)
}

const OPERATOR: &str = "sim4-fixture";

fn token_file_keys() -> Arc<crate::serve::api_keys::ApiKeys> {
    let path = std::env::temp_dir().join(format!(
        "ember-sim4-skipped-token-hashes-{}",
        std::process::id()
    ));
    std::fs::write(
        &path,
        format!(
            "operator {}\n",
            hex::encode(sha2::Sha256::digest(OPERATOR.as_bytes()))
        ),
    )
    .expect("write the token-hashes fixture");
    let keys = crate::serve::api_keys::ApiKeys::from_token_hashes_file(&path)
        .expect("the production token-hashes reader parses the fixture");
    let _ = std::fs::remove_file(&path);
    Arc::new(keys)
}

fn health(port: u16) -> anyhow::Result<(u16, serde_json::Value)> {
    let (status, _head, body) = http(port, "GET", "/health", &[], "")?;
    Ok((status, json(&body)))
}

fn poll_health_until(
    port: u16,
    mut done: impl FnMut(u16, &serde_json::Value) -> bool,
) -> anyhow::Result<(u16, serde_json::Value)> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, body) = health(port)?;
        if done(status, &body) {
            return Ok((status, body));
        }
        if Instant::now() >= deadline {
            anyhow::bail!("health did not reach the expected state: {status} {body}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// `/metrics` series backed by process-wide statics (`serve/admission.rs`,
/// `serve/front.rs`). A server process has one boot, so in production they
/// are that boot's; in this test process every other test's fronts and
/// admission waves move them between the control boot and the self-test boot,
/// so a cross-boot comparison would measure the neighbours, not the window.
const PROCESS_WIDE: [&str; 10] = [
    "ember_queue_rejections_total",
    "ember_connections_active",
    "ember_connection_rejections_total",
    "ember_connection_rejections_dropped_total",
    "ember_http_timeouts_total",
    "ember_admission_queue_depth",
    "ember_admission_waves_total",
    "ember_admission_wave_lanes_total",
    "ember_admission_waited_microseconds_total",
    "ember_admission_waited_microseconds_max",
];

/// One boot's `/metrics`, without the [`PROCESS_WIDE`] series.
fn metrics(port: u16) -> anyhow::Result<serde_json::Value> {
    let (status, _head, body) = http(port, "GET", "/metrics?format=json", &[], "")?;
    if status != 200 {
        anyhow::bail!("/metrics answered {status}: {body}");
    }
    let mut value = json(&body);
    let object = value
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("/metrics?format=json is not an object: {body}"))?;
    for key in PROCESS_WIDE {
        anyhow::ensure!(
            object.remove(key).is_some(),
            "/metrics no longer reports {key}"
        );
    }
    Ok(value)
}

fn digest(port: u16) -> anyhow::Result<serde_json::Value> {
    let (status, _head, body) = http(port, "GET", "/v1/ember/digest", &[], "")?;
    if status != 200 {
        anyhow::bail!("/v1/ember/digest answered {status}: {body}");
    }
    Ok(json(&body))
}

/// Capture one boot's post-front `/metrics` and digest (the visibility
/// control).
fn probe_metrics_off(port: u16) -> anyhow::Result<()> {
    let (status, body) = health(port)?;
    edit(|capture| {
        capture.health_status = Some(status);
        capture.health_body = Some(body);
        capture.metrics = Some(metrics(port).expect("off metrics"));
        capture.digest = Some(digest(port).expect("off digest"));
    });
    Ok(())
}

/// Wait for the self-test to report ok, then capture `/health`, `/metrics`
/// and the digest.
fn probe_after_ok(port: u16) -> anyhow::Result<()> {
    let (status, body) = poll_health_until(port, |status, body| {
        status == 200 && body["self_test"]["state"] == "ok"
    })?;
    edit(|capture| {
        capture.health_status = Some(status);
        capture.health_body = Some(body);
        capture.metrics = Some(metrics(port).expect("on metrics"));
        capture.digest = Some(digest(port).expect("on digest"));
    });
    state().test_backdate_finished_start();
    let (_, later) = health(port)?;
    edit(|capture| capture.health_ms_later = later["self_test"]["ms"].as_u64());
    Ok(())
}

/// While the driver is held in `Running`, show the starting health and the
/// typed gate refusal, then release it and wait for ok.
fn probe_gate(port: u16) -> anyhow::Result<()> {
    let (status, body) = poll_health_until(port, |status, body| {
        status == 503 && body["self_test"]["state"] == "running"
    })?;
    edit(|capture| {
        capture.health_status = Some(status);
        capture.health_body = Some(body);
    });
    let request = serde_json::json!({
        "model": "sim4",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 4,
    })
    .to_string();
    let (status, head, body) = http(
        port,
        "POST",
        "/v1/chat/completions",
        request.as_bytes(),
        "Content-Type: application/json\r\n",
    )?;
    edit(|capture| {
        capture.gate_status = Some(status);
        capture.gate_body = Some(json(&body));
        capture.gate_retry_after = head.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.trim()
                .eq_ignore_ascii_case("retry-after")
                .then(|| value.trim().to_string())
        });
    });
    state().test_release_running();
    poll_health_until(port, |status, body| {
        status == 200 && body["self_test"]["state"] == "ok"
    })?;
    Ok(())
}

/// Wait until the driver reports a failed step, so the cell can assert the
/// /health view before the rank threads return.
fn probe_failure(port: u16) -> anyhow::Result<()> {
    let (status, body) =
        poll_health_until(port, |_status, body| body["self_test"]["state"] == "failed")?;
    edit(|capture| {
        capture.health_status = Some(status);
        capture.health_body = Some(body);
    });
    Ok(())
}

fn probe_ready_tokens(port: u16) -> anyhow::Result<()> {
    let (status, body) = health(port)?;
    anyhow::ensure!(
        status == 200 && body["self_test"]["state"] == "skipped",
        "{status}: {body}"
    );
    let (unauthenticated, _, _) = http(port, "GET", "/v1/models", &[], "")?;
    let (authenticated, _, _) = http(
        port,
        "GET",
        "/v1/models",
        &[],
        &format!("Authorization: Bearer {OPERATOR}\r\n"),
    )?;
    anyhow::ensure!(
        (unauthenticated, authenticated) == (401, 200),
        "models returned {unauthenticated} without a token, {authenticated} with one"
    );
    Ok(())
}

fn small(sessions: usize, self_test: bool) -> SimConfig {
    let probe = match MODE.load(Ordering::SeqCst) {
        1 => probe_metrics_off,
        2 => probe_after_ok,
        3 => probe_gate,
        4 => probe_failure,
        5 => probe_ready_tokens,
        _ => unreachable!("the cell selects its probe before the boot"),
    };
    SimConfig {
        sessions,
        window_secs: 12,
        turns: 2,
        output_tokens: 6,
        output_cap: 6,
        speed: 60,
        first_prompt: 512,
        final_prompt: 1_024,
        continuous: true,
        hang_ups: 0,
        refusals: 0,
        untagged_rows: 0,
        skew_ms: 0,
        read_timeout_secs: 30,
        // The same prompt on both turns exercises the normal session-cache
        // hit path after the window closes.
        repeat_prompt: true,
        self_test,
        probe_front: Some(probe),
        ..SimConfig::ci()
    }
}

#[test]
fn sim4_boot_self_test_is_ok_and_invisible() {
    if !isolated_health_cell() {
        return;
    }
    // Both boots stop before any session, so the /metrics comparison samples
    // the same lifecycle point. The control never runs the window.
    reset(1, None);
    let control = small(0, false);
    let control = run_replay(&control, &[]).expect("the control boot");
    assert!(control.rank_failures.iter().all(Option::is_none));
    let control_metrics = capture().metrics.expect("control metrics");
    let control_digest = capture().digest;
    assert!(control_digest.is_some(), "control digest");

    let boot_state = SelfTest::new();
    reset(2, Some(Arc::clone(&boot_state)));
    let mut config = small(0, true);
    config.self_test_state = Some(boot_state);
    let outcome = run_replay(&config, &[]).expect("the self-test boot");
    assert!(
        outcome.rank_failures.iter().all(Option::is_none),
        "a rank failed: {:?}",
        outcome.rank_failures
    );

    let captured = capture();
    let health = captured.health_body.expect("ok health");
    assert_eq!(captured.health_status, Some(200), "{health}");
    assert_eq!(health["self_test"]["state"], "ok", "{health}");
    let ms = health["self_test"]["ms"]
        .as_u64()
        .expect("self-test ms present");
    eprintln!("[ sim4 self-test ] ok in {ms} ms: {health}");
    assert_eq!(
        captured.health_ms_later,
        Some(ms),
        "/health must report the test's cost, not the time since it started"
    );
    eprintln!(
        "[ sim4 self-test ] wall control {:?} on {:?}",
        control.wall, outcome.wall
    );
    let steps = health["self_test"]["steps"]
        .as_array()
        .expect("steps array");
    let step = |name: &str| {
        steps
            .iter()
            .find(|step| step["step"] == name)
            .unwrap_or_else(|| panic!("step {name} missing: {health}"))
    };
    for name in ["short", "long", "join"] {
        assert!(
            step(name)["ms"].as_u64().is_some(),
            "step {name} did not run: {health}"
        );
    }
    assert_eq!(step("tool")["skipped"], "no_tools", "{health}");
    assert_eq!(step("image")["skipped"], "no_vision", "{health}");

    let on_metrics = captured.metrics.expect("on metrics");
    if on_metrics != control_metrics {
        let mut differences = Vec::new();
        if let (Some(on), Some(control)) = (on_metrics.as_object(), control_metrics.as_object()) {
            let keys: std::collections::BTreeSet<_> =
                on.keys().chain(control.keys()).cloned().collect();
            for key in keys {
                if on.get(&key) != control.get(&key) {
                    differences.push((
                        key.clone(),
                        on.get(&key).cloned(),
                        control.get(&key).cloned(),
                    ));
                }
            }
        }
        panic!("the self-test left a client-visible /metrics difference: {differences:?}");
    }
    assert_eq!(
        captured.digest, control_digest,
        "the self-test left a client-visible /v1/ember/digest difference"
    );

    // The same two-session replay with and without the window: the sessions'
    // answers, prompt sizes and cache outcomes must be identical (sorted,
    // because the client threads race for exchange order).
    reset(1, None);
    let control = small(2, false);
    let control_trace = synthetic_trace(&control);
    let control = run_replay(&control, &control_trace).expect("the control replay");
    assert_replay(&control);
    reset(2, Some(Arc::clone(&SelfTest::new())));
    let mut config = small(2, true);
    config.self_test_state = Some(state());
    let trace = synthetic_trace(&config);
    let outcome = run_replay(&config, &trace).expect("the self-test replay");
    assert_replay(&outcome);
    let results = |outcome: &super::sim::SimOutcome| {
        let mut rows = outcome
            .exchanges
            .iter()
            .map(|e| {
                (
                    e.session,
                    e.turn,
                    e.status,
                    e.answer_len,
                    e.prompt_tokens,
                    e.cached_tokens,
                )
            })
            .collect::<Vec<_>>();
        rows.sort();
        rows
    };
    assert_eq!(
        results(&outcome),
        results(&control),
        "the self-test changed the sessions' answers"
    );
}

#[test]
fn sim4_boot_self_test_refuses_clients_until_ok() {
    if !isolated_health_cell() {
        return;
    }
    let state = SelfTest::new();
    state.test_hold_running();
    reset(3, Some(Arc::clone(&state)));
    let mut config = small(1, true);
    config.self_test_state = Some(state);
    let trace = synthetic_trace(&config);
    let outcome = run_replay(&config, &trace).expect("the gated boot");
    assert_replay(&outcome);
    assert!(
        outcome.rank_failures.iter().all(Option::is_none),
        "a rank failed: {:?}",
        outcome.rank_failures
    );

    let captured = capture();
    assert_eq!(captured.health_status, Some(503));
    let health = captured.health_body.expect("starting health");
    assert_eq!(health["status"], "starting", "{health}");
    assert_eq!(health["self_test"]["state"], "running", "{health}");
    assert_eq!(captured.gate_status, Some(503));
    let gate = captured.gate_body.expect("gate body");
    assert_eq!(gate["error"]["code"], "self_test_running", "{gate}");
    assert_eq!(
        captured.gate_retry_after.as_deref(),
        Some("1"),
        "the gate refusal must carry Retry-After"
    );
}

/// A boot whose scripted model answers as `reply` passes every step it runs.
/// Returns the `long` stream's `(content, reasoning_content)` text.
fn boot_ok_with(reply: ScriptedReply) -> (String, String) {
    let state = SelfTest::new();
    reset(2, Some(Arc::clone(&state)));
    let mut config = small(0, true);
    config.scripted_reply = reply;
    config.self_test_state = Some(Arc::clone(&state));
    let outcome = run_replay(&config, &[]).expect("the self-test boot");
    assert!(
        outcome.rank_failures.iter().all(Option::is_none),
        "a rank failed: {:?}",
        outcome.rank_failures
    );
    let health = capture().health_body.expect("ok health");
    assert_eq!(health["self_test"]["state"], "ok", "{health}");
    let steps = health["self_test"]["steps"]
        .as_array()
        .expect("steps array");
    for name in ["short", "long", "join"] {
        assert!(
            steps
                .iter()
                .any(|step| step["step"] == name && step["ms"].as_u64().is_some()),
            "step {name} did not run: {health}"
        );
    }
    state.test_long_text()
}

/// The official package's model reasons through all 128 tokens of `long`
/// (david/ember#998 c59455). The steps prove serving, not the model's words,
/// so a reply that is reasoning from the first token to the last passes.
#[test]
fn sim4_boot_self_test_passes_a_reasoning_only_reply() {
    if !isolated_health_cell() {
        return;
    }
    let (content, reasoning) = boot_ok_with(ScriptedReply::ReasoningOnly);
    assert!(
        content.is_empty(),
        "the scripted reply carried content: {content:?}"
    );
    assert!(
        !reasoning.is_empty(),
        "the scripted reply carried no reasoning"
    );
}

/// A model that ends its turn at once answers with empty content and finish
/// `stop`; that is its choice, not a serving failure.
#[test]
fn sim4_boot_self_test_passes_an_empty_reply() {
    if !isolated_health_cell() {
        return;
    }
    let (content, reasoning) = boot_ok_with(ScriptedReply::Empty);
    assert!(
        content.is_empty() && reasoning.is_empty(),
        "the scripted reply was not empty: {content:?} / {reasoning:?}"
    );
}

/// The fault-injection seam (`EMBER_DEBUG_SELF_TEST_FAIL`) fails the named
/// step: `/health` names it with the failed envelope (not the running one, and
/// no `Retry-After`), and every rank returns the typed refusal, exit 2.
fn assert_provoked_failure(step: &'static str) {
    let state = SelfTest::new();
    state.test_provoke(step);
    reset(4, Some(Arc::clone(&state)));
    let mut config = small(0, true);
    config.self_test_state = Some(Arc::clone(&state));
    let outcome = run_replay(&config, &[]).expect("the failing boot");

    let captured = capture();
    assert_eq!(captured.health_status, Some(503));
    let health = captured.health_body.expect("failed health");
    assert_eq!(health["self_test"]["state"], "failed", "{health}");
    assert_eq!(health["self_test"]["step"], step, "{health}");
    assert!(
        health["self_test"]["reason"]
            .as_str()
            .is_some_and(|reason| reason.contains(crate::serve::self_test::PROVOKE_ENV)),
        "{health}"
    );
    assert_eq!(health["status"], "failed", "{health}");
    assert_eq!(
        health["error"]["code"],
        crate::serve::self_test::FAILED_CODE,
        "{health}"
    );
    assert!(
        health["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains(&format!("failed at step {step}"))),
        "{health}"
    );
    let answer = crate::serve::self_test::health_answer(Some(&state)).expect("a failed answer");
    assert_eq!(answer.retry_after, None, "a failed boot is not coming back");

    assert!(
        outcome.stuck.is_none(),
        "failed boot hung: {:?}",
        outcome.stuck
    );
    // The first refusal can abort the world before a peer's next dispatch
    // poll. All ranks must exit; those reporting the failure must name its
    // typed cause rather than an incidental transport error.
    let mut failures = outcome.rank_failures.iter().flatten().peekable();
    assert!(
        failures.peek().is_some(),
        "no rank reported the failed boot"
    );
    for failure in failures {
        assert!(
            failure.typed_config_refusal,
            "rank failure is not a ConfigRefusal: {}",
            failure.message
        );
        assert_eq!(failure.exit_code, 2, "{}", failure.message);
        assert!(
            failure.message.contains(&format!("step {step}")),
            "the failure does not name the step: {}",
            failure.message
        );
    }
}

#[test]
fn sim4_boot_self_test_failure_exits_two() {
    if !isolated_health_cell() {
        return;
    }
    assert_provoked_failure("long");
}

/// `join` is provoked after `short` and `long` passed; the withheld join
/// fails once the long stream ended.
#[test]
fn sim4_boot_self_test_provoked_join_fails_at_join() {
    if !isolated_health_cell() {
        return;
    }
    assert_provoked_failure("join");
}

#[test]
fn sim4_boot_self_test_skips_under_a_token_file() {
    if !isolated_health_cell() {
        return;
    }
    let keys = token_file_keys();
    let mode = BootMode::resolve(None, true).unwrap();
    reset(5, None);
    let mut config = small(0, true);
    config.self_test_state = Handle::new(mode).unwrap().into_state();
    config.api_keys = Some(keys);
    let outcome = run_replay(&config, &[]).expect("boot with token hashes");
    assert!(outcome.rank_failures.iter().all(Option::is_none));
    assert!(
        outcome.launches.iter().all(Vec::is_empty),
        "a skipped boot launched a test step"
    );
}
