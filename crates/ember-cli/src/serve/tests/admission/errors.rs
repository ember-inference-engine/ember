//! Queue and plan failures: the public status each admission failure turns into, and the pending-slot accounting.
use super::*;

/// Queue overflow is a 429 with Retry-After and the structured body, written
/// before the owning thread sees the request.
#[test]
fn queue_overflow_is_a_429_with_retry_after() {
    if !super::run_isolated_test() {
        return;
    }
    let (mut server, client) = pair();
    let before = QUEUE_REJECTIONS.load(std::sync::atomic::Ordering::Relaxed);
    reject_queue_full(&mut server.stream, WireProtocol::Chat);
    drop(server);
    assert_eq!(
        QUEUE_REJECTIONS.load(std::sync::atomic::Ordering::Relaxed),
        before + 1
    );
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 429"), "{reply}");
    assert!(reply.contains("Retry-After: 1"), "{reply}");
    assert_eq!(json_body(&reply)["error"]["code"], "queue_full");
}

/// A plan-boundary timeout is a **retryable** refusal, not an internal
/// error. The acceptance replay counted 273 x HTTP 500 `internal_error`
/// from these waves; the world was alive and the wave published no
/// success, so the client can retry. The typed status is 503 with
/// `Retry-After`, and the typed cause survives the context layers the
/// wave path adds (the downcast searches the anyhow chain).
#[test]
fn a_plan_timeout_is_a_retryable_503_with_retry_after() {
    let error =
        anyhow::Error::new(crate::launch_plan::PlanTimeout { key: 30 }).context("wave 30 failed");
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    let payload: serde_json::Value = serde_json::from_str(&body).expect("a JSON body");
    assert_eq!(
        payload["error"]["code"], "plan_boundary_timeout",
        "a timeout must not be reported as internal_error: {payload}"
    );
    assert_ne!(payload["error"]["code"], "internal_error");

    let (mut server, client) = pair();
    assert!(server.fail_for(WireProtocol::Chat, &error, false));
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 503"), "{reply}");
    assert!(reply.contains("Retry-After: 1"), "{reply}");
    assert_eq!(json_body(&reply)["error"]["code"], "plan_boundary_timeout");
}

/// The launch gate has its own 30 s fail-safe. A gate timeout is a world
/// abort, but its lanes still get the retryable service-unavailable shape
/// rather than the generic internal error: the wave published nothing and
/// the world is restarting.
#[test]
fn a_launch_gate_timeout_is_a_retryable_503() {
    let at = ember_cuda::LaunchIdentity::new(3, 7, "decode1");
    let error = anyhow::Error::new(ember_cuda::LaunchGateError::TimedOut {
        waiting: 1,
        degree: 4,
        timeout: std::time::Duration::from_secs(30),
        rank: 2,
        at,
        states: vec![(0, Some(at)), (1, None), (2, Some(at)), (3, None)],
    })
    .context("wave 3 failed");
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "503 Service Unavailable");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("a JSON body")["error"]["code"],
        "launch_gate_timeout"
    );
    let (mut server, client) = pair();
    assert!(server.fail_for(WireProtocol::Chat, &error, false));
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 503"), "{reply}");
    assert!(reply.contains("Retry-After: 1"), "{reply}");
}

/// A shape or same-entry graph disagreement at the gate fails only its wave:
/// the lanes get a typed retryable 503 the world front can publish unchanged
/// (the body names no rank, so every rank's body is the same bytes). An
/// identity disagreement at another ordinal is a desync and keeps the 500.
#[test]
fn a_wave_scoped_gate_failure_is_a_retryable_503_and_a_desync_is_not() {
    let shape = anyhow::Error::new(ember_cuda::LaunchGateError::ShapeMismatch {
        expected: ember_cuda::BatchFingerprint::new(2, &[2]),
        actual: ember_cuda::BatchFingerprint::new(3, &[2, 1]),
        generation: 3,
    })
    .context("wave 3 failed");
    let graph = |rank, ordinal| {
        anyhow::Error::new(ember_cuda::LaunchGateError::IdentityMismatch {
            rank,
            expected: ember_cuda::LaunchIdentity::new(3, 7, "decode1"),
            actual: ember_cuda::LaunchIdentity::new(3, ordinal, "snapshot1"),
        })
    };
    let (status, body) = error_response(&shape, false);
    assert_eq!(status, "503 Service Unavailable");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("a JSON body")["error"]["code"],
        "launch_gate_wave_failed"
    );
    assert_eq!(
        error_response(&graph(1, 7), false),
        error_response(&graph(2, 7), false),
        "the body must not depend on the reporting rank"
    );
    let (mut server, client) = pair();
    assert!(server.fail_for(WireProtocol::Chat, &graph(2, 7), false));
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 503"), "{reply}");
    assert!(reply.contains("Retry-After: 1"), "{reply}");

    let (status, body) = error_response(&graph(2, 8), false);
    assert_eq!(status, "500 Internal Server Error");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("a JSON body")["error"]["code"],
        "internal_error"
    );
}

/// Every other wave failure keeps the generic 500 and no Retry-After: this
/// is an exception for the typed recoverable round, not a blanket
/// "retry every wave".
#[test]
fn a_generic_wave_failure_keeps_the_internal_error() {
    let error = anyhow::anyhow!("the ranks staged different shapes");
    let (status, body) = error_response(&error, false);
    assert_eq!(status, "500 Internal Server Error");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("a JSON body")["error"]["code"],
        "internal_error"
    );
    let (mut server, client) = pair();
    assert!(server.fail_for(WireProtocol::Chat, &error, false));
    drop(server);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 500"), "{reply}");
    assert!(!reply.contains("Retry-After:"), "{reply}");
}

/// The total pending bound covers the channel and the dispatch queue: two
/// slots, third refused, release admits again, and it never goes negative.
#[test]
fn the_total_pending_bound_counts_every_queued_job() {
    static TEST_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let first = PendingPermit::acquire(&TEST_PENDING, 2).expect("first slot");
    let second = PendingPermit::acquire(&TEST_PENDING, 2).expect("second slot");
    assert!(
        PendingPermit::acquire(&TEST_PENDING, 2).is_none(),
        "third slot is refused"
    );
    drop(second);
    let readmitted =
        PendingPermit::acquire(&TEST_PENDING, 2).expect("a launched wave frees its slots");
    assert_eq!(TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst), 2);
    drop(readmitted);
    drop(first);
    assert_eq!(
        TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "every permit returned its slot"
    );
}

/// A `Job` owns its pending slot: dropping the job, including one abandoned
/// in a held deque, returns it without any manual release.
#[test]
fn dropping_a_job_returns_its_pending_slot() {
    static TEST_PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let job = |server: NetConn| Job {
        stream: server.stream,
        request: Some((
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            String::new(),
        )),
        enqueued_at: std::time::Instant::now(),
        wave: None,
        wave_checked: false,
        permit: Some(PendingPermit::acquire(&TEST_PENDING, 4).expect("slot")),
    };
    let held = job(pair().0);
    assert_eq!(TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst), 1);
    drop(held);
    assert_eq!(
        TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "a dropped job returns its slot even without being dispatched"
    );

    // Three jobs abandoned together (an aborted `held` deque) release all
    // three: the abort path needs no per-job release loop.
    let mut abandoned: std::collections::VecDeque<Job> = std::collections::VecDeque::new();
    for _ in 0..3 {
        abandoned.push_back(job(pair().0));
    }
    assert_eq!(TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst), 3);
    drop(abandoned);
    assert_eq!(
        TEST_PENDING.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "an abandoned wave's held queue releases every permit"
    );
}

/// A malformed read is answered exactly once (400) and is never sent to the
/// queue, so it cannot draw a second 429 or occupy a channel slot.
#[test]
fn a_malformed_read_is_answered_once_and_not_enqueued() {
    let (mut server, client) = pair();
    let counter = std::sync::atomic::AtomicU64::new(0);
    reject_malformed(
        &mut server.stream,
        &anyhow::anyhow!("bad headers"),
        &counter,
    );
    drop(server);
    let reply = read_reply(client);
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "one status line: {reply}"
    );
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
    assert!(
        !reply.contains("429"),
        "no second queue-full response: {reply}"
    );
    assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
}
