//! The wave-failure tests: a rank-local refusal body must fail only its wave,
//! and a record must never mask a launched lane.
use super::*;
fn response_body(response: &str) -> serde_json::Value {
    let body = response.split("\r\n\r\n").nth(1).unwrap_or("");
    serde_json::from_str(body).unwrap_or_else(|error| panic!("{error}: {response:?}"))
}

/// Two ranks refuse the same wave with different rank-local bodies
/// (`PageLeaseBusy` vs `SnapshotCapacity`) and record it. The front must
/// answer every lane of that wave with one retryable `503
/// rank_world_wave_failed`, leave the world serving, and forget the record;
/// a later wave publishes normally.
#[test]
pub(super) fn a_recorded_wave_failure_with_rank_local_bodies_fails_only_its_wave() {
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        wave_failure_rank(
            "503 Service Unavailable",
            PAGE_LEASE_BUSY_BODY,
            Arc::clone(&world),
            "the cohort was refused before admission",
            Arc::clone(&seen),
        ),
        wave_failure_rank(
            "503 Service Unavailable",
            SNAPSHOT_CAPACITY_BODY,
            Arc::clone(&world),
            "the cohort was refused before admission",
            Arc::clone(&seen),
        ),
    ];
    let (wave, mut clients) = wave_clients(2);
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    let waves = seen.lock().expect("seen wave ids").clone();
    assert!(!waves.is_empty(), "the wave reached both ranks");
    let wave_id = waves[0];
    assert!(
        waves.iter().all(|seen| *seen == wave_id),
        "one wave id reaches both ranks: {waves:?}"
    );
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable"),
            "lane {lane}: {response}"
        );
        assert!(
            response.contains("Retry-After: 1"),
            "lane {lane} must be retryable: {response}"
        );
        let body = response_body(&response);
        assert_eq!(
            body["error"]["code"], "rank_world_wave_failed",
            "lane {lane}: {response}"
        );
        assert_eq!(body["error"]["type"], "rank_world_error", "{response}");
    }
    assert_eq!(
        world.abort_reason(),
        None,
        "a recorded pre-launch wave failure must not abort the world"
    );
    assert_eq!(
        world.wave_failure(wave_id),
        None,
        "the dispatch retires the wave's record"
    );
    let health = drive_on(&world, &ports, "GET", "/health", "");
    let health = String::from_utf8_lossy(&health);
    assert!(
        health.starts_with("HTTP/1.1 200"),
        "an outside request after the failed wave must serve: {health}"
    );
    // A later wave publishes normally: the record was for wave id and gone.
    let next_ports = [
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
        fake_rank("{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
    ];
    let (next_wave, mut next_clients) = wave_clients(2);
    dispatch_wave(next_wave, &next_ports, &world).expect("the next wave");
    for (lane, client) in next_clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "lane {lane} after the failed wave: {response}"
        );
    }
    assert!(
        world.abort_reason().is_none(),
        "the next wave must not see the retired failure"
    );
}

/// The streaming dispatcher consults the same record before its abort: every
/// lane gets one `503 rank_world_wave_failed` status answer, never an SSE
/// terminal frame, and the world keeps serving.
#[test]
pub(super) fn a_recorded_wave_failure_fails_a_streaming_wave_without_an_abort() {
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        wave_failure_rank(
            "503 Service Unavailable",
            PAGE_LEASE_BUSY_BODY,
            Arc::clone(&world),
            "the cohort was refused before admission",
            Arc::clone(&seen),
        ),
        wave_failure_rank(
            "503 Service Unavailable",
            SNAPSHOT_CAPACITY_BODY,
            Arc::clone(&world),
            "the cohort was refused before admission",
            Arc::clone(&seen),
        ),
    ];
    let (wave, mut clients) = streaming_wave_clients(2);
    dispatch_wave(wave, &ports, &world).expect("streaming wave dispatch");
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable"),
            "lane {lane}: {response}"
        );
        assert!(
            response.contains("Retry-After: 1"),
            "lane {lane} must be retryable: {response}"
        );
        assert!(
            !response.contains("data: "),
            "a wave that never started sends no SSE frame: {response}"
        );
        let body = response_body(&response);
        assert_eq!(
            body["error"]["code"], "rank_world_wave_failed",
            "lane {lane}: {response}"
        );
    }
    assert!(
        world.abort_reason().is_none(),
        "a recorded pre-launch failure must not abort the world"
    );
}

/// The direct (one-lane) wire path reads the same record. A single generation
/// request is its own wave id; two ranks refusing it with different bodies
/// answer one retryable 503 and leave `/health` serving.
#[test]
pub(super) fn a_recorded_wave_failure_fails_a_direct_request_without_an_abort() {
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        wave_failure_rank(
            "503 Service Unavailable",
            PAGE_LEASE_BUSY_BODY,
            Arc::clone(&world),
            "the request was refused before admission",
            Arc::clone(&seen),
        ),
        wave_failure_rank(
            "503 Service Unavailable",
            SNAPSHOT_CAPACITY_BODY,
            Arc::clone(&world),
            "the request was refused before admission",
            Arc::clone(&seen),
        ),
    ];
    let response = drive_on(&world, &ports, "POST", "/v1/completions", "{}");
    let response = String::from_utf8_lossy(&response);
    assert!(
        response.starts_with("HTTP/1.1 503 Service Unavailable"),
        "{response}"
    );
    assert!(response.contains("Retry-After: 1"), "{response}");
    let body = response_body(&response);
    assert_eq!(
        body["error"]["code"], "rank_world_wave_failed",
        "{response}"
    );
    assert!(
        world.abort_reason().is_none(),
        "a direct request's recorded failure must not abort the world"
    );
    let health = drive_on(&world, &ports, "GET", "/health", "");
    let health = String::from_utf8_lossy(&health);
    assert!(
        health.starts_with("HTTP/1.1 200"),
        "outside requests must not observe the direct request's failure: {health}"
    );
    let wave_id = seen.lock().expect("seen wave ids")[0];
    assert_eq!(
        world.wave_failure(wave_id),
        None,
        "the direct dispatch retires its record"
    );
}

/// A completion-record *read* failure after every lane answered 200 with
/// identical bodies fails only that wave: every lane gets the retryable typed
/// 503, the world is not aborted, an outside request and the next wave are
/// byte-identical to a never-failed control world, and the front writes no
/// rank record.
#[test]
pub(super) fn a_record_read_failure_fails_only_its_wave() {
    const OK: &str = "{\"choices\":[{\"text\":\" OK\"}]}";
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        fake_rank(OK, "aa"),
        failing_record_rank(
            OK,
            "application/json",
            "500 Internal Server Error",
            Arc::clone(&seen),
        ),
    ];
    let (wave, mut clients) = wave_clients(2);
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    let waves = seen.lock().expect("seen wave ids").clone();
    assert_eq!(waves.len(), 2, "rank 1 saw both lanes: {waves:?}");
    let wave_id = waves[0];
    assert!(
        waves.iter().all(|seen| *seen == wave_id),
        "one wave id reaches both lanes: {waves:?}"
    );
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable"),
            "lane {lane}: {response}"
        );
        assert!(
            response.contains("Retry-After: 1"),
            "lane {lane} must be retryable: {response}"
        );
        let body = response_body(&response);
        assert_eq!(
            body["error"]["code"], "rank_world_wave_failed",
            "lane {lane}: {response}"
        );
        assert_eq!(body["error"]["type"], "rank_world_error", "{response}");
        assert!(
            !response.contains("\"choices\""),
            "no model text may be published: {response}"
        );
    }
    assert_eq!(
        world.abort_reason(),
        None,
        "a record read failure after every body agreed must not abort the world"
    );
    assert_eq!(
        world.wave_failure(wave_id),
        None,
        "a front record read failure writes no rank record"
    );
    // An outside request never observes the failed wave: the answer is
    // byte-identical to a world that never failed.
    let control = RankWorld::new(world_gpus(2)).unwrap();
    let control_ports = [fake_rank(OK, "aa"), fake_rank(OK, "aa")];
    let outside = drive_on(&world, &ports, "GET", "/v1/models", "");
    let control_outside = drive_on(&control, &control_ports, "GET", "/v1/models", "");
    assert_eq!(
        outside, control_outside,
        "an outside request on the failed world must equal the never-failed control"
    );
    // The next wave is byte-identical to a never-failed world's.
    let next_ports = [fake_rank(OK, "aa"), fake_rank(OK, "aa")];
    let next = drive_on(&world, &next_ports, "POST", "/v1/completions", "{}");
    let control_next = drive_on(&control, &next_ports, "POST", "/v1/completions", "{}");
    assert_eq!(
        next, control_next,
        "the next wave must be identical to a never-failed world's"
    );
    assert!(world.abort_reason().is_none());
    assert!(control.abort_reason().is_none());
}

/// The direct (one-lane) wire path answers the same record-read failure typed
/// and leaves the world serving: its request is its own wave id.
#[test]
pub(super) fn a_direct_record_read_failure_fails_only_its_request() {
    const OK: &str = "{\"choices\":[{\"text\":\" OK\"}]}";
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        fake_rank(OK, "aa"),
        failing_record_rank(
            OK,
            "application/json",
            "500 Internal Server Error",
            Arc::clone(&seen),
        ),
    ];
    let response = drive_on(&world, &ports, "POST", "/v1/completions", "{}");
    let response = String::from_utf8_lossy(&response).to_string();
    assert!(
        response.starts_with("HTTP/1.1 503 Service Unavailable"),
        "{response}"
    );
    assert!(response.contains("Retry-After: 1"), "{response}");
    let body = response_body(&response);
    assert_eq!(
        body["error"]["code"], "rank_world_wave_failed",
        "{response}"
    );
    assert!(
        !response.contains("\"choices\""),
        "no model text may be published: {response}"
    );
    assert!(
        world.abort_reason().is_none(),
        "the direct request's record read failure must not abort the world"
    );
    let wave_id = seen.lock().expect("seen wave ids")[0];
    assert_eq!(
        world.wave_failure(wave_id),
        None,
        "a front record read failure writes no rank record"
    );
    let health = drive_on(&world, &ports, "GET", "/health", "");
    assert!(
        String::from_utf8_lossy(&health).starts_with("HTTP/1.1 200"),
        "outside requests must not observe it: {}",
        String::from_utf8_lossy(&health)
    );
}

/// The streaming dispatcher's record read fails after every rank's SSE frames
/// agreed: the started lane gets one terminal `rank_world_wave_failed` frame,
/// never its commit block, and the world stays up.
#[test]
pub(super) fn a_streaming_record_read_failure_fails_only_its_wave() {
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        streaming_rank(SSE_FRAMES, "aa").0,
        failing_record_rank(
            SSE_FRAMES,
            "text/event-stream",
            "500 Internal Server Error",
            Arc::clone(&seen),
        ),
    ];
    let (wave, mut clients) = streaming_wave_clients(1);
    dispatch_wave(wave, &ports, &world).expect("streaming wave dispatch");
    let response = read_client(clients.remove(0));
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{response}"
    );
    assert_one_terminal_error_frame(&response);
    assert!(
        response.contains("rank_world_wave_failed"),
        "the terminal frame carries the wave-failure code: {response}"
    );
    assert!(
        world.abort_reason().is_none(),
        "a record read failure after the SSE frames agreed must not abort the world"
    );
    let wave_id = seen.lock().expect("seen wave ids")[0];
    assert_eq!(
        world.wave_failure(wave_id),
        None,
        "a front record read failure writes no rank record"
    );
}

/// Identical bodies whose completion-record digests differ still abort: the
/// record read fine, so its disagreement is real device divergence.
#[test]
pub(super) fn a_wave_record_digest_mismatch_still_aborts() {
    const OK: &str = "{\"choices\":[{\"text\":\" OK\"}]}";
    let ports = [fake_rank(OK, "aa"), fake_rank(OK, "bb")];
    let (wave, mut clients) = wave_clients(2);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable"),
            "lane {lane}: {response}"
        );
        assert!(
            response.contains("Retry-After: 1"),
            "an abort is retryable: {response}"
        );
        assert!(
            !response.contains("rank_world_wave_failed"),
            "a record that reads fine but disagrees is not a read failure: {response}"
        );
    }
    assert!(
        world.abort_reason().is_some(),
        "a completion-record digest mismatch must abort the world"
    );
}

/// A 200-vs-503 split with no wave-failure record still aborts: a 200 proves a
/// lane launched, so the difference cannot be wave-scoped.
#[test]
pub(super) fn a_status_split_without_a_record_still_aborts() {
    let ports = [
        refusal_rank("200 OK", "{\"choices\":[{\"text\":\" OK\"}]}", "aa"),
        refusal_rank("503 Service Unavailable", SNAPSHOT_CAPACITY_BODY, "aa"),
    ];
    let (wave, mut clients) = wave_clients(2);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for client in clients.drain(..) {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 503 Service Unavailable"),
            "{response}"
        );
        assert!(
            !response.contains("rank_world_wave_failed"),
            "a 200 anywhere keeps the abort: {response}"
        );
    }
    assert!(
        world.abort_reason().is_some(),
        "a 200-vs-503 split must abort the world"
    );
}

/// Without a record the same body difference is still the terminal abort:
/// only the rank's explicit pre-launch record may replace it.
#[test]
pub(super) fn a_body_difference_without_a_record_still_aborts_the_world() {
    let ports = [
        refusal_rank("503 Service Unavailable", PAGE_LEASE_BUSY_BODY, "aa"),
        refusal_rank("503 Service Unavailable", SNAPSHOT_CAPACITY_BODY, "aa"),
    ];
    let (wave, mut clients) = wave_clients(2);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for client in clients.drain(..) {
        let response = read_client(client);
        assert!(
            response.starts_with("HTTP/1.1 503") && response.contains("Retry-After: 1\r\n"),
            "an unrecorded difference is a (retryable) world abort: {response}"
        );
        assert!(
            !response.contains("rank_world_wave_failed"),
            "an unrecorded difference is not a wave failure: {response}"
        );
    }
    assert!(
        world.abort_reason().is_some(),
        "a body difference with no pre-launch record must abort the world"
    );
}

/// A record does not mask a 200: a status split proves some lane launched, so
/// the wave's symmetric-work guarantee is gone and the world aborts.
#[test]
pub(super) fn a_record_with_a_200_response_still_aborts_the_world() {
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        wave_failure_rank(
            "200 OK",
            "{\"choices\":[{\"text\":\" OK\"}]}",
            Arc::clone(&world),
            "a writer that must not be trusted",
            Arc::clone(&seen),
        ),
        wave_failure_rank(
            "503 Service Unavailable",
            SNAPSHOT_CAPACITY_BODY,
            Arc::clone(&world),
            "the request was refused before admission",
            Arc::clone(&seen),
        ),
    ];
    let response = drive_on(&world, &ports, "POST", "/v1/completions", "{}");
    let response = String::from_utf8_lossy(&response);
    assert!(
        response.starts_with("HTTP/1.1 503") && !response.contains("rank_world_wave_failed"),
        "a 200 seen anywhere keeps the abort: {response}"
    );
    assert!(
        world.abort_reason().is_some(),
        "a record must never mask a launched lane"
    );
}
