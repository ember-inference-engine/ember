//! The world front's `/health` seed-progress rules: comparator normalisation
//! and the merged world answer.
//!
//! The probe is answered by every rank front on its own thread, and each rank
//! finishes its deferred catalogue pass at a different instant, so one poll of
//! the world can sample four different `graphs_*` reports. These rules make
//! that progress rank-local for the comparison - `graphs_total` is the only
//! shared plan fact - and publish one world-agreed answer instead of rank 0's
//! local race.

use super::normalize_volatile;
use std::time::Duration;

/// How long the world front keeps its listener open after a world abort, so a
/// fleet probe can read the failure instead of a refused connect.
///
/// The window is bounded well under the 10 s stop [`shutdown::BOUND`], and the
/// front returns its abort error when it ends (or at once when SIGINT wins).
/// Tests shrink it so a front test stays fast; the production value is 3 s.
///
/// [`shutdown::BOUND`]: crate::serve::shutdown::BOUND
#[cfg(not(test))]
pub(super) const FAILED_HEALTH_HOLD: Duration = Duration::from_secs(3);
#[cfg(test)]
pub(super) const FAILED_HEALTH_HOLD: Duration = Duration::from_millis(500);

/// The bounded `/health` answer after the world aborted.
///
/// The ranks are gone and the process is about to exit, so this is the last
/// observation a probe can make: `503`, `"state":"failed"`, the abort reason,
/// the structured wave when the failure named one (`null` otherwise), and the
/// usual `rank_world_aborted` error object. A failed boot self-test is the
/// cause of the abort that follows it (its ranks exit 2 and the front loses
/// their ports), so the error object is then the self-test's
/// `self_test_failed` one, whichever of the two the probe races into.
/// `retry_after_s` stays 0: the endpoint is not coming back, the process
/// exits, and a retry belongs to the replacement.
pub(super) fn failed_health(
    reason: &str,
    wave: Option<u64>,
    active_requests: u64,
    oldest_request_age_ms: u64,
    self_test: Option<&crate::serve::self_test::SelfTest>,
) -> crate::serve::drain::HealthAnswer {
    // Otherwise the front's own `rank_world_aborted` envelope, exactly as the
    // 502 writer emits it (`write_json_error`), so one code names the same
    // failure on every surface.
    let error = crate::serve::self_test::failed_error(self_test).unwrap_or_else(|| {
        serde_json::json!({
            "message": reason,
            "type": "rank_world_error",
            "code": "rank_world_aborted",
        })
    });
    let body = serde_json::json!({
        "status": "failed",
        "reason": reason,
        "wave": wave,
        "self_test": crate::serve::self_test::health_object(self_test),
        "error": error,
    });
    let body = crate::serve::drain::with_state(
        &body.to_string(),
        crate::serve::drain::State::Failed,
        0,
        active_requests,
        oldest_request_age_ms,
    );
    crate::serve::drain::HealthAnswer {
        status: "503 Service Unavailable",
        body,
        retry_after: None,
    }
}

/// The framed failed-health answer for `method`: a `GET` body, a `HEAD`'s
/// headers only, or `None` for another method (which the caller answers with
/// the generic abort body).
pub(super) fn failed_reply(
    method: &str,
    reason: &str,
    wave: Option<u64>,
    active_requests: u64,
    oldest_request_age_ms: u64,
    self_test: Option<&crate::serve::self_test::SelfTest>,
) -> Option<Vec<u8>> {
    if !matches!(method, "GET" | "HEAD") {
        return None;
    }
    let answer = failed_health(
        reason,
        wave,
        active_requests,
        oldest_request_age_ms,
        self_test,
    );
    let mut raw = crate::serve::drain::http_response(&answer, "").into_bytes();
    if method == "HEAD" {
        // Keep the `Content-Length` of the body a GET would receive, but send
        // the header block only.
        raw.truncate(super::find_header_end(&raw).map_or(raw.len(), |end| end + 4));
    }
    Some(raw)
}

/// Remove the four rank-local seed fields from a `/health` object and return
/// the exact catalogue total when both counts are present.
///
/// An object that carries `graphs_ready` is a rank's own seed report. The
/// counts and the reason of one poll are not a content difference: rank fronts
/// answer the probe at different seed instants. The catalogue plan is shared,
/// so `seeded + lazy` stays exact as `graphs_total`, which every rank must
/// agree on; a different total is a real plan/shard divergence.
pub(super) fn take_seed_progress(
    map: &mut serde_json::Map<String, serde_json::Value>,
) -> Option<u64> {
    // Area-02 telemetry counters are rank-local live observations; the world
    // publishes their merged value from `merge_body`, not as a comparison fact
    // between ranks.
    for (key, _) in AREA02_TELEMETRY_KEYS {
        map.remove(key);
    }
    map.remove("graphs_ready");
    map.remove("graphs_lazy_reason");
    // The self-test state is process state, not a rank fact: four ranks can
    // straddle Running/Finished at one poll, and the world front owns the one
    // answer it publishes (`merge_body`).
    map.remove("self_test");
    let seeded = map.remove("graphs_seeded").and_then(|v| v.as_u64());
    let lazy = map.remove("graphs_lazy").and_then(|v| v.as_u64());
    seeded
        .zip(lazy)
        .and_then(|(seeded, lazy)| seeded.checked_add(lazy))
}

#[derive(Clone, Copy)]
enum Area02HealthAgg {
    /// Authority rank 0 (replicated state such as `POST /v1/continuations`
    /// anchors broadcast to every rank by `wire.rs::forward_all`).
    Rank0,
    /// Request-scoped counters: summed across disjoint DP-EP ranks, or taken
    /// from authority rank 0 under TP where every rank executes the same
    /// broadcast request (matching `/metrics`).
    Sum,
    /// Process-shared counters merged by worst-rank max.
    Max,
}

/// `(metric, agg)` for the six area-02 health fields. Process-wide keep-alive
/// counters and the shared boot quarantine count merge by max; replicated
/// continuation anchors use authority rank 0 (matching `GET /v1/continuations`
/// and `world_proxy/metrics.rs::Scope::Rank0`); request-scoped prefix-guard
/// refusals and saved delta tokens sum across disjoint DP-EP ranks when
/// `sum_rank_owned` is true and keep rank 0 under TP (`sum_rank_owned == false`,
/// matching `/metrics`, which routes TP scrapes only to rank 0).
const AREA02_TELEMETRY_KEYS: [(&str, Area02HealthAgg); 6] = [
    ("ember_keep_alive_reused_total", Area02HealthAgg::Max),
    (
        "ember_keep_alive_connections_closed_total",
        Area02HealthAgg::Max,
    ),
    ("ember_prefix_guard_rejects_total", Area02HealthAgg::Sum),
    ("ember_anchors_active", Area02HealthAgg::Rank0),
    (
        "ember_continuations_delta_tokens_saved_total",
        Area02HealthAgg::Sum,
    ),
    (
        "ember_quarantined_unmapped_graphs_total",
        Area02HealthAgg::Max,
    ),
];

/// Normalise the `/health` warm object's per-poll fields (`state`,
/// `resident_bytes`, and `unsettled_bytes`, which each settle scan stores
/// while the pass still runs). The planned total is kept: it is identical on
/// every rank, so a divergence there is a real plan/shard mismatch and must
/// still abort the world.
pub(super) fn normalize_engram_warm(value: serde_json::Value) -> serde_json::Value {
    let serde_json::Value::Object(map) = value else {
        return normalize_volatile(value);
    };
    serde_json::Value::Object(
        map.into_iter()
            .map(|(key, value)| {
                let value = match key.as_str() {
                    "state" | "resident_bytes" | "unsettled_bytes" => serde_json::Value::Null,
                    _ => normalize_volatile(value),
                };
                (key, value)
            })
            .collect(),
    )
}

/// Drop the `ember` block fields the world plan does not own.
///
/// The step plan owns the answer, the cached span and the finish decision. It
/// does not own the snapshot row a rank happened to allocate or the reason its
/// local admission missed: those are per-rank diagnostics, and the continuous
/// front compares every other body field. A rank that publishes its local row
/// must not make two ranks' identical answers disagree.
pub(super) fn normalize_ember_diagnostics(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(mut map) => {
            map.remove("snapshot_slot");
            map.remove("prefix");
            normalize_volatile(serde_json::Value::Object(map))
        }
        other => normalize_volatile(other),
    }
}

/// Merge the four catalogue-seed fields across the world's `/health` bodies
/// and return the rebuilt JSON body.
///
/// The probe is answered by four rank fronts at different seed instants: each
/// rank finishes its deferred catalogue pass on its own thread, so one poll
/// samples four different `graphs_*` reports (see [`take_seed_progress`]). The
/// published answer is the minimum progress of the world - ready only when
/// every rank is ready, the least `graphs_seeded`, the most `graphs_lazy`, and
/// the worst local refusal (`memory > probe > build > opt-out > deferred`) -
/// never rank 0's local race. Every other rank-0 field (`status`,
/// `engram_warm`) is preserved exactly as rank 0 sent it.
///
/// `None` when a body does not carry all four fields with the right types. The
/// caller then publishes rank 0's raw bytes unchanged: same-binary ranks always
/// carry the fields, and a merge that cannot be proven must neither invent an
/// answer nor abort the world.
pub(super) fn merge_body(
    first_body: &[u8],
    bodies: &[&[u8]],
    self_test: Option<&crate::serve::self_test::SelfTest>,
    sum_rank_owned: bool,
) -> Option<Vec<u8>> {
    let reports = bodies
        .iter()
        .map(|body| serde_json::from_slice::<serde_json::Value>(body).ok())
        .collect::<Option<Vec<_>>>()?;
    let mut ready = true;
    let mut seeded = u64::MAX;
    let mut lazy = 0;
    let mut reason = crate::serve::SeedRefusal::Deferred;
    let mut telemetry_acc = [0u64; 6];
    let mut telemetry_seen = [false; 6];
    for report in &reports {
        let report = report.as_object()?;
        ready &= report.get("graphs_ready")?.as_bool()?;
        seeded = seeded.min(report.get("graphs_seeded")?.as_u64()?);
        lazy = lazy.max(report.get("graphs_lazy")?.as_u64()?);
        reason = reason.worse(crate::serve::SeedRefusal::from_label(
            report.get("graphs_lazy_reason")?.as_str()?,
        ));
        for (index, (key, agg)) in AREA02_TELEMETRY_KEYS.iter().enumerate() {
            if let Some(value) = report.get(*key).and_then(|value| value.as_u64()) {
                telemetry_acc[index] = if !telemetry_seen[index] {
                    value
                } else {
                    match agg {
                        Area02HealthAgg::Rank0 => telemetry_acc[index],
                        Area02HealthAgg::Sum if sum_rank_owned => {
                            telemetry_acc[index].saturating_add(value)
                        }
                        Area02HealthAgg::Sum => telemetry_acc[index],
                        Area02HealthAgg::Max => telemetry_acc[index].max(value),
                    }
                };
                telemetry_seen[index] = true;
            }
        }
    }
    let mut body = serde_json::from_slice::<serde_json::Value>(first_body)
        .ok()?
        .as_object()
        .cloned()?;
    body.insert("graphs_ready".to_string(), serde_json::Value::Bool(ready));
    body.insert("graphs_seeded".to_string(), serde_json::Value::from(seeded));
    body.insert("graphs_lazy".to_string(), serde_json::Value::from(lazy));
    body.insert(
        "graphs_lazy_reason".to_string(),
        serde_json::Value::String(if ready {
            "none".to_string()
        } else {
            reason.as_str().to_string()
        }),
    );
    body.insert(
        "self_test".to_string(),
        crate::serve::self_test::health_object(self_test),
    );
    for (index, (key, _)) in AREA02_TELEMETRY_KEYS.iter().enumerate() {
        if telemetry_seen[index] {
            body.insert(
                (*key).to_string(),
                serde_json::Value::from(telemetry_acc[index]),
            );
        }
    }
    Some(serde_json::Value::Object(body).to_string().into_bytes())
}

/// The CORS headers a rank `/health` response carried, in wire order. The
/// world front preserves them when it frames its own 503 around the body.
fn response_cors_block(first: &super::wire::Response) -> String {
    let Ok(head) = std::str::from_utf8(first.head()) else {
        return String::new();
    };
    let mut block = String::new();
    for line in head.split("\r\n").skip(1) {
        let Some((name, _)) = line.split_once(':') else {
            continue;
        };
        let lower = name.trim().to_ascii_lowercase();
        if lower == "vary" || lower.starts_with("access-control-") {
            block.push_str(line);
            block.push_str("\r\n");
        }
    }
    block
}

/// The world front's `/health` reply, or `None` to publish rank 0's raw bytes
/// verbatim.
///
/// Only a `GET` answered `200` or `503` is a health document the public
/// contract (`serve/drain.rs`) extends with `state`, `retry_after_s` and
/// `active_requests`. While the world drains, the ranks still answer `200`
/// (they serve the admitted lanes), so the world front frames its own draining
/// `503` around their merged body; a `HEAD` gets that `503`'s headers only. A
/// `HEAD` answer never carries a body, and any other method or status (the
/// empty `405` a `POST` gets, a `401`) is not a health answer: labelling it
/// `stopped` would misreport a serving world.
pub(super) fn world_reply(
    method: &str,
    first: &super::wire::Response,
    bodies: &[&[u8]],
    drain: &crate::serve::drain::Drain,
    self_test: Option<&crate::serve::self_test::SelfTest>,
    sum_rank_owned: bool,
) -> Option<Vec<u8>> {
    let head = match method {
        "GET" => false,
        "HEAD" => true,
        _ => return None,
    };
    // Keep the rank's CORS grant when this front synthesizes a 503 around its
    // body; rebuilding the response with an empty grant would turn a draining
    // or boot-self-test probe into a browser network error for configured
    // origins.
    let cors = response_cors_block(first);
    let merged = || {
        let body = merge_body(first.body(), bodies, self_test, sum_rank_owned)
            .unwrap_or_else(|| first.body().to_vec());
        String::from_utf8_lossy(&body).into_owned()
    };
    if first.status == 200 && drain.draining() {
        let answer = drain.health(false, merged);
        let mut raw = crate::serve::drain::http_response(&answer, &cors).into_bytes();
        if head {
            raw.truncate(super::find_header_end(&raw)? + 4);
        }
        return Some(raw);
    }
    // The boot self-test is the world's readiness gate: a 200 body would tell
    // a harness the process serves while every generation request still gets
    // `503 self_test_running`. Publish the self-test's own answer (starting,
    // or failed once a step failed) instead; the rank bodies differ only in
    // the volatile `self_test` field, which the comparator removes.
    if !drain.draining() {
        if let Some(answer) = crate::serve::self_test::health_answer(self_test) {
            let mut raw = crate::serve::drain::http_response(&answer, &cors).into_bytes();
            if head {
                raw.truncate(super::find_header_end(&raw)? + 4);
            }
            return Some(raw);
        }
    }
    let state = match (head, first.status) {
        (false, 200) => crate::serve::drain::State::Serving,
        (false, 503) => crate::serve::drain::State::Stopped,
        _ => return None,
    };
    let body = crate::serve::drain::with_state(
        &merged(),
        state,
        0,
        drain.active_requests(),
        drain.oldest_request_age_ms(),
    );
    rewrite_body(&first.raw, body.as_bytes())
}

/// Rebuild one raw HTTP/1.1 response around `body`: the status line, every
/// other header and their order are preserved, and `Content-Length` is
/// replaced (or added when the rank sent none).
pub(super) fn rewrite_body(raw: &[u8], body: &[u8]) -> Option<Vec<u8>> {
    let header_end = super::find_header_end(raw)?;
    let head = std::str::from_utf8(&raw[..header_end]).ok()?;
    let mut rebuilt = Vec::with_capacity(header_end + 4 + body.len());
    let mut replaced = false;
    for line in head.split("\r\n") {
        if let Some((name, _)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                rebuilt.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
                replaced = true;
                continue;
            }
        }
        rebuilt.extend_from_slice(line.as_bytes());
        rebuilt.extend_from_slice(b"\r\n");
    }
    if !replaced {
        rebuilt.extend_from_slice(format!("Content-Length: {}\r\n", body.len()).as_bytes());
    }
    rebuilt.extend_from_slice(b"\r\n");
    rebuilt.extend_from_slice(body);
    Some(rebuilt)
}

#[cfg(test)]
mod tests {
    use crate::serve::{GraphSeedStatus, SeedRefusal};
    use crate::world_proxy::bodies_agree;
    use std::io::{Read, Write};
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::sync::Arc;
    use std::time::Duration;

    /// A failed boot self-test makes its ranks exit 2, and the world front
    /// then aborts on the lost ports. A probe that lands after the abort still
    /// reads the cause: the `self_test_failed` error with the step, next to the
    /// abort's own reason. Without a failed self-test the error stays
    /// `rank_world_aborted`.
    #[test]
    fn the_failed_health_after_a_self_test_failure_names_the_self_test() {
        let reason = "rank 0: rank request failed: rank port 1: response has no header terminator";
        let body = |self_test: Option<&crate::serve::self_test::SelfTest>| {
            let answer = super::failed_health(reason, None, 0, 0, self_test);
            assert_eq!(answer.status, "503 Service Unavailable");
            assert_eq!(answer.retry_after, None);
            serde_json::from_str::<serde_json::Value>(&answer.body).expect("a JSON body")
        };

        let plain = body(None);
        assert_eq!(plain["error"]["code"], "rank_world_aborted", "{plain}");

        let state = crate::serve::self_test::SelfTest::new();
        let running = body(Some(&state));
        assert_eq!(running["error"]["code"], "rank_world_aborted", "{running}");

        state.test_fail("long", "the stream ended early");
        let failed = body(Some(&state));
        assert_eq!(failed["status"], "failed", "{failed}");
        assert_eq!(failed["state"], "failed", "{failed}");
        assert_eq!(failed["reason"], reason, "{failed}");
        assert_eq!(failed["self_test"]["state"], "failed", "{failed}");
        assert_eq!(
            failed["error"]["code"],
            crate::serve::self_test::FAILED_CODE,
            "{failed}"
        );
        assert!(
            failed["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("failed at step long")),
            "{failed}"
        );
    }

    /// Four `/health` bodies with different seed progress must agree through
    /// the front's comparator; only the catalogue total is exact. The reason a
    /// rank gives is rank-local too.
    #[test]
    fn catalogue_seed_progress_is_rank_local() {
        let health = |ready: bool, seeded: u64, lazy: u64, reason: &str| {
            format!(
                "{{\"status\":\"ok\",\"engram_warm\":{{}},\"graphs_ready\":{ready},\
                 \"graphs_seeded\":{seeded},\"graphs_lazy\":{lazy},\
                 \"graphs_lazy_reason\":\"{reason}\"}}"
            )
        };
        let rank0 = health(false, 19, 124, "deferred");
        for (rank, body) in [
            (1, health(false, 40, 103, "deferred")),
            (2, health(false, 100, 43, "build")),
            (3, health(true, 143, 0, "none")),
        ] {
            assert!(
                bodies_agree(rank0.as_bytes(), body.as_bytes()),
                "rank {rank}'s seed progress must not abort the world"
            );
        }
        // A different catalogue plan (143 vs 142 graphs) is a real divergence.
        let other_plan = health(false, 19, 123, "memory");
        assert!(
            !bodies_agree(rank0.as_bytes(), other_plan.as_bytes()),
            "a different catalogue total is a real divergence"
        );
        // The refusal reason is rank-local: the same counts agree whatever the
        // reason names.
        assert!(bodies_agree(
            health(false, 19, 124, "memory").as_bytes(),
            health(false, 19, 124, "deferred").as_bytes()
        ));
    }

    /// One fake rank that answers every request from the live seed status, as
    /// the real rank front answers `/health`: `GET` with the document, `HEAD`
    /// with its headers only, and any other method with the empty `405`.
    fn graph_seed_rank(status: Arc<GraphSeedStatus>) -> u16 {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind graph seed rank");
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = match stream {
                    Ok(stream) => stream,
                    Err(_) => continue,
                };
                let mut buf = Vec::new();
                let mut chunk = [0u8; 2048];
                loop {
                    if super::super::find_header_end(&buf).is_some() {
                        break;
                    }
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => buf.extend_from_slice(&chunk[..n]),
                    }
                }
                let method = String::from_utf8_lossy(&buf)
                    .split(' ')
                    .next()
                    .unwrap_or_default()
                    .to_string();
                let body = crate::serve::health_ok_body_with(
                    crate::engram_resident::EngramResidentCounters::default(),
                    status.report(),
                );
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let response = match method.as_str() {
                    "GET" => format!("{head}{body}"),
                    "HEAD" => head,
                    _ => "HTTP/1.1 405 Method Not Allowed\r\nAllow: GET, HEAD\r\n\
                          Content-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_string(),
                };
                let _ = stream.write_all(response.as_bytes());
            }
        });
        port
    }

    fn expected_answer(statuses: &[Arc<GraphSeedStatus>]) -> (bool, u64, u64, &'static str) {
        let reports: Vec<crate::serve::GraphsReady> =
            statuses.iter().map(|status| status.report()).collect();
        let ready = reports.iter().all(|report| report.ready);
        let seeded = reports
            .iter()
            .map(|report| report.seeded)
            .min()
            .expect("one report");
        let lazy = reports
            .iter()
            .map(|report| report.lazy)
            .max()
            .expect("one report");
        let reason = if ready {
            "none"
        } else {
            reports
                .iter()
                .map(|report| SeedRefusal::from_label(report.reason))
                .fold(SeedRefusal::Deferred, |worst, reason| worst.worse(reason))
                .as_str()
        };
        (ready, seeded, lazy, reason)
    }

    fn raw_request(address: SocketAddr, request: &[u8]) -> Vec<u8> {
        let mut client = TcpStream::connect(address).expect("connect to bound listener");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client.write_all(request).unwrap();
        client.flush().unwrap();
        let mut response = Vec::new();
        client.read_to_end(&mut response).unwrap();
        response
    }

    fn poll_health(address: SocketAddr) -> serde_json::Value {
        let response = raw_request(
            address,
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        let text = String::from_utf8_lossy(&response).to_string();
        assert!(text.starts_with("HTTP/1.1 200"), "{text}");
        let header_end = super::super::find_header_end(&response).expect("a header block");
        serde_json::from_slice(&response[header_end + 4..]).expect("a JSON health body")
    }

    /// The real world front over four fake ranks.
    fn start_front(
        ports: Vec<u16>,
    ) -> (
        SocketAddr,
        Arc<crate::rank_group::RankWorld>,
        std::thread::JoinHandle<impl Sized>,
    ) {
        let world = crate::rank_group::RankWorld::new((0..4).collect()).unwrap();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let front_world = Arc::clone(&world);
        let front = std::thread::spawn(move || {
            super::super::run_wave(
                listener,
                ports,
                front_world,
                8,
                1,
                super::super::GatherPolicy {
                    settle: Duration::ZERO,
                    mode: crate::admission::SettleMode::Fixed,
                    quiet_gap: Duration::ZERO,
                    cap: Duration::ZERO,
                },
            )
        });
        (address, world, front)
    }

    /// The real four-rank front must publish one world-agreed seed answer: the
    /// minimum progress across ranks, never rank 0's local race, while the
    /// ranks finish their deferred seed pass at staggered instants.
    #[test]
    fn four_rank_health_reports_one_world_seed_answer() {
        let statuses: Vec<Arc<GraphSeedStatus>> = (0..4)
            .map(|_| Arc::new(GraphSeedStatus::new(143)))
            .collect();
        for (rank, status) in statuses.iter().enumerate() {
            status.set(
                19,
                124,
                if rank == 3 {
                    SeedRefusal::Memory
                } else {
                    SeedRefusal::Deferred
                },
            );
        }
        let ports: Vec<u16> = statuses
            .iter()
            .map(|status| graph_seed_rank(Arc::clone(status)))
            .collect();
        let (address, world, front) = start_front(ports);

        let mut last_seeded = 0;
        let mut last_lazy = u64::MAX;
        for poll in 0..8 {
            let expected = expected_answer(&statuses);
            let body = poll_health(address);
            assert!(
                world.abort_reason().is_none(),
                "poll {poll} aborted the world: {:?}",
                world.abort_reason()
            );
            let ready = body["graphs_ready"].as_bool().expect("graphs_ready");
            let seeded = body["graphs_seeded"].as_u64().expect("graphs_seeded");
            let lazy = body["graphs_lazy"].as_u64().expect("graphs_lazy");
            let reason = body["graphs_lazy_reason"]
                .as_str()
                .expect("graphs_lazy_reason");
            assert_eq!(
                (ready, seeded, lazy, reason),
                expected,
                "poll {poll}: the world must publish the merge of the four ranks"
            );
            assert!(
                seeded >= last_seeded,
                "poll {poll}: graphs_seeded went backwards ({last_seeded} -> {seeded})"
            );
            assert!(
                lazy <= last_lazy,
                "poll {poll}: graphs_lazy went forwards ({last_lazy} -> {lazy})"
            );
            last_seeded = seeded;
            last_lazy = lazy;
            if poll == 1 {
                assert!(!ready, "rank 0 ready alone is not world readiness");
                assert_eq!(reason, "memory", "the worst local refusal must be named");
            }
            if poll == 7 {
                assert!(ready, "the final poll has every rank ready");
                assert_eq!((seeded, lazy, reason), (143, 0, "none"));
            }
            // Stagger the ranks' completion: rank `poll` becomes ready.
            if poll < 4 {
                let reason = if poll == 3 {
                    SeedRefusal::Memory
                } else {
                    SeedRefusal::Deferred
                };
                statuses[poll].set(143, 0, reason);
            }
        }

        world.abort(0, "test done");
        let _ = front.join();
    }

    /// The rank's `/health` CORS grant must survive the world front's
    /// synthesized 503s (boot self-test and drain), just as it survives the
    /// merged 200's head rewrite.
    #[test]
    fn world_synthesized_health_503s_keep_the_rank_cors_grant() {
        static PENDING_IDLE: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static IDLE: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING_IDLE);
        static PENDING_DRAIN: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING_DRAIN);
        DRAIN.configure(Duration::from_secs(3600));
        DRAIN.begin();

        let body = concat!(
            "{\"status\":\"ok\",\"engram_warm\":{},\"graphs_ready\":true,",
            "\"graphs_seeded\":0,\"graphs_lazy\":0,\"graphs_lazy_reason\":\"none\"}"
        );
        let raw = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
             Access-Control-Allow-Origin: http://ui.example\r\nVary: Origin\r\n\
             Connection: close\r\n\r\n{body}",
            body.len()
        );
        let first = super::super::wire::parse_response(raw.into_bytes()).expect("rank response");
        let state = crate::serve::self_test::SelfTest::new();
        state.test_hold_running();

        let cases = [
            (
                "boot self-test",
                super::world_reply("GET", &first, &[first.body()], &IDLE, Some(&state), false),
            ),
            (
                "draining",
                super::world_reply("GET", &first, &[first.body()], &DRAIN, None, false),
            ),
        ];
        for (name, answer) in cases {
            let raw = answer.unwrap_or_else(|| panic!("{name}: no synthesized answer"));
            let text = String::from_utf8(raw).expect("UTF-8 answer");
            assert!(text.starts_with("HTTP/1.1 503"), "{name}: {text}");
            assert!(
                text.contains("Access-Control-Allow-Origin: http://ui.example\r\n"),
                "{name}: CORS grant dropped: {text}"
            );
            assert!(text.contains("Vary: Origin\r\n"), "{name}: {text}");
        }
    }

    /// Only a `GET` answer is the health document the world front extends.
    /// `HEAD` keeps rank 0's bodiless bytes, and the empty `405` a `POST` gets
    /// is published as is: a serving world never reports `state: "stopped"`
    /// for a method refusal. A draining world frames its own `503` for both
    /// probe methods, and the `HEAD` one still has no body.
    #[test]
    fn the_world_front_extends_only_a_get_health_answer() {
        let statuses: Vec<Arc<GraphSeedStatus>> =
            (0..4).map(|_| Arc::new(GraphSeedStatus::new(3))).collect();
        for status in &statuses {
            status.set(3, 0, SeedRefusal::Deferred);
        }
        let ports: Vec<u16> = statuses
            .iter()
            .map(|status| graph_seed_rank(Arc::clone(status)))
            .collect();
        let rank_head = raw_request(
            SocketAddr::from(([127, 0, 0, 1], ports[0])),
            b"HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
        DRAIN.configure(Duration::from_secs(3600));
        let (address, world, front) = start_front(ports);
        world.use_drain(&DRAIN);

        let body = poll_health(address);
        assert_eq!(body["state"], "serving", "{body}");
        assert!(body["active_requests"].is_u64(), "{body}");
        assert_eq!(body["graphs_ready"], true, "{body}");

        let head = raw_request(
            address,
            b"HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        assert_eq!(
            String::from_utf8_lossy(&head),
            String::from_utf8_lossy(&rank_head),
            "HEAD publishes rank 0's headers and no body"
        );

        let post = raw_request(
            address,
            b"POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\
              Connection: close\r\n\r\n",
        );
        let post = String::from_utf8_lossy(&post);
        assert!(post.starts_with("HTTP/1.1 405"), "{post}");
        assert!(
            post.ends_with("\r\n\r\n"),
            "the 405 keeps its empty body: {post}"
        );
        assert!(!post.contains("stopped"), "{post}");
        assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());

        // A drain started by hand: no monitor, so no process-wide stop runs.
        assert!(DRAIN.begin(), "this test starts the drain");
        let draining = raw_request(
            address,
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        let draining = String::from_utf8_lossy(&draining);
        assert!(draining.starts_with("HTTP/1.1 503"), "{draining}");
        let (_, body) = draining.split_once("\r\n\r\n").expect("a header block");
        let body: serde_json::Value = serde_json::from_str(body).expect("a JSON health body");
        assert_eq!(body["state"], "draining", "{body}");
        assert_eq!(
            body["graphs_ready"], true,
            "the ranks' merged fields: {body}"
        );
        let head = raw_request(
            address,
            b"HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
        );
        let head = String::from_utf8_lossy(&head);
        assert!(head.starts_with("HTTP/1.1 503"), "{head}");
        assert!(head.contains("Retry-After: "), "{head}");
        assert!(head.ends_with("\r\n\r\n"), "a HEAD carries no body: {head}");

        world.abort(0, "test done");
        let _ = front.join();
    }

    #[test]
    fn merge_body_respects_topology_for_area02_counters_while_folding_seed_readiness() {
        let body = |ready: bool, prefix_guard: u64, anchors: u64, delta: u64| {
            format!(
                "{{\"status\":\"ok\",\"graphs_ready\":{ready},\"graphs_seeded\":1,\
                 \"graphs_lazy\":0,\"graphs_lazy_reason\":\"none\",\
                 \"ember_keep_alive_reused_total\":4,\
                 \"ember_keep_alive_connections_closed_total\":1,\
                 \"ember_prefix_guard_rejects_total\":{prefix_guard},\
                 \"ember_anchors_active\":{anchors},\
                 \"ember_continuations_delta_tokens_saved_total\":{delta},\
                 \"ember_quarantined_unmapped_graphs_total\":5}}"
            )
            .into_bytes()
        };
        // 4 identical TP vs DP-EP rank reports (`[100, 100, 100, 100]`): TP keeps
        // rank 0's request counters (matching `/metrics`) while still folding all-rank
        // seed readiness; DP-EP sums disjoint rank-owned request counters to 400.
        let r0 = body(true, 100, 3, 100);
        let r1 = body(false, 100, 3, 100);
        let r2 = body(true, 100, 3, 100);
        let r3 = body(true, 100, 3, 100);
        let ranks = [r0.as_slice(), r1.as_slice(), r2.as_slice(), r3.as_slice()];

        let tp_merged = super::merge_body(&r0, &ranks, None, false).expect("merge TP health");
        let tp: serde_json::Value = serde_json::from_slice(&tp_merged).expect("TP JSON");
        assert_eq!(tp["graphs_ready"], false);
        assert_eq!(tp["ember_keep_alive_reused_total"], 4);
        assert_eq!(tp["ember_keep_alive_connections_closed_total"], 1);
        assert_eq!(tp["ember_prefix_guard_rejects_total"], 100);
        assert_eq!(tp["ember_anchors_active"], 3);
        assert_eq!(tp["ember_continuations_delta_tokens_saved_total"], 100);
        assert_eq!(tp["ember_quarantined_unmapped_graphs_total"], 5);

        let dpep_merged = super::merge_body(&r0, &ranks, None, true).expect("merge DP-EP health");
        let dpep: serde_json::Value = serde_json::from_slice(&dpep_merged).expect("DP-EP JSON");
        assert_eq!(dpep["graphs_ready"], false);
        assert_eq!(dpep["ember_keep_alive_reused_total"], 4);
        assert_eq!(dpep["ember_keep_alive_connections_closed_total"], 1);
        assert_eq!(dpep["ember_prefix_guard_rejects_total"], 400);
        assert_eq!(dpep["ember_anchors_active"], 3);
        assert_eq!(dpep["ember_continuations_delta_tokens_saved_total"], 400);
        assert_eq!(dpep["ember_quarantined_unmapped_graphs_total"], 5);

        // Heterogeneous DP-EP ranks still sum disjoint counters and keep rank 0 anchors.
        let rank0 = body(true, 2, 3, 100);
        let rank1 = body(true, 3, 4, 200);
        let merged =
            super::merge_body(&rank0, &[&rank0, &rank1], None, true).expect("merge health");
        let body: serde_json::Value = serde_json::from_slice(&merged).expect("merged JSON");
        assert_eq!(body["ember_prefix_guard_rejects_total"], 5);
        assert_eq!(body["ember_anchors_active"], 3);
        assert_eq!(body["ember_continuations_delta_tokens_saved_total"], 300);
    }
}
