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
    map.remove("graphs_ready");
    map.remove("graphs_lazy_reason");
    let seeded = map.remove("graphs_seeded").and_then(|v| v.as_u64());
    let lazy = map.remove("graphs_lazy").and_then(|v| v.as_u64());
    seeded
        .zip(lazy)
        .and_then(|(seeded, lazy)| seeded.checked_add(lazy))
}

/// Normalise the `/health` warm object's per-poll fields. The planned total is
/// kept: it is identical on every rank, so a divergence there is a real
/// plan/shard mismatch and must still abort the world.
pub(super) fn normalize_engram_warm(value: serde_json::Value) -> serde_json::Value {
    let serde_json::Value::Object(map) = value else {
        return normalize_volatile(value);
    };
    serde_json::Value::Object(
        map.into_iter()
            .map(|(key, value)| {
                let value = match key.as_str() {
                    "state" | "resident_bytes" => serde_json::Value::Null,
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
pub(super) fn merge_body(first_body: &[u8], bodies: &[&[u8]]) -> Option<Vec<u8>> {
    let reports = bodies
        .iter()
        .map(|body| serde_json::from_slice::<serde_json::Value>(body).ok())
        .collect::<Option<Vec<_>>>()?;
    let mut ready = true;
    let mut seeded = u64::MAX;
    let mut lazy = 0;
    let mut reason = crate::serve::SeedRefusal::Deferred;
    for report in &reports {
        let report = report.as_object()?;
        ready &= report.get("graphs_ready")?.as_bool()?;
        seeded = seeded.min(report.get("graphs_seeded")?.as_u64()?);
        lazy = lazy.max(report.get("graphs_lazy")?.as_u64()?);
        reason = reason.worse(crate::serve::SeedRefusal::from_label(
            report.get("graphs_lazy_reason")?.as_str()?,
        ));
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
    Some(serde_json::Value::Object(body).to_string().into_bytes())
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
    use std::time::{Duration, Instant};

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
    /// the real rank front answers `/health`.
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
                let body = crate::serve::health_ok_body_with(
                    crate::engram_resident::EngramResidentCounters::default(),
                    status.report(),
                );
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\
                     Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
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

    fn connect_front(address: SocketAddr) -> TcpStream {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match TcpStream::connect(address) {
                Ok(stream) => return stream,
                Err(e) => {
                    assert!(
                        Instant::now() < deadline,
                        "the front on {address} never bound: {e}"
                    );
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        }
    }

    fn poll_health(address: SocketAddr) -> serde_json::Value {
        let mut client = connect_front(address);
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        client
            .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .unwrap();
        client.flush().unwrap();
        let mut response = Vec::new();
        client.read_to_end(&mut response).unwrap();
        let text = String::from_utf8_lossy(&response).to_string();
        assert!(text.starts_with("HTTP/1.1 200"), "{text}");
        let header_end = super::super::find_header_end(&response).expect("a header block");
        serde_json::from_slice(&response[header_end + 4..]).expect("a JSON health body")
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
        let world = crate::rank_group::RankWorld::new((0..4).collect()).unwrap();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let front_world = Arc::clone(&world);
        let front = std::thread::spawn(move || {
            super::super::run(
                "127.0.0.1",
                address.port(),
                &ports,
                front_world,
                8,
                1,
                super::super::GatherPolicy {
                    settle: Duration::ZERO,
                    mode: crate::admission::SettleMode::Fixed,
                    quiet_gap: Duration::ZERO,
                    cap: Duration::ZERO,
                },
                crate::continuous::AdmissionMode::Wave,
                4,
            )
        });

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
            std::thread::sleep(Duration::from_millis(100));
        }

        world.abort(0, "test done");
        let _ = front.join();
    }
}
