//! The wave-shape tests, moved out of `verdict.rs` unchanged.
use super::*;

/// Every rank receives every lane, in lane order and with the same wave id;
/// each client receives its own lane's body.
#[test]
pub(super) fn a_wave_reaches_every_rank_in_lane_order_and_publishes_per_lane() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let (wave, mut clients) = wave_clients(4);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response.ends_with(&format!("{{\"lane\":{lane}}}")),
            "{response}"
        );
    }
    for seen in [&seen0, &seen1] {
        let seen = seen.lock().unwrap();
        let lanes: Vec<usize> = seen.iter().map(|(_, lane, _)| *lane).collect();
        assert_eq!(lanes, vec![0, 1, 2, 3]);
        assert!(seen.iter().all(|(_, _, lanes)| *lanes == 4));
        assert!(seen.iter().all(|(wave, _, _)| *wave == seen[0].0));
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The GSM8K wave shape: 32 distinct clients, one lane each. Every client
/// must receive its own lane's body, and every rank must see the complete
/// 0..31 set in lane order. A response that reaches another client is the
/// cross-assignment the accuracy run measured.
#[test]
pub(super) fn a_32_lane_wave_publishes_each_lane_its_own_body() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let (wave, mut clients) = wave_clients(32);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response.ends_with(&format!("{{\"lane\":{lane}}}")),
            "client {lane} received another lane's body: {response}"
        );
    }
    for seen in [&seen0, &seen1] {
        let seen = seen.lock().unwrap();
        let lanes: Vec<usize> = seen.iter().map(|(_, lane, _)| *lane).collect();
        assert_eq!(lanes, (0..32).collect::<Vec<_>>());
        assert!(seen.iter().all(|(_, _, lanes)| *lanes == 32));
        assert!(seen.iter().all(|(wave, _, _)| *wave == seen[0].0));
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The public front bounds the body it buffers before forwarding it. The
/// rank ports already refuse a body over 32 MiB; without this, the front was
/// the only unbounded reader in the chain. The refusal is typed, so the
/// committed answer is `413 request_too_large` and not the generic
/// malformed-request `400 bad_request`.
#[test]
pub(super) fn an_oversized_public_request_body_is_refused_before_it_is_buffered() {
    let (mut server, mut client) = pair();
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n",
        MAX_BODY + 1
    );
    client.write_all(head.as_bytes()).expect("write head");
    let error = match read_request(&mut server) {
        Ok(_) => panic!("an oversized body must not be buffered"),
        Err(error) => error,
    };
    assert!(
        error.downcast_ref::<RequestTooLarge>().is_some(),
        "a body past the bound is a typed refusal: {error}"
    );
    let (code, kind) = read_failure_status(&error);
    assert_eq!((code, kind), (413, "request_too_large"), "{error}");
    let mut wire = Vec::new();
    write_json_error(&mut wire, code, kind, &error.to_string());
    let wire = String::from_utf8(wire).expect("utf-8 error body");
    assert!(wire.starts_with("HTTP/1.1 413 Payload Too Large"), "{wire}");
    assert!(wire.contains("request_too_large"), "{wire}");
    assert!(!wire.contains("400 Bad Request"), "{wire}");
}

/// A one-lane wave is tagged like any other cohort. The tag is what routes
/// it to `take_queued_wave` + `handle_batch`, where the per-lane admission
/// plan can restore a prefix every rank holds. An untagged lane took the
/// single-request path, which forces `allow_hit = false` under a world
/// (`reason: "plan"`) and re-prefilled 164k tokens; the acceptance replay's
/// 26 `plan` misses were exactly its 22 warm-up + 4 measured one-lane
/// cohorts. `--max-batch 1` still passes the front's lane-count check.
#[test]
pub(super) fn a_one_lane_wave_is_tagged_like_any_cohort() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let (wave, mut clients) = wave_clients(1);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    let response = read_client(clients.remove(0));
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(
        response.ends_with("{\"lane\":0}"),
        "the lone lane keeps its index: {response}"
    );
    let seen0 = seen0.lock().unwrap().clone();
    let seen1 = seen1.lock().unwrap().clone();
    assert_eq!(seen0.len(), 1);
    assert_eq!(seen1.len(), 1);
    assert_eq!((seen0[0].1, seen0[0].2), (0, 1), "lane 0 of 1");
    assert_eq!((seen1[0].1, seen1[0].2), (0, 1), "lane 0 of 1");
    assert_eq!(seen0[0].0, seen1[0].0, "one wave id on every rank");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// Four-rank form of the tag check: one lane, four rank ports, every rank
/// receives the same cohort tag. This is the dispatch change that lets a
/// one-lane wave reach the per-lane admission plan on all four ranks.
#[test]
pub(super) fn a_four_rank_front_tags_a_one_lane_cohort_on_every_rank() {
    const RANKS: usize = 4;
    let mut ports = Vec::with_capacity(RANKS);
    let mut heads = Vec::with_capacity(RANKS);
    for _ in 0..RANKS {
        let (port, seen) = head_recording_rank("{\"choices\":[{\"text\":\"hi\"}]}", "aa");
        ports.push(port);
        heads.push(seen);
    }
    let (wave, clients) = wave_clients(1);
    let world = RankWorld::new(world_gpus(RANKS)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for (rank, seen) in heads.iter().enumerate() {
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "rank {rank} received one lane");
        let lower = seen[0].to_ascii_lowercase();
        assert!(
            lower.contains("x-ember-wave-lanes: 1"),
            "rank {rank} got no one-lane tag: {}",
            seen[0]
        );
        assert!(
            lower.contains("x-ember-wave-lane: 0"),
            "rank {rank} got no lane index: {}",
            seen[0]
        );
        assert!(
            lower.contains("x-ember-wave-id:"),
            "rank {rank} got no wave id: {}",
            seen[0]
        );
    }
    assert_eq!(clients.len(), 1);
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// One lane's per-request failure must not withhold its siblings or abort
/// the world. The ranks' completion tables deliberately disagree here; a
/// mixed wave has no publication witness to compare, and the body check
/// already proved every successful lane.
#[test]
pub(super) fn a_mixed_wave_answers_each_lane_and_keeps_the_world_up() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_rank(Arc::clone(&seen0), "aa", Some(1)),
        lane_rank(Arc::clone(&seen1), "bb", Some(1)),
    ];
    let (wave, clients) = wave_clients(3);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(responses[0].starts_with("HTTP/1.1 200"), "{}", responses[0]);
    assert!(responses[0].ends_with("{\"lane\":0}"), "{}", responses[0]);
    assert!(responses[1].starts_with("HTTP/1.1 500"), "{}", responses[1]);
    assert!(responses[1].contains("refused prompt"), "{}", responses[1]);
    assert!(responses[2].starts_with("HTTP/1.1 200"), "{}", responses[2]);
    assert!(responses[2].ends_with("{\"lane\":2}"), "{}", responses[2]);
    assert!(
        world.abort_reason().is_none(),
        "a lane failure is not a world failure: {:?}",
        world.abort_reason()
    );
}

/// A rank that answers a different lane body revokes the whole wave: every
/// client gets 502 and no lane's text is published.
#[test]
pub(super) fn a_disagreeing_wave_lane_publishes_nothing() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "bb"),
    ];
    let (wave, clients) = wave_clients(3);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for client in clients {
        let response = read_client(client);
        assert_retryable_abort(&response);
        assert!(response.contains("rank_world_disagrees"), "{response}");
    }
    assert!(world.abort_reason().is_some());
}

/// The continuous front's accept channel is bounded. A full queue returns
/// the request to the acceptor, which answers 429; it never grows an
/// unbounded accept-side backlog.
#[test]
pub(super) fn a_bounded_incoming_sink_reports_a_full_queue() {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let sink = IncomingSink::Bounded(tx);
    let (first, _) = incoming("/v1/completions");
    let (second, _) = incoming("/v1/completions");
    assert!(sink.send(first).is_ok());
    assert!(sink.send(second).is_err(), "a full queue pushes back");
    drop(rx);
    let (third, _) = incoming("/v1/completions");
    assert!(sink.send(third).is_err(), "a closed queue pushes back");
}

fn send_front_request(address: std::net::SocketAddr, request: &str) -> TcpStream {
    let mut client = TcpStream::connect(address).expect("connect to the bound front");
    client.write_all(request.as_bytes()).expect("write request");
    client
}

fn await_serving_front(address: std::net::SocketAddr) {
    // The front (not a rank) answers this read without starting a drain.
    // A successful connect alone would only prove that the listener is bound.
    let client = send_front_request(address, "GET /admin/drain HTTP/1.1\r\nHost: test\r\n\r\n");
    let response = read_client(client);
    assert!(response.starts_with("HTTP/1.1 405"), "{response}");
}

/// A continuous front that stops because a rank failed must return the
/// abort, not `Ok(())`: `main` maps `Ok` to exit status 0, which is exactly
/// the silent swarm death the GPU run showed. The accept loop observes the
/// same abort and closes the queue, so the collector can wake on the
/// disconnect before it sees the abort at the top of the loop; both paths
/// must name the abort.
#[test]
pub(super) fn a_continuous_front_returns_the_world_abort_instead_of_exiting_zero() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let abort_world = Arc::clone(&world);
    let front = std::thread::spawn(move || {
        run_continuous(
            listener,
            Vec::new(),
            world,
            8,
            8,
            std::time::Duration::ZERO,
            4,
        )
    });
    await_serving_front(address);
    abort_world.abort(1, "fake rank failure");
    let result = front.join().expect("the continuous front thread");
    let error = result.expect_err("a stopped continuous front must not return Ok");
    assert!(
        format!("{error:#}").contains("fake rank failure"),
        "the exit must name the abort: {error:#}"
    );
    assert!(
        abort_world.abort_reason().is_some(),
        "the abort stays recorded"
    );
}

/// W43 on the continuous front: a lane the front accepted while its join
/// collector was parked never reaches a cohort, and the abort used to drop the
/// bounded channel with a bare FIN. It must instead read the retryable `503
/// Retry-After: 1 rank_world_aborted` with the reason.
///
/// The lane is parked deterministically: every rank reports the media drain
/// (`set_deferred`), so `drain_waiting` holds the collector. A `429` on a
/// one-slot queue proves that the other client has been queued before the abort.
#[test]
pub(super) fn an_aborted_continuous_front_answers_its_queued_lane_typed() {
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static DRAIN: crate::serve::drain::Drain = crate::serve::drain::Drain::new(&PENDING);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    world.use_drain(&DRAIN);
    {
        let admission = world.admission();
        admission.set_deferred(0, true);
        admission.set_deferred(1, true);
    }
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let abort_world = Arc::clone(&world);
    let front = std::thread::spawn(move || {
        run_continuous(listener, Vec::new(), world, 8, 8, Duration::ZERO, 1)
    });
    let (tx, replies) = std::sync::mpsc::channel();
    for _ in 0..2 {
        let mut client = send_front_request(
            address,
            "POST /v1/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n\
             Content-Length: 2\r\nConnection: close\r\n\r\n{}",
        );
        let tx = tx.clone();
        std::thread::spawn(move || {
            let mut raw = String::new();
            client.read_to_string(&mut raw).expect("a complete reply");
            let _ = tx.send(raw);
        });
    }
    drop(tx);
    let full = replies
        .recv_timeout(Duration::from_secs(10))
        .expect("a full queue");
    assert!(full.starts_with("HTTP/1.1 429"), "{full}");
    abort_world.abort_in_wave(1, 9, "wave 9 failed: fake rank failure");

    let raw = replies
        .recv_timeout(Duration::from_secs(10))
        .expect("the abort answers the other, queued lane");
    assert_retryable_abort(&raw);
    let (_, body) = raw.split_once("\r\n\r\n").expect("a head block");
    let refusal: serde_json::Value = serde_json::from_str(body).expect("refusal JSON");
    assert_eq!(refusal["error"]["code"], "rank_world_aborted", "{body}");
    assert!(
        refusal["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("fake rank failure")),
        "{body}"
    );

    let result = front.join().expect("the continuous front thread");
    assert!(result.is_err(), "the front still returns the abort");
}

/// A wave-mode front that stops because a rank failed must return the
/// abort, not `Ok(())`. `main` maps `Ok` to exit status 0; the #360 §4
/// replay showed exactly that silent death (`exit code 0`, then 4,105
/// connection failures). On the base this test fails because `run_wave`
/// returns `Ok(())` after the accept loop sees the abort.
#[test]
pub(super) fn a_wave_front_returns_the_world_abort_instead_of_exiting_zero() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let abort_world = Arc::clone(&world);
    let front = std::thread::spawn(move || {
        run_wave(
            listener,
            Vec::new(),
            world,
            8,
            8,
            crate::world_proxy::GatherPolicy {
                settle: std::time::Duration::ZERO,
                mode: crate::admission::SettleMode::Adaptive,
                quiet_gap: WAVE_QUIET_GAP,
                cap: WAVE_GATHER_CAP,
            },
        )
    });
    await_serving_front(address);
    abort_world.abort(1, "fake rank failure");
    let result = front.join().expect("the wave front thread");
    let error = result.expect_err("a stopped wave front must not return Ok");
    assert!(
        format!("{error:#}").contains("fake rank failure"),
        "the exit must name the abort: {error:#}"
    );
    assert!(
        abort_world.abort_reason().is_some(),
        "the abort stays recorded"
    );
}

/// The failed-health window after a world abort (david/ember#998, step 3).
///
/// Before this change the accept loop broke at the abort flag and dropped the
/// listener: a probe that raced the exit got ECONNREFUSED, and an
/// already-accepted `/health` had no `state` field at all. The front now keeps
/// serving for a bounded window: `GET /health` is a `503` with
/// `"state":"failed"`, the reason and the structured wave; `HEAD /health` is
/// the same status without a body. The probes are fully written before the
/// accept loop starts; the test window closes on an empty backlog.
#[test]
pub(super) fn an_aborted_wave_front_serves_failed_health_before_it_exits() {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap();
    let world = RankWorld::new(world_gpus(2)).unwrap();
    world.abort_in_wave(2, 7, "wave 7 failed: fake rank failure");
    let get = send_front_request(address, "GET /health HTTP/1.1\r\nHost: test\r\n\r\n");
    let head_probe = send_front_request(address, "HEAD /health HTTP/1.1\r\nHost: test\r\n\r\n");
    let post = send_front_request(
        address,
        "POST /v1/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n\
         Content-Length: 2\r\nConnection: close\r\n\r\n{}",
    );
    let (tx, _rx) = std::sync::mpsc::channel();
    accept_loop(
        listener,
        Vec::new(),
        Arc::clone(&world),
        IncomingSink::Unbounded(tx),
        None,
        Arc::new(AcceptedConnections {
            failed_window_queued_only: true,
            ..Default::default()
        }),
    );

    let raw = read_client(get);
    let (head, body) = raw.split_once("\r\n\r\n").expect("a head block");
    assert!(head.starts_with("HTTP/1.1 503"), "{head}");
    let health: serde_json::Value = serde_json::from_str(body).expect("health JSON");
    assert_eq!(health["state"], "failed", "{body}");
    assert_eq!(health["status"], "failed", "{body}");
    assert_eq!(health["wave"], 7, "{body}");
    assert_eq!(
        health["reason"], "rank 2: wave 7 failed: fake rank failure",
        "{body}"
    );
    assert_eq!(health["error"]["code"], "rank_world_aborted", "{body}");
    assert_eq!(health["error"]["type"], "rank_world_error", "{body}");
    assert_eq!(health["retry_after_s"], 0, "{body}");

    let raw = read_client(head_probe);
    let (head, body) = raw.split_once("\r\n\r\n").expect("a HEAD head block");
    assert!(head.starts_with("HTTP/1.1 503"), "{head}");
    assert!(body.is_empty(), "a HEAD carries no body: {body:?}");

    // A new non-health connection in the same window is the retryable world
    // abort, never a reset: the client learns to retry against the
    // replacement instead of treating the failure as permanent.
    let raw = read_client(post);
    assert_retryable_abort(&raw);
    assert!(raw.contains("rank_world_aborted"), "{raw}");

    assert_eq!(world.abort_wave(), Some(7));
}

/// A stale boundary refuses only the join lanes it settled. The front must
/// publish one typed 500 for that lane even though the fake rank answered
/// 200: the refusal is the cohort's decision, not a per-rank capacity
/// difference, and the running cohort is untouched.
#[test]
pub(super) fn a_refused_stale_join_is_published_as_a_typed_500() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let port = lane_echo_rank(Arc::clone(&seen), "aa");
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let admission = world.admission();
    admission.announce_initial(1, 0, &[]).unwrap();
    admission.enter_wave(0, 1).unwrap();
    admission.set_live(0, 1);
    let local = std::collections::BTreeSet::new();
    let at_five = admission
        .boundary(0, 5, 8, &local, Default::default())
        .unwrap();
    assert!(at_five.stale.is_none());
    assert!(admission.announce_join(2, 1, &[false]));
    let key = crate::continuous::LaneKey::new(2, 0);
    let held: std::collections::BTreeSet<_> = [key].into_iter().collect();
    let stale = admission
        .boundary(0, 0, 8, &held, Default::default())
        .unwrap();
    assert_eq!(stale.stale.as_ref().map(|stale| stale.resume), Some(6));
    assert_eq!(
        admission.refusal(key).as_deref(),
        Some(
            "admission boundary moved past this join (requested step 0, world at step 6); \
                 the running cohort continued"
        )
    );
    let (wave, mut clients) = wave_clients(1);
    dispatch_wave_continuous(
        wave,
        &[port],
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("a refused join is not a dispatch error");
    let response = read_client(clients.pop().expect("one client"));
    assert!(response.starts_with("HTTP/1.1 500"), "{response}");
    assert!(response.contains("admission_boundary_stale"), "{response}");
    assert!(
        world.abort_reason().is_none(),
        "the running cohort must stay alive"
    );
}

/// A continuous cohort is tagged even when it has one lane: the rank must
/// route it through `take_queued_wave`, because an untagged one-lane job
/// takes the serial single path and can never join a running wave.
#[test]
pub(super) fn a_continuous_one_lane_wave_is_tagged_for_the_rank() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let port = lane_echo_rank(Arc::clone(&seen), "aa");
    let world = RankWorld::new(world_gpus(1)).unwrap();
    let admission = world.admission();
    let request = Request {
        method: "POST".into(),
        path: "/v1/completions".into(),
        headers: Vec::new(),
        body: b"{}".to_vec(),
        stream: false,
        body_affinity_hash: None,
        body_content_prefixes: None,
    };
    let responses = send_wave_continuous(port, std::slice::from_ref(&request), 77, &admission)
        .expect("one tagged lane");
    assert_eq!(responses.len(), 1);
    assert!(responses[0].is_some());
    assert_eq!(*seen.lock().unwrap(), vec![(77, 0, 1)]);
}

/// The continuous dispatcher writes a join cohort to every rank and
/// publishes each lane only after the ranks agree. It does not wait for a
/// previous wave: the caller announced this cohort as a join first.
#[test]
pub(super) fn a_continuous_join_cohort_reaches_every_rank_and_publishes() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let world = RankWorld::new(world_gpus(2)).unwrap();
    let admission = world.admission();
    admission.announce_initial(1, 0, &[]).unwrap();
    std::thread::scope(|scope| {
        let entering = scope.spawn(|| admission.enter_wave(0, 1));
        admission.enter_wave(1, 1).unwrap();
        entering.join().unwrap().unwrap();
    });
    admission.set_live(0, 1);
    admission.set_live(1, 1);
    let (wave, mut clients) = wave_clients(2);
    assert_eq!(
        admission.announce_cohort(2, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Join
    );
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        2,
        crate::continuous::CohortKind::Join,
    )
    .expect("continuous dispatch");
    for (lane, client) in clients.drain(..).enumerate() {
        let response = read_client(client);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response.ends_with(&format!("{{\"lane\":{lane}}}")),
            "{response}"
        );
    }
    for seen in [&seen0, &seen1] {
        let seen = seen.lock().unwrap();
        assert_eq!(*seen, vec![(2, 0, 2), (2, 1, 2)]);
    }
    assert!(world.abort_reason().is_none());
}

/// The four-rank metadata-only case. Rank 3 renders a different
/// unnormalised `model` on one lane while every rank's cohort record
/// (computed from the same committed rows) agrees, so the lane gets one
/// typed 502, its sibling publishes, and the world survives: an initial
/// cohort classifies a decoded difference on its own lane records.
#[test]
pub(super) fn a_four_rank_initial_metadata_only_difference_costs_one_lane() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const MODEL_ONLY: &str = "{\"id\":\"cmpl-ember-aa\",\"model\":\"other-model\",\
                                  \"choices\":[{\"text\":\" OK\"}]}";
    let ports = [
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, None, &[1, 2, 3], "aa").0,
        rows_rank(OK, Some((MODEL_ONLY, 1)), &[1, 2, 3], "aa").0,
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(
        responses[0].starts_with("HTTP/1.1 200"),
        "the agreeing lane publishes: {}",
        responses[0]
    );
    assert!(responses[0].ends_with(OK), "{}", responses[0]);
    assert!(
        responses[1].starts_with("HTTP/1.1 502"),
        "the differing lane is answered typed: {}",
        responses[1]
    );
    assert!(
        responses[1].contains("rank_world_disagrees"),
        "{}",
        responses[1]
    );
    assert!(
        !responses[1].ends_with(MODEL_ONLY),
        "the differing lane publishes no body: {}",
        responses[1]
    );
    assert!(
        world.abort_reason().is_none(),
        "a metadata-only difference must leave the world up: {:?}",
        world.abort_reason()
    );
}

/// A cohort with no exact lane record still classifies a metadata-only
/// difference on the body whitelist, exactly as a join does: one lane 502,
/// the sibling publishes, the world stays up. An inexact record is not
/// evidence of a disagreement, so nothing aborts on its absence.
#[test]
pub(super) fn a_four_rank_initial_metadata_difference_without_an_exact_record_keeps_the_world_up() {
    const OK: &str = "{\"id\":\"cmpl-ember-aa\",\"choices\":[{\"text\":\" OK\"}]}";
    const MODEL_ONLY: &str = "{\"id\":\"cmpl-ember-aa\",\"model\":\"other-model\",\
                                  \"choices\":[{\"text\":\" OK\"}]}";
    let ports = [
        rows_rank_with_exact(OK, None, &[1], "aa", false).0,
        rows_rank_with_exact(OK, None, &[1], "aa", false).0,
        rows_rank_with_exact(OK, None, &[1], "aa", false).0,
        rows_rank_with_exact(OK, Some((MODEL_ONLY, 1)), &[1], "aa", false).0,
    ];
    let world = RankWorld::new(world_gpus(4)).unwrap();
    let admission = world.admission();
    assert_eq!(
        admission.announce_cohort(1, 2, &[false, false]).unwrap(),
        crate::continuous::CohortKind::Initial
    );
    let (wave, clients) = wave_clients(2);
    dispatch_wave_continuous(
        wave,
        &ports,
        &world,
        &admission,
        1,
        crate::continuous::CohortKind::Initial,
    )
    .expect("continuous dispatch");
    let responses: Vec<String> = clients.into_iter().map(read_client).collect();
    assert!(
        responses[0].starts_with("HTTP/1.1 200"),
        "the agreeing lane publishes: {}",
        responses[0]
    );
    assert!(
        responses[1].starts_with("HTTP/1.1 502"),
        "the differing lane is answered typed: {}",
        responses[1]
    );
    assert!(
        responses[1].contains("rank_world_disagrees"),
        "{}",
        responses[1]
    );
    assert!(
        responses[1].contains("fallback compared the bodies"),
        "the 502 names the body gate: {}",
        responses[1]
    );
    assert!(
        world.abort_reason().is_none(),
        "an inexact record must not abort the world: {:?}",
        world.abort_reason()
    );
}
