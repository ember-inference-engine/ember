use super::*;
use crate::admission::SettleMode;
use crate::world_proxy::admission::ClientStream;
use crate::world_proxy::wire::Request;
use crate::world_proxy::TestSink;
use std::net::{TcpListener, TcpStream};
use std::time::Duration;

fn make_incoming(path: &str, session: &str, body: &str) -> Incoming {
    Incoming {
        stream: ClientStream::Sink(TestSink::default()),
        request: Request {
            method: "POST".into(),
            path: path.into(),
            headers: vec![("X-Session-Id".into(), session.into())],
            body: body.as_bytes().to_vec(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
        head_at: Instant::now(),
        _lane: crate::serve::drain::Lane::untracked(),
        capture: None,
    }
}

fn make_tcp_incoming(stream: TcpStream, session: &str) -> Incoming {
    Incoming {
        stream: ClientStream::tcp(stream, false),
        request: Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![("X-Session-Id".into(), session.into())],
            body: br#"{"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
        head_at: Instant::now(),
        _lane: crate::serve::drain::Lane::untracked(),
        capture: None,
    }
}

fn zero_gather() -> GatherPolicy {
    GatherPolicy {
        settle: Duration::ZERO,
        mode: SettleMode::Adaptive,
        quiet_gap: Duration::ZERO,
        cap: Duration::ZERO,
    }
}

fn session_hash(session: &str) -> u64 {
    let incoming = make_incoming("/v1/chat/completions", session, "{}");
    request_affinity_hash(&incoming.request).expect("session header yields affinity hash")
}

fn session_label(item: &Incoming) -> &str {
    item.request
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("x-session-id"))
        .map(|(_, v)| v.as_str())
        .unwrap_or("")
}

#[test]
fn warm_session_tracker_bounds_capacity_and_evicts_oldest() {
    let tracker = WarmSessionTracker::with_capacity(4);
    assert!(tracker.is_empty());
    for h in 1..=4u64 {
        tracker.mark_warm(h);
    }
    assert!(!tracker.is_empty());
    assert_eq!(tracker.len(), 4);
    for h in 1..=4u64 {
        assert!(tracker.is_warm(h));
    }

    // Refreshing `1` after advancing tick past refresh_window keeps `1` alive when `5` arrives,
    // evicting `2` (now oldest) instead.
    tracker.mark_warm(1);
    tracker.mark_warm(5);
    assert_eq!(tracker.len(), 4);
    assert!(tracker.is_warm(1), "refreshed entry 1 must stay warm");
    assert!(
        !tracker.is_warm(2),
        "oldest unrefreshed entry 2 must evict at cap=4"
    );
    assert!(tracker.is_warm(5));

    // Burst of 100 distinct hashes never exceeds capacity.
    for h in 100..200u64 {
        tracker.mark_warm(h);
        assert!(tracker.len() <= 4);
    }
    assert!(tracker.is_warm(199));
    assert!(!tracker.is_warm(100));
}

#[test]
fn dp_ep_queue_preserves_fifo_when_cold_or_uncontested() {
    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
    let heads = HeadArrivals::default();

    // Cold ramp (`tracker.is_empty()`): strict FIFO even under contention (`width = 2`, 5 queued).
    for i in 0..5 {
        tx.try_push(make_incoming(
            "/v1/chat/completions",
            &format!("cold-{i}"),
            "{}",
        ))
        .ok()
        .expect("push cold");
    }
    let w1 = queue
        .collect_continuous_wave(2, || 0, || true, || false, &heads, zero_gather())
        .expect("wave 1");
    let names1: Vec<&str> = w1.iter().map(session_label).collect();
    assert_eq!(names1, vec!["cold-0", "cold-1"]);

    // Uncontested (`entries.len() <= width`): strict FIFO even when warm sessions exist.
    tracker.mark_warm(session_hash("cold-4"));
    let w2 = queue
        .collect_continuous_wave(4, || 0, || true, || false, &heads, zero_gather())
        .expect("wave 2");
    let names2: Vec<&str> = w2.iter().map(session_label).collect();
    assert_eq!(names2, vec!["cold-2", "cold-3", "cold-4"]);
}

#[test]
fn dp_ep_queue_prioritizes_warm_continuations_with_bounded_anti_starvation() {
    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    for i in 0..6 {
        tracker.mark_warm(session_hash(&format!("warm-{i}")));
    }
    let (tx, queue) = DpEpAdmissionQueue::new(32, Arc::clone(&tracker));
    let heads = HeadArrivals::default();

    // Enqueue 3 cold Turn-0 arrivals ahead of 6 returning warm continuations.
    for i in 0..3 {
        tx.try_push(make_incoming(
            "/v1/chat/completions",
            &format!("cold-{i}"),
            "{}",
        ))
        .ok()
        .expect("push cold");
    }
    for i in 0..6 {
        tx.try_push(make_incoming(
            "/v1/chat/completions",
            &format!("warm-{i}"),
            "{}",
        ))
        .ok()
        .expect("push warm");
    }

    // Drain 1 slot at a time (`fleet_capacity = 4, inflight = 3 -> width = 1`).
    let mut order = Vec::new();
    for _ in 0..9 {
        let w = queue
            .collect_continuous_wave(4, || 3, || true, || false, &heads, zero_gather())
            .expect("admitted");
        assert_eq!(w.len(), 1);
        order.push(session_label(&w[0]).to_string());
    }

    // At most `WARM_ADMISSION_BURST_CAP` (4) warm continuations may bypass `cold-0`,
    // then `cold-0` is unconditionally admitted and the burst cap resets.
    assert_eq!(
        order,
        vec![
            "warm-0", "warm-1", "warm-2", "warm-3", "cold-0", "warm-4", "warm-5", "cold-1",
            "cold-2"
        ]
    );
}

#[test]
fn dp_ep_queue_prunes_closed_clients_before_queue_full_and_keeps_live_bound() {
    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    let (tx, queue) = DpEpAdmissionQueue::new(4, Arc::clone(&tracker));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let mut clients = Vec::new();
    let mut servers = Vec::new();
    for _ in 0..6 {
        let c = TcpStream::connect(addr).unwrap();
        let (s, _) = listener.accept().unwrap();
        clients.push(c);
        servers.push(s);
    }

    // Fill `max_queue = 4` with live clients.
    for i in 0..4 {
        let s = servers.remove(0);
        tx.try_push(make_tcp_incoming(s, &format!("s-{i}")))
            .ok()
            .expect("queue has space");
    }
    assert_eq!(queue.len(), 4);

    // 5th live client must be refused (`429 queue_full`) while all 4 are alive.
    let s4 = servers.remove(0);
    let rejected = tx
        .try_push(make_tcp_incoming(s4, "s-4"))
        .expect_err("live full queue must refuse");
    assert_eq!(session_label(&rejected), "s-4");

    // Close clients 0 and 2 while queued.
    let _closed_0 = clients.remove(0);
    let _closed_2 = clients.remove(1);
    drop(_closed_0);
    drop(_closed_2);
    // Wait until kernel delivers TCP FIN so `peer_closed` observes both dead sockets.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        let remaining_if_pruned = {
            let state = queue.state.lock().unwrap();
            state
                .entries
                .iter()
                .filter(|e| !e.stream.peer_closed())
                .count()
        };
        if remaining_if_pruned == 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    // Now pushing 2 new healthy clients succeeds by pruning the 2 dead sockets first!
    tx.try_push(*rejected)
        .ok()
        .expect("dead sockets must be pruned before returning queue_full");
    let s5 = servers.remove(0);
    tx.try_push(make_tcp_incoming(s5, "s-5"))
        .ok()
        .expect("second pruned slot accepts live client");
    assert_eq!(queue.len(), 4);

    // Pop wave of width 4 and verify only the 4 live clients remain.
    let heads = HeadArrivals::default();
    let wave = queue
        .collect_continuous_wave(4, || 0, || true, || false, &heads, zero_gather())
        .expect("wave");
    let labels: Vec<&str> = wave.iter().map(session_label).collect();
    assert_eq!(labels, vec!["s-1", "s-3", "s-4", "s-5"]);
    drop(clients);
}

#[test]
fn dp_ep_queue_preserves_same_path_grouping_under_priority_selection() {
    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    tracker.mark_warm(session_hash("warm-msg"));
    tracker.mark_warm(session_hash("warm-chat"));

    let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
    let heads = HeadArrivals::default();

    tx.try_push(make_incoming("/v1/chat/completions", "cold-chat", "{}"))
        .ok()
        .unwrap();
    tx.try_push(make_incoming("/v1/messages", "warm-msg", "{}"))
        .ok()
        .unwrap();
    tx.try_push(make_incoming("/v1/chat/completions", "warm-chat", "{}"))
        .ok()
        .unwrap();
    tx.try_push(make_incoming("/v1/messages", "cold-msg", "{}"))
        .ok()
        .unwrap();

    // Contested width=2: first selected is `warm-msg` (`/v1/messages`), so
    // wave 1 takes only `/v1/messages` items (`warm-msg`, `cold-msg`).
    let w1 = queue
        .collect_continuous_wave(4, || 2, || true, || false, &heads, zero_gather())
        .expect("messages wave");
    assert!(w1.iter().all(|i| i.request.path == "/v1/messages"));
    let labels1: Vec<&str> = w1.iter().map(session_label).collect();
    assert_eq!(labels1, vec!["warm-msg", "cold-msg"]);

    // Remaining `/v1/chat/completions` items admit cleanly on wave 2.
    let w2 = queue
        .collect_continuous_wave(4, || 2, || true, || false, &heads, zero_gather())
        .expect("chat wave");
    assert!(w2.iter().all(|i| i.request.path == "/v1/chat/completions"));
    let labels2: Vec<&str> = w2.iter().map(session_label).collect();
    assert_eq!(labels2, vec!["cold-chat", "warm-chat"]);
}

#[test]
fn dp_ep_queue_disconnects_cleanly_when_all_senders_drop() {
    let tracker = Arc::new(WarmSessionTracker::with_capacity(16));
    let (tx, queue) = DpEpAdmissionQueue::new(8, tracker);
    let tx2 = tx.clone();
    tx.try_push(make_incoming("/v1/chat/completions", "one", "{}"))
        .ok()
        .unwrap();
    drop(tx);
    drop(tx2);

    let heads = HeadArrivals::default();
    let w1 = queue
        .collect_continuous_wave(4, || 0, || true, || false, &heads, zero_gather())
        .expect("queued item drains before disconnect");
    assert_eq!(w1.len(), 1);
    assert!(
        queue
            .collect_continuous_wave(4, || 0, || true, || false, &heads, zero_gather())
            .is_none(),
        "empty disconnected queue must return None"
    );
}

#[test]
fn dp_ep_queue_reduces_warm_queue_wait_under_saturated_cold_churn_while_bounding_cold_wait() {
    // Deterministic saturated admission model matching continuous 15% cold-arrival
    // churn bursts at C256 / C512 / C1024 / C2048: a burst of cold Turn-0 sessions
    // arrives ahead of returning warm continuations while fleet slots free steadily
    // (`width` slots/tick). Compare FIFO vs `DpEpAdmissionQueue`.
    for (label, cold_burst, warm_burst, width) in [
        ("C256-churn", 32usize, 64usize, 4usize),
        ("C512-churn", 64, 128, 8),
        ("C1024-churn", 128, 256, 16),
        ("C2048-churn", 256, 512, 32),
    ] {
        let total = cold_burst + warm_burst;
        let tracker = Arc::new(WarmSessionTracker::with_capacity(warm_burst * 2));
        for w in 0..warm_burst {
            tracker.mark_warm(session_hash(&format!("warm-{w}")));
        }
        let (tx, queue) = DpEpAdmissionQueue::new(total, Arc::clone(&tracker));
        let heads = HeadArrivals::default();

        for c in 0..cold_burst {
            tx.try_push(make_incoming(
                "/v1/chat/completions",
                &format!("cold-{c}"),
                "{}",
            ))
            .ok()
            .unwrap();
        }
        for w in 0..warm_burst {
            tx.try_push(make_incoming(
                "/v1/chat/completions",
                &format!("warm-{w}"),
                "{}",
            ))
            .ok()
            .unwrap();
        }

        let mut warm_pos_prio = Vec::with_capacity(warm_burst);
        let mut cold_pos_prio = Vec::with_capacity(cold_burst);
        let mut admitted = 0usize;
        while admitted < total {
            let wave = queue
                .collect_continuous_wave(
                    width * 2,
                    || width,
                    || true,
                    || false,
                    &heads,
                    zero_gather(),
                )
                .expect("wave");
            for item in &wave {
                if session_label(item).starts_with("warm-") {
                    warm_pos_prio.push(admitted);
                } else {
                    cold_pos_prio.push(admitted);
                }
                admitted += 1;
            }
        }

        // Measure an actual plain-FIFO queue draining the exact same workload
        // in batches of `width` (rather than an arithmetic model).
        let mut fifo_entries: VecDeque<Incoming> = VecDeque::with_capacity(total);
        for c in 0..cold_burst {
            fifo_entries.push_back(make_incoming(
                "/v1/chat/completions",
                &format!("cold-{c}"),
                "{}",
            ));
        }
        for w in 0..warm_burst {
            fifo_entries.push_back(make_incoming(
                "/v1/chat/completions",
                &format!("warm-{w}"),
                "{}",
            ));
        }
        let mut warm_pos_fifo = Vec::with_capacity(warm_burst);
        let mut fifo_admitted = 0usize;
        while !fifo_entries.is_empty() {
            for _ in 0..width {
                let Some(item) = fifo_entries.pop_front() else {
                    break;
                };
                if session_label(&item).starts_with("warm-") {
                    warm_pos_fifo.push(fifo_admitted);
                }
                fifo_admitted += 1;
            }
        }
        assert_eq!(fifo_admitted, total);
        assert_eq!(warm_pos_fifo.len(), warm_burst);

        let fifo_warm_p50 = warm_pos_fifo[warm_burst / 2];
        let fifo_warm_p95 = warm_pos_fifo[(warm_burst * 95) / 100];
        let prio_warm_p50 = warm_pos_prio[warm_burst / 2];
        let prio_warm_p95 = warm_pos_prio[(warm_burst * 95) / 100];
        let prio_cold_first = cold_pos_prio[0];
        let prio_cold_max = *cold_pos_prio.last().unwrap();

        assert!(
            prio_warm_p50 < fifo_warm_p50,
            "{label}: warm p50 wait position must improve ({prio_warm_p50} vs measured FIFO {fifo_warm_p50})"
        );
        assert_eq!(
            prio_cold_first, WARM_ADMISSION_BURST_CAP,
            "{label}: oldest cold arrival must admit right after WARM_ADMISSION_BURST_CAP warm bypasses"
        );
        assert!(
            prio_cold_max < total,
            "{label}: every cold arrival must complete within the drained queue"
        );
        eprintln!(
            "[dp_ep_queue_ab] {label}: warm_pos p50={prio_warm_p50} (measured FIFO {fifo_warm_p50}), \
             p95={prio_warm_p95} (measured FIFO {fifo_warm_p95}), cold_first={prio_cold_first}, cold_max={prio_cold_max}"
        );
    }
}

#[test]
fn warm_session_tracker_ring_stays_strictly_bounded_under_fixed_session_refreshes() {
    // Reproduces #2234 rev=8649 Note [2]: cap=8 filled with 8 hashes, hash 1
    // retires pinned at the front while hashes 2..=8 refresh 20,000 times.
    let tracker = WarmSessionTracker::with_capacity(8);
    for h in 1..=8u64 {
        tracker.mark_warm(h);
    }
    for step in 0..20_000u64 {
        let h = 2 + (step % 7);
        tracker.mark_warm(h);
        assert!(
            tracker.ring_len() <= 16,
            "ring_len {} exceeded 2*cap at step {step}",
            tracker.ring_len()
        );
        assert_eq!(tracker.len(), 8);
    }
    // Hash 1 remained live at the front until a 9th distinct hash arrives,
    // when hash 1 (oldest LRU) evicts cleanly.
    assert!(tracker.is_warm(1));
    tracker.mark_warm(9);
    assert_eq!(tracker.len(), 8);
    assert!(!tracker.is_warm(1));
    assert!(tracker.is_warm(9));
    assert!(tracker.ring_len() <= 16);
}

#[test]
fn is_http_2xx_response_head_accepts_only_2xx_status_lines() {
    assert!(is_http_2xx_response_head(b"HTTP/1.1 200 OK\r"));
    assert!(is_http_2xx_response_head(b"HTTP/1.0 200 OK\r"));
    assert!(is_http_2xx_response_head(b"HTTP/1.1 201 Cre"));
    assert!(!is_http_2xx_response_head(b"HTTP/1.1 400 Bad"));
    assert!(!is_http_2xx_response_head(b"HTTP/1.1 429 Too"));
    assert!(!is_http_2xx_response_head(b"HTTP/1.1 500 Int"));
    assert!(!is_http_2xx_response_head(b"HTTP/1.1 503 Ser"));
    assert!(!is_http_2xx_response_head(b"HTTP/1.1 20"));
    assert!(!is_http_2xx_response_head(b""));
}

#[test]
fn dp_ep_queue_prioritizes_headerless_append_only_multiturn_continuation() {
    // #2234 rev=8649 Note [4]: real multi-turn chat body without `X-Session-Id`
    // where Turn 2 appends assistant + follow-up user messages onto Turn 0.
    let make_headerless = |body: &str| Incoming {
        stream: ClientStream::Sink(TestSink::default()),
        request: Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: Vec::new(),
            body: body.as_bytes().to_vec(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
        head_at: Instant::now(),
        _lane: crate::serve::drain::Lane::untracked(),
        capture: None,
    };

    let turn0_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are a coding agent working on ember."},{"role":"user","content":"Inspect session cache eviction."}]}"#;
    let turn2_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are a coding agent working on ember."},{"role":"user","content":"Inspect session cache eviction."},{"role":"assistant","content":"Checking serve/cache/eviction.rs now."},{"role":"user","content":"Now write a regression test for dense rings."}]}"#;
    let cold_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are a coding agent working on ember."},{"role":"user","content":"Brand new cold session question."}]}"#;

    let turn0 = make_headerless(turn0_body);
    let turn2 = make_headerless(turn2_body);
    let cold = make_headerless(cold_body);

    let h0 = request_affinity_hash(&turn0.request).expect("turn0 affinity hash");
    let h2 = request_affinity_hash(&turn2.request).expect("turn2 affinity hash");
    let hc = request_affinity_hash(&cold.request).expect("cold affinity hash");
    assert_eq!(
        h0, h2,
        "append-only Turn 2 body must keep Turn 0's prefix affinity hash without X-Session-Id"
    );
    assert_ne!(
        h0, hc,
        "distinct cold first-user turn must hash differently"
    );

    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    tracker.mark_warm(h0);
    let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
    let heads = HeadArrivals::default();

    // Enqueue cold Turn-0 strictly before headerless append-only Turn-2.
    tx.try_push(cold).ok().expect("push cold");
    tx.try_push(turn2).ok().expect("push turn2");

    // Contested width=1 must prioritize Turn-2 ahead of the older cold arrival.
    let w1 = queue
        .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
        .expect("first wave");
    assert_eq!(w1.len(), 1);
    assert_eq!(w1[0].request.body, turn2_body.as_bytes());
    let w2 = queue
        .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
        .expect("second wave");
    assert_eq!(w2.len(), 1);
    assert_eq!(w2[0].request.body, cold_body.as_bytes());
}

#[test]
fn dp_ep_queue_bounded_prune_sweeps_deep_queue_across_rotating_cursor() {
    // #2234 rev=8649 Note [3]: with a deep queue (`> PRUNE_SCAN_BUDGET`), a dead
    // socket sitting past index `PRUNE_SCAN_BUDGET` is still reaped cleanly via
    // rotating cursor sweeps and never admitted on pop.
    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    let depth = PRUNE_SCAN_BUDGET * 2 + 4;
    let (tx, queue) = DpEpAdmissionQueue::new(depth, Arc::clone(&tracker));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let client_dead = TcpStream::connect(addr).unwrap();
    let (server_dead, _) = listener.accept().unwrap();

    for i in 0..(depth - 1) {
        tx.try_push(make_incoming(
            "/v1/chat/completions",
            &format!("live-{i}"),
            "{}",
        ))
        .ok()
        .expect("push live");
    }
    tx.try_push(make_tcp_incoming(server_dead, "deep-dead"))
        .ok()
        .expect("push deep dead");
    assert_eq!(queue.len(), depth);

    drop(client_dead);
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut total_pruned = 0usize;
    while total_pruned == 0 && Instant::now() < deadline {
        total_pruned += queue.prune_closed();
        if total_pruned == 0 {
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    assert_eq!(
        total_pruned, 1,
        "rotating bounded prune cursor must reap dead socket past PRUNE_SCAN_BUDGET"
    );
    assert_eq!(queue.len(), depth - 1);
}

#[test]
fn reply_completeness_tracker_matches_protocol_framing_and_rejects_truncated_2xx() {
    let check_chunks = |path: &str, wire: &[u8], expected: bool| {
        // Whole buffer in one chunk.
        let mut whole = ReplyCompletenessTracker::new(path);
        whole.feed(wire);
        assert_eq!(
            whole.is_complete(),
            expected,
            "whole-chunk mismatch on {path}"
        );
        // 1-byte chunks to exercise every header/delimiter/boundary split.
        let mut bytewise = ReplyCompletenessTracker::new(path);
        for b in wire.chunks(1) {
            bytewise.feed(b);
        }
        assert_eq!(
            bytewise.is_complete(),
            expected,
            "bytewise mismatch on {path}"
        );
    };

    // Content-Length: complete vs short vs empty vs non-2xx.
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}",
        true,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{}",
        false,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n",
        false,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\n\r\n{}",
        false,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{}",
        false,
    );

    // Chat SSE (`data: [DONE]\n\n`).
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"a\":1}\n\ndata: [DONE]\n\n",
        true,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\n",
        false,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"a\":1}\n\n",
        false,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\n\njunk",
        false,
    );

    // Anthropic Messages SSE (`event: message_stop`).
    check_chunks(
        "/v1/messages",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: content_block_delta\ndata: {}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        true,
    );
    check_chunks(
        "/v1/messages",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: content_block_delta\ndata: {}\n\n",
        false,
    );

    // Responses SSE (`event: response.completed` with >64-byte payload).
    let big_responses = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: response.completed\ndata: {{\"pad\":\"{}\"}}\n\n",
        "x".repeat(200)
    );
    check_chunks("/v1/responses", big_responses.as_bytes(), true);
    check_chunks(
        "/v1/responses",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: response.output_text.delta\ndata: {}\n\n",
        false,
    );

    // NDJSON (normal + oversized >512B line with straddling `"done":true`).
    check_chunks(
        "/api/chat",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":false}\n{\"done\":true}\n",
        true,
    );
    check_chunks(
        "/api/chat",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":false}\n",
        false,
    );
    let long_ndjson = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{{\"pad\":\"{}\",\"done\":true}}\n",
        "y".repeat(500)
    );
    check_chunks("/api/chat", long_ndjson.as_bytes(), true);

    // Generic chunked body (standard, multi-chunk, extensions, trailers, and
    // fail-closed rejection of truncated chunk bodies ending in `0\r\n\r\n`).
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        true,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n",
        false,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4;ext=foo\r\n{\"a\"\r\n3\r\n:1}\r\n0;last=1\r\nX-Checksum: deadbeef\r\nX-Trace: ok\r\n\r\n",
        true,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\njunk",
        false,
    );
    // A truncated 16-byte chunk whose payload happens to contain `0\r\n\r\n`
    // must NOT be falsely accepted as complete.
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n10\r\nabcdef0\r\n\r\n",
        false,
    );

    // Large header blocks (> 512 B) + oversized single non-framing header line (> 256 B).
    let big_header_cl = format!(
        "HTTP/1.1 200 OK\r\nX-Trace: {}\r\nX-Extra-1: {}\r\nContent-Length: 2\r\n\r\n{{}}",
        "t".repeat(400),
        "h".repeat(200),
    );
    assert!(big_header_cl.len() > 600);
    check_chunks("/v1/chat/completions", big_header_cl.as_bytes(), true);
    let big_header_sse = format!(
        "HTTP/1.1 200 OK\r\nX-Pad-A: {}\r\nX-Pad-B: {}\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\ndata: {{\"a\":1}}\r\n\r\ndata: [DONE]\r\n\r\n",
        "a".repeat(320),
        "b".repeat(320),
    );
    check_chunks("/v1/chat/completions", big_header_sse.as_bytes(), true);

    // Conflicting / malformed Content-Length must fail closed.
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}",
        false,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Length: nope\r\n\r\n{}",
        false,
    );

    // CRLF-terminated SSE blocks across all three StreamCommit routes.
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"a\":1}\r\n\r\ndata: [DONE]\r\n\r\n",
        true,
    );
    check_chunks(
        "/v1/chat/completions",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: [DONE]\r\n\r",
        false,
    );
    check_chunks(
        "/v1/messages",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: message_stop\r\ndata: {\"type\":\"message_stop\"}\r\n\r\n",
        true,
    );
    check_chunks(
        "/v1/responses",
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\nevent: response.completed\r\ndata: {}\r\n\r\n",
        true,
    );

    // NDJSON structural edge cases: embedded strings, nested objects, duplicate
    // keys, whitespace, CRLF, trailing comma, and oversized >512 B false-positive traps.
    check_chunks(
        "/api/chat",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"content\":\"\\\"done\\\":true\",\"done\":false}\n",
        false,
    );
    check_chunks(
        "/api/chat",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"meta\":{\"done\":true},\"done\":false}\n",
        false,
    );
    check_chunks(
        "/api/chat",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":true,\"done\":false}\n",
        false,
    );
    check_chunks(
        "/api/chat",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":false,\"done\" : true}\r\n",
        true,
    );
    check_chunks(
        "/api/chat",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{\"done\":true,}\n",
        false,
    );
    let long_ndjson_trap = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{{\"pad\":\"{}\",\"text\":\"\\\"done\\\":true\",\"nested\":{{\"done\":true}},\"done\":false}}\n",
        "z".repeat(1_024)
    );
    check_chunks("/api/chat", long_ndjson_trap.as_bytes(), false);
    let long_ndjson_true = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n{{\"pad\":\"{}\",\"done\":true}}\n",
        "z".repeat(2_048)
    );
    check_chunks("/api/chat", long_ndjson_true.as_bytes(), true);
}

#[test]
fn ndjson_scanner_matches_serde_json_value_oracle_across_randomized_objects() {
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let header = b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n";
    let keys = ["msg", "done", "meta", "usage", "content", "done_reason"];
    let vals = [
        "true",
        "false",
        "null",
        "42",
        "-3.14e2",
        "\"hello\\\"done\\\":true\\\\\"",
        "{\"done\":true,\"arr\":[1,2,{\"done\":true}]}",
        "[\"\\\"done\\\":true\",{\"done\":false}]",
        "\"true\"",
    ];
    for trial in 0..500u64 {
        rng = splitmix64(rng ^ trial);
        let n_fields = (rng as usize) % 7;
        let mut line = String::from("{");
        for f in 0..n_fields {
            rng = splitmix64(rng);
            if f > 0 {
                line.push(',');
            }
            if (rng & 1) != 0 {
                line.push(' ');
            }
            let k = keys[((rng >> 2) as usize) % keys.len()];
            let v = vals[((rng >> 8) as usize) % vals.len()];
            line.push('"');
            line.push_str(k);
            line.push('"');
            if (rng & 2) != 0 {
                line.push(' ');
            }
            line.push(':');
            if (rng & 4) != 0 {
                line.push(' ');
            }
            line.push_str(v);
        }
        // Inject occasional malformed syntax to ensure fail-closed parity.
        let broken = trial % 19 == 0;
        if broken {
            match (rng >> 16) % 4 {
                0 => line.push_str(",}"),
                1 => line.push_str("} trailing"),
                2 => {} // unclosed `{`
                _ => line.push_str(",\"done\":truex}"),
            }
        } else {
            line.push('}');
        }
        let expected = serde_json::from_slice::<serde_json::Value>(line.as_bytes())
            .ok()
            .is_some_and(|v| {
                v.as_object()
                    .is_some_and(|m| m.get("done") == Some(&serde_json::Value::Bool(true)))
            });

        let mut wire = Vec::with_capacity(header.len() + line.len() + 2);
        wire.extend_from_slice(header);
        wire.extend_from_slice(line.as_bytes());
        if trial % 3 == 0 {
            wire.push(b'\r');
        }
        wire.push(b'\n');

        let mut whole = ReplyCompletenessTracker::new("/api/chat");
        whole.feed(&wire);
        assert_eq!(
            whole.is_complete(),
            expected,
            "whole-chunk NDJSON oracle mismatch trial={trial} line={line}"
        );

        let chunk_size = 1 + ((rng >> 24) as usize % 7);
        let mut chunked = ReplyCompletenessTracker::new("/api/chat");
        for chunk in wire.chunks(chunk_size) {
            chunked.feed(chunk);
        }
        assert_eq!(
            chunked.is_complete(),
            expected,
            "chunked({chunk_size}) NDJSON oracle mismatch trial={trial} line={line}"
        );
    }
}

#[test]
fn cold_ramp_mixed_route_early_exit_matches_reference_oracle_at_1024_and_with_dead_peers() {
    let paths = ["/v1/chat/completions", "/v1/messages", "/v1/responses"];
    let mut rng = 0x517C_C1B7_2722_0A95u64;

    // 1. Cold ramp (empty warm tracker) at depth=1024 with mixed routes & varying widths.
    for &(depth, width) in &[(1_024usize, 4usize), (1_024, 16), (1_024, 64), (256, 3)] {
        let tracker = WarmSessionTracker::with_capacity(2_048);
        let ref_seen: HashMap<u64, u64> = HashMap::new();
        let mut ref_entries = VecDeque::with_capacity(depth);
        let mut opt_entries = VecDeque::with_capacity(depth);
        for i in 0..depth {
            rng = splitmix64(rng);
            // Put a non-matching route at index 1..5 to guarantee the early-exit rotate_right
            // branch is exercised on every wave.
            let path = if i == 0 {
                paths[0]
            } else if i <= 3 {
                paths[1]
            } else {
                paths[(rng as usize) % paths.len()]
            };
            let sid = format!("cr-{depth}-{width}-{i}");
            ref_entries.push_back(make_incoming(path, &sid, "{}"));
            opt_entries.push_back(make_incoming(path, &sid, "{}"));
        }
        let mut ref_state = ReferenceQueueState::new(ref_entries, 0);
        let mut opt_state = QueueState::from_deque(opt_entries, 0);
        while !ref_state.entries.is_empty() {
            let mut ref_dead = Vec::new();
            let mut opt_dead = Vec::new();
            let rw =
                reference_pop_prioritized_batch(&mut ref_state, &ref_seen, width, &mut ref_dead);
            let ow = pop_prioritized_batch(&mut opt_state, &tracker, width, &mut opt_dead);
            let rl: Vec<&str> = rw.iter().map(session_label).collect();
            let ol: Vec<&str> = ow.iter().map(session_label).collect();
            assert_eq!(
                ol, rl,
                "cold-ramp wave mismatch depth={depth} width={width}"
            );
            let rr: Vec<&str> = ref_state.entries.iter().map(session_label).collect();
            let or: Vec<&str> = opt_state.entries.iter().map(session_label).collect();
            assert_eq!(
                or, rr,
                "cold-ramp remaining mismatch depth={depth} width={width}"
            );
        }
        assert!(opt_state.entries.is_empty());
    }

    // 2. Real TCP peers with dead sockets interspersed across mixed routes during cold ramp.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let n = 48usize;
    let mut live_clients_ref = Vec::new();
    let mut live_clients_opt = Vec::new();
    let mut ref_entries = VecDeque::with_capacity(n);
    let mut opt_entries = VecDeque::with_capacity(n);
    for i in 0..n {
        let dead_peer = i % 5 == 0 || i == 2;
        let path = if i == 0 {
            paths[0]
        } else if i <= 4 {
            paths[1]
        } else {
            paths[i % 2]
        };
        let label = format!("tcp-{i}");
        let c1 = std::net::TcpStream::connect(addr).unwrap();
        let (s1, _) = listener.accept().unwrap();
        let mut inc1 = make_tcp_incoming(s1, &label);
        inc1.request.path = path.to_owned();
        let c2 = std::net::TcpStream::connect(addr).unwrap();
        let (s2, _) = listener.accept().unwrap();
        let mut inc2 = make_tcp_incoming(s2, &label);
        inc2.request.path = path.to_owned();
        if dead_peer {
            drop(c1);
            drop(c2);
        } else {
            live_clients_ref.push(c1);
            live_clients_opt.push(c2);
        }
        ref_entries.push_back(inc1);
        opt_entries.push_back(inc2);
    }
    // Wait briefly for loopback FIN delivery on closed peers.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        let ready = ref_entries
            .iter()
            .enumerate()
            .all(|(i, e)| !(i % 5 == 0 || i == 2) || e.stream.peer_closed())
            && opt_entries
                .iter()
                .enumerate()
                .all(|(i, e)| !(i % 5 == 0 || i == 2) || e.stream.peer_closed());
        if ready {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let tracker = WarmSessionTracker::with_capacity(256);
    let ref_seen: HashMap<u64, u64> = HashMap::new();
    let mut ref_state = ReferenceQueueState::new(ref_entries, 0);
    let mut opt_state = QueueState::from_deque(opt_entries, 0);
    while !ref_state.entries.is_empty() {
        let mut ref_dead = Vec::new();
        let mut opt_dead = Vec::new();
        let rw = reference_pop_prioritized_batch(&mut ref_state, &ref_seen, 4, &mut ref_dead);
        let ow = pop_prioritized_batch(&mut opt_state, &tracker, 4, &mut opt_dead);
        assert_eq!(
            ow.iter().map(session_label).collect::<Vec<_>>(),
            rw.iter().map(session_label).collect::<Vec<_>>()
        );
        assert_eq!(
            opt_dead.iter().map(session_label).collect::<Vec<_>>(),
            ref_dead.iter().map(session_label).collect::<Vec<_>>()
        );
        assert_eq!(
            opt_state
                .entries
                .iter()
                .map(session_label)
                .collect::<Vec<_>>(),
            ref_state
                .entries
                .iter()
                .map(session_label)
                .collect::<Vec<_>>()
        );
    }
    drop(live_clients_ref);
    drop(live_clients_opt);
}

struct ReferenceQueueState {
    entries: VecDeque<Incoming>,
    warm_bypasses: usize,
    prune_cursor: usize,
}

impl ReferenceQueueState {
    fn new(entries: VecDeque<Incoming>, warm_bypasses: usize) -> Self {
        Self {
            entries,
            warm_bypasses,
            prune_cursor: 0,
        }
    }
}

fn reference_extract_closed_entries_bounded(
    entries: &mut VecDeque<Incoming>,
    cursor: &mut usize,
    budget: usize,
    dead: &mut Vec<Incoming>,
) {
    if entries.is_empty() || budget == 0 {
        *cursor = 0;
        return;
    }
    let mut idx = *cursor % entries.len();
    let mut probed = 0usize;
    let limit = budget.min(entries.len());
    while probed < limit && !entries.is_empty() {
        if idx >= entries.len() {
            idx = 0;
        }
        probed += 1;
        if entries[idx].stream.peer_closed() {
            if let Some(removed) = entries.remove(idx) {
                dead.push(removed);
            }
        } else {
            idx += 1;
        }
    }
    *cursor = if entries.is_empty() {
        0
    } else {
        idx % entries.len()
    };
}

fn reference_pop_first_live(
    entries: &mut VecDeque<Incoming>,
    dead: &mut Vec<Incoming>,
) -> Option<Incoming> {
    while let Some(front) = entries.pop_front() {
        if front.stream.peer_closed() {
            dead.push(front);
        } else {
            return Some(front);
        }
    }
    None
}

/// Verbatim pre-optimization `O(width * depth)` reference implementation of
/// `pop_prioritized_batch` (with `VecDeque::remove(idx)` and per-step linear
/// scans) used as an exact differential parity oracle and A/B baseline.
fn reference_pop_prioritized_batch(
    state: &mut ReferenceQueueState,
    warm_seen: &HashMap<u64, u64>,
    width: usize,
    dead: &mut Vec<Incoming>,
) -> Vec<Incoming> {
    reference_extract_closed_entries_bounded(
        &mut state.entries,
        &mut state.prune_cursor,
        PRUNE_SCAN_BUDGET,
        dead,
    );
    if state.entries.is_empty() || width == 0 {
        return Vec::new();
    }
    if state.entries.len() <= width || warm_seen.is_empty() {
        let Some(first) = reference_pop_first_live(&mut state.entries, dead) else {
            state.warm_bypasses = 0;
            return Vec::new();
        };
        let path = first.request.path.clone();
        let mut wave = Vec::with_capacity(width.min(state.entries.len() + 1));
        wave.push(first);
        let mut i = 0;
        while wave.len() < width && i < state.entries.len() {
            if state.entries[i].stream.peer_closed() {
                if let Some(removed) = state.entries.remove(i) {
                    dead.push(removed);
                }
                continue;
            }
            if state.entries[i].request.path == path {
                if let Some(item) = state.entries.remove(i) {
                    wave.push(item);
                }
            } else {
                i += 1;
            }
        }
        if state.entries.is_empty() {
            state.warm_bypasses = 0;
        }
        return wave;
    }
    let is_warm = |item: &Incoming| -> bool {
        request_affinity_hash(&item.request).is_some_and(|h| warm_seen.contains_key(&h))
    };
    let mut wave = Vec::with_capacity(width);
    let mut selected_path: Option<String> = None;
    while wave.len() < width {
        let oldest_idx = match selected_path.as_deref() {
            None => (!state.entries.is_empty()).then_some(0),
            Some(path) => state.entries.iter().position(|e| e.request.path == path),
        };
        let Some(oldest_idx) = oldest_idx else {
            break;
        };
        if state.entries[oldest_idx].stream.peer_closed() {
            if let Some(removed) = state.entries.remove(oldest_idx) {
                dead.push(removed);
            }
            continue;
        }
        let (pick_idx, is_bypass, resets_bypass) = if is_warm(&state.entries[oldest_idx]) {
            (oldest_idx, false, false)
        } else if state.warm_bypasses < WARM_ADMISSION_BURST_CAP {
            let warm_behind = state
                .entries
                .iter()
                .enumerate()
                .skip(oldest_idx + 1)
                .find(|(_, e)| {
                    selected_path
                        .as_deref()
                        .is_none_or(|path| e.request.path == path)
                        && is_warm(e)
                })
                .map(|(idx, _)| idx);
            if let Some(warm_idx) = warm_behind {
                (warm_idx, true, false)
            } else {
                (oldest_idx, false, oldest_idx == 0)
            }
        } else {
            (oldest_idx, false, oldest_idx == 0)
        };
        let item = state.entries.remove(pick_idx).unwrap();
        if pick_idx != oldest_idx && item.stream.peer_closed() {
            dead.push(item);
            continue;
        }
        if is_bypass {
            state.warm_bypasses += 1;
        } else if resets_bypass {
            state.warm_bypasses = 0;
        }
        if selected_path.is_none() {
            selected_path = Some(item.request.path.clone());
        }
        wave.push(item);
    }
    if !state.entries.iter().any(|e| !is_warm(e)) {
        state.warm_bypasses = 0;
    }
    wave
}

#[test]
fn pop_prioritized_batch_matches_reference_oracle_across_randomized_mixed_queues() {
    let paths = ["/v1/chat/completions", "/v1/messages", "/v1/responses"];
    let mut rng = 0xCAFE_BABE_1234_5678u64;

    for trial in 0..120u64 {
        rng = splitmix64(rng ^ trial);
        let depth = if trial % 20 == 0 {
            1_100 // exercises Heap fallback past INLINE_SLOT_STATE_CAP = 1024
        } else {
            4 + ((rng as usize) % 96)
        };
        let width = 1 + (((rng >> 12) as usize) % 24);
        let init_bypasses = ((rng >> 20) as usize) % (WARM_ADMISSION_BURST_CAP + 2);
        let warm_pct = ((rng >> 28) % 101) as usize;

        let tracker = WarmSessionTracker::with_capacity(2_048);
        let mut ref_seen: HashMap<u64, u64> = HashMap::new();
        let mut ref_entries = VecDeque::with_capacity(depth);
        let mut opt_entries = VecDeque::with_capacity(depth);

        for i in 0..depth {
            rng = splitmix64(rng);
            let path = paths[(rng as usize) % paths.len()];
            let is_warm = ((rng >> 8) as usize % 100) < warm_pct;
            let sid = if is_warm {
                format!("warm-{trial}-{i}")
            } else {
                format!("cold-{trial}-{i}")
            };
            let mut inc_ref = make_incoming(path, &sid, "{}");
            let h = request_affinity_hash(&inc_ref.request).unwrap();
            inc_ref.request.body_affinity_hash = Some(Some(h));
            let mut inc_opt = make_incoming(path, &sid, "{}");
            inc_opt.request.body_affinity_hash = Some(Some(h));
            if is_warm {
                tracker.mark_warm(h);
                ref_seen.insert(h, i as u64 + 1);
            }
            ref_entries.push_back(inc_ref);
            opt_entries.push_back(inc_opt);
        }

        let mut ref_state = ReferenceQueueState::new(ref_entries, init_bypasses);
        let mut opt_state = QueueState::from_deque(opt_entries, init_bypasses);

        let mut step = 0usize;
        while !ref_state.entries.is_empty() {
            let mut ref_dead = Vec::new();
            let mut opt_dead = Vec::new();
            let ref_wave =
                reference_pop_prioritized_batch(&mut ref_state, &ref_seen, width, &mut ref_dead);
            let opt_wave = pop_prioritized_batch(&mut opt_state, &tracker, width, &mut opt_dead);

            let ref_labels: Vec<&str> = ref_wave.iter().map(session_label).collect();
            let opt_labels: Vec<&str> = opt_wave.iter().map(session_label).collect();
            assert_eq!(
                opt_labels, ref_labels,
                "wave mismatch on trial={trial} step={step} depth={depth} width={width}"
            );
            assert_eq!(
                opt_state.warm_bypasses, ref_state.warm_bypasses,
                "warm_bypasses mismatch on trial={trial} step={step}"
            );
            let ref_rem: Vec<&str> = ref_state.entries.iter().map(session_label).collect();
            let opt_rem: Vec<&str> = opt_state.entries.iter().map(session_label).collect();
            assert_eq!(
                opt_rem, ref_rem,
                "remaining queue mismatch on trial={trial} step={step}"
            );
            step += 1;
        }
        assert!(opt_state.entries.is_empty());
    }
}

#[test]
#[ignore = "timed release microbenchmark: run with --release --ignored --nocapture --test-threads=1"]
fn bench_dp_ep_queue_pop_prioritized_batch_ab() {
    use std::hint::black_box;

    for &(label, depth, width, cold_prefix, iters) in &[
        ("max_queue_64_w16", 64usize, 16usize, 24usize, 4_000usize),
        ("max_queue_256_w64", 256, 64, 96, 1_500),
        ("max_queue_1024_w64", 1_024, 64, 384, 400),
        ("max_queue_1024_w256", 1_024, 256, 384, 200),
    ] {
        let tracker = WarmSessionTracker::with_capacity(4_096);
        let mut ref_seen: HashMap<u64, u64> = HashMap::new();
        let mut template: Vec<(String, u64, bool)> = Vec::with_capacity(depth);
        for i in 0..depth {
            let is_warm = i >= cold_prefix && (i % 5 != 0);
            let sid = format!("s-{i}");
            let h = session_hash(&sid);
            if is_warm {
                tracker.mark_warm(h);
                ref_seen.insert(h, i as u64 + 1);
            }
            template.push((sid, h, is_warm));
        }

        let build_queue = || -> VecDeque<Incoming> {
            template
                .iter()
                .map(|(sid, h, _)| {
                    let mut inc = make_incoming("/v1/chat/completions", sid, "{}");
                    inc.request.body_affinity_hash = Some(Some(*h));
                    inc
                })
                .collect()
        };

        let mut ref_times = [0.0f64; 3];
        let mut opt_times = [0.0f64; 3];
        for run in 0..3 {
            let mut ref_sink = 0u64;
            let mut ref_ns = 0u128;
            for _ in 0..iters {
                let mut st = ReferenceQueueState::new(build_queue(), 0);
                let mut dead = Vec::new();
                let t0 = Instant::now();
                let w = reference_pop_prioritized_batch(&mut st, &ref_seen, width, &mut dead);
                ref_ns += t0.elapsed().as_nanos();
                ref_sink ^= w.len() as u64;
                if let Some(last) = w.last() {
                    ref_sink = ref_sink
                        .wrapping_add(last.request.body_affinity_hash.flatten().unwrap_or(0));
                }
                black_box(st.entries.len());
            }
            black_box(ref_sink);
            ref_times[run] = (ref_ns as f64) / 1e3 / (iters as f64);

            let mut opt_sink = 0u64;
            let mut opt_ns = 0u128;
            for _ in 0..iters {
                let mut st = QueueState::from_deque(build_queue(), 0);
                let mut dead = Vec::new();
                let t0 = Instant::now();
                let w = pop_prioritized_batch(&mut st, &tracker, width, &mut dead);
                opt_ns += t0.elapsed().as_nanos();
                opt_sink ^= w.len() as u64;
                if let Some(last) = w.last() {
                    opt_sink = opt_sink
                        .wrapping_add(last.request.body_affinity_hash.flatten().unwrap_or(0));
                }
                black_box(st.entries.len());
            }
            black_box(opt_sink);
            assert_eq!(ref_sink, opt_sink);
            opt_times[run] = (opt_ns as f64) / 1e3 / (iters as f64);
        }
        let mut r_sorted = ref_times;
        let mut o_sorted = opt_times;
        r_sorted.sort_by(|a, b| a.total_cmp(b));
        o_sorted.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "BENCH_DP_EP_QUEUE {label}: ref_med={:.2}us opt_med={:.2}us speedup={:.2}x (runs_ref={:?} runs_opt={:?})",
            r_sorted[1],
            o_sorted[1],
            r_sorted[1] / o_sorted[1],
            ref_times,
            opt_times,
        );
    }
}

#[test]
#[ignore = "timed release microbenchmark for cold-ramp pop and zero-alloc ReplyCompletenessTracker A/B"]
fn bench_cold_ramp_pop_and_reply_tracker_ab() {
    use std::hint::black_box;

    // 1. Cold-ramp mixed-route `pop_prioritized_batch` (depth=1024, non-matching head prefix).
    for &(label, width, iters) in &[
        ("cold_ramp_1024_w4", 4usize, 2_000usize),
        ("cold_ramp_1024_w16", 16, 1_500),
        ("cold_ramp_1024_w64", 64, 1_000),
    ] {
        let depth = 1_024usize;
        let tracker = WarmSessionTracker::with_capacity(4_096);
        let template: Vec<(&'static str, String)> = (0..depth)
            .map(|i| {
                let path = if i == 0 || i > 2 {
                    "/v1/chat/completions"
                } else {
                    "/v1/messages"
                };
                (path, format!("c-{i}"))
            })
            .collect();
        let build = || -> VecDeque<Incoming> {
            template
                .iter()
                .map(|(p, sid)| make_incoming(p, sid, "{}"))
                .collect()
        };
        let mut total_ns = 0u128;
        let mut chk = 0u64;
        for _ in 0..iters {
            let mut st = QueueState::from_deque(build(), 0);
            let mut dead = Vec::new();
            let t0 = Instant::now();
            let w = pop_prioritized_batch(&mut st, &tracker, width, &mut dead);
            total_ns += t0.elapsed().as_nanos();
            chk = chk
                .rotate_left(3)
                .wrapping_add((w.len() as u64) * 31 + st.entries.len() as u64);
            black_box(&w);
        }
        let us = total_ns as f64 / 1e3 / iters as f64;
        eprintln!("COLD_RAMP_BENCH {label}: us={us:.2} chk={chk:016x}");
    }

    // 2. Streaming `ReplyCompletenessTracker` throughput (128-chunk NDJSON, SSE, chunked).
    let mut ndjson_chunks: Vec<Vec<u8>> = Vec::with_capacity(130);
    ndjson_chunks.push(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n\r\n".to_vec());
    for i in 0..127 {
        ndjson_chunks.push(
            format!(
                "{{\"model\":\"dsv41\",\"message\":{{\"role\":\"assistant\",\"content\":\"tok_{i} hello world\"}},\"done\":false}}\n"
            )
            .into_bytes(),
        );
    }
    ndjson_chunks.push(
        b"{\"model\":\"dsv41\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"eval_count\":128}\n"
            .to_vec(),
    );

    let mut sse_chunks: Vec<Vec<u8>> = Vec::with_capacity(130);
    sse_chunks.push(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n".to_vec());
    for i in 0..127 {
        sse_chunks.push(
            format!(
                "data: {{\"id\":\"c\",\"choices\":[{{\"delta\":{{\"content\":\"t{i}\"}}}}]}}\n\n"
            )
            .into_bytes(),
        );
    }
    sse_chunks.push(b"data: [DONE]\n\n".to_vec());

    let mut chunked_chunks: Vec<Vec<u8>> = Vec::with_capacity(130);
    chunked_chunks.push(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec());
    for i in 0..127 {
        let payload = format!("{{\"i\":{i},\"text\":\"payload_bytes_0123456789\"}}");
        chunked_chunks.push(format!("{:x}\r\n{payload}\r\n", payload.len()).into_bytes());
    }
    chunked_chunks.push(b"0\r\n\r\n".to_vec());

    let stream_iters = 2_000usize;
    for &(label, path, chunks) in &[
        ("reply_ndjson_128", "/api/chat", &ndjson_chunks),
        ("reply_sse_128", "/v1/chat/completions", &sse_chunks),
        ("reply_chunked_128", "/v1/chat/completions", &chunked_chunks),
    ] {
        let t0 = Instant::now();
        let mut complete_count = 0usize;
        for _ in 0..stream_iters {
            let mut tr = ReplyCompletenessTracker::new(path);
            for ch in chunks {
                tr.feed(black_box(ch));
            }
            complete_count += usize::from(tr.is_complete());
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / stream_iters as f64;
        assert_eq!(complete_count, stream_iters);
        eprintln!("REPLY_TRACKER_BENCH {label}: us={us:.2} complete={complete_count}");
    }
}

#[test]
fn dp_ep_queue_progressive_warm_tracking_eliminates_few_shot_false_warm_collisions() {
    let make_scanned = |body: &str| -> Incoming {
        let (summary, body_cache_salt) =
            super::super::json_scan::scan_request_json_with_header_and_body_salt(
                body.as_bytes(),
                None,
            );
        Incoming {
            stream: ClientStream::Sink(TestSink::default()),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                body: body.as_bytes().to_vec(),
                stream: summary.stream,
                body_affinity_hash: Some(summary.affinity_hash),
                body_content_prefixes: Some(super::super::wire::CachedBodyPrefixes {
                    content_prefixes: summary.content_prefixes,
                    has_prompt_cache_key: summary.has_prompt_cache_key,
                    has_explicit_prompt_cache_key: summary.has_explicit_prompt_cache_key,
                    continuation: summary
                        .continuation_id
                        .map(crate::serve::continuations::dispatch::Dispatch::Pending),
                    body_cache_salt,
                    body_priority_tier: summary.priority_tier,
                    continuation_prefix_tokens: 0,
                    continuation_routing_id: 0,
                }),
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        }
    };

    let turn0_a_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Few-shot example question."},{"role":"assistant","content":"Few-shot example answer."},{"role":"user","content":"Session A task."}]}"#;
    let turn1_a_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Few-shot example question."},{"role":"assistant","content":"Few-shot example answer."},{"role":"user","content":"Session A task."},{"role":"assistant","content":"Session A reply."},{"role":"user","content":"Session A follow-up."}]}"#;
    let cold_b_body = r#"{"model":"dsv41","messages":[{"role":"system","content":"You are Aider."},{"role":"user","content":"Few-shot example question."},{"role":"assistant","content":"Few-shot example answer."},{"role":"user","content":"Session B brand-new cold task."}]}"#;

    let turn0_a = make_scanned(turn0_a_body);
    let turn1_a = make_scanned(turn1_a_body);
    let cold_b = make_scanned(cold_b_body);

    // Confirm legacy affinity_hash collided here (proving why progressive tracking matters).
    assert_eq!(
        request_affinity_hash(&turn0_a.request),
        request_affinity_hash(&cold_b.request)
    );

    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    let (primary, secondary) =
        super::super::dp_ep::request_warm_mark_keys(&turn0_a.request).unwrap();
    WarmSessionMark::new_with_secondary(Arc::clone(&tracker), primary, secondary).record();

    let (tx, queue) = DpEpAdmissionQueue::new(16, Arc::clone(&tracker));
    let heads = HeadArrivals::default();
    // Enqueue cold sibling strictly before returning warm Turn-1.
    tx.try_push(cold_b).ok().expect("push cold_b");
    tx.try_push(turn1_a).ok().expect("push turn1_a");

    // Contested width=1 must admit warm Turn-1 ahead of cold sibling B.
    let w1 = queue
        .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
        .expect("first wave");
    assert_eq!(w1.len(), 1);
    assert_eq!(w1[0].request.body, turn1_a_body.as_bytes());
    let w2 = queue
        .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
        .expect("second wave");
    assert_eq!(w2.len(), 1);
    assert_eq!(w2[0].request.body, cold_b_body.as_bytes());
}

#[test]
#[ignore = "timed release microbenchmark: run with --release --ignored --nocapture --test-threads=1"]
fn bench_explicit_session_salt_cache_ab() {
    use std::hint::black_box;

    for &(label, pad_bytes, depth, width, iters) in &[
        (
            "explicit_64k_q256_w64",
            64 * 1024usize,
            256usize,
            64usize,
            10usize,
        ),
        ("explicit_256k_q128_w32", 256 * 1024, 128, 32, 8),
    ] {
        let filler = "x".repeat(pad_bytes);
        let body_str = format!(
            r#"{{"model":"dsv41","stream":true,"messages":[{{"role":"system","content":"{filler}"}},{{"role":"user","content":"solve"}}],"max_tokens":64}}"#
        );
        let body_bytes = body_str.into_bytes();
        let (summary, body_cache_salt) =
            super::super::json_scan::scan_request_json_with_header_and_body_salt(&body_bytes, None);
        let cached_meta = super::super::wire::CachedBodyPrefixes {
            content_prefixes: summary.content_prefixes,
            has_prompt_cache_key: summary.has_prompt_cache_key,
            has_explicit_prompt_cache_key: summary.has_explicit_prompt_cache_key,
            continuation: summary
                .continuation_id
                .map(crate::serve::continuations::dispatch::Dispatch::Pending),
            body_cache_salt,
            body_priority_tier: summary.priority_tier,
            continuation_prefix_tokens: 0,
            continuation_routing_id: 0,
        };

        let tracker = WarmSessionTracker::with_capacity(4_096);
        let mut sids = Vec::with_capacity(depth);
        for i in 0..depth {
            let sid = format!("replay-{i}");
            if i >= depth / 3 && i % 3 != 0 {
                tracker.mark_warm(session_hash(&sid));
            }
            sids.push(sid);
        }

        let build = |with_cache: bool| -> VecDeque<Incoming> {
            sids.iter()
                .map(|sid| Incoming {
                    stream: ClientStream::Sink(TestSink::default()),
                    request: Request {
                        method: "POST".into(),
                        path: "/v1/chat/completions".into(),
                        headers: vec![("X-Agent-Replay-Session".into(), sid.clone())],
                        body: body_bytes.clone(),
                        stream: true,
                        body_affinity_hash: Some(summary.affinity_hash),
                        body_content_prefixes: with_cache.then(|| cached_meta.clone()),
                    },
                    head_at: Instant::now(),
                    _lane: crate::serve::drain::Lane::untracked(),
                    capture: None,
                })
                .collect()
        };

        let mut uncached_us = [0.0f64; 3];
        let mut cached_us = [0.0f64; 3];
        for run in 0..3 {
            let mut ns_uncached = 0u128;
            let mut sink_u = 0usize;
            for _ in 0..iters {
                let mut st = QueueState::from_deque(build(false), 0);
                let mut dead = Vec::new();
                let t0 = Instant::now();
                let w = pop_prioritized_batch(&mut st, &tracker, width, &mut dead);
                ns_uncached += t0.elapsed().as_nanos();
                sink_u += w.len();
                black_box(&w);
            }
            uncached_us[run] = ns_uncached as f64 / 1e3 / iters as f64;

            let mut ns_cached = 0u128;
            let mut sink_c = 0usize;
            for _ in 0..iters {
                let mut st = QueueState::from_deque(build(true), 0);
                let mut dead = Vec::new();
                let t0 = Instant::now();
                let w = pop_prioritized_batch(&mut st, &tracker, width, &mut dead);
                ns_cached += t0.elapsed().as_nanos();
                sink_c += w.len();
                black_box(&w);
            }
            assert_eq!(sink_u, sink_c);
            cached_us[run] = ns_cached as f64 / 1e3 / iters as f64;
        }
        uncached_us.sort_by(|a, b| a.total_cmp(b));
        cached_us.sort_by(|a, b| a.total_cmp(b));
        eprintln!(
            "BENCH_EXPLICIT_SALT_CACHE {label}: uncached_med={:.1}us cached_med={:.2}us speedup={:.1}x",
            uncached_us[1],
            cached_us[1],
            uncached_us[1] / cached_us[1],
        );
    }
}

#[test]
fn warm_tracker_secondary_keys_never_evict_primary_sessions() {
    // Closes #2381 rev #9366 NOTE 2: 100% single-message traffic calling
    // `mark_warm_pair(primary, Some(secondary))` must retain the full
    // `max_entries` primary session capacity while bounding both rings.
    let cap = 8usize;
    let tracker = WarmSessionTracker::with_capacity(cap);
    for i in 0..cap {
        let primary = 1_000 + i as u64;
        let secondary = 2_000 + i as u64;
        tracker.mark_warm_pair(primary, Some(secondary));
    }
    assert_eq!(tracker.len(), cap);
    assert_eq!(tracker.secondary_len(), cap);
    assert!(tracker.ring_len() <= cap * 2);
    assert!(tracker.secondary_ring_len() <= cap * 2);
    for i in 0..cap {
        assert!(
            tracker.is_warm(1_000 + i as u64),
            "primary session {i} was prematurely evicted by secondary key"
        );
        assert!(
            tracker.is_warm(2_000 + i as u64),
            "secondary key {i} should remain warm within its own cap"
        );
    }
    // Overflow both tables and verify strict LRU eviction & ring bounds.
    for i in cap..(cap * 3) {
        tracker.mark_warm_pair(1_000 + i as u64, Some(2_000 + i as u64));
        assert!(tracker.len() <= cap);
        assert!(tracker.secondary_len() <= cap);
        assert!(tracker.ring_len() <= cap * 2);
        assert!(tracker.secondary_ring_len() <= cap * 2);
    }
    assert!(!tracker.is_warm(1_000));
    assert!(!tracker.is_warm(2_000));
    assert!(tracker.is_warm(1_000 + (cap * 3 - 1) as u64));
    assert!(tracker.is_warm(2_000 + (cap * 3 - 1) as u64));
}

#[test]
fn queue_slab_epoch_cache_and_cold_prefix_match_oracle_across_inserts_evictions_and_pushes() {
    let paths = [
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/custom/route",
    ];
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    // Small tracker capacity (16) forces frequent `evict_epoch` transitions
    // alongside `insert_epoch` transitions and refreshes.
    let tracker = WarmSessionTracker::with_capacity(16);
    let mut ref_state = ReferenceQueueState::new(VecDeque::new(), 0);
    let mut opt_state = QueueState::new();
    let mut next_id = 0u64;

    let make_pair = |path: &str, sid: &str| -> (Incoming, Incoming, u64) {
        let mut a = make_incoming(path, sid, "{}");
        let h = request_affinity_hash(&a.request).unwrap();
        a.request.body_affinity_hash = Some(Some(h));
        let mut b = make_incoming(path, sid, "{}");
        b.request.body_affinity_hash = Some(Some(h));
        (a, b, h)
    };

    for step in 0..160usize {
        rng = splitmix64(rng ^ step as u64);
        // Push 0..=8 new arrivals (mix of fresh cold and returning sessions).
        let pushes = (rng as usize) % 9;
        for _ in 0..pushes {
            rng = splitmix64(rng);
            let path = paths[(rng as usize) % paths.len()];
            let sid = if (rng >> 8).is_multiple_of(3) && next_id > 0 {
                format!("sess-{}", ((rng >> 16) % next_id.min(48)))
            } else {
                let s = format!("sess-{next_id}");
                next_id += 1;
                s
            };
            let (a, b, _) = make_pair(path, &sid);
            ref_state.entries.push_back(a);
            opt_state.entries.push_back(b);
        }

        // Randomly mark 0..=3 sessions warm (causing inserts, refreshes, and LRU evictions).
        let marks = ((rng >> 24) as usize) % 4;
        for _ in 0..marks {
            rng = splitmix64(rng);
            if next_id > 0 {
                let target = (rng % next_id.min(48)) as usize;
                let sid = format!("sess-{target}");
                let h = session_hash(&sid);
                let sec = ((rng >> 10) & 1 != 0).then_some(h ^ 0x55AA_55AA_55AA_55AA);
                tracker.mark_warm_pair(h, sec);
            }
        }

        // Snapshot exact warm set from tracker for the reference oracle.
        let ref_seen: HashMap<u64, u64> = {
            let inner = tracker.inner.lock().unwrap();
            let mut m: HashMap<u64, u64> =
                inner.primary.seen.iter().map(|(&k, &v)| (k, v)).collect();
            for (&k, &v) in &inner.secondary.seen {
                m.entry(k).or_insert(v);
            }
            m
        };

        let width = 1 + (((rng >> 32) as usize) % 6);
        let mut ref_dead = Vec::new();
        let mut opt_dead = Vec::new();
        let ref_wave =
            reference_pop_prioritized_batch(&mut ref_state, &ref_seen, width, &mut ref_dead);
        let opt_wave = pop_prioritized_batch(&mut opt_state, &tracker, width, &mut opt_dead);

        let ref_labels: Vec<&str> = ref_wave.iter().map(session_label).collect();
        let opt_labels: Vec<&str> = opt_wave.iter().map(session_label).collect();
        assert_eq!(opt_labels, ref_labels, "step={step} wave mismatch");
        assert_eq!(
            opt_state.warm_bypasses, ref_state.warm_bypasses,
            "step={step} warm_bypasses mismatch"
        );
        let ref_rem: Vec<&str> = ref_state.entries.iter().map(session_label).collect();
        let opt_rem: Vec<&str> = opt_state.entries.iter().map(session_label).collect();
        assert_eq!(opt_rem, ref_rem, "step={step} remaining queue mismatch");
    }
}

#[test]
fn pop_prioritized_batch_rate_limits_speculative_prune_while_blocking_dead_candidates() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let tracker = WarmSessionTracker::with_capacity(64);
    let mut live_clients = Vec::new();
    let mut state = QueueState::new();

    // Push 4 live TCP clients, then 1 that we will close AFTER the first pop.
    let mut close_after_first: Option<TcpStream> = None;
    for i in 0..5usize {
        let c = TcpStream::connect(addr).unwrap();
        let (s, _) = listener.accept().unwrap();
        let inc = make_tcp_incoming(s, &format!("tcp-rl-{i}"));
        if i == 2 {
            close_after_first = Some(c);
        } else {
            live_clients.push(c);
        }
        state.entries.push_back(inc);
    }

    // First pop runs the initial speculative prune and stamps `last_prune`.
    let mut dead = Vec::new();
    let w1 = pop_prioritized_batch(&mut state, &tracker, 1, &mut dead);
    assert_eq!(w1.len(), 1);
    assert_eq!(session_label(&w1[0]), "tcp-rl-0");
    assert!(dead.is_empty());
    assert!(state.last_prune.is_some());

    // Close client #2 and wait for loopback FIN delivery.
    drop(close_after_first);
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        let closed = state
            .entries
            .iter()
            .find(|e| session_label(e) == "tcp-rl-2")
            .is_some_and(|e| e.stream.peer_closed());
        if closed {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    // Immediate second pop (within SPECULATIVE_PRUNE_INTERVAL) admits live #1
    // without speculatively sweeping #2 yet.
    let mut dead2 = Vec::new();
    let w2 = pop_prioritized_batch(&mut state, &tracker, 1, &mut dead2);
    assert_eq!(w2.len(), 1);
    assert_eq!(session_label(&w2[0]), "tcp-rl-1");

    // Third pop reaches dead #2 directly: MUST reap #2 into `dead` and admit #3.
    let mut dead3 = Vec::new();
    let w3 = pop_prioritized_batch(&mut state, &tracker, 1, &mut dead3);
    assert_eq!(w3.len(), 1);
    assert_eq!(session_label(&w3[0]), "tcp-rl-3");
    assert_eq!(dead3.len() + dead2.len(), 1);
    drop(live_clients);
}

#[test]
#[ignore = "timed release microbenchmark: persistent 1024-deep steady-state warm tail & cold prefix"]
fn bench_dp_ep_queue_persistent_steady_state_ab() {
    use std::hint::black_box;

    // Simulates steady-state C1024 saturation: 1,000 cold Turn-0 arrivals
    // queued in front while returning warm continuations arrive at the back
    // (with an already-warm session ID) and are popped one-by-one or in
    // small bursts.
    const COLD_DEPTH: usize = 1_000;
    const ITERS: usize = 4_000;

    let tracker = WarmSessionTracker::with_capacity(4_096);
    let mut ref_seen: HashMap<u64, u64> = HashMap::new();
    let warm_sid = "warm-tail-session";
    let warm_h = session_hash(warm_sid);
    tracker.mark_warm(warm_h);
    ref_seen.insert(warm_h, 1);

    let make_entry = |sid: &str, h: u64| -> Incoming {
        let mut inc = make_incoming("/v1/chat/completions", sid, "{}");
        inc.request.body_affinity_hash = Some(Some(h));
        inc
    };

    let mut cold_sids: Vec<(String, u64)> = Vec::with_capacity(COLD_DEPTH);
    for i in 0..COLD_DEPTH {
        let sid = format!("cold-front-{i}");
        let h = session_hash(&sid);
        cold_sids.push((sid, h));
    }

    let mut ref_state = ReferenceQueueState::new(
        cold_sids.iter().map(|(s, h)| make_entry(s, *h)).collect(),
        0,
    );
    let mut opt_state = QueueState::from_deque(
        cold_sids.iter().map(|(s, h)| make_entry(s, *h)).collect(),
        0,
    );

    // Warm 1 pop so `opt_state` populates `cold_prefix_tail` and `last_prune`.
    {
        let mut d = Vec::new();
        ref_state.entries.push_back(make_entry(warm_sid, warm_h));
        opt_state.entries.push_back(make_entry(warm_sid, warm_h));
        let rw = reference_pop_prioritized_batch(&mut ref_state, &ref_seen, 1, &mut d);
        let ow = pop_prioritized_batch(&mut opt_state, &tracker, 1, &mut d);
        assert_eq!(session_label(&rw[0]), warm_sid);
        assert_eq!(session_label(&ow[0]), warm_sid);
    }

    let mut ref_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut chk = 0u64;
    for it in 0..ITERS {
        // Replenish when anti-starvation pops a cold front entry every 5th wave.
        let push_warm = make_entry(warm_sid, warm_h);
        ref_state.entries.push_back(push_warm);
        let mut d_ref = Vec::new();
        let t0 = Instant::now();
        let rw = reference_pop_prioritized_batch(&mut ref_state, &ref_seen, 1, &mut d_ref);
        ref_ns += t0.elapsed().as_nanos();
        if session_label(&rw[0]) != warm_sid {
            let (ref s, h) = cold_sids[it % COLD_DEPTH];
            ref_state.entries.push_back(make_entry(s, h));
        }

        let push_warm_opt = make_entry(warm_sid, warm_h);
        opt_state.entries.push_back(push_warm_opt);
        let mut d_opt = Vec::new();
        let t1 = Instant::now();
        let ow = pop_prioritized_batch(&mut opt_state, &tracker, 1, &mut d_opt);
        opt_ns += t1.elapsed().as_nanos();
        assert_eq!(session_label(&ow[0]), session_label(&rw[0]));
        if session_label(&ow[0]) != warm_sid {
            let (ref s, h) = cold_sids[it % COLD_DEPTH];
            opt_state.entries.push_back(make_entry(s, h));
        }
        chk ^= (ow.len() as u64).wrapping_add(it as u64);
    }
    black_box(chk);
    let ref_us = ref_ns as f64 / 1e3 / ITERS as f64;
    let opt_us = opt_ns as f64 / 1e3 / ITERS as f64;
    eprintln!(
        "BENCH_DP_EP_QUEUE_PERSISTENT_TAIL1000: ref={:.2}us opt={:.3}us speedup={:.1}x",
        ref_us,
        opt_us,
        ref_us / opt_us
    );
}

#[test]
fn interactive_preempts_queued_normal_and_background_and_background_avoids_starvation() {
    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    let (tx, queue) = DpEpAdmissionQueue::new(32, Arc::clone(&tracker));
    let heads = HeadArrivals::default();

    let make_req = |label: &str, hdr: Option<&str>, body: &str| {
        let mut headers = vec![("X-Session-Id".into(), label.into())];
        if let Some(p) = hdr {
            headers.push(("X-Ember-Priority".into(), p.into()));
        }
        Incoming {
            stream: ClientStream::Sink(TestSink::default()),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers,
                body: body.as_bytes().to_vec(),
                stream: false,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        }
    };

    // Enqueue background first, then 10 normal requests, then an interactive
    // arrival via header and one via JSON body at the very back of the queue.
    tx.try_push(make_req("bg-0", Some("background"), r#"{"messages":[]}"#))
        .ok()
        .expect("push bg-0");
    for i in 0..10 {
        tx.try_push(make_req(&format!("norm-{i}"), None, r#"{"messages":[]}"#))
            .ok()
            .expect("push normal");
    }
    tx.try_push(make_req(
        "inter-hdr",
        Some("interactive"),
        r#"{"messages":[]}"#,
    ))
    .ok()
    .expect("push inter-hdr");
    tx.try_push(make_req(
        "inter-body",
        None,
        r#"{"priority":"interactive","messages":[]}"#,
    ))
    .ok()
    .expect("push inter-body");

    // Pop 1-wide waves: both Interactive requests MUST admit first in FIFO order!
    let mut order = Vec::new();
    for _ in 0..13 {
        let w = queue
            .collect_continuous_wave(2, || 1, || true, || false, &heads, zero_gather())
            .expect("wave");
        assert_eq!(w.len(), 1);
        let sid = w[0]
            .request
            .headers
            .iter()
            .find(|(k, _)| k == "X-Session-Id")
            .unwrap()
            .1
            .clone();
        order.push(sid);
    }
    assert_eq!(order[0], "inter-hdr");
    assert_eq!(order[1], "inter-body");
    // Next NON_BG_ADMISSION_BURST_CAP (8) slots go to Normal ahead of bg-0.
    for (idx, item) in order[2..10].iter().enumerate() {
        assert_eq!(item, &format!("norm-{idx}"));
    }
    // Anti-starvation cap rescues bg-0 immediately on the 9th non-interactive turn!
    assert_eq!(order[10], "bg-0");
    assert_eq!(order[11], "norm-8");
    assert_eq!(order[12], "norm-9");
}

#[test]
fn homogeneous_background_and_interactive_queues_take_fifo_fast_path_with_route_grouping() {
    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    tracker.mark_warm(session_hash("bg-1"));
    let (tx, queue) = DpEpAdmissionQueue::new(32, Arc::clone(&tracker));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let dead_client = TcpStream::connect(addr).unwrap();
    let (dead_server, _) = listener.accept().unwrap();

    let make_prio_req = |stream: ClientStream, path: &str, label: &str, prio: &str| Incoming {
        stream,
        request: Request {
            method: "POST".into(),
            path: path.into(),
            headers: vec![
                ("X-Session-Id".into(), label.into()),
                ("X-Ember-Priority".into(), prio.into()),
            ],
            body: br#"{"messages":[]}"#.to_vec(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
        head_at: Instant::now(),
        _lane: crate::serve::drain::Lane::untracked(),
        capture: None,
    };

    // Homogeneous all-Background queue with a dead socket at head and mixed routes.
    tx.try_push(make_prio_req(
        ClientStream::tcp(dead_server, false),
        "/v1/chat/completions",
        "bg-dead",
        "background",
    ))
    .ok()
    .expect("push dead bg");
    tx.try_push(make_prio_req(
        ClientStream::Sink(TestSink::default()),
        "/v1/chat/completions",
        "bg-0",
        "background",
    ))
    .ok()
    .expect("push bg-0");
    tx.try_push(make_prio_req(
        ClientStream::Sink(TestSink::default()),
        "/v1/responses",
        "bg-resp",
        "background",
    ))
    .ok()
    .expect("push bg-resp");
    tx.try_push(make_prio_req(
        ClientStream::Sink(TestSink::default()),
        "/v1/chat/completions",
        "bg-1",
        "background",
    ))
    .ok()
    .expect("push bg-1");

    drop(dead_client);
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if queue
            .state
            .lock()
            .unwrap()
            .entries
            .iter()
            .next()
            .is_some_and(|e| e.stream.peer_closed())
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    let mut state = queue.state.lock().unwrap();
    state.interactive_bypasses = 5;
    state.non_bg_bypasses = 7;
    state.last_prune = Some(Instant::now());
    let mut dead = Vec::new();
    let w1 = pop_prioritized_batch(&mut state, &tracker, 2, &mut dead);
    let labels1: Vec<&str> = w1.iter().map(session_label).collect();
    assert_eq!(labels1, vec!["bg-0", "bg-1"]);
    assert_eq!(dead.len(), 1);
    assert_eq!(session_label(&dead[0]), "bg-dead");
    assert_eq!(state.interactive_bypasses, 0);
    assert_eq!(state.non_bg_bypasses, 0);
    assert_eq!(state.entries.len(), 1);
    let w2 = pop_prioritized_batch(&mut state, &tracker, 2, &mut dead);
    assert_eq!(
        w2.iter().map(session_label).collect::<Vec<_>>(),
        vec!["bg-resp"]
    );
    assert!(state.entries.is_empty());
    drop(state);

    // Homogeneous all-Interactive queue pops in exact FIFO order too.
    for i in 0..3 {
        tx.try_push(make_prio_req(
            ClientStream::Sink(TestSink::default()),
            "/v1/chat/completions",
            &format!("inter-{i}"),
            "interactive",
        ))
        .ok()
        .expect("push inter");
    }
    let heads = HeadArrivals::default();
    let w3 = queue
        .collect_continuous_wave(3, || 0, || true, || false, &heads, zero_gather())
        .expect("wave");
    assert_eq!(
        w3.iter().map(session_label).collect::<Vec<_>>(),
        vec!["inter-0", "inter-1", "inter-2"]
    );
}

#[test]
fn qos_mixed_storm_prunes_dead_peers_beyond_probe_budget_and_enforces_burst_cap() {
    let tracker = Arc::new(WarmSessionTracker::with_capacity(64));
    tracker.mark_warm(session_hash("unrelated-warm"));
    let (tx, queue) = DpEpAdmissionQueue::new(128, Arc::clone(&tracker));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let dead_bg_c = TcpStream::connect(addr).unwrap();
    let (dead_bg_s, _) = listener.accept().unwrap();
    let dead_inter_c = TcpStream::connect(addr).unwrap();
    let (dead_inter_s, _) = listener.accept().unwrap();

    let make_prio_req = |stream: ClientStream, label: &str, prio: &str| Incoming {
        stream,
        request: Request {
            method: "POST".into(),
            path: "/v1/chat/completions".into(),
            headers: vec![
                ("X-Session-Id".into(), label.into()),
                ("X-Ember-Priority".into(), prio.into()),
            ],
            body: br#"{"messages":[]}"#.to_vec(),
            stream: false,
            body_affinity_hash: None,
            body_content_prefixes: None,
        },
        head_at: Instant::now(),
        _lane: crate::serve::drain::Lane::untracked(),
        capture: None,
    };

    // Seed dead bg at head + 79 live bg (exceeding PRUNE_SCAN_BUDGET=64) +
    // 10 Interactive at tail (indices 80..89, with index 82 dead so it is
    // unprobed during Loop 1 and MUST still be caught in Loop 2).
    tx.try_push(make_prio_req(
        ClientStream::tcp(dead_bg_s, false),
        "bg-dead",
        "background",
    ))
    .ok()
    .expect("push dead bg");
    for i in 0..79 {
        tx.try_push(make_prio_req(
            ClientStream::Sink(TestSink::default()),
            &format!("bg-{i}"),
            "background",
        ))
        .ok()
        .expect("push bg");
    }
    for i in 0..10 {
        let stream = if i == 2 {
            ClientStream::tcp(dead_inter_s.try_clone().unwrap(), false)
        } else {
            ClientStream::Sink(TestSink::default())
        };
        let label = if i == 2 {
            "inter-dead".to_string()
        } else {
            format!("inter-{i}")
        };
        tx.try_push(make_prio_req(stream, &label, "interactive"))
            .ok()
            .expect("push inter");
    }
    drop(dead_inter_s);
    drop(dead_bg_c);
    drop(dead_inter_c);

    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        let closed_count = queue
            .state
            .lock()
            .unwrap()
            .entries
            .iter()
            .filter(|e| e.stream.peer_closed())
            .count();
        if closed_count == 2 {
            break;
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    let mut state = queue.state.lock().unwrap();
    // Skip speculative pre-prune so `pop_qos_prioritized_batch` handles both
    // the head dead bg (within PRUNE_SCAN_BUDGET) and tail dead interactive
    // (beyond PRUNE_SCAN_BUDGET).
    state.last_prune = Some(Instant::now());
    let mut dead = Vec::new();
    let wave = pop_prioritized_batch(&mut state, &tracker, 12, &mut dead);
    let labels: Vec<&str> = wave.iter().map(session_label).collect();
    assert_eq!(
        labels,
        vec![
            "inter-0", "inter-1", "inter-3", "inter-4", "inter-5", "inter-6", "inter-7", "inter-8",
            "bg-0", "inter-9", "bg-1", "bg-2",
        ]
    );
    let dead_labels: Vec<&str> = dead.iter().map(session_label).collect();
    assert_eq!(dead_labels, vec!["bg-dead", "inter-dead"]);
}
