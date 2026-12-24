//! The tagged-wave front: acceptance and loss before handoff, delivery stalls, and the plan's view of a wave.
use super::*;

fn listener() -> std::net::TcpListener {
    std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind")
}

/// The reviewer's scenario: the front has one permit, one partial lane
/// holds it, and the next lane of a two-lane wave is refused at accept.
/// The refusal must be attributed from the request header block and count
/// as a pre-handoff loss, so `await_announced_wave` returns `Lost` at once
/// instead of waiting out its liveness backstop and turning the per-lane
/// 429 into a late world stop.
#[test]
fn a_lane_refused_at_accept_is_a_pre_handoff_loss() {
    use std::io::{Read as _, Write as _};
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let limit = std::sync::Arc::new(crate::accept::Limit::bounded(1).expect("limit"));
    // Both connections and their bytes are in the backlog before acceptance.
    // Lane zero stays partial and holds the sole permit during the refusal.
    let listener = listener();
    let addr = listener.local_addr().expect("addr");
    let tag = WaveTag {
        id: 71,
        lane: 0,
        lanes: 2,
    };
    let mut lane_zero = std::net::TcpStream::connect(addr).expect("lane 0 connect");
    let request = tagged_wave_request(tag.id, 0, tag.lanes);
    let (prefix, last) = request.as_bytes().split_at(request.len() - 1);
    lane_zero.write_all(prefix).expect("partial lane 0");

    let mut lane_one = std::net::TcpStream::connect(addr).expect("lane 1 connect");
    lane_one
        .set_read_timeout(Some(std::time::Duration::from_secs(3)))
        .expect("read timeout");
    lane_one
        .write_all(tagged_wave_request(tag.id, 1, tag.lanes).as_bytes())
        .expect("lane 1 write");
    let (_, work, delivery) =
        spawn_pre_handoff_front(listener, limit, |_| Duration::ZERO, 8, &PENDING);
    let mut reply = String::new();
    lane_one.read_to_string(&mut reply).expect("the 429 reply");
    assert!(
        reply.starts_with("HTTP/1.1 429"),
        "the over-limit lane is refused at accept: {reply}"
    );

    lane_zero.write_all(last).expect("finish lane 0");
    let job = work
        .recv_timeout(Duration::from_secs(3))
        .expect("lane 0 handoff");
    assert_eq!(job.wave, Some(tag), "the accepted lane keeps its wave tag");
    let mut queue = crate::admission::Queue::new();
    queue.push(job.enqueued_at, job);
    wait_for_pre_handoff(|| delivery.is_complete(tag.id), "both lanes handled");
    let mut metrics = Metrics::default();
    let _clock = sample_clock::install(std::time::Instant::now(), Duration::from_nanos(1));
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        Duration::from_nanos(2),
    );
    assert_eq!(
        outcome,
        WaveWait::Lost { present: 1 },
        "the refused lane must be a typed loss, not a deadline"
    );
}

/// Malformed and read-deadline drops happen before `hand_off`, but both
/// keep the bytes that carry the wave tag. Each must complete the wave's
/// delivery count, or the dispatch wait would fall through to the 30 s
/// backstop after the front already disposed of the lane.
#[test]
fn malformed_and_timed_out_tagged_requests_are_pre_handoff_losses() {
    use std::io::{Read as _, Write as _};
    const PARTIAL: &[u8] = b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
        X-Ember-Wave-Id: 73\r\nX-Ember-Wave-Lane: 0\r\nX-Ember-Wave-Lanes: 1\r\n";
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let limit = std::sync::Arc::new(crate::accept::Limit::bounded(8).expect("limit"));
    let (addr, _work, delivery) = spawn_pre_handoff_front(
        listener(),
        limit,
        |reader| {
            if reader.buffered_len() == PARTIAL.len()
                && reader.wave_tag().is_some_and(|tag| tag.id == 73)
            {
                Duration::from_secs(6)
            } else {
                Duration::ZERO
            }
        },
        8,
        &PENDING,
    );

    // A declared body over the 32 MiB cap is a typed malformed read, but
    // the header block still names wave 72's only lane.
    let mut malformed = std::net::TcpStream::connect(addr).expect("malformed connect");
    malformed
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                  X-Ember-Wave-Id: 72\r\nX-Ember-Wave-Lane: 0\r\n\
                  X-Ember-Wave-Lanes: 1\r\nContent-Length: 67108865\r\n\r\n",
        )
        .expect("malformed write");
    malformed
        .set_read_timeout(Some(std::time::Duration::from_secs(3)))
        .expect("read timeout");
    let mut reply = String::new();
    malformed.read_to_string(&mut reply).expect("the 413 reply");
    assert!(reply.starts_with("HTTP/1.1 413"), "{reply}");
    assert!(
        delivery.is_complete(72),
        "malformed lane counted before the reply"
    );

    // A header block with the tag but no terminator is closed by the
    // front's read deadline; the partial buffer is the loss witness.
    let mut timed_out = std::net::TcpStream::connect(addr).expect("timeout connect");
    timed_out.write_all(PARTIAL).expect("partial timeout write");
    timed_out
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("read timeout");
    let mut byte = [0; 1];
    assert_eq!(timed_out.read(&mut byte).expect("deadline close"), 0);
    assert!(
        delivery.is_complete(73),
        "read-deadline close counts the partial tag"
    );
}

/// A 27-lane wave whose last four lanes reach rank 1 after its batching
/// hold has already expired must still launch the complete set on every
/// rank. This is the #360 §4 shape: the front writes every lane before it
/// reads any response, so the spread is a write/parse schedule, not a lost
/// lane. On the base rule (`arrived + hold`, then abort) this test fails
/// with `wave 41 delivered 23 of 27 lanes; refusing to launch a lane set
/// the world front did not form`.
#[test]
fn a_27_lane_wave_delivered_past_the_hold_launches_the_whole_set_on_every_rank() {
    const LANES: usize = 27;
    const RANKS: usize = 3;
    let base = std::time::Instant::now() - Duration::from_millis(20);
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let mut deliveries = Vec::new();
    let mut rank_threads = Vec::new();
    for rank in 0..RANKS {
        let (tx, work) = std::sync::mpsc::sync_channel(0);
        let delivery = std::sync::Arc::new(WaveDelivery::default());
        let first = WaveTag {
            id: 41,
            lane: 0,
            lanes: LANES,
        };
        let mut queue = crate::admission::Queue::new();
        queue.push(base, fake_wave_job(first));
        delivery.observe(first);
        let initial = if rank == 1 { LANES - 4 } else { 1 };
        for lane in 1..initial {
            let tag = WaveTag { lane, ..first };
            queue.push(base, fake_wave_job(tag));
            delivery.observe(tag);
        }
        let started = started_tx.clone();
        let rank_delivery = std::sync::Arc::clone(&delivery);
        rank_threads.push(std::thread::spawn(move || {
            let mut metrics = Metrics::default();
            let (tag, present) =
                match take_queued_wave(&mut queue).expect("a tagged wave is queued") {
                    QueuedWave::Short { tag, present, .. } => (tag, present),
                    other => panic!("rank {rank}: expected a short wave, got {other:?}"),
                };
            assert_eq!(present, initial, "rank {rank} starts with a short wave");
            started
                .send(())
                .expect("the rank reached the short-wave wait");
            // Scheduling the other ranks must not consume the dead-front budget.
            let _clock = sample_clock::install(std::time::Instant::now(), Duration::ZERO);
            let outcome = await_announced_wave(
                &mut queue,
                &work,
                &mut metrics,
                &rank_delivery,
                tag,
                WAVE_LANE_DEADLINE,
            );
            // The assertion text is the base failure: a hold-bound abort
            // reports the lanes that had arrived when the hold expired.
            assert_eq!(
                outcome,
                WaveWait::Ready,
                "wave {} delivered {} of {} lanes; refusing to launch a lane set the \
                     world front did not form",
                tag.id,
                match &outcome {
                    WaveWait::Lost { present }
                    | WaveWait::Deadline { present }
                    | WaveWait::Overfull { present } => *present,
                    _ => present,
                },
                tag.lanes
            );
            match take_queued_wave(&mut queue).expect("the complete wave") {
                QueuedWave::Complete { jobs, .. } => jobs
                    .into_iter()
                    .map(|job| job.wave.expect("a tagged job").lane)
                    .collect::<Vec<_>>(),
                other => panic!("rank {rank}: expected a complete wave, got {other:?}"),
            }
        }));
        deliveries.push((tx, delivery, initial));
    }
    drop(started_tx);
    for _ in 0..RANKS {
        started_rx
            .recv()
            .expect("every rank is waiting on the short wave");
    }
    // Rank 1 has already observed 23 lanes stamped before the 1 ms hold.
    // Each missing lane rendezvouses with the real wait on the reader channel.
    for (tx, delivery, initial) in &deliveries {
        for lane in *initial..LANES {
            deliver_fake_wave_lane(
                tx,
                delivery,
                WaveTag {
                    id: 41,
                    lane,
                    lanes: LANES,
                },
            );
        }
    }
    let expected: Vec<usize> = (0..LANES).collect();
    let sets: Vec<Vec<usize>> = rank_threads
        .into_iter()
        .map(|thread| thread.join().expect("a fake rank thread"))
        .collect();
    for (rank, set) in sets.iter().enumerate() {
        assert_eq!(set, &expected, "rank {rank} launched a different lane set");
    }
}

/// A lane the rank front refused (a full queue, a closed socket) is a
/// genuine loss: once the front has handled every announced lane, a short
/// queue must fail closed immediately instead of launching a subset or
/// waiting out the liveness bound.
#[test]
fn a_lane_dropped_after_the_front_read_every_lane_is_a_typed_loss() {
    const LANES: usize = 27;
    let tag = WaveTag {
        id: 7,
        lane: 0,
        lanes: LANES,
    };
    let delivery = WaveDelivery::default();
    let mut queue = crate::admission::Queue::new();
    for lane in 0..LANES - 1 {
        let lane = WaveTag { lane, ..tag };
        queue.push(std::time::Instant::now(), fake_wave_job(lane));
        delivery.observe(lane);
    }
    // The front handled the last lane but refused it; no job exists for it.
    delivery.observe(WaveTag {
        lane: LANES - 1,
        ..tag
    });
    let (_tx, work) = std::sync::mpsc::sync_channel(1);
    let mut metrics = Metrics::default();
    // Only the first poll precedes the deadline. A proven loss must return
    // there, without waiting on a reader that has nothing more to send.
    let _clock = sample_clock::install(std::time::Instant::now(), Duration::from_nanos(1));
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        Duration::from_nanos(2),
    );
    assert_eq!(outcome, WaveWait::Lost { present: LANES - 1 });
}

/// A front that dies mid-wave eventually trips the liveness backstop. The
/// rank still refuses to launch a subset; the bound is only a backstop,
/// not the delivery decision.
#[test]
fn an_unfinished_wave_hits_the_liveness_bound_without_launching_a_subset() {
    const LANES: usize = 27;
    let tag = WaveTag {
        id: 8,
        lane: 0,
        lanes: LANES,
    };
    let delivery = WaveDelivery::default();
    let mut queue = crate::admission::Queue::new();
    for lane in 0..LANES - 1 {
        let lane = WaveTag { lane, ..tag };
        queue.push(std::time::Instant::now(), fake_wave_job(lane));
        delivery.observe(lane);
    }
    // With a disconnected reader the pre-deadline pass must reach the
    // channel; exactly at the deadline the same wave must refuse the subset.
    let (tx, work) = std::sync::mpsc::sync_channel(1);
    drop(tx);
    let mut metrics = Metrics::default();
    let stall = Duration::from_millis(30);
    {
        let _clock =
            sample_clock::install(std::time::Instant::now(), stall - Duration::from_nanos(1));
        assert_eq!(
            await_announced_wave(&mut queue, &work, &mut metrics, &delivery, tag, stall),
            WaveWait::Disconnected,
        );
    }
    let _clock = sample_clock::install(std::time::Instant::now(), stall);
    let outcome = await_announced_wave(&mut queue, &work, &mut metrics, &delivery, tag, stall);
    assert_eq!(outcome, WaveWait::Deadline { present: LANES - 1 });
}

/// Two fronts sharing an id, or duplicate lane ids, can queue more lanes
/// than the announcement. No slicing rule can make that set safe.
#[test]
fn an_overfull_wave_is_refused_instead_of_sliced() {
    let tag = WaveTag {
        id: 9,
        lane: 0,
        lanes: 2,
    };
    let delivery = WaveDelivery::default();
    let mut queue = crate::admission::Queue::new();
    for lane in 0..3 {
        let lane = WaveTag { lane, ..tag };
        queue.push(std::time::Instant::now(), fake_wave_job(lane));
        delivery.observe(lane);
    }
    let (_tx, work) = std::sync::mpsc::sync_channel(1);
    let mut metrics = Metrics::default();
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        WAVE_LANE_DEADLINE,
    );
    assert_eq!(outcome, WaveWait::Overfull { present: 3 });
}

/// A full-count group that repeats a lane (for example lane 0 twice for a
/// two-lane wave) is not the announced set either. It must not be taken as
/// complete, and waiting on it must refuse it instead of returning `Ready`
/// forever while the missing lane never appears.
#[test]
fn a_duplicate_lane_with_a_full_count_is_refused_instead_of_ready() {
    let tag = WaveTag {
        id: 11,
        lane: 0,
        lanes: 2,
    };
    let delivery = WaveDelivery::default();
    let mut queue = crate::admission::Queue::new();
    for _ in 0..2 {
        let duplicate = WaveTag { lane: 0, ..tag };
        queue.push(std::time::Instant::now(), fake_wave_job(duplicate));
        delivery.observe(duplicate);
    }
    assert!(
        matches!(
            take_queued_wave(&mut queue),
            Some(QueuedWave::Short { tag: short, present: 2, .. }) if short == tag
        ),
        "a duplicate lane must not be taken as a complete wave"
    );
    assert_eq!(queue.len(), 2, "the malformed group stays queued");
    let (_tx, work) = std::sync::mpsc::sync_channel(1);
    let mut metrics = Metrics::default();
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        tag,
        WAVE_LANE_DEADLINE,
    );
    assert_eq!(outcome, WaveWait::InvalidLanes { present: 2 });
}

/// A dispatch loop can take the completed wave the instant the last lane
/// is sent. The handoff captures its wave entry before running the handoff
/// closure, and `forget` removes the map entry; the observation that lands
/// after the take increments the captured counters but must not recreate a
/// stale entry for the next dispatch.
#[test]
fn forgetting_a_taken_wave_cannot_race_its_last_handoff() {
    let delivery = std::sync::Arc::new(WaveDelivery::default());
    let tag = WaveTag {
        id: 12,
        lane: 0,
        lanes: 1,
    };
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let handoff = {
        let delivery = std::sync::Arc::clone(&delivery);
        std::thread::spawn(move || {
            delivery.handoff(tag, || {
                started_tx.send(()).expect("started");
                release_rx.recv().expect("release");
                true
            })
        })
    };
    started_rx.recv().expect("the handoff is in its closure");
    // The dispatch loop takes the wave and forgets it while the front is
    // still inside the handoff. The loop does not wait for the front.
    delivery.forget(12);
    release_tx.send(()).expect("release the handoff");
    assert!(handoff.join().expect("handoff thread"));
    assert!(
        !delivery.is_complete(12),
        "the taken wave stays forgotten; the late observation must not re-insert it"
    );
}

/// The liveness bound must be evaluable even while another thread owns the
/// delivery map. The old wait consulted `is_complete` (a blocking mutex)
/// before its deadline, so a front parked inside a handoff made the 30 s
/// backstop unreachable: the GPU wedge had no `[ FAIL ]` for minutes.
#[test]
fn a_wave_wait_fires_even_when_the_delivery_map_is_held() {
    let delivery = std::sync::Arc::new(WaveDelivery::default());
    let tag = WaveTag {
        id: 91,
        lane: 0,
        lanes: 2,
    };
    delivery.announce(tag);
    let (held_tx, held_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let holder = {
        let delivery = std::sync::Arc::clone(&delivery);
        std::thread::spawn(move || {
            let _guard = delivery.waves.lock().expect("delivery map");
            held_tx.send(()).expect("held");
            release_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("wave wait deadlocked on map");
        })
    };
    held_rx.recv().expect("the holder owns the map");
    let mut queue = crate::admission::Queue::new();
    let (_tx, work) = std::sync::mpsc::sync_channel(1);
    let mut metrics = Metrics::default();
    let stall = Duration::from_millis(50);
    let _clock = sample_clock::install(std::time::Instant::now(), stall / 2);
    let outcome = await_announced_wave(&mut queue, &work, &mut metrics, &delivery, tag, stall);
    release_tx.send(()).expect("release");
    holder.join().expect("holder");
    assert_eq!(outcome, WaveWait::Deadline { present: 0 });
}

/// The fleet replay's shape on a CPU world: 25 lanes whose declared bodies
/// are larger than a loopback buffer are announced to four rank fronts,
/// then the writer parks mid-body (a world front blocked in `write_all`
/// looks exactly like this from the rank). No lane ever reaches a handoff,
/// so the old idle dispatch waited in `work.recv()` forever. The announced
/// headers must arm the no-byte bound, `/health` must answer on each
/// front's own thread throughout, and the wait must end in a typed stall.
#[test]
fn a_large_lane_body_that_stops_arriving_is_a_typed_stall_and_health_answers() {
    use std::io::{Read as _, Write as _};
    const RANKS: usize = 4;
    const LANES: usize = 25;
    const DECLARED_BODY: usize = 8 << 20;
    const SENT_BODY: usize = 64 << 10;
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut writers = Vec::with_capacity(RANKS);
    let mut ranks = Vec::with_capacity(RANKS);
    for _ in 0..RANKS {
        let (addr, work, delivery) = spawn_pre_handoff_front(
            listener(),
            std::sync::Arc::new(crate::accept::Limit::bounded(LANES + 4).expect("limit")),
            |_| Duration::ZERO,
            LANES,
            &PENDING,
        );
        let writer = std::thread::spawn(move || {
            let mut held = Vec::with_capacity(LANES);
            for lane in 0..LANES {
                let mut stream = std::net::TcpStream::connect(addr).expect("lane connect");
                let head = format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                         Content-Type: application/json\r\n\
                         X-Ember-Wave-Id: 9001\r\nX-Ember-Wave-Lane: {lane}\r\n\
                         X-Ember-Wave-Lanes: {LANES}\r\n\
                         Content-Length: {DECLARED_BODY}\r\n\r\n"
                );
                stream.write_all(head.as_bytes()).expect("lane header");
                // The declared body is larger than any loopback buffer.
                // Writing only a prefix and then parking is what a front
                // blocked in `write_all` looks like from the rank.
                stream.write_all(&[b'x'; SENT_BODY]).expect("partial body");
                held.push(stream);
            }
            held
        });
        writers.push(writer);
        ranks.push((addr, work, delivery));
    }
    // No writer can produce another byte, but every incomplete connection stays open.
    let _held: Vec<_> = writers
        .into_iter()
        .map(|writer| writer.join().expect("writer"))
        .collect();
    for (_, _, delivery) in &ranks {
        wait_for_pre_handoff(
            || {
                delivery.announced(9001) == Some((LANES, 0))
                    && delivery
                        .activity(9001)
                        .is_some_and(|n| n >= (LANES * SENT_BODY) as u64)
            },
            "every announced lane to be visible before its body completes",
        );
    }
    // `/health` is answered by the front, not queued behind the wave.
    for (addr, _, _) in &ranks {
        let mut probe = std::net::TcpStream::connect(addr).expect("health connect");
        probe
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .expect("read timeout");
        probe
            .write_all(b"GET /health HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n")
            .expect("health write");
        let mut reply = String::new();
        probe.read_to_string(&mut reply).expect("health reply");
        assert!(
            reply.starts_with("HTTP/1.1 200"),
            "the health probe must not wait on the wave: {reply}"
        );
        let body = reply.split_once("\r\n\r\n").expect("the reply body").1;
        let body: serde_json::Value = serde_json::from_str(body).expect("health JSON");
        assert_eq!(body["status"], "ok", "{reply}");
        assert_eq!(
            body["engram_warm"]["state"], "off",
            "this CPU world installs no warm: {reply}"
        );
    }
    // All writers have parked and no read can expire. A zero stall budget
    // exercises the real idle-wake branch without waiting for a clock tick.
    for (_, work, delivery) in &ranks {
        let reason = match wait_for_idle_job(work, delivery, Duration::ZERO) {
            IdleWake::Stalled(reason) => reason,
            IdleWake::Job(_) => panic!("no lane body completed, so no job is due"),
            IdleWake::Poll => panic!("this wait has no wake predicate"),
            IdleWake::Shutdown => panic!("no shutdown was requested"),
            IdleWake::Disconnected => panic!("the front must stay open"),
        };
        assert!(reason.contains("wave 9001"), "{reason}");
        assert!(reason.contains("no byte"), "{reason}");
    }
}

/// A reader pool smaller than the wave is not a hang: a lane body is read
/// before the front needs a queue permit, and a lane the rank cannot accept
/// is a typed loss. The wave resolves promptly as `Lost`, never `Ready`
/// with a subset and never at the liveness bound.
#[test]
fn a_reader_pool_smaller_than_the_wave_is_a_typed_loss_not_a_hang() {
    use std::io::Write as _;
    const LANES: usize = 8;
    const KEPT: usize = 3;
    static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let (addr, work, delivery) = spawn_pre_handoff_front(
        listener(),
        std::sync::Arc::new(crate::accept::Limit::bounded(KEPT).expect("limit")),
        |_| Duration::ZERO,
        KEPT,
        &PENDING,
    );
    let body = vec![b'{'; 200 << 10];
    for lane in 0..LANES {
        let mut stream = std::net::TcpStream::connect(addr).expect("lane connect");
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\n\
                 Content-Type: application/json\r\n\
                 X-Ember-Wave-Id: 31\r\nX-Ember-Wave-Lane: {lane}\r\n\
                 X-Ember-Wave-Lanes: {LANES}\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        stream.write_all(head.as_bytes()).expect("lane head");
        // A full body is read even when the queue is already full; the
        // refusal happens after the read, never in place of it.
        stream.write_all(&body).expect("lane body");
        // Release the read permit before the next accept. This test saturates
        // admission behind a reader, not the accept-refusal path above.
        wait_for_pre_handoff(
            || delivery.announced(31) == Some((LANES, lane + 1)),
            "the reader to dispose of this lane",
        );
    }
    assert!(delivery.is_complete(31));
    let mut queue = crate::admission::Queue::new();
    let mut metrics = Metrics::default();
    let _clock = sample_clock::install(std::time::Instant::now(), Duration::from_nanos(1));
    let outcome = await_announced_wave(
        &mut queue,
        &work,
        &mut metrics,
        &delivery,
        WaveTag {
            id: 31,
            lane: 0,
            lanes: LANES,
        },
        Duration::from_nanos(2),
    );
    assert_eq!(
        outcome,
        WaveWait::Lost { present: KEPT },
        "the overflow lanes are losses, not a slow write"
    );
}

/// Malformed reads are counted once at ingest and never enter the admission
/// queue, so they cannot occupy a wave slot or raise `queued`.
#[test]
fn ingest_job_drops_malformed_without_a_wave_slot() {
    let (server, client) = pair();
    drop(client);
    let job = Job {
        stream: server.stream,
        request: None,
        enqueued_at: std::time::Instant::now(),
        wave: None,
        wave_checked: false,
        permit: None,
    };
    let mut queue = crate::admission::Queue::new();
    let mut metrics = Metrics::default();
    assert!(!ingest_job(&mut queue, &mut metrics, job));
    assert!(queue.is_empty(), "a malformed job never enters the queue");
    assert_eq!(metrics.errors, 1);
}

/// A request that arrives on the reader channel while a decode wave is
/// running never passes through `ingest_job`, so the pull seam must parse
/// its headers itself. Without that, the boundary sees an empty wave, the
/// coordinator returns no delta, and the job is parked outside the cohort.
#[test]
fn a_mid_wave_arrival_from_the_reader_channel_keeps_its_wave_tag() {
    let (tagged_server, tagged_client) = pair();
    drop(tagged_client);
    let (plain_server, plain_client) = pair();
    drop(plain_client);
    let (arrivals, work) = std::sync::mpsc::channel();
    arrivals
        .send(Job {
            stream: tagged_server.stream,
            request: Some((
                "POST".to_string(),
                "/v1/chat/completions".to_string(),
                Vec::new(),
                "POST /v1/chat/completions HTTP/1.1\r\n\
                     X-Ember-Wave-Id: 41\r\nX-Ember-Wave-Lane: 1\r\n\
                     X-Ember-Wave-Lanes: 2\r\n"
                    .to_string(),
            )),
            enqueued_at: std::time::Instant::now(),
            wave: None,
            wave_checked: false,
            permit: None,
        })
        .expect("the reader channel takes the tagged job");
    arrivals
        .send(Job {
            stream: plain_server.stream,
            request: Some((
                "GET".to_string(),
                "/health".to_string(),
                Vec::new(),
                String::new(),
            )),
            enqueued_at: std::time::Instant::now(),
            wave: None,
            wave_checked: false,
            permit: None,
        })
        .expect("the reader channel takes the untagged job");
    let mut queue = crate::admission::Queue::new();
    let mut held = std::collections::VecDeque::new();
    pull_held_jobs(
        &mut held,
        &mut queue,
        &work,
        &std::collections::BTreeSet::new(),
        None,
    );
    assert_eq!(held.len(), 2, "both channel jobs are held");
    assert_eq!(
        held[0].wave,
        Some(WaveTag {
            id: 41,
            lane: 1,
            lanes: 2
        }),
        "a mid-wave arrival keeps the tag its headers name"
    );
    assert_eq!(held[1].wave, None, "an untagged job stays untagged");
    assert!(queue.is_empty(), "the empty queue contributes nothing");
}

/// The stub dispatcher: eight stamped jobs with a 70 us spread form `[4,4]`,
/// and each wave's `waited` is measured from the oldest job's stamp.
#[test]
fn stub_dispatcher_forms_four_and_four_from_stamped_jobs() {
    let base = std::time::Instant::now();
    let mut queue = crate::admission::Queue::new();
    let mut peers = Vec::new();
    for i in 0..8u64 {
        let (server, client) = pair();
        peers.push(client);
        queue.push(
            base + std::time::Duration::from_micros(i * 10),
            Job {
                stream: server.stream,
                request: Some((
                    "POST".to_string(),
                    "/v1/chat/completions".to_string(),
                    Vec::new(),
                    String::new(),
                )),
                enqueued_at: base + std::time::Duration::from_micros(i * 10),
                wave: None,
                wave_checked: false,
                permit: None,
            },
        );
    }
    let policy = crate::admission::Policy::fixed(2_000, 0);
    let mut waves = Vec::new();
    for _ in 0..2 {
        match queue.next(
            base + std::time::Duration::from_micros(70),
            4,
            policy,
            false,
        ) {
            crate::admission::Launch::Now { items, waited, .. } => {
                assert!(waited <= policy.hold);
                waves.push(items.len());
            }
            other => panic!("expected a launch, got {other:?}"),
        }
    }
    assert_eq!(waves, vec![4, 4]);
}
