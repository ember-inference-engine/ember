//! Batch accounting: failed frames and lanes, keepalives, deferred answers, and the per-name counters.
use super::*;

#[test]
fn a_failed_batch_leaves_a_started_stream_alone() {
    let (mut started, started_client) = pair();
    started.begin_sse().expect("SSE headers");
    let (mut fresh, fresh_client) = pair();
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("decode_batch staging failed");

    note_batch_failure([&mut started, &mut fresh], &mut metrics, &err, false);
    drop(started);
    drop(fresh);

    let started_reply = read_reply(started_client);
    assert_eq!(started_reply.matches("HTTP/1.1").count(), 1);
    assert!(!started_reply.contains("internal server error"));
    let fresh_reply = read_reply(fresh_client);
    assert!(status_line(&fresh_reply).starts_with("HTTP/1.1 500"));
    assert_eq!(json_body(&fresh_reply)["error"]["code"], "internal_error");
    assert_eq!(metrics.errors, 2, "both failed requests count once");
}

#[test]
fn a_client_disconnect_does_not_panic() {
    let (mut conn, client) = pair();
    close_client(&conn, client);
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("request failed after the client left");
    note_failure(&mut conn, &mut metrics, &err, false);
    // A success write to the same gone client is also a warning, not a crash.
    conn.reply("200 OK", "{\"ok\":true}");
    assert_eq!(metrics.errors, 1);
}

#[test]
fn a_failed_batch_answers_every_lane_and_counts_each_request() {
    let (mut first, first_client) = pair();
    let (mut second, second_client) = pair();
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("decode_batch staging failed");

    note_batch_failure([&mut first, &mut second], &mut metrics, &err, false);
    drop(first);
    drop(second);

    for client in [first_client, second_client] {
        let reply = read_reply(client);
        assert!(status_line(&reply).starts_with("HTTP/1.1 500"));
        assert_eq!(json_body(&reply)["error"]["code"], "internal_error");
    }
    assert_eq!(metrics.errors, 2, "one count per failed lane");
}

#[test]
fn dispatch_outcome_counts_a_handler_failure_exactly_once() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let outcome = dispatch_outcome(
        &mut conn,
        &mut metrics,
        false,
        Err(anyhow::anyhow!("handler failed before replying")),
    );
    assert!(outcome.is_err());
    assert_eq!(metrics.errors, 1);

    // A second counting seam on the same request must not increment again.
    let again = dispatch_outcome(
        &mut conn,
        &mut metrics,
        false,
        Err(anyhow::anyhow!("the same request failed twice")),
    );
    assert!(again.is_err());
    assert_eq!(metrics.errors, 1, "the counted guard must hold");
    drop(conn);

    let reply = read_reply(client);
    assert_eq!(reply.matches("HTTP/1.1").count(), 1);
    assert!(status_line(&reply).starts_with("HTTP/1.1 500"));
    assert_eq!(json_body(&reply)["error"]["code"], "internal_error");
}

#[test]
fn an_inline_rejection_and_its_ok_outcome_count_once() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_request(
        &mut conn,
        &mut metrics,
        "400 Bad Request",
        "invalid request",
        "invalid_request",
    );
    // The handler returns Ok after handling the rejection; dispatch_outcome
    // must not count that request a second time.
    let outcome = dispatch_outcome(&mut conn, &mut metrics, false, Ok(()));
    assert!(outcome.is_ok());
    assert_eq!(metrics.errors, 1);
    drop(conn);

    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 400"));
    assert_eq!(json_body(&reply)["error"]["code"], "invalid_request");
}

#[test]
fn a_queued_batch_abort_answers_the_remaining_jobs() {
    let (first, first_client) = pair();
    let (second, second_client) = pair();
    let jobs = vec![
        (
            first.stream,
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            String::new(),
        ),
        (
            second.stream,
            "POST".to_string(),
            "/v1/chat/completions".to_string(),
            Vec::new(),
            "Origin: http://ui.example\r\n".to_string(),
        ),
    ];
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("delegated request failed");
    // The drain builds a connection per row, so the row's own headers are
    // the only way the browser grant reaches its answer.
    let origins = vec!["http://ui.example".to_string()];
    fail_queued_jobs(jobs, &mut metrics, &err, false, &origins);

    assert_eq!(metrics.errors, 2, "each drained job counts once");
    let ungranted = read_reply(first_client);
    assert!(status_line(&ungranted).starts_with("HTTP/1.1 500"));
    assert_eq!(json_body(&ungranted)["error"]["code"], "internal_error");
    assert!(!has_cors_grant(&ungranted), "{ungranted}");
    let granted = read_reply(second_client);
    assert!(status_line(&granted).starts_with("HTTP/1.1 500"));
    assert_eq!(json_body(&granted)["error"]["code"], "internal_error");
    assert!(
        response_headers(&granted).lines().any(|line| {
            line.eq_ignore_ascii_case("Access-Control-Allow-Origin: http://ui.example")
        }),
        "{granted}"
    );
}

/// Review 394: the 200 is committed when the admitted request's prefill
/// starts, not at the first token, so a 40 s prefill does not leave the
/// client with no bytes. A client that already left is still marked gone
/// without being prefetched, and its sibling keeps its stream.
#[test]
fn a_streaming_lane_commits_its_header_when_the_prefill_starts() {
    let (first, first_client) = pair();
    let (second, second_client) = pair();
    close_client(&first, first_client);
    let mut lives = vec![test_live(first), test_live(second)];

    start_batch_streams(&mut lives, std::time::Duration::ZERO);

    assert!(lives[0].gone, "the closed lane must be marked gone");
    assert!(
        lives[0].done,
        "the closed lane must not be prefetched or decoded"
    );
    assert!(!lives[1].gone, "the sibling lane must stay admitted");
    assert!(
        lives[1].sink.started(),
        "the admitted lane commits the 200 before its prefill"
    );
    assert!(
        lives[1].sink.has_writer(),
        "the committed lane owns the bounded writer before the prefill"
    );
    drop(lives);

    let second_reply = read_reply(second_client);
    assert!(second_reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"));
    assert!(
        !second_reply.contains(": keep-alive"),
        "a zero interval disables the keep-alive"
    );
}

/// A failure after the committed header is ONE typed terminal frame, never
/// a silent close. A failure before the header keeps the typed status: the
/// pre-prefill refusals that this seam still owes a status line have not
/// happened yet at that point.
#[test]
fn a_batch_lane_failure_after_the_header_writes_one_terminal_frame() {
    let (conn, client) = pair();
    let mut lives = vec![test_live(conn)];
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("launch gate timed out");
    start_batch_streams(&mut lives, std::time::Duration::ZERO);
    note_streaming_lane_failure_to(&mut lives[0], &mut metrics, &err, &mut false);
    drop(lives);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "the committed header is preserved: {reply:?}"
    );
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "a started stream gets no second status line: {reply:?}"
    );
    assert_eq!(
        reply.matches("data: {\"error\"").count(),
        1,
        "exactly one typed terminal frame: {reply:?}"
    );
    assert!(!reply.contains("[DONE]"), "a failure has no success tail");
}

/// The keep-alive a committed stream owes its client: an SSE comment every
/// interval while no data frame has been written, and never after the first
/// one. The comment is ignored by an SSE parser, so a client that later gets
/// its deltas cannot see it as another event.
#[test]
fn a_committed_batch_stream_sends_keepalives_until_its_first_frame() {
    use std::io::{BufRead, BufReader, Read, Write};
    let (conn, client) = pair();
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .expect("stuck writer guard");
    let mut client = BufReader::new(client);
    let mut lives = vec![test_live(conn)];
    let tick = StreamOut::observe_idle_tick();
    start_batch_streams(&mut lives, std::time::Duration::from_millis(20));
    let mut header = String::new();
    while !header.ends_with("\r\n\r\n") {
        assert_ne!(
            client.read_line(&mut header).expect("read header"),
            0,
            "header EOF"
        );
    }
    assert!(header.starts_with("HTTP/1.1 200 OK"), "{header}");
    let mut comment = vec![0; SSE_KEEPALIVE_FRAME.len()];
    client
        .read_exact(&mut comment)
        .expect("pre-token keep-alive");
    assert_eq!(comment, SSE_KEEPALIVE_FRAME);
    lives[0]
        .sink
        .writer()
        .expect("the writer")
        .write_all(b"data: {}\n\n")
        .expect("the first frame");
    tick.recv_timeout(std::time::Duration::from_secs(10))
        .expect("post-publication idle tick");
    drop(lives);
    let mut rest = Vec::new();
    client.read_to_end(&mut rest).expect("writer EOF");
    let rest = String::from_utf8_lossy(&rest);
    assert!(
        rest.contains("data: {}\n\n"),
        "the first frame reached the client: {rest:?}"
    );
    let after = &rest[rest.find("data: {}\n\n").expect("the frame") + "data: {}\n\n".len()..];
    assert!(
        !after.contains(": keep-alive"),
        "no keep-alive may follow the first frame: {rest:?}"
    );
}

/// Review 394 note 5: the early return at a failed first-byte commit must
/// release the prefix ticket and the snapshot reservation. A leaked row is
/// `503 snapshot_capacity` until restart.
#[test]
fn a_failed_first_byte_commit_releases_the_prefix_and_snapshot() {
    let mut serving = replay_serving(false, &[], false);
    let (conn, client) = pair();
    close_client(&conn, client);
    let mut lane = test_live(conn);
    lane.slot = 0;
    lane.resume.prefix_slot = 3;
    lane.resume.snapshot_slot = 7;
    lane.prefix_ticket = Some(serving.prefix_hook.grant_fresh());
    serving.reserved_snapshots.insert(7);
    serving.cached.push_back(CachedPrefix {
        in_use: true,
        ..cached(&[1, 2], 3, 64, 1)
    });
    assert!(
        serving.finish_lane(lane, &mut None).is_none(),
        "no pending world fact"
    );
    assert_eq!(
        serving.prefix_hook.metrics().releases,
        1,
        "the cut abandoned its ticket"
    );
    assert!(
        !serving.reserved_snapshots.contains(&7),
        "the snapshot reservation must not outlive the lane"
    );
    assert!(
        !serving.cached[0].in_use,
        "the pinned prefix source must be unpinned"
    );
}

/// Review 394 note 8: a wave abort must flush a deferred continuous lane's
/// buffered answer before the lane is dropped. The typed failure is written
/// into the deferred Vec; dropping the connection without releasing it is a
/// silent close.
#[test]
fn a_wave_abort_flushes_a_deferred_lanes_answer() {
    let (conn, client) = deferred_pair();
    let mut lane = test_live(conn);
    lane.sink.begin_sse().expect("buffer the committed header");
    let mut lives = vec![lane];
    let mut cached = std::collections::VecDeque::new();
    let mut reserved = std::collections::BTreeSet::new();
    let mut hook = ServingPrefixHook::new();
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("world launch gate refused the wave");
    abandon_wave(
        &mut lives,
        std::iter::empty::<WaveRow>(),
        Vec::new(),
        &mut cached,
        &mut reserved,
        &mut hook,
        &mut metrics,
        &err,
        false,
        false,
        &[],
    );
    drop(lives);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "the buffered header reached the client: {reply:?}"
    );
    assert_eq!(
        reply.matches("data: {\"error\"").count(),
        1,
        "one typed terminal frame, not a silent close: {reply:?}"
    );
    assert!(!reply.contains("[DONE]"), "{reply:?}");
}

/// The single-request path's keep-alive guard: it writes comment frames
/// while nothing has been published, and `pause` stops it for good so the
/// first data frame is never split by a late tick.
#[test]
fn the_single_path_keepalive_stops_before_the_first_frame() {
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let mut client = TcpStream::connect(addr).expect("connect");
    let (server, _) = listener.accept().expect("accept");
    client
        .set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .expect("read timeout");
    let keepalive = StreamKeepAlive::spawn(
        server.try_clone().expect("socket clone"),
        std::time::Duration::from_millis(100),
        SSE_KEEPALIVE_FRAME,
    );
    let mut comment = vec![0; SSE_KEEPALIVE_FRAME.len()];
    client.read_exact(&mut comment).expect("a keep-alive");
    assert_eq!(comment, SSE_KEEPALIVE_FRAME);
    keepalive.pause();
    let mut server = server;
    server.write_all(b"data: {}\n\n").expect("the first frame");
    drop(server);
    let mut rest = String::new();
    client
        .read_to_string(&mut rest)
        .expect("paused timer and server closed their sockets");
    let before = rest
        .strip_suffix("data: {}\n\n")
        .expect("the data frame was last");
    assert!(
        before
            .as_bytes()
            .chunks(SSE_KEEPALIVE_FRAME.len())
            .all(|frame| frame == SSE_KEEPALIVE_FRAME),
        "only keep-alives may precede the first frame: {before:?}"
    );
}

/// Review 394 B2: a deferred continuous lane must still get the bounded
/// writer at release. Without it every delta after release is written on the
/// shared decode step, so one slow client stalls the whole wave.
#[test]
fn a_released_deferred_lane_keeps_its_bounded_writer() {
    let (conn, client) = deferred_pair();
    let mut lane = test_live(conn);
    lane.stream_keepalive = std::time::Duration::ZERO;
    assert!(
        begin_lane_stream(&mut lane).expect("buffer the deferred header"),
        "the admitted lane commits its header"
    );
    assert!(
        !lane.sink.has_writer(),
        "a deferred lane must not write before the world releases it"
    );
    release_lane_deferred(&mut lane);
    assert!(
        lane.sink.has_writer(),
        "after release a continuous lane must still write through the bounded writer"
    );
    drop(lane);
    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{reply:?}"
    );
}

#[test]
fn the_metrics_help_text_describes_the_counted_rejections() {
    let metrics = Metrics {
        errors: 3,
        ..Metrics::default()
    };
    let body = metrics_body(&metrics);
    assert!(body.contains(
            "# HELP ember_requests_total Requests whose answer reached the client (a batch lane ended by its own typed terminal counts; a batch abort or a post-header joiner prepare failure without a world fact does not)."
        ));
    assert!(body.contains("\nember_requests_total 0\n"));
    assert!(body.contains("# HELP ember_errors_total Requests rejected or failed, counted once."));
    assert!(body.contains("\nember_errors_total 3\n"));
}

#[test]
fn a_late_lane_cuda_death_updates_the_server_flag() {
    let (mut first, first_client) = pair();
    let (mut second, second_client) = pair();
    let mut metrics = Metrics::default();
    let mut context_dead = false;

    note_lane_failure(
        &mut first,
        &mut metrics,
        &anyhow::anyhow!("first lane tokenizer failed"),
        &mut context_dead,
    );
    assert!(!context_dead);
    note_lane_failure(
        &mut second,
        &mut metrics,
        &anyhow::anyhow!("CUDA driver error: illegal memory access at 0x1234"),
        &mut context_dead,
    );
    assert!(context_dead, "a later lane must set the dead-context flag");
    assert_eq!(metrics.errors, 2);
    drop(first);
    drop(second);

    assert!(status_line(&read_reply(first_client)).starts_with("HTTP/1.1 500"));
    assert!(status_line(&read_reply(second_client)).starts_with("HTTP/1.1 503"));
}

#[test]
fn requests_count_answers_not_failures() {
    let (mut failed, _client) = pair();
    let mut metrics = Metrics::default();
    note_failure(
        &mut failed,
        &mut metrics,
        &anyhow::anyhow!("handler failed"),
        false,
    );
    assert_eq!(metrics.errors, 1);
    assert_eq!(metrics.requests, 0, "a failed lane was not answered");

    record_answer(&mut metrics, 3, 2, 1, 1, None);
    assert_eq!(metrics.requests, 1);
    assert_eq!(metrics.prompt_tokens, 3);
    assert_eq!(metrics.completion_tokens, 2);
    assert_eq!(metrics.cached_tokens, 1);
    assert_eq!(metrics.image_requests, 1);
}

#[test]
fn a_gone_lane_is_not_counted_again_by_a_later_batch_failure() {
    let (first, first_client) = pair();
    let (second, second_client) = pair();
    let mut lives = vec![test_live(first), test_live(second)];
    lives[0].gone = true;
    let mut metrics = Metrics::default();
    let err = anyhow::anyhow!("batch failed after a client left");

    note_batch_failure_skipping_gone(&mut lives, &mut metrics, &err, false);
    assert_eq!(metrics.errors, 1, "only the live lane is counted");
    drop(lives);

    assert!(read_reply(first_client).is_empty());
    let second_reply = read_reply(second_client);
    assert!(status_line(&second_reply).starts_with("HTTP/1.1 500"));
}

#[test]
fn image_requests_counts_requests_with_images_not_entries() {
    let mut metrics = Metrics::default();
    let images = [vision_image(256, 64), vision_image(256, 64)];
    record_answer(&mut metrics, 1, 1, 0, usize::from(!images.is_empty()), None);
    assert_eq!(metrics.requests, 1);
    assert_eq!(
        metrics.image_requests, 1,
        "two images in one request still mean one image request"
    );

    let no_images: [ember_core::VisionInputs; 0] = [];
    record_answer(
        &mut metrics,
        1,
        1,
        0,
        usize::from(!no_images.is_empty()),
        None,
    );
    assert_eq!(metrics.requests, 2);
    assert_eq!(
        metrics.image_requests, 1,
        "a text request adds no image count"
    );
}

#[test]
fn token_usage_renders_per_name_after_an_authenticated_answer() {
    let mut metrics = Metrics::default();
    // One authenticated answered request: the name is what the auth seam put
    // on the connection, the numbers are what `record_answer` moved for it.
    let cell_a: std::sync::Arc<str> = "cell-a".into();
    record_answer(&mut metrics, 7, 3, 2, 0, Some(&cell_a));
    record_answer(&mut metrics, 5, 1, 0, 0, None);
    record_unauthorized(&mut metrics);
    record_unauthorized(&mut metrics);

    let usage = metrics.token_usage.get("cell-a").expect("one row");
    assert_eq!(
        *usage,
        TokenUsage {
            requests: 1,
            prompt_tokens: 7,
            completion_tokens: 3,
            cached_tokens: 2,
        }
    );
    assert_eq!(metrics.unauthorized, 2, "both 401 seams count");

    let text = metrics_body(&metrics);
    assert!(
        text.contains("ember_token_requests_total{token=\"cell-a\"} 1\n"),
        "{text}"
    );
    assert!(
        text.contains("ember_token_prompt_tokens_total{token=\"cell-a\"} 7\n"),
        "{text}"
    );
    assert!(
        text.contains("ember_token_completion_tokens_total{token=\"cell-a\"} 3\n"),
        "{text}"
    );
    assert!(
        text.contains("ember_token_cached_tokens_total{token=\"cell-a\"} 2\n"),
        "{text}"
    );
    assert!(text.contains("ember_unauthorized_total 2\n"), "{text}");

    let json = metrics_json(&metrics, None);
    assert_eq!(json["ember_token_requests_total{token=\"cell-a\"}"], 1);
    assert_eq!(json["ember_token_prompt_tokens_total{token=\"cell-a\"}"], 7);
    assert_eq!(json["ember_token_cached_tokens_total{token=\"cell-a\"}"], 2);
    assert_eq!(json["ember_unauthorized_total"], 2);

    // A boot with no authenticated answer yet still names every series.
    let fresh = metrics_body(&Metrics::default());
    for series in [
        "ember_token_requests_total 0",
        "ember_token_prompt_tokens_total 0",
        "ember_token_completion_tokens_total 0",
        "ember_token_cached_tokens_total 0",
        "ember_unauthorized_total 0",
    ] {
        assert!(fresh.contains(series), "{series} missing: {fresh}");
    }
}
