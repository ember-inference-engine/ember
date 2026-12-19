//! World-front tests: streamed routes, gather receipts, bursts and the
//! adaptive and fixed cohort windows.

use super::*;
/// Build a streaming wave of `lanes` client/server pairs.
pub(super) fn streaming_wave_clients(lanes: usize) -> (Vec<Incoming>, Vec<TcpStream>) {
    streaming_wave_clients_for(lanes, "/v1/chat/completions")
}

/// The same pairs on another route, so a named Anthropic lane drives the
/// same wave and continuous dispatchers as a chat lane.
pub(super) fn streaming_wave_clients_for(lanes: usize, path: &str) -> (Vec<Incoming>, Vec<TcpStream>) {
    let mut wave = Vec::new();
    let mut clients = Vec::new();
    for _ in 0..lanes {
        let (server, client) = pair();
        wave.push(Incoming {
            stream: ClientStream::tcp(server, false),
            request: Request {
                method: "POST".into(),
                path: path.into(),
                headers: Vec::new(),
                body: br#"{"stream":true}"#.to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        });
        clients.push(client);
    }
    (wave, clients)
}

/// One streaming lane whose client is a test sink.
pub(super) fn streaming_incoming() -> (Incoming, TestSink) {
    let sink = TestSink::default();
    (
        Incoming {
            stream: ClientStream::Sink(sink.clone()),
            request: Request {
                method: "POST".into(),
                path: "/v1/chat/completions".into(),
                headers: Vec::new(),
                body: br#"{"stream":true}"#.to_vec(),
                stream: true,
                body_affinity_hash: None,
                body_content_prefixes: None,
            },
            head_at: Instant::now(),
            _lane: crate::serve::drain::Lane::untracked(),
            capture: None,
        },
        sink,
    )
}

/// A second, distinguishable stream: same shape, different content token.
pub(super) const SSE_FRAMES_OTHER: &str = concat!(
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{\"content\":\"bye\"}}]}\n\n",
    "data: {\"id\":\"chatcmpl-ember-aa\",\"object\":\"chat.completion.chunk\",\
         \"created\":1700000000,\"choices\":[{\"index\":0,\"delta\":{},\
         \"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// The Anthropic Messages lifecycle the rank writes for a streamed turn,
/// thinking block included: `message_start`, the thinking block's start,
/// deltas and stop, the text block's start, deltas and stop,
/// `message_delta`, and the terminal `message_stop`. Every frame is a named
/// `event:` block, and there is no `[DONE]` on this surface.
pub(super) const MESSAGES_SSE_FRAMES: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\
         \"id\":\"msg-ember-aa\",\"type\":\"message\",\"role\":\"assistant\",\
         \"model\":\"replay-model\",\"content\":[],\"stop_reason\":null,\
         \"stop_sequence\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":0,\
         \"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0}}}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\
         \"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\
         \"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hm\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\
         \"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\
         \"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\
         \"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\
         \"output_tokens\":1}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

/// The same lifecycle as rank 1 renders it: the only difference is the
/// minted message id, which the comparator normalises (as it does for a
/// chat chunk id).
pub(super) const MESSAGES_SSE_FRAMES_RANK1: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\
         \"id\":\"msg-ember-bb\",\"type\":\"message\",\"role\":\"assistant\",\
         \"model\":\"replay-model\",\"content\":[],\"stop_reason\":null,\
         \"stop_sequence\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":0,\
         \"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0}}}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\
         \"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\
         \"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hm\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\
         \"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\
         \"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\
         \"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\
         \"output_tokens\":1}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

/// The same lifecycle with a different text delta at the same frame index:
/// a content difference the world must not commit.
pub(super) const MESSAGES_SSE_FRAMES_OTHER: &str = concat!(
    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\
         \"id\":\"msg-ember-aa\",\"type\":\"message\",\"role\":\"assistant\",\
         \"model\":\"replay-model\",\"content\":[],\"stop_reason\":null,\
         \"stop_sequence\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":0,\
         \"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0}}}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\
         \"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\
         \"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hm\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\
         \"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
    "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\
         \"delta\":{\"type\":\"text_delta\",\"text\":\"bye\"}}\n\n",
    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
    "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\
         \"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\
         \"output_tokens\":1}}\n\n",
    "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
);

/// A streaming wave relays rank 0's frames as SSE and publishes exactly one
/// `[DONE]` once both ranks agree on the frames and the record digest.
#[test]
pub(super) fn a_streaming_wave_relays_sse_and_publishes_one_done() {
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(SSE_FRAMES, "aa");
    let ports = [port0, port1];
    let (wave, clients) = streaming_wave_clients(1);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_stream_wave(wave, &ports, &world).expect("streaming wave");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{response}"
    );
    assert_eq!(response.matches("data: [DONE]").count(), 1, "{response}");
    assert!(
        response.contains("\"delta\":{\"content\":\"hello\"}"),
        "{response}"
    );
    assert!(response.ends_with(SSE_FRAMES), "{response}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A streamed Messages lane relays the named lifecycle in order - thinking
/// block included - and publishes exactly one `message_stop`, withheld
/// until both ranks agreed. The DeepSeek spelling is the route chat-demo
/// uses, so it is the one driven here.
#[test]
pub(super) fn a_streamed_messages_lane_relays_the_named_lifecycle() {
    let (port0, _) = streaming_rank(MESSAGES_SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(MESSAGES_SSE_FRAMES_RANK1, "aa");
    let ports = [port0, port1];
    let (wave, clients) = streaming_wave_clients_for(1, "/anthropic/v1/messages");
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_stream_wave(wave, &ports, &world).expect("streaming wave");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{response}"
    );
    assert_eq!(
        response.matches("event: message_stop\n").count(),
        1,
        "exactly one commit: {response}"
    );
    assert_eq!(
        response.matches("event: message_start\n").count(),
        1,
        "{response}"
    );
    assert!(
        response.contains("\"type\":\"thinking_delta\""),
        "the thinking block is relayed: {response}"
    );
    assert!(
        response.contains("\"type\":\"text_delta\",\"text\":\"hello\""),
        "{response}"
    );
    assert!(!response.contains("[DONE]"), "{response}");
    assert!(
        response.ends_with(MESSAGES_SSE_FRAMES),
        "rank 0's frames, in order, commit last: {response}"
    );
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A Messages lane whose frames disagree withholds `message_stop` and
/// aborts the world: the Anthropic client never sees its success event.
#[test]
pub(super) fn a_disagreeing_messages_stream_withholds_message_stop_and_aborts() {
    let (port0, _) = streaming_rank(MESSAGES_SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(MESSAGES_SSE_FRAMES_OTHER, "aa");
    let ports = [port0, port1];
    let (wave, clients) = streaming_wave_clients_for(1, "/v1/messages");
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_stream_wave(wave, &ports, &world).expect("streaming wave");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(
        !response.contains("event: message_stop"),
        "the commit must be withheld: {response}"
    );
    assert_eq!(
        response.matches("event: error\n").count(),
        1,
        "one terminal error event: {response}"
    );
    let reason = world.abort_reason().expect("world aborted");
    assert!(reason.contains("rank 1"), "{reason}");
}

/// A continuous join cohort relays the same Anthropic lifecycle and
/// publishes its one `message_stop` only after every rank agreed.
#[test]
pub(super) fn a_streamed_messages_join_relays_and_publishes_one_message_stop() {
    let (port0, _) = streaming_rank(MESSAGES_SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(MESSAGES_SSE_FRAMES_RANK1, "aa");
    let ports = [port0, port1];
    let world = continuous_running_world(1);
    let admission = world.admission();
    let (wave, clients) = streaming_wave_clients_for(1, "/v1/messages");
    assert_eq!(
        admission.announce_cohort(2, 1, &[false]).unwrap(),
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
    .expect("continuous stream dispatch");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(
        response.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{response}"
    );
    assert_eq!(
        response.matches("event: message_stop\n").count(),
        1,
        "{response}"
    );
    assert!(response.ends_with(MESSAGES_SSE_FRAMES), "{response}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The direct-client path relays a single streaming generation through the
/// same lane verification, including a `?query` path.
#[test]
pub(super) fn a_single_streaming_request_relays_sse() {
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(SSE_FRAMES, "aa");
    let (response, world) = drive_request(
        &[port0, port1],
        "/v1/chat/completions?trace=1",
        r#"{"stream":true}"#,
    );
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200 OK"), "{text}");
    assert!(text.ends_with(SSE_FRAMES), "{text}");
    assert_eq!(text.matches("data: [DONE]").count(), 1, "{text}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// The front's one-request path (the client-facing seam chat-demo uses)
/// relays a Messages row instead of rewriting it to a buffered answer.
#[test]
pub(super) fn a_single_streamed_messages_request_relays_named_sse() {
    let (port0, _) = streaming_rank(MESSAGES_SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(MESSAGES_SSE_FRAMES_RANK1, "aa");
    let (response, world) = drive_request(
        &[port0, port1],
        "/anthropic/v1/messages",
        r#"{"stream":true}"#,
    );
    let text = String::from_utf8_lossy(&response);
    assert!(text.starts_with("HTTP/1.1 200 OK"), "{text}");
    assert!(text.ends_with(MESSAGES_SSE_FRAMES), "{text}");
    assert_eq!(text.matches("event: message_stop\n").count(), 1, "{text}");
    assert!(!text.contains("[DONE]"), "{text}");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// A rank whose content frame differs revokes the commit: the frames that
/// already went out stay out, one typed terminal error frame follows them,
/// `[DONE]` is withheld, and the world aborts.
#[test]
pub(super) fn a_disagreeing_stream_withholds_done_and_aborts() {
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(SSE_FRAMES_OTHER, "aa");
    let ports = [port0, port1];
    let (wave, clients) = streaming_wave_clients(1);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_stream_wave(wave, &ports, &world).expect("streaming wave");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    assert_one_terminal_error_frame(&response);
    assert!(
        response.contains("\"code\":\"rank_world_disagrees\""),
        "the terminal frame names the disagreement: {response}"
    );
    let reason = world.abort_reason().expect("world aborted");
    assert!(reason.contains("rank 1"), "{reason}");
}

/// Identical frames are not enough: a differing completion-record digest
/// still withholds `[DONE]`, sends one typed terminal error frame, and
/// aborts the world.
#[test]
pub(super) fn a_streaming_digest_disagreement_withholds_done_and_aborts() {
    let (port0, _) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _) = streaming_rank(SSE_FRAMES, "bb");
    let ports = [port0, port1];
    let (wave, clients) = streaming_wave_clients(1);
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_stream_wave(wave, &ports, &world).expect("streaming wave");
    let response = read_client(clients.into_iter().next().unwrap());
    assert!(response.starts_with("HTTP/1.1 200 OK"), "{response}");
    assert_one_terminal_error_frame(&response);
    let reason = world.abort_reason().expect("world aborted");
    assert!(reason.contains("completion record"), "{reason}");
}

/// A client that stopped reading is a client-gone lane, not a rank failure:
/// the relay's read error from the closed rank sockets must not abort the
/// world, and nothing more is written to the dead lane.
#[test]
pub(super) fn a_cancelled_streaming_client_is_not_a_rank_failure() {
    let (port0, _served0) = streaming_rank(SSE_FRAMES, "aa");
    let (port1, _served1) = streaming_rank(SSE_FRAMES, "aa");
    let ports = [port0, port1];
    let (first, first_sink) = streaming_incoming();
    let (second, second_sink) = streaming_incoming();
    first_sink.cancel();
    second_sink.cancel();
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_stream_wave(vec![first, second], &ports, &world).expect("streaming wave");
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
    assert!(first_sink.bytes().is_empty());
    assert!(second_sink.bytes().is_empty());
}

/// `collect_wave` never mixes routes: a generation request waits for its
/// siblings while a health request is parked for the next wave.
#[test]
pub(super) fn collect_wave_keeps_routes_apart() {
    let base = Instant::now();
    let mut io = FakeWaveIo::new(base, &[]);
    io.queue(0, "/v1/completions");
    io.queue(0, "/health");
    io.queue(0, "/v1/completions");
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        4,
        adaptive_gather(Duration::from_millis(50)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 2);
    assert!(wave
        .iter()
        .all(|item| item.request.path == "/v1/completions"));
    assert_eq!(deferred.len(), 1);
    assert_eq!(deferred[0].request.path, "/health");
}

/// The boot receipt states the shipped default and the flags that move it.
#[test]
pub(super) fn the_gather_receipt_names_the_default_and_its_flags() {
    let line = adaptive_gather(Duration::from_millis(2)).receipt(32);
    assert!(line.contains("adaptive"), "{line}");
    assert!(line.contains("quiet gap 700 us"), "{line}");
    assert!(line.contains("--wave-quiet-gap-us"), "{line}");
    assert!(line.contains("cap 12000 us"), "{line}");
    assert!(line.contains("--wave-gather-cap-us"), "{line}");
    assert!(line.contains("up to 32 lane(s)"), "{line}");

    let fixed_line = fixed_gather(Duration::from_millis(2)).receipt(32);
    assert!(
        fixed_line.contains("--wave-settle-us 2000 us"),
        "{fixed_line}"
    );
    assert!(!fixed_line.contains("--wave-quiet-gap-us"), "{fixed_line}");
    assert!(!fixed_line.contains("--wave-gather-cap-us"), "{fixed_line}");

    let off = adaptive_gather(Duration::ZERO).receipt(32);
    assert!(off.contains("off: --wave-settle-us 0"), "{off}");
}

/// The adaptive default: a lone request waits one quiet gap, which must be
/// less than the 2 ms idle gather it replaces.
#[test]
pub(super) fn a_lone_request_pays_one_quiet_gap() {
    let mut io = FakeWaveIo::new(Instant::now(), &[]);
    io.queue(0, "/v1/completions");
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        8,
        adaptive_gather(Duration::from_secs(1)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 1);
    assert_eq!(
        io.elapsed_us(),
        WAVE_QUIET_GAP.as_micros() as u64,
        "a lone request pays exactly one quiet gap, not the 1 s settle"
    );
    assert!(
        WAVE_QUIET_GAP < IDLE_GATHER,
        "the quiet gap must cost less than the 2 ms idle gather it replaces"
    );
}

/// A burst that is already queued still gives a late companion one quiet
/// gap before dispatching the cohort.
#[test]
pub(super) fn four_queued_arrivals_form_one_cohort_after_one_quiet_gap() {
    let mut io = FakeWaveIo::new(Instant::now(), &[]);
    for _ in 0..4 {
        io.queue(0, "/v1/completions");
    }
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        8,
        adaptive_gather(Duration::from_secs(1)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 4);
    assert!(wave
        .iter()
        .all(|item| item.request.path == "/v1/completions"));
    assert_eq!(
        io.elapsed_us(),
        WAVE_QUIET_GAP.as_micros() as u64,
        "an already-queued cohort is dispatched after one quiet gap"
    );
}

/// The window is the cohort rule, not a decode-time hold: a wave in flight
/// does not extend the gather, and its arrival does not shorten it.
#[test]
pub(super) fn a_wave_in_flight_does_not_extend_the_gather() {
    let mut io = FakeWaveIo::new(Instant::now(), &[(0, 20_000)]);
    io.queue(0, "/v1/completions");
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        8,
        adaptive_gather(Duration::from_millis(500)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 1);
    assert_eq!(io.elapsed_us(), WAVE_QUIET_GAP.as_micros() as u64);
}

/// A cohort formed while a wave decodes is dispatched on the same quiet
/// gap; the next wave does not sit out a fresh settle window.
#[test]
pub(super) fn a_busy_front_forms_the_next_cohort_on_the_quiet_gap() {
    let mut io = FakeWaveIo::new(Instant::now(), &[(0, 5_000)]);
    for _ in 0..3 {
        io.queue(0, "/v1/completions");
    }
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        8,
        adaptive_gather(Duration::from_millis(500)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 3);
    assert_eq!(io.elapsed_us(), WAVE_QUIET_GAP.as_micros() as u64);
}

/// The control arm keeps the old behaviour: `Fixed` waits out the settle
/// window even on an idle front.
#[test]
pub(super) fn fixed_mode_still_waits_out_the_settle_window() {
    let mut io = FakeWaveIo::new(Instant::now(), &[]);
    io.queue(0, "/v1/completions");
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        8,
        fixed_gather(Duration::from_millis(150)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 1);
    assert_eq!(io.elapsed_us(), 150_000);
}

/// Collect every cohort a front forms from a fixed burst of client posts.
/// `gap` is the interval between two consecutive posts. Returns the cohort
/// widths and the fake clock's elapsed time.
pub(super) fn burst_cohorts(
    clients: usize,
    gap: Duration,
    width: usize,
    gather: GatherPolicy,
) -> (Vec<usize>, u64) {
    let mut io = FakeWaveIo::new(Instant::now(), &[]);
    let gap_us = gap.as_micros() as u64;
    for index in 0..clients {
        io.queue(index as u64 * gap_us, "/v1/completions");
    }
    let mut deferred = std::collections::VecDeque::new();
    let mut widths = Vec::new();
    while !io.arrivals.is_empty() {
        let wave = collect_wave(&mut io, &mut deferred, width, gather)
            .expect("a burst with arrivals always forms a cohort");
        widths.push(wave.len());
    }
    (widths, io.elapsed_us())
}

/// Eight posts 280 us apart are one cohort: the quiet gap (700 us) is
/// wider than the inter-post gap, so the window stays open across the
/// burst and closes one quiet gap after the last head.
#[test]
pub(super) fn eight_posts_280_us_apart_form_one_cohort() {
    let gap = Duration::from_micros(280);
    let (cohorts, elapsed) =
        burst_cohorts(8, gap, 32, adaptive_gather(Duration::from_millis(2)));
    assert_eq!(cohorts, vec![8], "the burst is one cohort");
    assert_eq!(
        elapsed,
        7 * 280 + WAVE_QUIET_GAP.as_micros() as u64,
        "the last head is at 1,960 us and the cohort closes one quiet gap later"
    );
}

/// The 30 s C32 cell's shape: 32 clients posting one per 280 us span
/// 8.68 ms, which the adaptive gather follows into one 32-lane cohort, so
/// the ladder can select `decode32`. The fixed arm is the control and
/// collects the same cohort.
#[test]
pub(super) fn a_32_client_burst_forms_one_cohort_with_the_adaptive_gather() {
    let gap = Duration::from_micros(280);
    let (adaptive_cohorts, adaptive_elapsed) =
        burst_cohorts(32, gap, 32, adaptive_gather(Duration::from_millis(2)));
    assert_eq!(
        adaptive_cohorts,
        vec![32],
        "32 posts 280 us apart are one cohort, not four 8-lane waves"
    );
    assert_eq!(
        adaptive_elapsed, 8_680,
        "the cohort is full at the last of 31 * 280 us, before the 12 ms cap"
    );

    let (fixed_cohorts, fixed_elapsed) =
        burst_cohorts(32, gap, 32, fixed_gather(Duration::from_secs(1)));
    assert_eq!(
        fixed_cohorts,
        vec![32],
        "the pre-adaptive fixed window collects the full C32 cohort"
    );
    assert_eq!(
        fixed_elapsed, 8_680,
        "fixed also returns as soon as the width is full"
    );
}

/// A head that arrives after the quiet gap starts the next cohort.
#[test]
pub(super) fn a_straggler_after_the_quiet_gap_starts_the_next_cohort() {
    let mut io = FakeWaveIo::new(Instant::now(), &[]);
    io.queue(0, "/v1/completions");
    io.queue(280, "/v1/completions");
    io.queue(5_000, "/v1/completions");
    let mut deferred = std::collections::VecDeque::new();
    let first = collect_wave(
        &mut io,
        &mut deferred,
        32,
        adaptive_gather(Duration::from_millis(2)),
    )
    .expect("first cohort");
    assert_eq!(first.len(), 2);
    assert_eq!(
        io.elapsed_us(),
        280 + WAVE_QUIET_GAP.as_micros() as u64,
        "the cohort closes one quiet gap after the second head"
    );
    let second = collect_wave(
        &mut io,
        &mut deferred,
        32,
        adaptive_gather(Duration::from_millis(2)),
    )
    .expect("second cohort");
    assert_eq!(second.len(), 1, "the straggler starts its own cohort");
    assert_eq!(
        io.elapsed_us(),
        5_000 + WAVE_QUIET_GAP.as_micros() as u64,
        "the straggler's cohort pays one quiet gap from its own head"
    );
}

/// The cap bounds a slow trickle: posts every 450 us never leave a quiet
/// gap, so the cohort closes at the 12 ms cap rather than at the gap.
#[test]
pub(super) fn the_gather_cap_bounds_a_slow_trickle() {
    let mut io = FakeWaveIo::new(Instant::now(), &[]);
    for index in 0..40u64 {
        io.queue(index * 450, "/v1/completions");
    }
    let mut deferred = std::collections::VecDeque::new();
    let first = collect_wave(
        &mut io,
        &mut deferred,
        32,
        adaptive_gather(Duration::from_millis(2)),
    )
    .expect("first cohort");
    assert_eq!(
        first.len(),
        27,
        "40 posts 450 us apart are split by the 12 ms cap, not by the quiet gap"
    );
    assert_eq!(
        io.elapsed_us(),
        WAVE_GATHER_CAP.as_micros() as u64,
        "the cap, not the quiet gap, ended the cohort"
    );
    let mut widths = vec![first.len()];
    while !io.arrivals.is_empty() {
        let wave = collect_wave(
            &mut io,
            &mut deferred,
            32,
            adaptive_gather(Duration::from_millis(2)),
        )
        .expect("cohort");
        widths.push(wave.len());
    }
    assert_eq!(
        widths.iter().sum::<usize>(),
        40,
        "every post is collected into one of the cohorts: {widths:?}"
    );
}

/// An arrival counts at the head, not at the completed body: 32 posts
/// whose heads span 280 us but whose 2 ms bodies complete later are one
/// cohort. Without the head bridge the first body's past-due quiet
/// deadline would split them one per completion.
#[test]
pub(super) fn long_bodies_form_one_cohort_when_their_heads_arrive_together() {
    let mut io = FakeWaveIo::new(Instant::now(), &[]);
    for index in 0..32u64 {
        io.queue_body(index * 280, index * 280 + 2_000, "/v1/chat/completions");
    }
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        32,
        adaptive_gather(Duration::from_millis(2)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 32, "the heads arrived together");
    assert_eq!(
        io.elapsed_us(),
        31 * 280 + 2_000,
        "the cohort waits for the last body, whose head is the 32nd post"
    );
}

/// B1: the base collector ran on the dispatch thread, so it could not open
/// wave N+1's settle window until wave N had returned. `Fixed` must
/// reproduce that cadence, not overlap the wait with N's decode.
#[test]
pub(super) fn fixed_mode_does_not_start_collecting_while_a_wave_is_in_flight() {
    let mut io = FakeWaveIo::new(Instant::now(), &[(0, 200_000)]);
    io.queue(10_000, "/v1/completions");
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        8,
        fixed_gather(Duration::from_millis(150)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 1);
    assert_eq!(
        io.elapsed_us(),
        350_000,
        "fixed must dispatch at the previous boundary + settle (200 ms + 150 ms), \
             not at first_arrival + settle (10 ms + 150 ms)"
    );
}

/// B3c: the committed fail-before control. The same lone-idle-arrival
/// timeline runs through the fixed (pre-change) arm and the adaptive arm;
/// the old arm violates the new idle bound, so this test fails if the
/// change is reverted to an unconditional settle.
#[test]
pub(super) fn the_fixed_control_arm_fails_the_idle_bound_that_adaptive_meets() {
    let mut fixed = FakeWaveIo::new(Instant::now(), &[]);
    fixed.queue(0, "/v1/completions");
    let mut deferred = std::collections::VecDeque::new();
    collect_wave(
        &mut fixed,
        &mut deferred,
        8,
        fixed_gather(Duration::from_secs(1)),
    )
    .expect("fixed wave");
    assert_eq!(
        fixed.elapsed_us(),
        1_000_000,
        "the pre-change arm must still pay the 1 s settle"
    );

    let mut adaptive = FakeWaveIo::new(Instant::now(), &[]);
    adaptive.queue(0, "/v1/completions");
    let mut deferred = std::collections::VecDeque::new();
    collect_wave(
        &mut adaptive,
        &mut deferred,
        8,
        adaptive_gather(Duration::from_secs(1)),
    )
    .expect("adaptive wave");
    assert_eq!(
        adaptive.elapsed_us(),
        WAVE_QUIET_GAP.as_micros() as u64,
        "adaptive idle pays one quiet gap"
    );
}

/// B3a: a client that cancels while its lane is buffered is still part of
/// the cohort. Every rank must receive the same tagged lane set, the
/// failed publish write is ignored, and the siblings are answered.
#[test]
pub(super) fn a_cancelled_buffered_lane_is_still_sent_to_every_rank() {
    let seen0 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen1 = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ports = [
        lane_echo_rank(Arc::clone(&seen0), "aa"),
        lane_echo_rank(Arc::clone(&seen1), "aa"),
    ];
    let mut io = FakeWaveIo::new(Instant::now(), &[]);
    let sink0 = io.queue(0, "/v1/completions");
    let cancelled = io.queue(0, "/v1/completions");
    let sink2 = io.queue(0, "/v1/completions");
    cancelled.cancel();
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_wave(
        &mut io,
        &mut deferred,
        8,
        adaptive_gather(Duration::from_millis(50)),
    )
    .expect("wave");
    assert_eq!(wave.len(), 3, "a cancelled lane stays in the cohort");
    let world = RankWorld::new(world_gpus(2)).unwrap();
    dispatch_wave(wave, &ports, &world).expect("wave dispatch");
    for (lane, sink) in [(0, &sink0), (2, &sink2)] {
        let response = String::from_utf8_lossy(&sink.bytes()).to_string();
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
        assert!(
            response.ends_with(&format!("{{\"lane\":{lane}}}")),
            "{response}"
        );
    }
    assert!(
        cancelled.bytes().is_empty(),
        "the cancelled client is not written a response"
    );
    for seen in [&seen0, &seen1] {
        let seen = seen.lock().unwrap();
        let lanes: Vec<usize> = seen.iter().map(|(_, lane, _)| *lane).collect();
        assert_eq!(lanes, vec![0, 1, 2], "every rank sees every lane");
        assert!(seen.iter().all(|(_, _, lanes)| *lanes == 3));
    }
    assert!(world.abort_reason().is_none(), "{:?}", world.abort_reason());
}

/// Continuous join collection dispatches immediately when lanes are already
/// active (`gather = ZERO`), pays only one adaptive quiet gap for a lone idle
/// arrival (strictly less than the fixed 2 ms `IDLE_GATHER`), and still
/// coalesces a simultaneous idle burst into one cohort.
#[test]
pub(super) fn continuous_join_wave_is_immediate_when_active_and_adaptive_when_idle() {
    // Active wave: zero gather wait, still drains already-queued companions.
    let mut active = FakeWaveIo::new(Instant::now(), &[]);
    active.queue(0, "/v1/chat/completions");
    active.queue(0, "/v1/chat/completions");
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_join_wave(&mut active, &mut deferred, 32, None, Duration::ZERO)
        .expect("active join wave");
    assert_eq!(wave.len(), 2);
    assert_eq!(
        active.elapsed_us(),
        0,
        "an active-wave join must not sleep before forwarding"
    );

    // Idle lone arrival: closes at `WAVE_QUIET_GAP`, not `IDLE_GATHER`.
    let mut lone = FakeWaveIo::new(Instant::now(), &[]);
    lone.queue(0, "/v1/chat/completions");
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_join_wave(
        &mut lone,
        &mut deferred,
        32,
        Some(WAVE_QUIET_GAP),
        IDLE_GATHER,
    )
    .expect("idle lone wave");
    assert_eq!(wave.len(), 1);
    assert_eq!(
        lone.elapsed_us(),
        WAVE_QUIET_GAP.as_micros() as u64,
        "a lone idle arrival pays one quiet gap, not the 2 ms fixed cap"
    );

    // Idle burst: four arrivals 250 us apart coalesce into one cohort.
    let mut burst = FakeWaveIo::new(Instant::now(), &[]);
    for idx in 0..4 {
        burst.queue(idx * 250, "/v1/chat/completions");
    }
    let mut deferred = std::collections::VecDeque::new();
    let wave = collect_join_wave(
        &mut burst,
        &mut deferred,
        32,
        Some(WAVE_QUIET_GAP),
        IDLE_GATHER,
    )
    .expect("idle burst wave");
    assert_eq!(
        wave.len(),
        4,
        "a 250 us idle burst must still coalesce into one cohort"
    );
}
