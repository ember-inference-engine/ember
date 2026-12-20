//! The `publication` frames tests; split out of `publication.rs` unchanged.
use super::*;

/// The streaming publisher builds into the lane's buffer and moves it to the
/// writer: no `to_vec` on the hot path. The writer observes the publisher's
/// own allocation (a copy would need a second live allocation, which the
/// allocator cannot alias), and the bytes are the frame's.
#[test]
fn a_lane_frame_reaches_the_writer_without_a_copy() {
    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.sink
        .set_writer(StreamOut::spawn_with(4, move |frame: &[u8]| {
            seen_tx
                .send((frame.as_ptr() as usize, frame.len(), frame.to_vec()))
                .expect("the test records the frame");
            Ok(())
        }));
    let mut frame = lane.sink.frame();
    frame.extend_from_slice(b"data: {\"choices\":[]}\n\n");
    let published = frame.as_ptr() as usize;
    let len = frame.len();
    lane.sink
        .send_frame(LaneReplyRoute::ChatDelta, frame)
        .expect("the frame queues");
    let (writer_ptr, writer_len, bytes) = seen_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer receives the frame");
    assert_eq!(writer_len, len);
    assert_eq!(
        writer_ptr, published,
        "the writer must receive the publisher's allocation, not a second copy"
    );
    assert_eq!(bytes, b"data: {\"choices\":[]}\n\n");
}

/// One frame buffer per lane: after the writer drains a frame it returns the
/// allocation, and the next publication builds in that same buffer.
#[test]
fn a_published_frame_buffer_is_reused_by_the_next_publication() {
    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.sink
        .set_writer(StreamOut::spawn_with(4, move |frame: &[u8]| {
            seen_tx
                .send((frame.as_ptr() as usize, frame.len()))
                .expect("the test records the frame");
            release_rx.recv().expect("the test releases the writer");
            Ok(())
        }));

    let mut first = lane.sink.frame();
    first.extend_from_slice(b"data: one\n\n");
    let first_ptr = first.as_ptr() as usize;
    lane.sink
        .send_frame(LaneReplyRoute::ChatDelta, first)
        .expect("the first frame queues");
    let (seen_ptr, _) = seen_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer receives the first frame");
    assert_eq!(seen_ptr, first_ptr);

    // The writer holds the only returned buffer until the release.
    assert_eq!(
        lane.sink.frame().capacity(),
        0,
        "the writer has not returned the buffer yet"
    );
    release_tx.send(()).expect("release the writer");

    // The writer returns the allocation after the write; wait for the pool.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    let mut second = loop {
        let candidate = lane.sink.frame();
        if candidate.capacity() > 0 {
            break candidate;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the writer did not return the frame buffer"
        );
        std::hint::spin_loop();
    };
    assert_eq!(
        second.as_ptr() as usize,
        first_ptr,
        "the second publication reuses the first frame's allocation"
    );
    second.extend_from_slice(b"data: two\n\n");
    lane.sink
        .send_frame(LaneReplyRoute::ChatDelta, second)
        .expect("the second frame queues");
    let (seen_ptr, len) = seen_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer receives the second frame");
    assert_eq!(seen_ptr, first_ptr);
    assert_eq!(len, b"data: two\n\n".len());
    // Release the writer's second call before the lane's writer is joined.
    release_tx.send(()).expect("release the writer");
}

/// The protocol publisher's per-lane bytes are exactly the concatenation of
/// `SseFrame::render()`, now built directly in one buffer and moved to the
/// writer.
#[test]
fn the_protocol_publisher_sends_the_rendered_frames_from_one_buffer() {
    let frames = [
        protocols::SseFrame::named(
            "message_start",
            serde_json::json!({"type": "message_start", "message": {"id": "msg_1"}}),
        ),
        protocols::SseFrame::named(
            "content_block_delta",
            serde_json::json!({
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "héllo \"world\""}
            }),
        ),
    ];
    let expected: Vec<u8> = frames
        .iter()
        .flat_map(|frame| frame.render().into_bytes())
        .collect();

    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.sink
        .set_writer(StreamOut::spawn_with(4, move |frame: &[u8]| {
            seen_tx
                .send(frame.to_vec())
                .expect("the test records the frame");
            Ok(())
        }));
    publish_lane_frames(&mut lane, LaneReplyRoute::ProtocolDelta, &frames)
        .expect("the protocol publication queues");
    let bytes = seen_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer receives the publication");
    assert_eq!(bytes, expected, "the protocol frames' bytes changed");
}

#[test]
fn usage_only_chat_publication_reuses_the_lane_frame() {
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.continuous_usage_stats = true;
    lane.tool = true; // The grammar withholds content until the tool-call tail.
    lane.out.push(1);
    let tokenizer = wire_tokenizer();
    let mut expected = Vec::new();
    write_sse_usage(
        &mut expected,
        &lane.chunk,
        lane.chat_stream_usage().unwrap(),
    )
    .unwrap();

    let (tx, rx) = std::sync::mpsc::channel();
    lane.sink.begin_sse().unwrap();
    lane.sink.set_writer(StreamOut::spawn_with(4, move |frame| {
        tx.send(frame.to_vec()).unwrap();
        Ok(())
    }));
    lane.sink.recycle_frame(Vec::with_capacity(512));
    let (count, ()) = crate::serve::tests::alloc_probe::count_allocations(|| {
        stream_delta(&mut lane, &tokenizer, false).unwrap();
    });
    assert_eq!(
        count.allocations, 0,
        "a warmed usage frame is built in place"
    );
    assert_eq!(
        rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap(),
        expected
    );
    assert_eq!(lane.stream_usage_sent, 1);
}

/// A C64 chat tail can include an ITL sample for every publication. Serialize
/// the finish, usage and sentinel in place and hand off that very allocation.
#[test]
fn chat_tail_with_timing_samples_is_one_owned_frame() {
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.sent_role = true;
    lane.include_usage = true;
    lane.continuous_usage_stats = false;
    let resp = serde_json::json!({
        "choices": [{"finish_reason":"tool_calls"}],
        "usage": {"prompt_tokens": 65536, "completion_tokens": 1025},
        "ember": {"itl_ms": vec![12.125; 1024]},
    });
    let mut expected = Vec::new();
    write_sse_tail(&mut expected, &resp, &lane.chunk, true, true, false, false);
    write_sse_done(&mut expected).unwrap();

    let (tx, rx) = std::sync::mpsc::channel();
    lane.sink.set_writer(StreamOut::spawn_with(1, move |frame| {
        tx.send((frame.as_ptr() as usize, frame.to_vec())).unwrap();
        Ok(())
    }));
    let frame = Vec::with_capacity(expected.len());
    let ptr = frame.as_ptr() as usize;
    lane.sink.recycle_frame(frame);
    let _ = crate::serve::host_trace::armed();
    let (cost, ()) = crate::serve::tests::alloc_probe::count_allocations(|| {
        crate::serve::publication::publish_stream_tail(
            &mut lane,
            LaneReplyRoute::ChatFinal,
            &resp,
            None,
        )
        .unwrap();
    });
    assert_eq!(cost.allocations, 0);
    assert_eq!(
        rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap(),
        (ptr, expected)
    );
}

/// The typed chat chunk serializer emits the exact bytes the insertion-ordered
/// `json!` payload did: same field order, role only on the first delta, and
/// `logprobs` after `delta`.
#[test]
fn the_chat_delta_frame_bytes_are_unchanged() {
    let meta = ChunkMeta {
        id: "chatcmpl-1".to_string(),
        model: "test-model".to_string(),
        created: 7,
    };
    let mut frame = Vec::new();
    write_sse_delta(&mut frame, "hello", &meta, false, None, None).expect("a chat delta");
    assert_eq!(
        String::from_utf8(frame).expect("UTF-8"),
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\
         \"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n"
    );

    let mut frame = Vec::new();
    write_sse_delta(&mut frame, "hi", &meta, true, None, None).expect("the first chat delta");
    assert_eq!(
        String::from_utf8(frame).expect("UTF-8"),
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\
         \"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\
         \"content\":\"hi\"}}]}\n\n"
    );

    let mut frame = Vec::new();
    write_sse_delta(
        &mut frame,
        "",
        &meta,
        false,
        Some(serde_json::json!({"content": []})),
        None,
    )
    .expect("a content-empty logprob delta");
    assert_eq!(
        String::from_utf8(frame).expect("UTF-8"),
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\
         \"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\
         \"logprobs\":{\"content\":[]}}]}\n\n"
    );

    let mut frame = Vec::new();
    write_sse_reasoning_delta(&mut frame, &meta, "hm", false, None).expect("a reasoning delta");
    assert_eq!(
        String::from_utf8(frame).expect("UTF-8"),
        "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":7,\
         \"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":\
         {\"reasoning_content\":\"hm\"}}]}\n\n"
    );
}

/// A full writer queue still cancels the lane instead of blocking the step
/// thread: moving the frame into the queue did not change the bound.
#[test]
fn a_full_frame_queue_is_a_cancellation_not_a_block() {
    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let mut out = StreamOut::spawn_with(1, move |_frame: &[u8]| {
        started_tx
            .send(())
            .expect("the writer reports its first frame");
        release_rx.recv().expect("the test releases the writer");
        Ok(())
    });
    let mut first = out.frame();
    first.extend_from_slice(b"one");
    out.send_frame(first).expect("the first frame queues");
    started_rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("the writer takes the first frame");
    let mut second = out.frame();
    second.extend_from_slice(b"two");
    out.send_frame(second)
        .expect("the second frame fills the one-slot queue");
    let mut third = out.frame();
    third.extend_from_slice(b"three");
    let error = out
        .send_frame(third)
        .expect_err("a full queue must not block or silently drop");
    assert_eq!(error.kind(), std::io::ErrorKind::BrokenPipe);
    assert!(
        out.failed(),
        "a full queue must latch the writer-failed cancellation flag"
    );
    // The writer holds the second (queued) frame and will call the closure
    // again; release that call before the writer is joined on drop.
    release_tx.send(()).expect("release the first queued frame");
    release_tx
        .send(())
        .expect("release the second queued frame");
}

/// The protocol publisher renders into its reused buffer; those bytes must be
/// exactly the ones `render()` produced, including the field order the
/// API-compatibility fixtures pin and JSON escaping of the payload.
#[test]
fn sse_frame_render_into_matches_render_byte_for_byte() {
    use protocols::SseFrame;
    let frames = [
        SseFrame::done(),
        SseFrame::data(serde_json::json!({"a": 1, "nested": {"z": [true, null, 3.5]}})),
        SseFrame::named(
            "content_block_delta",
            serde_json::json!({"text": "quote \" backslash \\ newline \n unicode \u{00e9}\u{4e16}"}),
        ),
        SseFrame::named("plain", serde_json::json!([])),
    ];
    for frame in frames {
        let expected = frame.render();
        let mut bytes = Vec::new();
        frame.render_into(&mut bytes);
        assert_eq!(
            String::from_utf8(bytes).expect("rendered bytes are UTF-8"),
            expected,
            "render_into changed the wire bytes: {expected:?}"
        );
    }
}
