use super::*;

/// Receipt harness for the 4-lane publication: one `stream_delta` frame per
/// chat lane and a two-frame protocol publication per lane. Run with
/// `cargo test --release --bin ember -- --ignored --nocapture four_lane_publication_cost`.
#[test]
#[ignore = "receipt harness; run with --release --ignored --nocapture"]
fn four_lane_publication_cost() {
    let (tokenizer, _) = replay_tokenizer();
    let piece = tokenizer
        .encode("the quick brown fox jumps over the lazy dog ")
        .expect("the replay tokenizer encodes");
    let tokens: Vec<u32> = piece.iter().copied().cycle().take(8).collect();
    let expected = tokenizer
        .decode_visible(&tokens)
        .expect("the replay tokenizer decodes");

    let (mut lanes, _records, _clients) = four_recording_lanes();
    for _ in 0..20 {
        for lane in lanes.iter_mut() {
            lane.out.extend_from_slice(&tokens);
        }
        for lane in lanes.iter_mut() {
            stream_delta(lane, &tokenizer, false).expect("warm chat publication");
        }
    }
    let mut samples = Vec::new();
    for _ in 0..300 {
        for lane in lanes.iter_mut() {
            lane.out.extend_from_slice(&tokens);
        }
        let started = std::time::Instant::now();
        for lane in lanes.iter_mut() {
            stream_delta(lane, &tokenizer, false).expect("chat publication");
        }
        samples.push(started.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    println!(
        "chat 4 lanes x 8 tokens: p50 {:.1} us, p90 {:.1} us ({} bytes)",
        samples[150] as f64 / 1000.0,
        samples[270] as f64 / 1000.0,
        expected.len()
    );

    let frames = [
        protocols::SseFrame::named(
            "message_start",
            serde_json::json!({"type": "message_start", "message": {"id": "msg_1"}}),
        ),
        protocols::SseFrame::named(
            "content_block_delta",
            serde_json::json!({
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": expected}
            }),
        ),
    ];
    let (mut lanes, _records, _clients) = four_recording_lanes();
    for _ in 0..20 {
        for lane in lanes.iter_mut() {
            publish_lane_frames(lane, LaneReplyRoute::ProtocolDelta, &frames)
                .expect("warm protocol publication");
        }
    }
    let mut samples = Vec::new();
    for _ in 0..300 {
        let started = std::time::Instant::now();
        for lane in lanes.iter_mut() {
            publish_lane_frames(lane, LaneReplyRoute::ProtocolDelta, &frames)
                .expect("protocol publication");
        }
        samples.push(started.elapsed().as_nanos() as u64);
    }
    samples.sort_unstable();
    println!(
        "protocol 4 lanes x 2 frames: p50 {:.1} us, p90 {:.1} us",
        samples[150] as f64 / 1000.0,
        samples[270] as f64 / 1000.0
    );
}

/// Four streaming chat lanes with recording writers. The client halves stay
/// alive for the lane's headers; the publication path after the first frame is
/// the bounded writer, exactly as production.
fn four_recording_lanes() -> (
    Vec<Live>,
    Vec<Arc<std::sync::Mutex<Vec<u8>>>>,
    Vec<TcpStream>,
) {
    let mut lanes = Vec::new();
    let mut records = Vec::new();
    let mut clients = Vec::new();
    for slot in 0..4i64 {
        let (conn, client) = pair();
        let mut lane = test_live(conn);
        lane.slot = slot;
        lane.state_slot = slot + 1;
        lane.streaming = true;
        lane.budget = 1_000_000;
        let record = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink_record = Arc::clone(&record);
        // The probe publishes as fast as it can, unlike a decode round; a
        // wide test queue keeps the harness from measuring its own back-pressure.
        lane.sink
            .set_writer(StreamOut::spawn_with(512, move |frame: &[u8]| {
                sink_record
                    .lock()
                    .expect("the test records the frame")
                    .extend_from_slice(frame);
                Ok(())
            }));
        lanes.push(lane);
        records.push(record);
        clients.push(client);
    }
    (lanes, records, clients)
}
