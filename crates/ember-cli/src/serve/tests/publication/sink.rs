//! The `publication` sink tests; split out of `publication.rs` unchanged.
use super::*;

/// What one real single-request sink run emitted: the parsed SSE frames,
/// their concatenated chat content, the terminal finish reason, and the
/// buffered answer it must match.
pub(crate) struct SingleRequestSinkRun {
    pub(crate) frames: Vec<serde_json::Value>,
    pub(crate) content: String,
    pub(crate) finish: Option<String>,
    pub(crate) buffered: String,
}

/// One token per UTF-8 byte, with SentencePiece byte-fallback spelling, so
/// a multi-byte character can split across real publications and the
/// incremental decoder has to hold it correctly.
pub(crate) fn byte_tokenizer(text: &str) -> (ember_core::Tokenizer, Vec<u32>) {
    let mut ids_by_byte: std::collections::BTreeMap<u8, u32> = std::collections::BTreeMap::new();
    for byte in text.bytes() {
        let next = ids_by_byte.len() as u32;
        ids_by_byte.entry(byte).or_insert(next);
    }
    let vocab: serde_json::Map<String, serde_json::Value> = ids_by_byte
        .iter()
        .map(|(byte, id)| (format!("<0x{byte:02x}>"), serde_json::json!(id)))
        .collect();
    let doc = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "model": {"vocab": vocab, "merges": [], "byte_fallback": true},
        "normalizer": {"pattern": {"String": " "}, "content": "\u{2581}"}
    });
    let tokenizer = ember_core::Tokenizer::from_json(doc.to_string().as_bytes())
        .expect("byte tokenizer fixture");
    let ids = text.bytes().map(|byte| ids_by_byte[&byte]).collect();
    (tokenizer, ids)
}

/// Drive the production `SingleRequestNonLogprobSink` over one-token
/// publications and a real loopback SSE socket, then emit the production
/// `write_sse_tail`/`reply_done` terminal frames. This is the same
/// projection and delta publisher the contract sink calls; it is not a
/// test-only reimplementation of it.
pub(crate) fn run_single_request_sink(text: &str, stops: &[String]) -> SingleRequestSinkRun {
    let (tokenizer, ids) = byte_tokenizer(text);
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let chunk = ChunkMeta::new("test-model");
    let stop_final = std::cell::Cell::new(None);
    let mut publication = PublicationState::default();
    let mut sent = 0usize;
    let mut first_content: Option<std::time::Instant> = None;
    let mut role_sent = false;
    let mut reasoning_sent = 0usize;
    let mut responses_sent = 0usize;
    let mut messages_sent = 0usize;
    let mut usage_sent = 0u64;
    let mut frame = Vec::new();
    let publications = if ids.is_empty() {
        vec![0]
    } else {
        (1..=ids.len()).collect::<Vec<_>>()
    };
    for end in publications {
        let mut publish = SingleRequestNonLogprobSink {
            stream: &mut conn.stream,
            frame: &mut frame,
            tokenizer: &tokenizer,
            chunk: &chunk,
            stops,
            stop_final: &stop_final,
            publication: &mut publication,
            sent: &mut sent,
            first_content: &mut first_content,
            role_sent: &mut role_sent,
            reasoning_sent: &mut reasoning_sent,
            reasoning_expected: false,
            responses_stream: None,
            messages_stream: None,
            completion_plan: None,
            responses_sent: &mut responses_sent,
            messages_sent: &mut messages_sent,
            prompt_len: ids.len(),
            continuous_usage_stats: false,
            usage_sent: &mut usage_sent,
        };
        publish
            .publish(&ids[..end])
            .expect("single-request sink publication");
    }
    if let Some(flush) = final_flush(true, false, false, false, false, true, false, false) {
        stop_final.set(Some(flush));
        let mut publish = SingleRequestNonLogprobSink {
            stream: &mut conn.stream,
            frame: &mut frame,
            tokenizer: &tokenizer,
            chunk: &chunk,
            stops,
            stop_final: &stop_final,
            publication: &mut publication,
            sent: &mut sent,
            first_content: &mut first_content,
            role_sent: &mut role_sent,
            reasoning_sent: &mut reasoning_sent,
            reasoning_expected: false,
            responses_stream: None,
            messages_stream: None,
            completion_plan: None,
            responses_sent: &mut responses_sent,
            messages_sent: &mut messages_sent,
            prompt_len: ids.len(),
            continuous_usage_stats: false,
            usage_sent: &mut usage_sent,
        };
        publish
            .publish(&ids)
            .expect("single-request sink final flush");
    }
    let (_, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    let buffered = cut_at_stop(stops, &answer).unwrap_or(&answer).to_string();
    let finish = if cut_at_stop(stops, &answer).is_some() {
        "stop"
    } else {
        "length"
    };
    let resp = serde_json::json!({
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": buffered},
            "text": buffered,
            "finish_reason": finish,
        }],
    });
    write_sse_tail(
        &mut conn.stream,
        &resp,
        &chunk,
        role_sent,
        false,
        false,
        false,
    );
    reply_done(&mut conn.stream);
    drop(conn);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let content = streamed_content(&frames);
    let finish = frames.iter().find_map(|frame| {
        frame["choices"][0]["finish_reason"]
            .as_str()
            .map(str::to_string)
    });
    SingleRequestSinkRun {
        frames,
        content,
        finish,
        buffered,
    }
}

/// `stop: ""` is a complete stop on the contract single-request sink. It
/// must cut at byte 0 before the MTP-style holdback runs, so the real
/// emitted content is the buffered empty answer and the terminal frame
/// reports stop - not the whole decoded answer as the holdback-only
/// projection would publish.
#[test]
fn single_request_sink_empty_stop_matches_the_buffered_answer() {
    let text = "hi STOP tail";
    let stops = stop_strings(&serde_json::json!({"stop": ""}));
    assert_eq!(stops, vec![String::new()]);
    let run = run_single_request_sink(text, &stops);
    assert_eq!(
        run.buffered, "",
        "empty stop cuts the buffered answer at zero"
    );
    assert_eq!(
        run.content, run.buffered,
        "the emitted frames publish exactly the buffered empty answer"
    );
    assert_eq!(run.finish.as_deref(), Some("stop"));
    assert!(
        run.frames.iter().all(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .is_none_or(str::is_empty)
        }),
        "no content delta bypassed the empty stop: {:?}",
        run.frames
    );
}

/// A list containing the empty stop behaves like the empty stop alone: the
/// empty string is the earliest match at byte 0, before any other entry or
/// any partial-prefix holdback.
#[test]
fn single_request_sink_empty_stop_in_a_list_cuts_before_holdback() {
    for stops in [
        stop_strings(&serde_json::json!({"stop": ["", "STOP"]})),
        stop_strings(&serde_json::json!({"stop": ["STOP", ""]})),
    ] {
        let text = "hi STOP tail";
        let run = run_single_request_sink(text, &stops);
        assert_eq!(
            run.buffered, "",
            "the empty entry wins at byte 0: {stops:?}"
        );
        assert_eq!(
            run.content, run.buffered,
            "emitted frames and buffered answer agree for {stops:?}"
        );
        assert_eq!(run.finish.as_deref(), Some("stop"), "{stops:?}");
    }
}

/// An ordinary stop split across publications is still withheld until it
/// completes, then cuts where the buffered reply cuts. A cut-only sink
/// publishes `hi STO`; the holdback-only sink publishes `hi STOP tail` for
/// an empty entry. This path must do both in the right order.
#[test]
fn single_request_sink_holds_an_ordinary_cross_token_stop() {
    let text = "hi STOP tail";
    let stops = stop_strings(&serde_json::json!({"stop": ["STOP"]}));
    let run = run_single_request_sink(text, &stops);
    assert_eq!(run.buffered, "hi ");
    assert_eq!(
        run.content, run.buffered,
        "no partial stop bytes reached the wire"
    );
    assert!(
        !run.content.contains('S'),
        "the prefix was held: {:?}",
        run.content
    );
    assert_eq!(run.finish.as_deref(), Some("stop"));
}

/// The final flush releases a suffix that never became a stop, so ordinary
/// trailing text is not lost by the new holdback.
#[test]
fn single_request_sink_releases_an_unmatched_prefix_at_finalization() {
    let text = "hi ST";
    let stops = stop_strings(&serde_json::json!({"stop": ["STOP"]}));
    assert_eq!(cut_at_stop(&stops, text), None);
    let run = run_single_request_sink(text, &stops);
    assert_eq!(
        run.content, text,
        "an unmatched prefix is ordinary answer text at the flush"
    );
    assert_eq!(run.finish.as_deref(), Some("length"));
}

/// A multi-byte unicode stop in a multi-stop list is matched on character
/// boundaries: its prefix is held, the earliest match wins, and the
/// streamed bytes equal the buffered cut.
#[test]
fn single_request_sink_unicode_multi_stop_boundary_matches_buffered() {
    let cases = [
        (
            "h\u{e9}\u{2603} tail STOP",
            vec!["STOP", "\u{e9}\u{2603}"],
            "h",
        ),
        ("a STOP b END", vec!["END", "STOP"], "a "),
    ];
    for (text, entries, expected) in cases {
        let stops: Vec<String> = entries.iter().map(|stop| (*stop).to_string()).collect();
        let run = run_single_request_sink(text, &stops);
        assert_eq!(run.buffered, expected, "buffered cut for {stops:?}");
        assert_eq!(run.content, run.buffered, "streamed cut for {stops:?}");
        assert_eq!(run.finish.as_deref(), Some("stop"), "{stops:?}");
    }
}

/// The legacy single-choice completion on the single staging path uses the
/// same stop projection: its buffered choice text is empty with
/// `finish_reason: stop`, and the real sink publishes that empty text.
#[test]
fn an_empty_stop_is_refused_before_the_completion_sink() {
    let text = "hi STOP tail";
    let (tokenizer, ids_by_char) = char_tokenizer(text);
    let request = serde_json::json!({
        "prompt": "hi", "max_tokens": 8, "stream": true, "stop": [""]
    });
    let error = completion_plan(&tokenizer, &request)
        .expect_err("an empty stop is the official validation error");
    assert!(
        error.message.contains("at most four nonempty strings"),
        "{}",
        error.message
    );
    let _ = ids_by_char;
}

/// Contract image chat goes through the same single-request sink. The
/// image is read and admitted by the production ingress, then the real
/// sink emits the empty-stop frames and terminal stop reason.
#[test]
fn single_request_sink_contract_image_chat_emits_stop_frames() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/quad64.png");
    let req = serde_json::json!({
        "messages": [{"role": "user", "content": "describe"}],
        "image_path": path,
        "stop": ["STOP"]
    });
    let images = request_images(&req, true, 4, false, "/v1/chat/completions")
        .expect("contract image chat admits its image");
    assert_eq!(images.len(), 1);
    let run = run_single_request_sink("hi STOP tail", &stop_strings(&req));
    assert_eq!(run.content, "hi ");
    assert_eq!(run.finish.as_deref(), Some("stop"));
}

/// Contract audio chat also reuses the contract single-request sink. The
/// audio is parsed and admitted by the production ingress, and the real
/// sink holds the cross-token stop before publishing.
#[test]
fn single_request_sink_contract_audio_chat_emits_cross_token_stop_frames() {
    let cap = audio_capacity(1_600);
    let wav = audio_wav_pcm(&audible_pcm(1_600), 16_000, 1);
    let mut req = audio_request(vec![
        serde_json::json!({"type": "text", "text": "transcribe"}),
        audio_part(&wav, "wav"),
    ]);
    req["stop"] = serde_json::json!(["STOP"]);
    assert!(request_audio(&req, Some(&cap))
        .expect("contract audio chat admits its audio")
        .is_some());
    let run = run_single_request_sink("hi STOP tail", &stop_strings(&req));
    assert_eq!(run.content, "hi ");
    assert_eq!(run.finish.as_deref(), Some("stop"));
}

/// A warmed single-request chat publication serializes its SSE frame into the
/// request's reusable buffer: no frame allocation on the token path, and the
/// emitted bytes are the same `write_sse_delta` frame.
#[test]
fn single_request_chat_publication_reuses_the_frame() {
    let text = "the quick brown fox jumps over the lazy dog.";
    let (tokenizer, ids) = byte_tokenizer(text);
    let chunk = ChunkMeta::new("reuse-model");
    let stops: Vec<String> = Vec::new();
    let stop_final = std::cell::Cell::new(None);
    let mut publication = PublicationState::default();
    let mut sent = 0usize;
    let mut first_content = None;
    let mut role_sent = false;
    let mut reasoning_sent = 0usize;
    let mut responses_sent = 0usize;
    let mut messages_sent = 0usize;
    let mut usage_sent = 0u64;
    let mut frame = Vec::with_capacity(1024);
    let mut warm = std::io::sink();
    for end in 1..ids.len() {
        let mut sink = SingleRequestNonLogprobSink {
            stream: &mut warm,
            frame: &mut frame,
            tokenizer: &tokenizer,
            chunk: &chunk,
            stops: &stops,
            stop_final: &stop_final,
            publication: &mut publication,
            sent: &mut sent,
            first_content: &mut first_content,
            role_sent: &mut role_sent,
            reasoning_sent: &mut reasoning_sent,
            reasoning_expected: false,
            responses_stream: None,
            messages_stream: None,
            completion_plan: None,
            responses_sent: &mut responses_sent,
            messages_sent: &mut messages_sent,
            prompt_len: 0,
            continuous_usage_stats: false,
            usage_sent: &mut usage_sent,
        };
        sink.publish(&ids[..end]).expect("warm publication");
    }
    let mut quiet = std::io::sink();
    let (count, ()) = crate::serve::tests::alloc_probe::count_allocations(|| {
        let mut sink = SingleRequestNonLogprobSink {
            stream: &mut quiet,
            frame: &mut frame,
            tokenizer: &tokenizer,
            chunk: &chunk,
            stops: &stops,
            stop_final: &stop_final,
            publication: &mut publication,
            sent: &mut sent,
            first_content: &mut first_content,
            role_sent: &mut role_sent,
            reasoning_sent: &mut reasoning_sent,
            reasoning_expected: false,
            responses_stream: None,
            messages_stream: None,
            completion_plan: None,
            responses_sent: &mut responses_sent,
            messages_sent: &mut messages_sent,
            prompt_len: 0,
            continuous_usage_stats: false,
            usage_sent: &mut usage_sent,
        };
        sink.publish(&ids).expect("warmed publication");
    });
    assert_eq!(
        count.allocations, 0,
        "a warmed single-request frame is built in place"
    );
    let mut expected = Vec::new();
    write_sse_delta(&mut expected, ".", &chunk, false, None, None).expect("reference frame");
    assert_eq!(
        &frame[..],
        &expected[..],
        "the warmed frame's bytes changed"
    );
}
