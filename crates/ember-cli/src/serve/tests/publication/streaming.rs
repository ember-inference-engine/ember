//! The `publication` streaming tests; split out of `publication.rs` unchanged.
use super::*;

pub(crate) fn streamed_content(frames: &[serde_json::Value]) -> String {
    frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect()
}

/// C13 staging: every copy is issued in block order on one stream, the
/// sources stay alive through the join, and a rejected copy still joins
/// before those sources can drop.
#[test]
fn staged_copies_keep_order_and_join_the_stream_once() {
    let staged = vec![
        (0x1000u64, vec![1u8], "first".to_string()),
        (0x2000, vec![2, 3], "second".into()),
    ];
    let events = std::cell::RefCell::new(Vec::new());
    let counts = staging::stage_async_copies(
        &staged,
        |va, data, label| {
            events
                .borrow_mut()
                .push(format!("copy {label} {va:#x} {}", data.len()));
            Ok(())
        },
        || {
            events.borrow_mut().push("sync".into());
            Ok(())
        },
    )
    .expect("staging");
    assert_eq!((counts.calls(), counts.bytes()), (2, 3));
    assert_eq!(
        events.into_inner(),
        ["copy first 0x1000 1", "copy second 0x2000 2", "sync"]
    );
}

#[test]
fn a_rejected_staged_copy_still_joins_the_stream() {
    let staged = vec![
        (0x1000u64, vec![1u8], "first".to_string()),
        (0x2000, vec![2, 3], "second".into()),
    ];
    let events = std::cell::RefCell::new(Vec::new());
    let error = staging::stage_async_copies(
        &staged,
        |_, _, label| {
            events.borrow_mut().push(format!("copy {label}"));
            if label == "second" {
                Err(anyhow::anyhow!("device fault"))
            } else {
                Ok(())
            }
        },
        || {
            events.borrow_mut().push("sync".into());
            Ok(())
        },
    )
    .expect_err("the copy failure propagates");
    assert!(error.to_string().contains("device fault"), "{error:#}");
    assert_eq!(events.into_inner(), ["copy first", "copy second", "sync"]);
}

#[test]
fn launch_staging_assembles_pending_tokens_and_joins_once() {
    let write = |buffer: &str, len: usize, data: Option<Vec<u8>>| ember_core::frame::FrameWrite {
        launch: 3,
        buffer: buffer.to_string(),
        offset: 0,
        alloc: None,
        data,
        len,
        addr: 0,
        synchronous: false,
        stream: None,
    };
    let block = [
        write("weights", 2, Some(vec![7, 8])),
        write("pending_token_ids", 4, Some(vec![0xff; 4])),
        write("pending_token_ids", 8, Some(vec![0xff; 8])),
        write("zero_fill", 3, None),
    ];
    let refs: Vec<&ember_core::frame::FrameWrite> = block.iter().collect();
    let events = std::cell::RefCell::new(Vec::new());
    let counts = staging::stage_launch_block(
        &refs,
        3,
        "decode1",
        0x0102_0304,
        false,
        |w| {
            Ok(match w.buffer.as_str() {
                "weights" => 0x1000,
                "pending_token_ids" => 0x2000,
                _ => 0x3000,
            })
        },
        |va, data, label| {
            events
                .borrow_mut()
                .push(format!("copy {label} {va:#x} {data:?}"));
            Ok(())
        },
        || {
            events.borrow_mut().push("sync".into());
            Ok(())
        },
    )
    .expect("staging");
    assert_eq!((counts.calls(), counts.bytes()), (4, 17));
    assert_eq!(
        events.into_inner(),
        [
            "copy weights 0x1000 [7, 8]",
            "copy pending_token_ids 0x2000 [4, 3, 2, 1]",
            "copy pending_token_ids 0x2000 [4, 3, 2, 1, 0, 0, 0, 0]",
            "copy zero_fill 0x3000 [0, 0, 0]",
            "sync",
        ]
    );
}

/// C13 batch publication: growing publications of complete UTF-8
/// concatenate to the same visible bytes the buffered reply decodes, with
/// no early replacement character. This exercises the batch helper
/// `stream_delta`, not an SSE handler.
#[test]
fn batch_streamed_visible_text_matches_the_buffered_answer_for_complete_utf8() {
    let (conn, client) = pair();
    let tokenizer = incremental_text_tokenizer();
    let ids = [1u32, 2, 3, 4];
    let mut live = test_live(conn);
    live.req = serde_json::json!({}).into();
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    drop(live);
    let reply = read_reply(client);
    let content = streamed_content(&data_frames(&reply));
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert!(reasoning.is_none(), "an ordinary answer has no reasoning");
    let stops = stop_strings(&serde_json::json!({}));
    let buffered = cut_at_stop(&stops, &answer).unwrap_or(&answer);
    assert_eq!(content, buffered);
    assert!(!content.contains('\u{FFFD}'), "{content:?}");
}

/// C13 terminal replacement: a batch lane whose answer ends in an
/// incomplete UTF-8 tail must publish the lossy decode's U+FFFD on its
/// final publication, not hold it forever. This is the terminal edge of the
/// batch helper, not an SSE handler.
#[test]
fn batch_streamed_visible_text_finalizes_the_terminal_replacement() {
    let (conn, client) = pair();
    let tokenizer = incremental_text_tokenizer();
    let ids = [9u32];
    let mut live = test_live(conn);
    live.req = serde_json::json!({}).into();
    live.out = ids.to_vec();
    stream_delta(&mut live, &tokenizer, false).expect("non-final stream delta");
    stream_delta(&mut live, &tokenizer, true).expect("final stream delta");
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let published: Vec<&str> = frames
        .iter()
        .filter_map(|frame| frame["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        published,
        vec!["\u{FFFD}"],
        "the non-final call sends nothing; the final call sends the replacement"
    );
    let content = streamed_content(&frames);
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert!(reasoning.is_none(), "an ordinary answer has no reasoning");
    let stops = stop_strings(&serde_json::json!({}));
    let buffered = cut_at_stop(&stops, &answer).unwrap_or(&answer);
    assert_eq!(buffered, "\u{FFFD}", "the whole decode is one replacement");
    assert_eq!(content, buffered);
}

/// The predicate that gates the final publication: every streaming
/// transform needs it, and the plain visible sink needs it unless the
/// answer is a tool call or a logprob stream.
#[test]
fn final_flush_requires_streaming_and_a_transform() {
    let plain = final_flush(true, false, false, false, false, false, true, false);
    assert!(plain.is_some(), "the plain visible sink finalizes");
    assert!(
        final_flush(true, false, false, false, false, false, true, true).is_none(),
        "a tool call's JSON is a tail delta, never this sink"
    );
    assert!(
        final_flush(true, false, false, false, false, false, false, false).is_none(),
        "a logprob stream cuts in the answer itself"
    );
    assert!(final_flush(true, true, false, false, false, false, false, false).is_some());
    assert!(final_flush(true, false, true, false, false, false, false, false).is_some());
    assert!(final_flush(true, false, false, true, false, false, false, false).is_some());
    assert!(final_flush(true, false, false, false, true, false, false, false).is_some());
    assert!(
        final_flush(true, false, false, false, false, true, false, false).is_some(),
        "a native lane finalizes its held parser tail even without logprobs"
    );
    assert!(
        final_flush(false, true, true, true, true, false, true, false).is_none(),
        "a non-streaming request has nothing to flush"
    );
}

/// The plain visible sink's real wire path (`visible_stream_text` into
/// `write_sse_delta`): a UTF-8 character split across tokens and a terminal
/// incomplete byte both concatenate to the buffered answer, and neither
/// holds its replacement forever. This is the sink transform the handlers
/// use; it is not the batch helper.
#[test]
fn sse_visible_text_finalizes_split_utf8_and_matches_the_buffered_answer() {
    let cases: [&[u32]; 2] = [&[1, 2, 3, 4, 5, 6], &[9]];
    for ids in cases {
        let (mut conn, client) = pair();
        let tokenizer = incremental_text_tokenizer();
        let meta = ChunkMeta::new("test-model");
        let mut visible = IncrementalVisibleText::default();
        let mut sent = 0usize;
        let mut sent_role = false;
        for end in 1..=ids.len() {
            let piece =
                visible_stream_text(&mut visible, &tokenizer, &ids[..end], false, false, false)
                    .expect("visible stream text");
            let delta = piece.get(sent..).unwrap_or("");
            sent = piece.len();
            if !delta.is_empty() {
                write_sse_delta(&mut conn.stream, delta, &meta, !sent_role, None, None)
                    .expect("write delta");
                sent_role = true;
            }
        }
        let piece = visible_stream_text(&mut visible, &tokenizer, ids, false, false, true)
            .expect("final visible stream text");
        let delta = piece.get(sent..).unwrap_or("");
        if !delta.is_empty() {
            write_sse_delta(&mut conn.stream, delta, &meta, !sent_role, None, None)
                .expect("write final delta");
        }
        drop(conn);
        let reply = read_reply(client);
        let content = streamed_content(&data_frames(&reply));
        let (reasoning, answer) = split_answer(&tokenizer, ids).expect("buffered split");
        assert!(reasoning.is_none(), "an ordinary answer has no reasoning");
        let stops = stop_strings(&serde_json::json!({}));
        let buffered = cut_at_stop(&stops, &answer).unwrap_or(&answer);
        assert_eq!(content, buffered, "case {ids:?}");
        assert_eq!(
            tokenizer.decode_visible(ids).expect("whole decode"),
            content,
            "case {ids:?}"
        );
    }
    // The terminal incomplete byte is released, not held forever.
    assert_eq!(
        incremental_text_tokenizer()
            .decode_visible(&[9])
            .expect("whole decode"),
        "\u{FFFD}"
    );
}

/// C13 stop semantics with a reasoning preamble: a client stop that occurs
/// in the reasoning text must not truncate the stream. The batch lane
/// withholds the preamble until the close marker and cuts only the answer,
/// exactly as `split_answer` does for the buffered reply.
#[test]
fn batch_stop_in_reasoning_does_not_drop_the_answer() {
    let (conn, client) = pair();
    let tokenizer = reasoning_stop_tokenizer();
    let ids = [1u32, 2, 3, 4];
    let mut live = test_live(conn);
    live.reasoning_expected = true;
    live.req = serde_json::json!({"stop": ["STOP"]}).into();
    let stops = stop_strings(&live.req);
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert_eq!(reasoning.as_deref(), Some("reasonSTOP"));
    assert_eq!(answer, "answer");
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    drop(live);
    let reply = read_reply(client);
    let content = streamed_content(&data_frames(&reply));
    let expected = cut_at_stop(&stops, &answer).unwrap_or(&answer);
    assert_eq!(content, expected, "the answer survives a stop in reasoning");
    assert!(!content.contains("STOP"), "{content:?}");
    assert!(!content.contains("reason"), "{content:?}");
}

/// Usage attribution is region membership, per lane. The close delimiter
/// belongs to reasoning, the tokens after it are answer content, and an
/// ordinary lane reports zero rather than borrowing its sibling's count.
#[test]
fn reasoning_token_count_credits_published_regions_only() {
    let tokenizer = reasoning_stop_tokenizer();
    // reason + STOP + `</think>` + answer
    assert_eq!(reasoning_token_count(&tokenizer, &[1, 2, 3, 4], false), 3);
    assert_eq!(reasoning_token_count(&tokenizer, &[1, 2, 3, 4], true), 3);
    assert_eq!(
        reasoning_token_count(&tokenizer, &[1, 4], false),
        0,
        "a stream with no close marker publishes no reasoning region"
    );
    assert_eq!(
        reasoning_token_count(&tokenizer, &[3, 4], false),
        0,
        "a close delimiter with no preamble credits nothing"
    );
    let lanes = [vec![1u32, 2, 3, 4], vec![1, 4]];
    let counts: Vec<usize> = lanes
        .iter()
        .map(|ids| reasoning_token_count(&tokenizer, ids, false))
        .collect();
    assert_eq!(counts, [3, 0], "one lane's count never leaks into another");

    let channel = ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{"h":1,"i":2,"thought":4,"answer":6},"merges":[],"byte_fallback":false},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .unwrap();
    assert_eq!(
        reasoning_token_count(&channel, &[91, 4, 92, 6], false),
        3,
        "the channel open, thought and close are reasoning; the answer is not"
    );
    assert_eq!(
        reasoning_token_count(&channel, &[91, 4], false),
        2,
        "an open channel with no close publishes its thought as reasoning"
    );
    assert_eq!(
        reasoning_token_count(&channel, &[1, 2, 91, 4, 92, 6], false),
        3,
        "content before the channel is not part of the reasoning region"
    );

    // The reply's published reasoning_content is the Chat authority: a tool
    // call that publishes no reasoning reports zero even if a marker was
    // generated before the call.
    assert_eq!(
        chat_reasoning_tokens_for_reply(&tokenizer, &[1, 2, 3, 4], None),
        0
    );
    assert_eq!(
        chat_reasoning_tokens_for_reply(&tokenizer, &[1, 2, 3, 4], Some("reasonSTOP")),
        3
    );
    // A native parser can flush an unclosed prefix from finish(); its
    // published text is locatable even though split_answer has no marker.
    let (native, native_ids) = replay_tokenizer();
    for reasoning in ["why", "hi", "think"] {
        let native_tokens = format!("<think>{reasoning}")
            .chars()
            .map(|ch| native_ids[&ch])
            .collect::<Vec<_>>();
        assert_eq!(
            chat_reasoning_tokens_for_reply(&native, &native_tokens, Some(reasoning)),
            native_tokens.len() as u64,
            "terminal-flushed native reasoning is credited: {reasoning}"
        );
    }

    // Responses counts a reasoning region only when its projection expected
    // one; a marker in a thinking-disabled request stays answer content.
    let prompt = [1u32, 2];
    let disabled = responses_usage_for(&tokenizer, &prompt, &[1, 2, 3, 4], 0, false);
    assert_eq!(
        disabled["output_tokens_details"]["reasoning_tokens"], 0,
        "a thinking-disabled Responses projection reports no reasoning"
    );
    let enabled = responses_usage_for(&tokenizer, &prompt, &[1, 2, 3, 4], 0, true);
    assert_eq!(
        enabled["output_tokens_details"]["reasoning_tokens"], 3,
        "an expected Responses region is counted"
    );
}

/// C13 stop semantics: a batch lane cuts where the buffered reply cuts and
/// publishes nothing past the first client stop string.
#[test]
fn streamed_visible_text_cuts_at_the_client_stop_like_the_buffered_answer() {
    let (conn, client) = pair();
    let tokenizer = wire_tokenizer();
    let ids = [1u32, 2, 3];
    let mut live = test_live(conn);
    live.req = serde_json::json!({"stop": ["STOP"]}).into();
    let stops = stop_strings(&live.req);
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert!(reasoning.is_none(), "an ordinary answer has no reasoning");
    let expected = cut_at_stop(&stops, &answer).expect("the stop cuts");
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    drop(live);
    let reply = read_reply(client);
    let content = streamed_content(&data_frames(&reply));
    assert_eq!(content, expected);
    assert!(!content.contains("STOP"), "{content:?}");
}

/// A stop sequence can straddle publication boundaries. The dense stream
/// must hold a suffix that is still a proper prefix of the stop, or it
/// publishes bytes the buffered answer cuts away. Before the holdback this
/// case streamed `hi STO`, while the buffered reply was `hi `.
#[test]
fn streamed_stop_across_tokens_is_withheld_until_it_fires() {
    let text = "hi STOP tail";
    let (tokenizer, ids_by_char) = char_tokenizer(text);
    let ids: Vec<u32> = text.chars().map(|ch| ids_by_char[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = serde_json::json!({"stop": ["STOP"]}).into();
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    let (_, buffered) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert_eq!(
        cut_at_stop(&stop_strings(&live.req), &buffered),
        Some("hi ")
    );
    drop(live);
    let reply = read_reply(client);
    let content = streamed_content(&data_frames(&reply));
    assert_eq!(content, "hi ", "no partial stop bytes were published");
    assert!(
        !content.contains('S'),
        "the stop prefix was held: {content:?}"
    );
}

/// Holding a possible stop prefix must not lose ordinary trailing text: the
/// final flush releases a suffix that never became a stop.
#[test]
fn streamed_unmatched_stop_prefix_is_released_at_finalization() {
    let text = "hi ST";
    let (tokenizer, ids_by_char) = char_tokenizer(text);
    let ids: Vec<u32> = text.chars().map(|ch| ids_by_char[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = serde_json::json!({"stop": ["STOP"]}).into();
    for end in 1..=ids.len() {
        live.out = ids[..end].to_vec();
        stream_delta(&mut live, &tokenizer, end == ids.len()).expect("stream delta");
    }
    drop(live);
    let reply = read_reply(client);
    assert_eq!(streamed_content(&data_frames(&reply)), "hi ST");
}
