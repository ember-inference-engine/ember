//! The `publication` incremental tests; split out of `publication.rs` unchanged.
use super::*;

pub(crate) fn incremental_text_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[{"id":90,"content":"<special>","special":true}],
              "model":{"vocab":{"h":1,"\u00c3":2,"\u00a9":3,"i":4,"\u00f0":5,"\u0141":6,"\u013a":7,"\u0122":8,"\ufffd":9,"\u00ff":10},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .expect("fixture tokenizer")
}

pub(crate) fn reasoning_stop_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[],
              "model":{"vocab":{"reason":1,"STOP":2,"</think>":3,"answer":4},"merges":[],"byte_fallback":false},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .expect("reasoning tokenizer fixture")
}

/// A tokenizer with the byte pieces, an invalid byte and the special
/// markers the close-event state machine reads.
pub(crate) fn publication_tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(
            br#"{
              "version":"1.0",
              "added_tokens":[
                {"id":90,"content":"<special>","special":true},
                {"id":91,"content":"<|channel>","special":true},
                {"id":92,"content":"<channel|>","special":true}
              ],
              "model":{"vocab":{"h":1,"\u00c3":2,"\u00a9":3,"i":4,"\u00f0":5,"\u0141":6,"\u013a":7,"\u0122":8,"\ufffd":9,"\u00ff":10,"a":11,"</think>":12,"\n":13,"thought":14,"b":15,"<":16,"t":17,"hink":18,">":19,"STOP":20},"merges":[],"byte_fallback":true},
              "normalizer":{"pattern":{"String":" "},"content":"\u2581"}
            }"#,
        )
        .expect("publication tokenizer")
}

pub(crate) fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// The append-only decoder must produce exactly the bytes the whole-prefix
/// lossy decode does, at every prefix of a random token stream, with the
/// split-character hold-back and the one finalizing publication.
#[test]
fn incremental_visible_text_matches_full_decode_over_random_streams() {
    let tokenizer = publication_tokenizer();
    let pool = [
        1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 90, 91, 92,
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for case in 0..48 {
        let len = 1 + (xorshift(&mut seed) % 96) as usize;
        let mut ids = Vec::with_capacity(len);
        for _ in 0..len {
            ids.push(pool[(xorshift(&mut seed) % pool.len() as u64) as usize]);
        }
        let mut visible = IncrementalVisibleText::default();
        let mut text_only = IncrementalVisibleText::default();
        let mut end = 0;
        while end < ids.len() {
            let step = 1 + (xorshift(&mut seed) % 5) as usize;
            end = (end + step).min(ids.len());
            let expected = tokenizer.decode_visible(&ids[..end]).expect("whole decode");
            let expected = expected.strip_suffix('\u{FFFD}').unwrap_or(&expected);
            assert_eq!(
                visible.update(&tokenizer, &ids[..end], false).unwrap(),
                expected,
                "stream {case} prefix {end}: {ids:?}"
            );
            text_only
                .ingest_with_ends::<false>(&tokenizer, &ids[..end], false)
                .unwrap();
            assert_eq!(text_only.text(), expected);
        }
        let whole = tokenizer.decode_visible(&ids).expect("whole decode");
        assert_eq!(
            visible.update(&tokenizer, &ids, true).unwrap(),
            whole,
            "finalizing stream {case}: {ids:?}"
        );
        text_only
            .ingest_with_ends::<false>(&tokenizer, &ids, true)
            .unwrap();
        assert_eq!(text_only.text(), whole);
        assert_eq!(text_only.ends.capacity(), 0);
    }
}

#[test]
fn native_visible_offsets_exclude_hidden_ids_and_lossy_plain_prefix() {
    let tok = ember_core::Tokenizer::from_json(
        r#"{"model":{"type":"BPE","vocab":{"Ã":0,"a":1}},"added_tokens":[{"id":2,"content":"<hidden>","special":true},{"id":3,"content":"｜DSML｜","special":false}]}"#.as_bytes(),
    )
    .unwrap();
    let ids = [0, 2, 3, 1];
    let mut visible = IncrementalVisibleText::default();
    for end in 1..=ids.len() {
        visible.ingest_native(&tok, &ids[..end], false).unwrap();
    }
    let text = visible.text();
    assert_eq!(text, "�｜DSML｜a");
    // A stop or SSE boundary can fall inside the visible added token.
    let start = "�｜".len();
    let pieces: Vec<_> = marked_pieces(&text[start..], start, &visible.added).collect();
    assert_eq!(pieces, [("DSML｜", true), ("a", false)]);
    assert_eq!(
        marked_pieces(&text[..start], 0, &visible.added).collect::<Vec<_>>(),
        [("�", false), ("｜", true)]
    );
}

/// Every index the publication keeps must agree with the whole-prefix
/// projection it replaces, at every prefix of a random token stream.
#[test]
fn incremental_indexes_match_the_whole_prefix_projections() {
    let tokenizer = publication_tokenizer();
    let pool = [
        1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 91, 92,
    ];
    let stops = vec!["STOP".to_string(), "ink>".to_string(), "\n\n".to_string()];
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    for case in 0..48 {
        let len = 1 + (xorshift(&mut seed) % 72) as usize;
        let mut ids = Vec::with_capacity(len);
        for _ in 0..len {
            ids.push(pool[(xorshift(&mut seed) % pool.len() as u64) as usize]);
        }
        let mut visible = IncrementalVisibleText::default();
        let mut answer = AnswerTrack::default();
        let mut responses = AnswerTrack::default();
        let mut trimmed = TrimmedText::default();
        let mut stop = StopCursor::default();
        let mut marker = NativePreambleScan::default();
        let mut stripper = MarkerStripper::default();
        let mut end = 0;
        while end < ids.len() {
            let step = 1 + (xorshift(&mut seed) % 4) as usize;
            end = (end + step).min(ids.len());
            let ids = &ids[..end];
            visible.update(&tokenizer, ids, false).unwrap();
            let text = visible.text();
            trimmed.update(text);
            let state = answer.update(&tokenizer, ids, text, false).unwrap();
            let (whole_start, whole_seen) =
                answer_content_state(&tokenizer, ids).expect("whole answer state");
            // The whole-prefix projection decodes the held incomplete tail
            // with a replacement the publication has not released. Project
            // its answer onto the published bytes: the same suffix, minus
            // whatever of it is still held.
            let full = tokenizer.decode_visible(ids).expect("whole decode");
            let held = full.strip_suffix('\u{FFFD}').unwrap_or(&full);
            if held.len() == full.len() && !answer.close.holding() {
                assert_eq!(
                    state.start,
                    whole_start,
                    "stream {case} prefix {end} text {text:?} close {:?} held {}",
                    ember_core::reasoning::reasoning_close(text),
                    answer.close.holding()
                );
            } else {
                // Either the buffered projection decodes a held incomplete
                // tail as a replacement, or the close scanner is waiting for
                // the byte/fence that decides a provisional close (a quoted
                // marker at the prefix end). The publication will release the
                // real bytes at that offset or resolve the close, so the
                // boundary cannot be mapped by a string prefix here. The next
                // publication checks it.
                assert!(state.start <= text.len(), "stream {case} prefix {end}");
            }
            if !answer.close.holding() {
                assert_eq!(state.marker_seen, whole_seen, "stream {case} prefix {end}");
                assert_eq!(
                    state.marker,
                    ember_core::reasoning::reasoning_close(text).map(|c| (c.at, c.len)),
                    "stream {case} prefix {end}"
                );
            }
            let (tool, hold) = marker.update(text, None);
            assert_eq!(
                tool,
                NATIVE_TOOL_MARKERS
                    .iter()
                    .filter_map(|m| text.find(m))
                    .min()
            );
            assert_eq!(
                hold,
                if tool.is_none() {
                    held_native_preamble(text)
                } else {
                    0
                }
            );
            let cut = stop.cut(text, &stops, state.start);
            let whole_cut = cut_at_stop(&stops, text.get(state.start..).unwrap_or(""));
            assert_eq!(
                cut.map(|at| at - state.start),
                whole_cut.map(str::len),
                "stream {case} prefix {end}"
            );
            for base in [0usize, state.start] {
                let answer_text = text.get(base..).unwrap_or("");
                let mut probe = StopCursor::default();
                let base_cut = probe.cut(text, &stops, base);
                let safe = stream_safe_end(text, &stops, base_cut, false, base);
                assert_eq!(
                    &text[base..safe],
                    crate::mtp_serve::streamable_text(answer_text, &stops, false),
                    "stream {case} prefix {end} base {base}"
                );
            }
            for at in [0usize, state.start, text.len()] {
                assert_eq!(
                    trimmed.before(at),
                    text[..at.min(text.len())].trim_end().len(),
                    "stream {case} prefix {end} trim {at}"
                );
            }
            let stripped = stripper.update(text, false);
            let whole = text_markers_removed(text);
            let held = held_marker_prefix(&whole).unwrap_or(whole.len());
            assert_eq!(stripped, &whole[..held], "stream {case} prefix {end}");
            // The protocol sink feeds this track, not `answer`: the
            // Responses projection is the earliest close event by token
            // position, so a marker after a channel close is text.
            let (source, close) = responses
                .update_responses(&tokenizer, ids, text, visible.ends(), false)
                .unwrap();
            let projected = match source {
                AnswerSource::Visible(start) => text.get(start..).unwrap_or(""),
                AnswerSource::Channel => responses.channel_suffix.text(),
            };
            let mut single_sent = 0usize;
            let single =
                responses_stream_delta(&tokenizer, ids, &[], true, false, &mut single_sent)
                    .expect("single-request protocol delta");
            let projected = if close { projected } else { "" };
            assert_eq!(projected, single, "responses stream {case} prefix {end}");
            assert_eq!(
                close,
                responses_close_seen(&tokenizer, ids, &full),
                "responses close {case} prefix {end}"
            );
        }
        // The final publication settles every cursor: a held marker prefix
        // is answer text then, and the channel suffix releases a held
        // character the same way the buffered decode does.
        visible.ingest(&tokenizer, &ids, true).unwrap();
        let text = visible.text();
        let (source, _) = responses
            .update_responses(&tokenizer, &ids, text, visible.ends(), true)
            .unwrap();
        let projected = match source {
            AnswerSource::Visible(start) => text.get(start..).unwrap_or(""),
            AnswerSource::Channel => responses.channel_suffix.text(),
        };
        let mut single_sent = 0usize;
        let single = responses_stream_delta(&tokenizer, &ids, &[], true, true, &mut single_sent)
            .expect("single-request final protocol delta");
        assert_eq!(projected, single, "responses final stream {case}");
        assert_eq!(
            stripper.update(text, true),
            text_markers_removed(text),
            "final strip {case}"
        );
    }
}

/// The regression pin: publishing round k of an 8k-token lane decodes one
/// token, not the prefix. `decoded_bytes` counts every token byte the
/// publication decoder touches; on the parent each round re-decoded the
/// whole output (`decode_visible(&live.out)`), so this bound failed by
/// construction.
#[test]
fn publication_decodes_new_tokens_only() {
    let tokenizer = publication_tokenizer();
    let ids: Vec<u32> = (0..8_192u32)
        .map(|at| match at % 7 {
            0 => 11,
            1 => 13,
            2 => 1,
            3 => 15,
            4 => 14,
            5 => 19,
            _ => 12,
        })
        .collect();
    let stops = vec!["STOP".to_string()];
    let mut state = PublicationState::default();
    let mut decoded_total = 0usize;
    for round in 0..ids.len() {
        let before = state.visible.decoded_bytes();
        let prefix = &ids[..=round];
        state.visible.ingest(&tokenizer, prefix, false).unwrap();
        let text = state.visible.text();
        let decoded = state.visible.decoded_bytes() - before;
        let token_bytes = tokenizer.token_bytes(ids[round]).unwrap().len();
        assert_eq!(
            decoded, token_bytes,
            "round {round} decoded {decoded} bytes for a {token_bytes}-byte token"
        );
        decoded_total += decoded;
        state.trimmed.update(text);
        state
            .answer
            .update(&tokenizer, prefix, text, false)
            .unwrap();
        let _ = state.stops.cut(text, &stops, 0);
        let _ = stream_safe_end(text, &stops, None, false, 0);
        if round % 512 == 0 || round + 1 == ids.len() {
            assert_eq!(
                text,
                tokenizer.decode_visible(prefix).unwrap(),
                "round {round} diverged from the whole decode"
            );
        }
    }
    assert_eq!(
        decoded_total,
        (0..ids.len())
            .map(|id| tokenizer.token_bytes(ids[id]).unwrap().len())
            .sum::<usize>(),
        "one pass over the stream, not one pass per round"
    );
}

/// Receipt harness for the STREAM O(N) inventory: the per-publication cost
/// of each whole-prefix step and of the append-only pipeline at 8k tokens.
/// `cargo test --release --bin ember -- --ignored --nocapture publication_cost_at_8k_tokens`
#[test]
#[ignore = "receipt harness; run with --release --ignored --nocapture"]
fn publication_cost_at_8k_tokens() {
    let tokenizer = publication_tokenizer();
    let ids: Vec<u32> = (0..8_192u32)
        .map(|at| match at % 7 {
            0 => 11,
            1 => 13,
            2 => 1,
            3 => 15,
            4 => 14,
            5 => 19,
            _ => 12,
        })
        .collect();
    let stops = vec!["STOP".to_string(), "thought".to_string()];
    // A width-8 speculative round publishes eight new tokens.
    let width = 8usize;
    let rounds = 100usize;
    let mut whole_decode = 0f64;
    let mut answer_state = 0f64;
    let mut stop_cut = 0f64;
    let mut stream_hold = 0f64;
    let mut append = 0f64;
    let entries: Vec<TokenLogprob> = ids
        .iter()
        .map(|&token| TokenLogprob {
            token,
            logprob: -0.5,
            top: vec![(token, -0.5)],
        })
        .collect();
    let mut old_logprobs = 0f64;
    let mut new_logprobs = 0f64;
    let mut old_logprobs_state = StreamLogprobs::default();
    let mut new_logprobs_state = StreamLogprobs::default();
    let mut state = PublicationState::default();
    let warm = ids.len() - width * rounds;
    state
        .visible
        .ingest(&tokenizer, &ids[..warm], false)
        .unwrap();
    for round in (warm..ids.len()).step_by(width) {
        let end = (round + width).min(ids.len());
        let prefix = &ids[..end];
        let start = std::time::Instant::now();
        let text = tokenizer.decode_visible(prefix).unwrap();
        whole_decode += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        let _ = answer_content_state(&tokenizer, prefix).unwrap();
        answer_state += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        let cut = cut_at_stop(&stops, &text);
        stop_cut += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        let _ = crate::mtp_serve::streamable_text(&text, &stops, false);
        stream_hold += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        old_logprobs_state
            .offer(
                &tokenizer,
                prefix,
                &entries[..end],
                text.len(),
                cut.map(str::len),
            )
            .unwrap();
        old_logprobs += start.elapsed().as_secs_f64() * 1e6;

        let start = std::time::Instant::now();
        state.visible.ingest(&tokenizer, prefix, false).unwrap();
        let text = state.visible.text();
        state.trimmed.update(text);
        state
            .answer
            .update(&tokenizer, prefix, text, false)
            .unwrap();
        let cut = state.stops.cut(text, &stops, 0);
        let _ = stream_safe_end(text, &stops, cut, false, 0);
        append += start.elapsed().as_secs_f64() * 1e6;
        let start = std::time::Instant::now();
        new_logprobs_state
            .offer_ends(
                &tokenizer,
                prefix,
                &entries[..end],
                text.len(),
                cut,
                state.visible.ends(),
            )
            .unwrap();
        new_logprobs += start.elapsed().as_secs_f64() * 1e6;
    }
    let per = |micros: f64| micros / rounds as f64;
    println!("rounds {rounds} at 8k tokens, per publication (µs):");
    println!("  decode_visible(whole prefix)   {:8.1}", per(whole_decode));
    println!("  answer_content_state           {:8.1}", per(answer_state));
    println!("  cut_at_stop(whole answer)      {:8.1}", per(stop_cut));
    println!("  streamable_text(whole answer)  {:8.1}", per(stream_hold));
    println!("  logprob offer (prefix/token)   {:8.1}", per(old_logprobs));
    println!("  append-only text+projections   {:8.1}", per(append));
    println!("  logprob offer_ends             {:8.1}", per(new_logprobs));
}

/// The logprob projection consumes the decoder's per-token boundaries and
/// owes exactly the entries the prefix-decoding form owes.
#[test]
fn incremental_logprob_offer_matches_the_decoding_form() {
    let tokenizer = publication_tokenizer();
    let ids = [11u32, 12, 13, 1, 12, 15, 90, 11];
    let entries: Vec<TokenLogprob> = ids
        .iter()
        .map(|&token| TokenLogprob {
            token,
            logprob: -0.5,
            top: vec![(token, -0.5f32)],
        })
        .collect();
    let mut visible = IncrementalVisibleText::default();
    let mut decoded = StreamLogprobs::default();
    let mut incremental = StreamLogprobs::default();
    for end in 1..=ids.len() {
        visible.update(&tokenizer, &ids[..end], false).unwrap();
        let text = visible.text();
        let content = 0usize;
        let stop = cut_at_stop(&["STOP".to_string()], text).map(str::len);
        decoded
            .offer(&tokenizer, &ids[..end], &entries[..end], content, stop)
            .unwrap();
        incremental
            .offer_ends(
                &tokenizer,
                &ids[..end],
                &entries[..end],
                content,
                stop,
                visible.ends(),
            )
            .unwrap();
        let owed_decoded: Vec<u32> = decoded
            .take_pending()
            .iter()
            .map(|entry| entry.token)
            .collect();
        let owed_incremental: Vec<u32> = incremental
            .take_pending()
            .iter()
            .map(|entry| entry.token)
            .collect();
        assert_eq!(owed_decoded, owed_incremental, "prefix {end}");
        decoded.restart();
        incremental.restart();
    }
}

#[test]
fn incremental_visible_text_holds_split_utf8_and_matches_whole_decode() {
    let tokenizer = incremental_text_tokenizer();
    let ids = [1, 90, 2, 3, 4, 5, 6, 7, 8];
    let mut incremental = IncrementalVisibleText::default();
    for end in 1..=ids.len() {
        let expected = tokenizer.decode_visible(&ids[..end]).expect("whole decode");
        let expected = expected.strip_suffix('\u{FFFD}').unwrap_or(&expected);
        assert_eq!(
            incremental
                .update(&tokenizer, &ids[..end], false)
                .expect("incremental decode"),
            expected,
            "prefix through token {end}"
        );
    }
    assert_eq!(
        incremental.update(&tokenizer, &ids, false).unwrap(),
        "héi😀"
    );
    assert_eq!(
        incremental.update(&tokenizer, &ids, false).unwrap(),
        "héi😀"
    );
}

#[test]
fn incremental_visible_text_accepts_multi_token_publication() {
    let tokenizer = incremental_text_tokenizer();
    let mut incremental = IncrementalVisibleText::default();
    assert_eq!(
        incremental
            .update(&tokenizer, &[1, 2, 3, 4], false)
            .unwrap(),
        "héi"
    );
    assert_eq!(
        incremental
            .update(&tokenizer, &[1, 2, 3, 4, 5, 6], false)
            .unwrap(),
        "héi",
        "a multi-token update can still end in an incomplete character"
    );
    assert_eq!(
        incremental
            .update(&tokenizer, &[1, 2, 3, 4, 5, 6, 7, 8], false)
            .unwrap(),
        "héi😀"
    );
}

#[test]
fn incremental_visible_text_preserves_real_and_invalid_replacements_before_split_utf8() {
    let tokenizer = incremental_text_tokenizer();
    for ids in [&[9u32, 2, 3][..], &[10, 2, 3][..]] {
        let mut incremental = IncrementalVisibleText::default();
        for end in 1..=ids.len() {
            let expected = tokenizer.decode_visible(&ids[..end]).expect("whole decode");
            let expected = expected.strip_suffix('\u{FFFD}').unwrap_or(&expected);
            assert_eq!(
                incremental
                    .update(&tokenizer, &ids[..end], false)
                    .expect("incremental decode"),
                expected,
                "replacement before split character, prefix {end}: {ids:?}"
            );
        }
        assert_eq!(incremental.update(&tokenizer, ids, false).unwrap(), "�é");
    }
}

/// The final sink call releases the held replacement (and an incomplete
/// tail) so the stream ends with exactly the bytes the buffered reply has.
#[test]
fn incremental_visible_text_finalizes_the_buffered_tail() {
    let tokenizer = incremental_text_tokenizer();
    for ids in [&[9u32][..], &[10][..], &[2][..]] {
        let mut incremental = IncrementalVisibleText::default();
        let whole = tokenizer.decode_visible(ids).expect("whole decode");
        let before = incremental.update(&tokenizer, ids, false).unwrap();
        assert_eq!(before, whole.strip_suffix('\u{FFFD}').unwrap_or(&whole));
        assert!(incremental.has_held_tail(), "{ids:?}");
        assert_eq!(incremental.update(&tokenizer, ids, true).unwrap(), whole);
        assert!(!incremental.has_held_tail());
    }
}

/// All single-request incremental sinks (native tools, chat reasoning, plain
/// chat with stops including `""`, and Responses/Messages/Ollama protocol
/// deltas) must publish byte-for-byte identical output to their whole-prefix
/// oracles while decoding each generated token at most once.
#[test]
fn single_request_incremental_sinks_match_whole_prefix_oracles() {
    let tokenizer = publication_tokenizer();
    let chunk = ChunkMeta {
        id: "chatcmpl-parity".into(),
        model: "test-model".into(),
        created: 0,
    };

    // 1. Plain chat + stops (both non-empty and empty stop) vs `single_request_stream_text`.
    let plain_ids = [1u32, 2, 3, 4, 11, 15, 20, 11, 15];
    for stops in [
        vec!["STOP".to_string(), "END".to_string()],
        vec!["".to_string(), "STOP".to_string()],
        Vec::new(),
    ] {
        let mut inc_out = Vec::new();
        let stop_final = std::cell::Cell::new(None);
        let mut publication = PublicationState::default();
        let mut sent = 0usize;
        let mut first_content = None;
        let mut role_sent = false;
        let mut reasoning_sent = 0usize;
        let mut responses_sent = 0usize;
        let mut messages_sent = 0usize;
        let mut usage_sent = 0u64;
        let mut frame = Vec::new();
        for end in 1..=plain_ids.len() {
            let mut sink = SingleRequestNonLogprobSink {
                stream: &mut inc_out,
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
                prompt_len: 8,
                continuous_usage_stats: false,
                usage_sent: &mut usage_sent,
            };
            sink.publish(&plain_ids[..end]).expect("plain step");
        }
        stop_final.set(Some(FinalFlush));
        let mut sink = SingleRequestNonLogprobSink {
            stream: &mut inc_out,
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
            prompt_len: 8,
            continuous_usage_stats: false,
            usage_sent: &mut usage_sent,
        };
        sink.publish(&plain_ids).expect("plain final");

        let mut oracle_out = Vec::new();
        let mut oracle_visible = IncrementalVisibleText::default();
        let mut oracle_sent = 0usize;
        let mut oracle_role = false;
        for (end, finalizing) in (1..=plain_ids.len())
            .map(|e| (e, false))
            .chain(std::iter::once((plain_ids.len(), true)))
        {
            let raw = oracle_visible
                .update(&tokenizer, &plain_ids[..end], finalizing)
                .expect("oracle visible");
            let cut = single_request_stream_text(raw, &stops, finalizing);
            let delta = cut.get(oracle_sent..).unwrap_or("");
            oracle_sent = cut.len();
            if !delta.is_empty() {
                write_sse_delta(&mut oracle_out, delta, &chunk, !oracle_role, None, None)
                    .expect("oracle delta");
                oracle_role = true;
            }
        }
        assert_eq!(inc_out, oracle_out, "plain chat stops={stops:?}");
        assert_eq!(
            publication.visible.decoded_bytes(),
            oracle_visible.decoded_bytes(),
            "decoded each token once for stops={stops:?}"
        );
    }

    // 2. Chat reasoning (`SingleRequestNonLogprobSink`) vs `publish_chat_reasoning_full`.
    let reasoning_ids = [14u32, 11, 15, 12, 13, 1, 2, 3, 4, 20, 11];
    let stops = vec!["STOP".to_string()];
    let mut inc_out = Vec::new();
    let stop_final = std::cell::Cell::new(None);
    let mut publication = PublicationState::default();
    let mut sent = 0usize;
    let mut first_content = None;
    let mut role_sent = false;
    let mut reasoning_sent = 0usize;
    let mut responses_sent = 0usize;
    let mut messages_sent = 0usize;
    let mut usage_sent = 0u64;
    let mut frame = Vec::new();
    for (end, finalizing) in (1..=reasoning_ids.len())
        .map(|e| (e, false))
        .chain(std::iter::once((reasoning_ids.len(), true)))
    {
        if finalizing {
            stop_final.set(Some(FinalFlush));
        }
        let mut sink = SingleRequestNonLogprobSink {
            stream: &mut inc_out,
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
            reasoning_expected: true,
            responses_stream: None,
            messages_stream: None,
            completion_plan: None,
            responses_sent: &mut responses_sent,
            messages_sent: &mut messages_sent,
            prompt_len: 8,
            continuous_usage_stats: false,
            usage_sent: &mut usage_sent,
        };
        sink.publish(&reasoning_ids[..end]).expect("reasoning step");
    }
    let mut oracle_out = Vec::new();
    let mut oracle_visible = IncrementalVisibleText::default();
    let mut oracle_sent = 0usize;
    let mut oracle_reasoning_sent = 0usize;
    let mut oracle_role = false;
    for (end, finalizing) in (1..=reasoning_ids.len())
        .map(|e| (e, false))
        .chain(std::iter::once((reasoning_ids.len(), true)))
    {
        let visible = oracle_visible
            .update(&tokenizer, &reasoning_ids[..end], finalizing)
            .expect("oracle visible");
        publish_chat_reasoning_full(
            &mut oracle_out,
            &tokenizer,
            &reasoning_ids[..end],
            visible,
            &chunk,
            &stops,
            finalizing,
            &mut oracle_reasoning_sent,
            &mut oracle_sent,
            &mut oracle_role,
            None,
        )
        .expect("oracle reasoning");
    }
    assert_eq!(inc_out, oracle_out, "chat reasoning SSE parity");

    // 3. `PublicationState::protocol_stream_delta` vs `responses_stream_delta`
    //    (including empty stops which Responses/Messages/Ollama ignore).
    for reasoning_expected in [true, false] {
        for stops in [
            vec!["".to_string(), "STOP".to_string()],
            vec!["STOP".to_string()],
        ] {
            let mut pub_state = PublicationState::default();
            let mut inc_sent = 0usize;
            let mut oracle_sent = 0usize;
            for (end, finalizing) in (1..=reasoning_ids.len())
                .map(|e| (e, false))
                .chain(std::iter::once((reasoning_ids.len(), true)))
            {
                let got = pub_state
                    .protocol_stream_delta(
                        &tokenizer,
                        &reasoning_ids[..end],
                        &stops,
                        reasoning_expected,
                        finalizing,
                        &mut inc_sent,
                    )
                    .expect("protocol_stream_delta");
                let want = responses_stream_delta(
                    &tokenizer,
                    &reasoning_ids[..end],
                    &stops,
                    reasoning_expected,
                    finalizing,
                    &mut oracle_sent,
                )
                .expect("responses_stream_delta");
                assert_eq!(
                    got, want,
                    "protocol delta mismatch reasoning={reasoning_expected} stops={stops:?} end={end} finalizing={finalizing}"
                );
            }
        }
    }

    // 4. `stream_single_request_native` vs `native_view_full` oracle.
    let fixture = "thought</think>\n<tool_call>\n<function=lookup>\n<parameter=q>hi</parameter>\n</function>\n</tool_call>";
    let (native_tok, char_ids) = char_tokenizer(fixture);
    let native_ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let req = serde_json::json!({
        "messages": [{"role": "user", "content": "lookup"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
            }
        }],
        "stop": ["STOP"],
    });
    let plan = crate::grammar_serve::tool_plan(&req)
        .expect("tool plan")
        .expect("plan");
    let config = native_parser_config(
        &plan,
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        },
        ChoiceFrame::Open,
    );
    let mut inc_native_bytes = Vec::new();
    let mut inc_native = Some(NativeStream::new(config.clone(), chunk.id.as_str()));
    let mut inc_role = false;
    let mut inc_saw_tool = false;
    let mut oracle_native_bytes = Vec::new();
    let mut oracle_native = NativeStream::new(config, chunk.id.as_str());
    let mut oracle_role = false;
    let native_stops = stop_strings(&req);
    for (end, finalizing) in (1..=native_ids.len())
        .map(|e| (e, false))
        .chain(std::iter::once((native_ids.len(), true)))
    {
        let inc_start = inc_native_bytes.len();
        let oracle_start = oracle_native_bytes.len();
        stream_single_request_native(
            &mut inc_native_bytes,
            &req,
            &native_ids[..end],
            false,
            &mut inc_native,
            true,
            &mut inc_role,
            &chunk,
            &native_tok,
            finalizing,
            false,
            &mut inc_saw_tool,
            None,
        )
        .expect("incremental native");
        let full_text = native_tok
            .decode_visible(&native_ids[..end])
            .expect("oracle decode");
        let view = native_view_full(
            &native_tok,
            &native_ids[..end],
            &full_text,
            None,
            &native_stops,
            true,
            finalizing,
            Some(oracle_native.parser.config()),
            Some(&mut oracle_native.close_split),
        )
        .expect("oracle native view");
        stream_native_sse_into(
            &mut oracle_native_bytes,
            &native_stops,
            &mut oracle_native,
            &mut oracle_role,
            &chunk,
            finalizing,
            view,
            None,
        )
        .expect("oracle native sse");
        assert_eq!(
            inc_native_bytes[inc_start..],
            oracle_native_bytes[oracle_start..],
            "native SSE publication at end={end}, finalizing={finalizing}"
        );
    }
    assert!(inc_saw_tool);
}
