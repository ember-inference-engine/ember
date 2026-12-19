//! Native stream publication: preamble, reasoning, parser terminals, caps, and the recorded tool turn.
use super::*;

#[test]
fn native_sse_publishes_a_large_argument_before_the_parameter_close() {
    let value: String = "abcdefghij".repeat(2_000);
    let fixture = format!("<tool_call>\n<function=lookup>\n<parameter=query>\n{value}");
    let (tokenizer, char_ids) = char_tokenizer(&fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.out = ids;
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, false).expect("partial value stream");
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let mut fragments = Vec::new();
    for frame in &frames {
        if let Some(delta) = frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .and_then(|calls| calls.first())
            .and_then(|call| call["function"]["arguments"].as_str())
        {
            fragments.push(delta.to_string());
        }
    }
    assert!(
        fragments.len() > 2,
        "a large value has more than two pre-close argument deltas: {reply}"
    );
    let largest = fragments.iter().map(String::len).max().unwrap_or(0);
    assert!(
        largest <= 128,
        "no terminal-only interior blob: largest fragment {largest}"
    );
    let arguments: String = fragments.concat();
    assert!(
        arguments.contains("abcdefgh"),
        "value bytes are already on the wire: {reply}"
    );
    assert!(
        !arguments.contains(&value),
        "the whole value is not one terminal fragment"
    );
}

#[test]
fn native_stream_holds_back_a_multibyte_tail_without_panicking() {
    let text = "hello é";
    let (tokenizer, char_ids) = char_tokenizer(text);
    let ids: Vec<u32> = text.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = serde_json::json!({"stop": ["ab"]}).into();
    live.out = ids;
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec![],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, false)
        .expect("the held-back byte is a char boundary");
    drop(live);
    let _ = read_reply(client);
}

/// A native turn published nothing until `</think>` (ticket `AGENT REPLAY
/// 2`): the client's first frame arrived only after the whole thinking
/// block. The prompt-opened preamble now streams token by token, holding
/// only the whitespace the buffered split trims.
#[test]
fn a_native_preamble_publishes_before_the_close_marker() {
    let recorded = recorded_native_turn();
    let text = recorded_native_text(&recorded);
    let request = recorded["request"].clone();
    let (tokenizer, char_ids) = char_tokenizer(&text);
    let ids: Vec<u32> = text.chars().map(|ch| char_ids[&ch]).collect();
    let close = text
        .find("</think>")
        .expect("the recorded turn closes thinking");
    let close_tokens = text[..close].chars().count();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = request.clone().into();
    live.reasoning_expected = true;
    live.native = Some(recorded_native_stream(&request));
    for id in &ids[..close_tokens] {
        live.out.push(*id);
        stream_native_delta(&mut live, &tokenizer, false).expect("live preamble");
    }
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let (reasoning, calls, content) = native_sse_channels(&reply);
    assert_eq!(
        reasoning, "Need a tool.",
        "the preamble is published before the close: {reply}"
    );
    assert!(
        calls.is_empty() && content.is_empty(),
        "no tool frame or answer content precedes the marker: {reply}"
    );
    let deltas = frames
        .iter()
        .filter(|frame| {
            frame["choices"][0]["delta"]["reasoning_content"]
                .as_str()
                .is_some_and(|piece| !piece.is_empty())
        })
        .count();
    assert!(
        deltas > 1,
        "the preamble arrives as fragments, not one frame at the close: {reply}"
    );
    assert!(
        !reply.contains("</thi"),
        "a marker prefix is never published as reasoning: {reply}"
    );
}

/// The property the ticket asks for: random token-boundary splits of the
/// recorded turn rebuild the buffered document. Every split publishes the
/// same `reasoning_content` bytes as the body's single value, the same
/// argument fragments, and no content, through both native sinks.
#[test]
fn native_preamble_random_splits_rebuild_the_recorded_turn() {
    let recorded = recorded_native_turn();
    let text = recorded_native_text(&recorded);
    let request = recorded["request"].clone();
    let (tokenizer, char_ids) = char_tokenizer(&text);
    let ids: Vec<u32> = text.chars().map(|ch| char_ids[&ch]).collect();
    let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("buffered split");
    assert_eq!(reasoning.as_deref(), Some("Need a tool."));
    let (finish, message, _) = native_tool_reply(
        &recorded_native_frontend(),
        &request,
        &answer,
        reasoning,
        false,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    let buffered_reasoning = message["reasoning_content"]
        .as_str()
        .expect("the body carries the reasoning");
    let buffered_arguments = message["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .expect("the body carries the call");
    let want = (
        buffered_reasoning.to_owned(),
        vec![buffered_arguments.to_owned()],
        String::new(),
    );
    for seed in 0..64u64 {
        let chunks = native_chunks(&ids, seed);
        let batch = publish_native_batch(&tokenizer, &ids, &request, &chunks);
        assert_eq!(batch, want, "batch split seed {seed}");
        let single = publish_native_single(&tokenizer, &ids, &request, &chunks);
        assert_eq!(single, want, "single-request split seed {seed}");
    }
}

/// A native tool marker that arrives before any close ends the preamble on
/// the wire: those bytes were already published as reasoning, so the parser
/// starts at the marker and the call is never re-published as content. The
/// buffered body still reports the preamble as `content`; docs/321 §3.1
/// records that region divergence for an unclosed thinking turn.
#[test]
fn a_tool_marker_before_the_close_starts_the_parser_there() {
    let fixture = "Need a tool.\n<tool_call>\n<function=lookup>\n\
                       <parameter=query>\nx\n</parameter>\n</function>\n</tool_call>";
    let marker = native_tool_marker(fixture).expect("the call marker");
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let request = native_tool_request(true, "auto");
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = request.clone().into();
    live.reasoning_expected = true;
    live.out = ids;
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("tool-first native stream");
    drop(live);
    let reply = read_reply(client);
    let (reasoning, calls, content) = native_sse_channels(&reply);
    assert_eq!(
        reasoning,
        &fixture[..marker],
        "the preamble is reasoning, untrimmed up to the marker: {reply}"
    );
    assert!(
        content.is_empty(),
        "the preamble is not repeated as content: {reply}"
    );
    assert_eq!(calls, vec![r#"{"query":"x"}"#.to_owned()], "{reply}");
    let (_, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &request,
        fixture,
        None,
        false,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    assert_eq!(
        message["content"],
        &fixture[..marker],
        "the body still reports the unclosed preamble as content"
    );
    assert_eq!(message["reasoning_content"], serde_json::Value::Null);
}

/// The auto-mode shape from #998: the model opens with `\n\n` and then emits
/// a complete native call. The buffered body has no content for that turn, so
/// the stream must not publish a blank content frame before the call either.
#[test]
fn native_stream_drops_whitespace_only_content_before_a_call() {
    let reply = publish_qwen_native_stream(&format!("\n\n{}", qwen_one_call()), false);
    let (_, calls, content) = native_sse_channels(&reply);
    assert_eq!(content, "", "no whitespace preamble: {reply}");
    assert_eq!(
        calls,
        vec![r#"{"query":"x"}"#.to_owned()],
        "the call still reconstructs: {reply}"
    );
    let frames = data_frames(&reply);
    let first_call = frames
        .iter()
        .position(|frame| {
            frame["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .is_some_and(|calls| !calls.is_empty())
        })
        .expect("a tool-call frame");
    assert!(
        frames[..first_call].iter().all(|frame| {
            frame["choices"][0]["delta"]["content"]
                .as_str()
                .is_none_or(str::is_empty)
        }),
        "no content frame precedes the call: {reply}"
    );
}

/// Whitespace on both sides of the call is still a whitespace-only turn: the
/// buffered body says `content: null`, so the final publication must not emit
/// the trailing run after the call either.
#[test]
fn native_stream_drops_whitespace_around_a_call_when_no_text_was_published() {
    let reply = publish_qwen_native_stream(&format!("\n\n{}\n", qwen_one_call()), false);
    let (_, calls, content) = native_sse_channels(&reply);
    assert_eq!(
        content, "",
        "no whitespace before or after the call: {reply}"
    );
    assert_eq!(
        calls,
        vec![r#"{"query":"x"}"#.to_owned()],
        "the call still reconstructs: {reply}"
    );
}

/// A whitespace run before a call is prose once the turn continues with text
/// after the call: the buffered body concatenates every content run, so the
/// stream must publish the held run too and both projections carry the same
/// bytes.
#[test]
fn native_stream_keeps_whitespace_before_a_call_when_prose_follows_it() {
    let fixture = format!("\n\n{}\n\nAfter the call.", qwen_one_call());
    let reply = publish_qwen_native_stream(&fixture, false);
    let (_, calls, content) = native_sse_channels(&reply);
    let (finish, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        &fixture,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    assert_eq!(
        message["content"], "\n\n\n\nAfter the call.",
        "the body keeps both runs: {message}"
    );
    assert_eq!(
        content, message["content"],
        "the stream publishes the body's content bytes: {reply}"
    );
    assert_eq!(
        calls,
        vec![r#"{"query":"x"}"#.to_owned()],
        "the call still reconstructs: {reply}"
    );
}

/// The artifact's exact DSML shape: two newline frames then the official
/// `<｜DSML｜ calls>` block. The DeepSeek lane drops the newlines before the
/// outer marker, so no content is published for them.
#[test]
fn native_stream_drops_newline_only_content_before_a_dsml_call() {
    let call = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n\
                <｜DSML｜ parameter name=\"query\" string=\"true\">x</｜DSML｜ parameter>\n\
                </｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let fixture = format!("\n\n{call}");
    let (tokenizer, char_ids) = char_tokenizer(&fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let request = native_tool_request(true, "auto");
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan parses")
        .expect("a constraining plan");
    let format = recorded_native_frontend()
        .native_format()
        .expect("the DSML frontend has a native format");
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = request.into();
    live.reasoning_expected = false;
    live.out = ids;
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format, ChoiceFrame::Open),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("DSML native stream");
    drop(live);
    let reply = read_reply(client);
    let (_, calls, content) = native_sse_channels(&reply);
    assert_eq!(content, "", "no newline preamble: {reply}");
    assert_eq!(
        calls,
        vec![r#"{"query": "x"}"#.to_owned()],
        "the DSML call still reconstructs: {reply}"
    );
}

#[test]
fn dsml_stream_distinguishes_literal_sibling_from_duplicate_with_identical_bytes() {
    const MARKER: &str = "｜DSML｜";
    const THOUGHT: &str = "Consider <｜DSML｜ calls> and <tool_call>. ";
    const OPEN: &str = "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"query\" string=\"true\">";
    const VALUE: &str =
        "first</｜DSML｜ parameter><｜DSML｜ parameter name=\"query\" string=\"true\">second";
    const CLOSE: &str = "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
    let tokenizer = crate::recipe_conformance::tokenizer();
    let text = format!("{THOUGHT}{OPEN}{VALUE}{CLOSE}");
    let value_start = THOUGHT.len() + OPEN.len();
    let mut request = native_tool_request(true, "auto");
    request["tools"][0]["function"]["parameters"] = serde_json::json!({
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]
    });
    // The live stop holdback cuts *inside* added marker tokens.
    request["stop"] = serde_json::json!(["STOP!"]);
    for duplicate in [false, true] {
        let spans: Vec<_> = text
            .match_indices(MARKER)
            .filter(|(at, _)| {
                *at >= THOUGHT.len()
                    && (duplicate || !(value_start..value_start + VALUE.len()).contains(at))
            })
            .map(|(at, m)| at..at + m.len())
            .collect();
        let ids = tokenizer.encode_prompt(&text, &spans).unwrap();
        assert_eq!(tokenizer.decode_visible(&ids).unwrap(), text);
        if !duplicate {
            use crate::serve::host_stop::{HostStopMode, HostStopScanner};

            // A stop spanning a literal preamble opener must not be lost by
            // moving the native stop cursor's base to that opener.
            let stop = "Consider <｜DSML｜";
            let config = recorded_native_stream(&request).parser.shared_config();
            let mut scanner = HostStopScanner::for_single(
                vec![stop.into()],
                true,
                HostStopMode::ChatNative(config.clone()),
            )
            .unwrap();
            let keep = scanner.scan_burst(&tokenizer, &ids, 0).unwrap().unwrap();
            assert!(tokenizer
                .decode_visible(&ids[..keep])
                .unwrap()
                .contains(stop));
            assert!(!tokenizer
                .decode_visible(&ids[..keep - 1])
                .unwrap()
                .contains(stop));
            let full = native_view_full(
                &tokenizer,
                &ids,
                &text,
                Some(&spans),
                &[],
                true,
                true,
                Some(&config),
                None,
            )
            .unwrap();
            assert_eq!(full.parse_from, THOUGHT.len());
        }

        // Token-by-token Chat and one-burst Responses use the two production
        // publishers, so this also covers coalescing and wire-specific routing.
        let (conn, client) = pair();
        let mut live = test_live(conn);
        live.req = request.clone().into();
        live.reasoning_expected = true;
        live.native = Some(recorded_native_stream(&request));
        live.reply = LaneReply::Responses {
            plan: ResponsesPlan {
                id: "resp".into(),
                created_at: 0,
                metadata: serde_json::json!({}),
                parallel_tool_calls: true,
                tool_choice: protocols::ResponsesToolChoice::Auto,
                tools: None,
            },
            stream: None,
        };
        let mut native = Some(recorded_native_stream(&request));
        let (mut role, mut saw_tool) = (false, false);
        let mut wire = Vec::new();
        let chat = (1..=ids.len()).try_for_each(|n| {
            stream_single_request_native(
                &mut wire,
                &request,
                &ids[..n],
                false,
                &mut native,
                true,
                &mut role,
                &live.chunk,
                &tokenizer,
                n == ids.len(),
                false,
                &mut saw_tool,
                None,
            )
            .map(|_| ())
        });
        live.out = ids;
        stream_native_delta(&mut live, &tokenizer, true).unwrap();
        let responses_error = live.failure.take();
        drop(live);
        let responses = read_reply(client);
        if duplicate {
            for error in [
                chat.unwrap_err(),
                responses_error.expect("duplicate on Responses"),
            ] {
                assert!(
                    error.downcast_ref::<NativeToolRefusal>().is_some(),
                    "{error}"
                );
                assert!(error.to_string().contains("duplicate"), "{error}");
            }
        } else {
            chat.unwrap();
            assert!(responses_error.is_none(), "{responses_error:?}");
            let (reasoning, calls, content) =
                native_sse_channels(std::str::from_utf8(&wire).unwrap());
            assert_eq!(reasoning, THOUGHT);
            assert!(content.is_empty());
            assert_eq!(calls.len(), 1);
            let arguments: serde_json::Value = serde_json::from_str(&calls[0]).unwrap();
            assert_eq!(arguments, serde_json::json!({"query": VALUE}));
            let fragments: String = data_frames(&responses)
                .iter()
                .filter(|event| event["type"] == "response.function_call_arguments.delta")
                .map(|event| event["delta"].as_str().unwrap())
                .collect();
            assert_eq!(fragments, calls[0]);
        }
    }
}

/// Read through EOF without finalizing either parser: every byte in these
/// replies had to reach the consumer from a live publication of this prefix.
fn dsml_chat_wire_through(
    request: &serde_json::Value,
    input: &ChatInput,
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
) -> [String; 2] {
    let (conn, batch_client) = pair();
    let mut live = test_live(conn);
    let config = input.native.as_ref().expect("admitted native DSML call");
    live.req = request.clone().into();
    live.native = Some(NativeStream::new(config.clone(), "resp"));
    live.tool = input.tool;
    live.reasoning_expected = input.reasoning_expected;
    let (mut single, single_client) = pair();
    single.begin_sse().expect("single SSE header");
    let mut native = Some(NativeStream::new(config.clone(), "resp"));
    let mut role_sent = false;
    let mut saw_tool = false;
    for &id in ids {
        live.out.push(id);
        stream_delta(&mut live, tokenizer, false).expect("batch publication");
        assert!(stream_single_request_native(
            &mut single,
            request,
            &live.out,
            input.tool,
            &mut native,
            input.reasoning_expected,
            &mut role_sent,
            &live.chunk,
            tokenizer,
            false,
            false,
            &mut saw_tool,
            None,
        )
        .expect("single publication"));
    }
    drop(live);
    drop(single);
    [read_reply(batch_client), read_reply(single_client)]
}

#[test]
fn dsml_chat_streams_short_escaped_value_before_parameter_close() {
    const BODY: &str = r#"{"query": "a\"\\\nb"#;
    const TYPED_PREFIX: &str = r#"{"query": "a\"\\\nb", "flag": "#;
    const COMPLETE: &str = r#"{"query": "a\"\\\nb", "flag": true}"#;
    // One scalar per token. The first argument byte is `{` at token 44;
    // token 91 adds the first value byte. Neither is the call-close token.
    let checkpoints = [
        ("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\"", None),
        (">", Some("{")),
        (
            "\n<｜DSML｜ parameter name=\"query\" string=\"true\">",
            Some(r#"{"query": ""#),
        ),
        ("a", Some(r#"{"query": "a"#)),
        ("\"\\\nb", Some(BODY)),
        // A close without a follower is still ambiguous. Its spelling and
        // the JSON closing quote must not be committed yet.
        ("</", Some(BODY)),
        ("｜DSML｜ parameter>", Some(BODY)),
        ("\n<｜DSML｜ parameter", Some(r#"{"query": "a\"\\\nb""#)),
        (" name=\"flag\" string=\"false\">True", Some(TYPED_PREFIX)),
        ("</｜DSML｜ parameter>", Some(TYPED_PREFIX)),
        ("\n</｜DSML｜ invoke>", Some(COMPLETE)),
        ("\n</｜DSML｜ calls>", Some(COMPLETE)),
    ];
    let fixture: String = checkpoints.iter().map(|&(text, _)| text).collect();
    let (tokenizer, char_ids) = char_tokenizer(&fixture);
    let ids: Vec<_> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let mut serving = replay_serving(false, &[], false);
    serving.chat = recorded_native_frontend();
    let mut request = serde_json::json!({
        "stream": true, "prompt": [1],
        "tools": [{"type": "function", "function": {
            "name": "lookup", "strict": true, "parameters": {
                "type": "object", "properties": {
                    "query": {"type": "string"}, "flag": {"type": "boolean"}
                }, "required": ["query", "flag"], "additionalProperties": false
            }
        }}]
    });
    let path = "/v1/chat/completions";
    let input = chat_input(&serving, &tokenizer, &request, path).expect("valid DSML request");
    assert!(
        !input.tool && input.grammar.is_none(),
        "native, not legacy JSON"
    );
    let mut through = 0;
    for (text, expected) in checkpoints {
        through += text.chars().count();
        for (sink, reply) in ["batch", "single"].into_iter().zip(dsml_chat_wire_through(
            &request,
            &input,
            &tokenizer,
            &ids[..through],
        )) {
            let (reasoning, calls, content) = native_sse_channels(&reply);
            assert!(
                reasoning.is_empty() && content.is_empty(),
                "{sink}: {reply}"
            );
            assert_eq!(
                calls,
                expected.as_slice(),
                "{sink} at token {through}: {reply}"
            );
        }
    }
    let (finish, message, _) = native_tool_reply(
        &serving.chat,
        &request,
        &fixture,
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered DSML reply")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    assert_eq!(message["tool_calls"][0]["function"]["arguments"], COMPLETE);

    // Chat accepts the strict declaration, not a second output grammar.
    request["response_format"] = serde_json::json!({"type": "json_object"});
    let error = chat_input(&serving, &tokenizer, &request, path)
        .err()
        .expect("a conflicting grammar is refused before streaming");
    let refusal = error
        .downcast_ref::<crate::grammar_serve::GrammarRefusal>()
        .unwrap();
    assert_eq!(refusal.code(), "invalid_request");
    assert!(refusal.message().contains("response_format and tools"));
}

/// Real preamble bytes are not trimmed, including whitespace that follows
/// them before the call. The buffered body keeps the same bytes, so the two
/// projections stay identical.
#[test]
fn native_stream_keeps_real_preamble_before_a_call_byte_for_byte() {
    let preamble = "I'll check the weather.\n\n";
    let reply = publish_qwen_native_stream(&format!("{preamble}{}", qwen_one_call()), false);
    let (_, calls, content) = native_sse_channels(&reply);
    assert_eq!(content, preamble, "the preamble is kept: {reply}");
    assert_eq!(
        calls,
        vec![r#"{"query":"x"}"#.to_owned()],
        "the call still reconstructs: {reply}"
    );
}

/// A whitespace-only turn with no tool call still publishes its bytes: the
/// hold is released by the final publication, not discarded.
#[test]
fn native_stream_keeps_whitespace_when_no_call_follows() {
    let fixture = "  \n";
    let reply = publish_qwen_native_stream(fixture, false);
    let (_, calls, content) = native_sse_channels(&reply);
    assert!(calls.is_empty(), "no call in this turn: {reply}");
    assert_eq!(
        content, fixture,
        "a normal stop keeps the whitespace: {reply}"
    );
}

/// The buffered counterpart: a complete call with only whitespace before it
/// has no content, matching the existing complete-call parser shape.
#[test]
fn native_buffered_whitespace_only_content_before_a_complete_call_is_null() {
    let (finish, message, text) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        &format!("\n\n{}", qwen_one_call()),
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    assert!(
        message["content"].is_null(),
        "a call with no prose has null content: {message}"
    );
    assert_eq!(text, "", "no legacy text for the call");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
}

/// A token cap inside an emitted call keeps the partial call, but the
/// whitespace-only prefix around it is not content. The capped replay path
/// builds its own content string, so it needs the same rule as the complete
/// document.
#[test]
fn native_buffered_whitespace_only_content_before_a_capped_call_is_null() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let fixture = format!("\n\n{}", &full[..cut]);
    let (finish, message, text) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        &fixture,
        None,
        false,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    assert_eq!(finish, "length", "a cap keeps the partial call");
    assert!(
        message["content"].is_null(),
        "the whitespace-only prefix is not content: {message}"
    );
    assert_eq!(text, "", "no legacy text for the partial call");
    assert_eq!(message["tool_calls"][0]["function"]["name"], "lookup");
}

/// A complete call after real prose keeps that prose exactly, including the
/// whitespace before the call.
#[test]
fn native_buffered_real_preamble_before_a_call_is_kept_byte_for_byte() {
    let preamble = "I'll check the weather.\n\n";
    let (finish, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        &format!("{preamble}{}", qwen_one_call()),
        None,
        true,
        false,
        "resp",
        ChoiceFrame::Open,
    )
    .expect("buffered native reply")
    .expect("native plan");
    assert_eq!(finish, "tool_calls");
    assert_eq!(
        message["content"], preamble,
        "the body keeps real preamble bytes: {message}"
    );
}

/// A thinking turn the token cap ends before any marker is released as
/// reasoning at finalisation: the bytes held as a possible marker prefix and
/// the trimmed whitespace are the last delta, and the parser never sees
/// them as content.
#[test]
fn an_unclosed_native_preamble_is_released_as_reasoning_at_the_cap() {
    let fixture = "Need a tool.\n\n";
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let request = native_tool_request(true, "auto");
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = request.clone().into();
    live.reasoning_expected = true;
    live.native = Some(recorded_native_stream(&request));
    for id in &ids {
        live.out.push(*id);
        stream_native_delta(&mut live, &tokenizer, false).expect("live preamble");
    }
    stream_native_delta(&mut live, &tokenizer, true).expect("capped finalization");
    drop(live);
    let reply = read_reply(client);
    let (reasoning, calls, content) = native_sse_channels(&reply);
    assert_eq!(reasoning, fixture, "the held tail is released: {reply}");
    assert!(calls.is_empty() && content.is_empty(), "{reply}");
}

#[test]
fn native_stream_splits_reasoning_before_the_parser() {
    let fixture = format!("<think>why</think>\n\n{}", qwen_one_call());
    let (tokenizer, char_ids) = char_tokenizer(&fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.reasoning_expected = true;
    live.out = ids;
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("native reasoning stream");
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert!(
        frames.iter().any(|frame| {
            frame["choices"][0]["delta"]["reasoning_content"]
                .as_str()
                .is_some_and(|text| text.contains("why"))
        }),
        "reasoning is published on its own channel: {reply}"
    );
    for frame in &frames {
        if let Some(text) = frame["choices"][0]["delta"]["content"].as_str() {
            assert!(
                !text.contains("why"),
                "reasoning leaked into content: {reply}"
            );
        }
    }
    assert!(frames.iter().any(|frame| {
        frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .is_some_and(|calls| !calls.is_empty())
    }));
}

#[test]
fn a_literal_think_close_inside_an_argument_is_not_a_boundary() {
    let fixture = "<tool_call>\n<function=lookup>\n<parameter=query>\na</think>b\n</parameter>\n</function>\n</tool_call>";
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    assert!(!native_close_splits(&tokenizer, &ids, fixture, None));
    let (_, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        fixture,
        None,
        true,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        message["tool_calls"][0]["function"]["arguments"],
        "{\"query\":\"a</think>b\"}"
    );
}

#[test]
fn a_no_think_native_lane_streams_before_finalization() {
    let fixture = qwen_one_call();
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.reasoning_expected = false;
    live.out = ids;
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, false).expect("a no-think lane streams immediately");
    drop(live);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert!(
        frames.iter().any(|frame| {
            frame["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .is_some_and(|calls| !calls.is_empty())
        }),
        "a tool frame is published before finalization: {reply}"
    );
}

#[test]
fn an_unclosed_think_prefix_is_reasoning_in_both_projections() {
    let (finish, message, text) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        "<think>why",
        None,
        false,
        false,
        "r",
        ChoiceFrame::Open,
    )
    .unwrap()
    .unwrap();
    assert_eq!(finish, "length");
    assert_eq!(message["reasoning_content"], "why");
    assert_eq!(message["content"], "");
    assert_eq!(text, "");
}

#[test]
fn a_native_parser_error_is_a_retryable_terminal_on_its_own_lane() {
    let fixture = qwen_one_call();
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.out = ids;
    let mut config = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec![],
        },
    );
    config.declared_tools = Some(vec!["lookup".into()]);
    config.max_arguments_bytes = 8;
    live.native = Some(NativeStream::new(config, "resp"));
    stream_native_delta(&mut live, &tokenizer, true)
        .expect("a lane parser error is not a wave error");
    let failure = live
        .failure
        .as_ref()
        .expect("a declared malformed frame is a failed tool call");
    let refusal = failure
        .downcast_ref::<NativeToolRefusal>()
        .expect("typed native refusal");
    assert_eq!(refusal.status, 500, "retryable status, not 422");
    assert_eq!(refusal.code, "native_tool_frame_malformed");
    assert!(live.done, "the lane ends on its own terminal");
}

#[test]
fn a_truncated_native_stream_is_incomplete_until_the_frame_closes() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let (tokenizer, char_ids) = char_tokenizer(&full[..cut]);
    let ids: Vec<u32> = full[..cut].chars().map(|ch| char_ids[&ch]).collect();
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto").into();
    live.out = ids;
    live.native = Some(NativeStream::new(
        ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("partial stream");
    let native = live.native.as_ref().expect("native lane");
    assert!(native.saw_tool, "the frame began");
    assert!(
        !native.parser.is_complete(),
        "an unclosed frame is not a complete call"
    );
    live.native.as_mut().unwrap().parser =
        ember_core::tool_parser::NativeParser::new(ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            },
        ));
    live.native
        .as_mut()
        .unwrap()
        .parser
        .feed(full)
        .expect("complete frame feeds");
    assert!(live.native.as_ref().unwrap().parser.is_complete());
}

#[test]
fn capped_native_sse_finish_lane_reports_length_with_partial_arguments() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let partial = &full[..cut];
    let (tokenizer, char_ids) = replay_tokenizer();
    let ids: Vec<u32> = partial.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    let request = native_tool_request(true, "auto");
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan parses")
        .expect("a constraining plan");
    let format = native_qwen_frontend()
        .native_format()
        .expect("qwen native format");
    live.req = request.into();
    live.out = ids;
    live.budget = live.out.len() as u32;
    live.generated = live.out.len();
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format, ChoiceFrame::Open),
        "resp",
    ));
    // The cap: role, ToolBegin and the opening argument fragments are on
    // the wire, and the parser is still inside the frame.
    stream_native_delta(&mut live, &tokenizer, true).expect("partial native stream");
    assert!(live.native.as_ref().is_some_and(|native| native.saw_tool));
    assert!(!live.native.as_ref().unwrap().parser.is_complete());
    live.stopped = false;
    live.done = true;
    let mut serving = replay_serving(false, &[], false);
    serving.chat = native_qwen_frontend();
    let mut first_error = None;
    assert!(
        serving.finish_lane(live, &mut first_error).is_none(),
        "a capped lane is answered"
    );
    assert!(
        first_error.is_none(),
        "a token cap is not a failure: {first_error:?}"
    );
    let line = crate::serve_log::take_last_request_line()
        .expect("the capped lane publishes one [ request ] line");
    assert!(
        line.contains("finish length"),
        "the cap is named `length`: {line}"
    );
    drop(serving);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert!(
        frames.iter().any(|frame| {
            frame["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .is_some_and(|calls| !calls.is_empty())
        }),
        "the partial tool frames are still there: {reply}"
    );
    let terminal = frames.last().expect("a terminal frame");
    assert!(terminal.get("error").is_none(), "no error frame: {reply}");
    assert_eq!(terminal["choices"][0]["finish_reason"], "length", "{reply}");
    assert!(
        reply.ends_with("data: [DONE]\n\n"),
        "a capped stream ends with the success sentinel: {reply}"
    );
}

/// The dense world lane's version of the same cap: the decode commit sees
/// the device's status-2 `max_new_tokens` row carrying the last token of a
/// streamed native call, and the finalizer answers `length` with the
/// partial call. A `stopped` lane here is the receipt's `finish error`
/// row: a stopped frame is now recovered as content (#998), so this pins the
/// cap's `length` answer only.
#[test]
fn a_capped_dense_native_lane_finishes_length_with_its_partial_call() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let partial = &full[..cut];
    let (tokenizer, char_ids) = replay_tokenizer();
    let ids: Vec<u32> = partial.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    let request = native_tool_request(true, "auto");
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan parses")
        .expect("a constraining plan");
    let format = native_qwen_frontend()
        .native_format()
        .expect("qwen native format");
    live.req = request.into();
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format, ChoiceFrame::Open),
        "resp",
    ));
    // Every token but the cap's last one was committed by an earlier step.
    live.budget = ids.len() as u32;
    live.eos = EosPolicy::new(true, 0);
    live.out = ids[..ids.len() - 1].to_vec();
    live.generated = ids.len();
    stream_native_delta(&mut live, &tokenizer, true).expect("prefix native stream");
    assert!(live.native.as_ref().is_some_and(|native| native.saw_tool));
    assert!(!live.native.as_ref().unwrap().parser.is_complete());
    let last = i64::from(*ids.last().expect("the partial call has a last id"));
    let mut serving = replay_serving(false, &[], false);
    serving.chat = native_qwen_frontend();
    serving.eos = vec![99];
    let mut lanes = vec![live];
    let mut done = serving
        .commit_dense_publications(&mut lanes, &[last], &[true], None, &[true])
        .expect("the cap's record commits");
    assert!(lanes.is_empty(), "the spent budget ends the lane");
    assert_eq!(done.len(), 1);
    let mut lane = done.pop().expect("the ended lane");
    let out = lane.out.clone();
    lane.budget = out.len() as u32;
    lane.generated = out.len();
    lane.stopped = false;
    lane.native.as_mut().expect("native lane").capped = true;
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "a capped lane is answered"
    );
    assert!(
        first_error.is_none(),
        "a token cap is not a failure: {first_error:?}"
    );
    assert_eq!(out, ids, "the cap's last id is published");
    let line = crate::serve_log::take_last_request_line()
        .expect("the capped lane publishes one [ request ] line");
    assert!(
        line.contains("finish length"),
        "the cap is named `length`: {line}"
    );
    drop(serving);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let terminal = frames.last().expect("a terminal frame");
    assert!(terminal.get("error").is_none(), "no error frame: {reply}");
    assert_eq!(terminal["choices"][0]["finish_reason"], "length", "{reply}");
    assert!(
        reply.ends_with("data: [DONE]\n\n"),
        "a capped stream ends with the success sentinel: {reply}"
    );
}

#[test]
fn a_stop_inside_a_native_frame_finishes_length_with_its_partial_call() {
    let full = qwen_one_call();
    let cut = full
        .find("</parameter>")
        .expect("the fixture has a parameter close");
    let partial = &full[..cut];
    let (tokenizer, char_ids) = replay_tokenizer();
    let ids: Vec<u32> = partial.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.sink.begin_sse().expect("SSE header");
    let request = native_tool_request(true, "auto");
    let plan = crate::grammar_serve::tool_plan(&request)
        .expect("tool plan parses")
        .expect("a constraining plan");
    let format = native_qwen_frontend()
        .native_format()
        .expect("qwen native format");
    live.req = request.into();
    live.out = ids;
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format, ChoiceFrame::Open),
        "resp",
    ));
    stream_native_delta(&mut live, &tokenizer, true).expect("partial native stream");
    assert!(!live.native.as_ref().unwrap().parser.is_complete());
    // A sampled stop id closed the turn inside the frame.
    live.stopped = true;
    live.done = true;
    let mut serving = replay_serving(false, &[], false);
    serving.chat = native_qwen_frontend();
    let mut first_error = None;
    assert!(serving.finish_lane(live, &mut first_error).is_none());
    assert!(
        first_error.is_none(),
        "a stop inside an emitted call is a partial call, not a failed turn: {first_error:?}"
    );
    let line = crate::serve_log::take_last_request_line()
        .expect("an answered lane publishes its one [ request ] line");
    assert!(
        line.contains("finish length"),
        "the truncation is named `length`: {line}"
    );
    drop(serving);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let terminal = frames.last().expect("a terminal frame");
    assert!(terminal.get("error").is_none(), "no error frame: {reply}");
    assert_eq!(
        terminal["choices"][0]["finish_reason"], "length",
        "the partial call keeps the truncation reason: {reply}"
    );
    assert!(
        reply.contains("data: [DONE]"),
        "a partial call closes with the success sentinel: {reply}"
    );
}

/// A cap on `/v1/messages` is Anthropic's `stop_reason: max_tokens` with
/// the partial text the stream already published. The surface refuses tool
/// declarations, so the cap can only land in prose.
#[test]
fn a_capped_messages_lane_reports_max_tokens_with_partial_content() {
    let (_tokenizer, char_ids) = replay_tokenizer();
    let text = "partial ans";
    let out: Vec<u32> = text.chars().map(|ch| char_ids[&ch]).collect();
    let (_, plan) = messages_plan(&serde_json::json!({
        "model": "m",
        "max_tokens": out.len(),
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
    }))
    .expect("messages plan");
    let mut state =
        protocols::MessagesStream::new(plan.id.clone(), "replay-model", out.len() as u64, 0);
    let deltas = state.delta(text);
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.reply = LaneReply::Messages {
        plan,
        stream: Some(state),
    };
    live.ids = vec![1].into();
    live.out = out;
    live.stopped = false;
    let mut serving = replay_serving(false, &[], false);
    let finished = serving
        .finish_reply(&mut live, 0.0)
        .expect("messages reply");
    assert_eq!(finished.finish, "max_tokens");
    assert_eq!(finished.body["stop_reason"], "max_tokens");
    assert_eq!(finished.body["content"][0]["text"], text);
    assert!(
        deltas
            .iter()
            .any(|frame| frame.data["delta"]["text"] == text),
        "the published text delta stays: {deltas:?}"
    );
    let tail = finished.tail.expect("a streamed lane closes its lifecycle");
    let stop = tail
        .iter()
        .find(|frame| frame.event.as_deref() == Some("message_delta"))
        .expect("message_delta");
    assert_eq!(stop.data["delta"]["stop_reason"], "max_tokens");
    assert!(
        tail.iter()
            .any(|frame| frame.event.as_deref() == Some("message_stop")),
        "the lifecycle closes: {tail:?}"
    );
}

#[test]
fn responses_keeps_prose_between_a_complete_and_a_truncated_call() {
    let full = qwen_one_call();
    let partial = full.split_once("</parameter>").unwrap().0;
    let (tokenizer, ids) = replay_tokenizer();
    let (conn, client) = pair();
    let mut lane = test_live(conn);
    let mut serving = replay_serving(false, &[], false);
    serving.chat = native_qwen_frontend();
    lane.req = native_tool_request(true, "auto").into();
    let plan = crate::grammar_serve::tool_plan(&lane.req).unwrap().unwrap();
    let config = native_parser_config(
        &plan,
        serving.chat.native_format().unwrap(),
        ChoiceFrame::Open,
    );
    lane.native = Some(NativeStream::new(config, &lane.chunk.id));
    lane.reply = LaneReply::Responses {
        plan: ResponsesPlan {
            id: "resp_mixed".into(),
            created_at: 0,
            metadata: serde_json::json!({}),
            parallel_tool_calls: true,
            tool_choice: protocols::ResponsesToolChoice::Auto,
            tools: None,
        },
        stream: None,
    };
    for (piece, done) in [(full, false), ("next step", false), (partial, true)] {
        lane.out.extend(piece.chars().map(|ch| ids[&ch]));
        stream_delta(&mut lane, &tokenizer, done).unwrap();
    }
    let streamed = serving.finish_reply(&mut lane, 0.0).unwrap();
    lane.streaming = false;
    let buffered = serving.finish_reply(&mut lane, 0.0).unwrap();
    drop(lane);
    let frames = data_frames(&read_reply(client));
    assert_eq!(streamed.body, buffered.body);
    let output = buffered.body["output"].as_array().unwrap();
    assert_eq!(buffered.body["status"], "incomplete");
    assert_eq!(output.len(), 3);
    assert_eq!(output[0]["status"], "completed");
    assert_eq!(output[1]["content"][0]["text"], "next step");
    assert_eq!(output[2]["status"], "incomplete");
    for index in [0, 2] {
        let arguments: String = frames
            .iter()
            .filter(|event| {
                event["type"] == "response.function_call_arguments.delta"
                    && event["output_index"] == index
            })
            .map(|event| event["delta"].as_str().unwrap())
            .collect();
        assert!(!arguments.is_empty());
        assert_eq!(output[index]["arguments"], arguments);
    }
}

/// A cap on `/v1/responses` is `status: incomplete` with
/// `incomplete_details.reason: max_output_tokens`, not a failed response,
/// and the partial text is the output item.
#[test]
fn a_capped_responses_lane_reports_incomplete_with_partial_content() {
    let (_tokenizer, char_ids) = replay_tokenizer();
    let text = "partial ans";
    let out: Vec<u32> = text.chars().map(|ch| char_ids[&ch]).collect();
    let plan = ResponsesPlan {
        id: "resp_cap".to_string(),
        created_at: 0,
        metadata: serde_json::json!({}),
        parallel_tool_calls: true,
        tool_choice: protocols::ResponsesToolChoice::Auto,
        tools: None,
    };
    let mut state = plan.stream("replay-model");
    let deltas = state.delta(text);
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.reply = LaneReply::Responses {
        plan,
        stream: Some(state),
    };
    live.ids = vec![1].into();
    live.out = out;
    live.stopped = false;
    let mut serving = replay_serving(false, &[], false);
    let finished = serving
        .finish_reply(&mut live, 0.0)
        .expect("responses reply");
    assert_eq!(finished.finish, "length");
    assert_eq!(finished.body["status"], "incomplete");
    assert_eq!(
        finished.body["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert_eq!(finished.body["output"][0]["content"][0]["text"], text);
    assert!(
        deltas.iter().any(|frame| frame.data["delta"] == text),
        "the published text delta stays: {deltas:?}"
    );
    let tail = finished.tail.expect("a streamed lane closes its lifecycle");
    let terminal = tail
        .iter()
        .find(|frame| frame.event.as_deref() == Some("response.incomplete"))
        .expect("response.incomplete");
    assert_eq!(terminal.data["response"]["status"], "incomplete");
    assert_eq!(
        terminal.data["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert!(
        !tail
            .iter()
            .any(|frame| { frame.event.as_deref() == Some("response.failed") }),
        "an incomplete response is not a failure: {tail:?}"
    );
}

#[test]
fn a_native_streamed_tail_does_not_repeat_the_calls() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE header");
    let meta = ChunkMeta::new("test-model");
    let resp = serde_json::json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_resp_0",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"query\":\"x\"}"},
                }],
            },
        }],
    });
    write_sse_tail(&mut conn.stream, &resp, &meta, true, false, false, true);
    drop(conn);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert_eq!(frames.len(), 1, "finish only, no repeated blob: {reply}");
    assert_eq!(frames[0]["choices"][0]["finish_reason"], "tool_calls");
    assert!(frames[0]["choices"][0]["delta"].get("tool_calls").is_none());
}

/// A tool reply is buffered as a message and streamed as one terminal
/// `tool_calls` delta before the finish chunk; no content delta is written
/// for it, so the role chunk is the first frame.
#[test]
fn a_tool_reply_streams_one_terminal_tool_calls_delta() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("m");
    let resp = serde_json::json!({
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call-ember-1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"},
                }],
            },
        }],
        "usage": {"completion_tokens": 7}
    });
    write_sse_tail(&mut conn.stream, &resp, &meta, false, true, false, false);
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    assert!(reply.ends_with("data: [DONE]\n\n"), "{reply}");
    let frames = data_frames(&reply);
    assert_eq!(frames.len(), 4, "role, tool_calls, finish, usage: {reply}");
    assert_eq!(
        frames[0]["choices"][0]["delta"],
        serde_json::json!({"role": "assistant"}),
        "a tool reply never sent a content delta, so the role chunk leads"
    );
    assert_eq!(
        frames[1]["choices"][0]["delta"]["tool_calls"],
        serde_json::json!([{
            "index": 0,
            "id": "call-ember-1",
            "type": "function",
            "function": {"name": "weather", "arguments": "{\"city\":\"Paris\"}"},
        }])
    );
    assert!(
        frames[1]["choices"][0].get("finish_reason").is_none(),
        "the call delta is not the finish chunk: {reply}"
    );
    assert_eq!(frames[2]["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(frames[3]["usage"]["completion_tokens"], 7);
    // A tool reply's content is never streamed as text.
    assert!(
        !frames
            .iter()
            .any(|frame| frame["choices"][0]["delta"].get("content").is_some()),
        "{reply}"
    );
}

#[test]
fn a_truncated_tool_stream_releases_its_partial_text() {
    let (mut conn, client) = pair();
    conn.begin_sse().expect("SSE headers");
    let meta = ChunkMeta::new("m");
    let partial = r#"{"name":"weather","arg"#;
    let resp = serde_json::json!({
        "choices": [{
            "finish_reason": "length",
            "text": partial,
            "message": {"role": "assistant", "content": partial},
        }],
        "usage": {"completion_tokens": 6}
    });
    write_sse_tail(&mut conn.stream, &resp, &meta, false, false, false, false);
    reply_done(&mut conn.stream);
    drop(conn);

    let reply = read_reply(client);
    let frames = data_frames(&reply);
    assert_eq!(frames.len(), 2, "content, finish: {reply}");
    assert_eq!(
        frames[0]["choices"][0]["delta"],
        serde_json::json!({"role": "assistant", "content": partial}),
        "the streamed bytes match the buffered partial answer"
    );
    assert_eq!(frames[1]["choices"][0]["finish_reason"], "length");
    assert!(
        frames
            .iter()
            .all(|frame| frame["choices"][0]["delta"].get("tool_calls").is_none()),
        "a truncated call is not a call: {reply}"
    );
}

/// The dispatch side's half of `docs/520`: one call renders the same
/// Prometheus and JSON documents the rank route serves and hands them to
/// the front's cache. A front-answered scrape therefore names the real
/// counters (including the G0 series), not a second, front-owned schema.
#[test]
fn publishing_a_snapshot_hands_the_front_the_serving_documents() {
    let mut serving = replay_dsv41_serving(&[], false);
    let snapshot = std::sync::Arc::new(front::MetricsSnapshot::default());
    serving.metrics_snapshot = Some(std::sync::Arc::clone(&snapshot));
    serving
        .metrics
        .decode_lanes
        .observe(32.0, &DECODE_LANE_BUCKETS);
    serving.metrics.admission_classes.insert("join", 1);
    serving.publish_metrics_snapshot();
    let rendered = snapshot.load().expect("the published snapshot");
    assert!(
        rendered
            .text
            .contains("ember_decode_lanes_bucket{le=\"32\"} 1"),
        "the text document lost the step width: {}",
        rendered.text
    );
    assert!(
        rendered
            .text
            .contains("ember_admission_class_total{class=\"join\"} 1"),
        "the text document lost the admission class: {}",
        rendered.text
    );
    assert!(
        !rendered.text.contains("ember_engram_resident_"),
        "the published snapshot leaves the live residency series to the front: {}",
        rendered.text
    );
    let json: serde_json::Value =
        serde_json::from_str(&rendered.json).expect("the JSON snapshot parses");
    assert_eq!(json["ember_decode_lanes_count"], serde_json::json!(1));
    assert_eq!(
        json["ember_admission_class_total{class=\"join\"}"],
        serde_json::json!(1)
    );
}

#[test]
fn a_zero_byte_preconnect_is_not_a_request_error() {
    let (mut conn, client) = pair();
    drop(client);
    let outcome = old_read_http(&mut conn.stream);
    assert!(
        matches!(outcome, Ok(None)),
        "a clean close is not a request"
    );

    // A request that sent bytes and then vanished is genuinely malformed.
    let (mut partial, mut partial_client) = pair();
    partial_client.write_all(b"PARTIAL").expect("write");
    drop(partial_client);
    let outcome = old_read_http(&mut partial.stream);
    assert!(outcome.is_err(), "partial headers stay malformed");
}

#[test]
fn a_repeated_token_is_content_not_a_republished_record() {
    let mut out = vec![11u32, 12];
    let eos = [99u32];
    let (stopped, sampled) = extend_answer(&mut out, &[12, 12, 13], &eos);
    assert!(!stopped);
    assert_eq!(sampled, 3);
    assert_eq!(out, vec![11, 12, 12, 12, 13], "the repeated tokens survive");

    let mut out = vec![7u32];
    let (stopped, sampled) = extend_answer(&mut out, &[8, 99, 9], &eos);
    assert!(stopped);
    assert_eq!(
        sampled, 2,
        "the terminal stop id was sampled even though it is not content"
    );
    assert_eq!(
        out,
        vec![7, 8],
        "a stop id ends the answer and is not content"
    );
}

/// B1: a first sampled token that is the package stop id is a legitimate
/// empty stop. It is only visible in `request_pending_token`, so the guard
/// must be "this launch sampled", not "the answer already has text".
#[test]
fn a_fresh_pending_stop_ends_an_empty_answer_but_a_stale_one_does_not() {
    let eos = [99u32];
    assert!(
        pending_ends_answer(true, 99, &eos),
        "a sampling launch published the terminal token: empty stop, not length"
    );
    assert!(
        !pending_ends_answer(false, 99, &eos),
        "init/restore/snapshot/intermediate prefill must not reuse the previous \
             request's stop id"
    );
    assert!(!pending_ends_answer(true, 7, &eos), "ordinary token");
    assert!(!pending_ends_answer(true, -1, &eos), "no pending sample");
    assert!(!pending_ends_answer(false, -1, &eos), "no pending sample");

    let mut out = Vec::new();
    let (stopped, sampled) = extend_answer(&mut out, &[], &eos);
    assert!(!stopped);
    assert_eq!(sampled, 0, "a launch with no published tokens sampled none");
    assert!(out.is_empty());
}

/// The frozen DSML checkpoint tokenizer: `</think>` and `|DSML|` are added
/// tokens, so the lane sees the same provenance the fleet package carries.
fn dsml_checkpoint_tokenizer() -> ember_core::Tokenizer {
    let bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/deepseek-recipe/tokenizer.json.zst"
    ))
    .expect("the frozen recipe tokenizer");
    let json = zstd::stream::decode_all(&bytes[..]).expect("decompress the recipe tokenizer");
    ember_core::Tokenizer::from_json(&json).expect("parse the recipe tokenizer")
}

/// `tool_choice: "required"` with thinking on is `RequiredAsAuto`: the
/// admission config has `require_call = false`, so the lane keeps a reasoning
/// close that lands inside a still-open declared call as argument text. The
/// finish projection must adopt that latched decision. A reply with no lane
/// has no latch, so its probe decides with the same admission config: ORing
/// `require_call` back in would split on the close and answer prose/`stop`
/// after the client already received the call, and would make `stream: false`
/// publish a different body than `stream: true` for the same bytes. The reply
/// here has an undeclared invoke before the declared `lookup` call whose value
/// holds the close, which is the one shape the two decisions disagree on.
#[test]
fn required_as_auto_finish_adopts_the_lane_close_split() {
    // U+FF5C bars, no zero-width space: the added-token spelling the parser
    // matches (`DSML_TOKEN`).
    const M: &str = "\u{FF5C}DSML\u{FF5C}";
    let tokenizer = dsml_checkpoint_tokenizer();
    assert!(tokenizer.has_dsml_provenance());
    let text = format!(
        "Need a tool.\n<{M} calls>\n<{M} invoke name=\"missing\">\n<{M} parameter name=\"x\" string=\"true\">v</{M} parameter>\n</{M} invoke>\n<{M} invoke name=\"lookup\">\n<{M} parameter name=\"y\" string=\"true\">w</think>tail\n</{M} parameter>\n</{M} invoke>\n</{M} calls>"
    );
    let ids = tokenizer.encode(&text).expect("encode the DSML turn");
    assert_eq!(tokenizer.decode_visible(&ids).expect("decode"), text);
    let mut config = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::Dsml {
            tag_separator: " ".to_owned(),
        },
    );
    config.reject_duplicate_parameters = true;
    config.declared_tools = Some(vec!["lookup".to_string(), "compute".to_string()]);
    config.require_call = false;
    config.starts_in_tool_calls = false;
    config.max_call_bytes = Some(ember_core::tool_parser::DSML_MAX_CALL_BYTES);
    let config = std::sync::Arc::new(config);
    let req = serde_json::json!({
        "tools": [
            {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "compute", "parameters": {"type": "object"}}}
        ],
        "tool_choice": "required"
    });
    let mut stream = Some(NativeStream::new(std::sync::Arc::clone(&config), "resp"));
    let chunk = ChunkMeta::new("dsml-required");
    let mut wire = Vec::new();
    let mut role_sent = false;
    let mut saw_tool = false;
    for end in 1..=ids.len() {
        let finalizing = end == ids.len();
        stream_single_request_native(
            &mut wire,
            &req,
            &ids[..end],
            false,
            &mut stream,
            true,
            &mut role_sent,
            &chunk,
            &tokenizer,
            finalizing,
            false,
            &mut saw_tool,
            None,
        )
        .expect("lane publication");
    }
    assert!(saw_tool, "the declared call begins on the lane");
    let wire = String::from_utf8(wire).expect("UTF-8 SSE");
    let (reasoning, fragments, content) = native_sse_channels(&wire);
    assert_eq!(reasoning, "Need a tool.\n");
    assert!(
        content.contains("invoke name=\"missing\""),
        "the undeclared invoke is published as content: {content:?}"
    );
    let streamed_args: String = fragments.concat();
    assert!(
        streamed_args.contains("</think>"),
        "the close is argument text on the lane: {streamed_args:?}"
    );
    let mut stream = stream.expect("stream");
    assert_eq!(
        stream.close_split,
        Some(false),
        "the lane keeps the close inside the declared call"
    );
    let cursors = stream.take_single_cursors().expect("single cursors");
    let serving = super::super::publication::replay_serving(false, &[], true);
    let resume = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 0,
        generation: 1,
        page_base: 0,
    };
    let stamp = RequestStamp::from_headers("x-ember-request-stamp: 67000000.abcdef\r\n");
    let media = crate::modality::MediaSpans::default();
    let reply = crate::serve::chat::chat_reply_wire_streamed(
        &serving,
        &tokenizer,
        &req,
        &chunk.id,
        &stamp,
        &[0u32, 1, 2],
        &ids,
        &resume,
        true,
        EosPolicy::default(),
        ids.len(),
        None,
        &[],
        0.0,
        &media,
        Some(std::sync::Arc::clone(&config)),
        true,
        Some(crate::serve::chat::StreamedFinish {
            publication: &cursors.publication,
            native: Some(&mut stream),
            reasoning_expected: true,
            cached_stops: Some(cursors.stops.as_slice()),
        }),
        None,
    )
    .expect("the finish projection");
    let choice = &reply.body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let call = &choice["message"]["tool_calls"][0]["function"];
    assert_eq!(call["name"], "lookup");
    assert_eq!(call["arguments"], streamed_args);
    assert_eq!(reply.tool_calls_count, 1);
    // The same bytes with `stream: false` have no latched split to adopt: the
    // projection's probe uses the admission config, so the buffered body
    // publishes the same call the stream did.
    let buffered = crate::serve::chat::chat_reply_wire_streamed(
        &serving,
        &tokenizer,
        &req,
        &chunk.id,
        &stamp,
        &[0u32, 1, 2],
        &ids,
        &resume,
        true,
        EosPolicy::default(),
        ids.len(),
        None,
        &[],
        0.0,
        &media,
        Some(std::sync::Arc::clone(&config)),
        true,
        None,
        None,
    )
    .expect("the buffered finish projection");
    let buffered_choice = &buffered.body["choices"][0];
    assert_eq!(buffered_choice["finish_reason"], "tool_calls");
    let buffered_call = &buffered_choice["message"]["tool_calls"][0]["function"];
    assert_eq!(buffered_call["name"], "lookup");
    assert_eq!(
        buffered_call["arguments"], streamed_args,
        "a reply with no lane publishes the same arguments as the stream"
    );
    assert_eq!(buffered.tool_calls_count, 1);
}
