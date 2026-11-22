//! The `native` serve tests; moved out of `serve.rs` unchanged (wave 3).
use super::protocol::status_line;
use super::*;
#[test]
fn native_sse_publishes_a_large_argument_before_the_parameter_close() {
    let value: String = "abcdefghij".repeat(2_000);
    let fixture = format!("<tool_call>\n<function=lookup>\n<parameter=query>\n{value}");
    let (tokenizer, char_ids) = char_tokenizer(&fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto");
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
    live.req = serde_json::json!({"stop": ["ab"]});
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

/// The recorded reference stream for a thinking turn that calls a tool:
/// `fixtures/deepseek/recipe/streams.json`'s `reasoning_then_tool_call`,
/// the pinned external encoder's own segment list (plain/added provenance).
pub(crate) fn recorded_native_turn() -> serde_json::Value {
    let streams: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../fixtures/deepseek/recipe/streams.json"
    ))
    .expect("recipe stream fixtures");
    streams
        .as_array()
        .expect("stream list")
        .iter()
        .find(|stream| stream["id"] == "reasoning_then_tool_call")
        .cloned()
        .expect("the recorded reasoning turn")
}

/// The recorded turn's visible text: every segment's bytes in order, which
/// is what the decoder publishes for the stream.
pub(crate) fn recorded_native_text(stream: &serde_json::Value) -> String {
    stream["segments"]
        .as_array()
        .expect("segments")
        .iter()
        .map(|segment| segment["text"].as_str().expect("segment text"))
        .collect()
}

/// The DSML lane one recorded request would serve: its parser config from
/// the request's tool plan, exactly as `chat_input` builds it.
pub(crate) fn recorded_native_stream(request: &serde_json::Value) -> NativeStream {
    let plan = crate::grammar_serve::tool_plan(request)
        .expect("tool plan")
        .expect("constraining plan");
    NativeStream::new(
        native_parser_config(
            &plan,
            ember_core::tool_parser::NativeToolFormat::Dsml {
                tag_separator: " ".to_owned(),
            },
        ),
        "resp",
    )
}

/// Every channel a native SSE reply published, concatenated in frame order:
/// reasoning, content, and each call's argument fragments by index.
pub(crate) fn native_sse_channels(reply: &str) -> (String, Vec<String>, String) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls: Vec<String> = Vec::new();
    for frame in data_frames(reply) {
        let delta = &frame["choices"][0]["delta"];
        if let Some(piece) = delta["reasoning_content"].as_str() {
            reasoning.push_str(piece);
        }
        if let Some(piece) = delta["content"].as_str() {
            content.push_str(piece);
        }
        for call in delta["tool_calls"].as_array().into_iter().flatten() {
            let index = call["index"].as_u64().unwrap_or(0) as usize;
            while calls.len() <= index {
                calls.push(String::new());
            }
            if let Some(piece) = call["function"]["arguments"].as_str() {
                calls[index].push_str(piece);
            }
        }
    }
    (reasoning, calls, content)
}

/// One deterministic chunking of `ids`: the LCG picks runs of 1..=5 tokens,
/// the same shape `recipe_conformance` uses for its split property.
pub(crate) fn native_chunks(ids: &[u32], seed: u64) -> Vec<usize> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    let mut chunks = Vec::new();
    let mut at = 0usize;
    while at < ids.len() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let count = ((state >> 33) as usize % 5) + 1;
        let end = (at + count).min(ids.len());
        chunks.push(end - at);
        at = end;
    }
    chunks
}

/// Publish one chunking through the batch native lane and return what
/// reached the client.
pub(crate) fn publish_native_batch(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    request: &serde_json::Value,
    chunks: &[usize],
) -> (String, Vec<String>, String) {
    let (conn, client) = pair();
    let mut live = test_live(conn);
    live.req = request.clone();
    live.reasoning_expected = true;
    live.native = Some(recorded_native_stream(request));
    let mut at = 0usize;
    for &count in chunks {
        live.out.extend_from_slice(&ids[at..at + count]);
        at += count;
        stream_native_delta(&mut live, tokenizer, false).expect("native publication");
    }
    stream_native_delta(&mut live, tokenizer, true).expect("native finalization");
    drop(live);
    native_sse_channels(&read_reply(client))
}

/// Publish one chunking through the single-request `handle()` sink.
pub(crate) fn publish_native_single(
    tokenizer: &ember_core::Tokenizer,
    ids: &[u32],
    request: &serde_json::Value,
    chunks: &[usize],
) -> (String, Vec<String>, String) {
    let (conn, client) = pair();
    let mut conn = conn;
    conn.begin_sse().expect("SSE headers");
    let chunk = ChunkMeta {
        id: "resp".into(),
        model: "test-model".into(),
        created: 0,
    };
    let mut native = Some(recorded_native_stream(request));
    let mut role_sent = false;
    let mut saw_tool = false;
    let mut out = Vec::new();
    let mut at = 0usize;
    for &count in chunks {
        out.extend_from_slice(&ids[at..at + count]);
        at += count;
        assert!(
            stream_single_request_native(
                &mut conn.stream,
                request,
                &out,
                false,
                &mut native,
                true,
                &mut role_sent,
                &chunk,
                tokenizer,
                false,
                &mut saw_tool,
            )
            .expect("single-request native publication"),
            "the native sink owns every publication"
        );
    }
    assert!(
        stream_single_request_native(
            &mut conn.stream,
            request,
            &out,
            false,
            &mut native,
            true,
            &mut role_sent,
            &chunk,
            tokenizer,
            true,
            &mut saw_tool,
        )
        .expect("single-request native finalization"),
        "the native sink owns the final publication"
    );
    drop(conn);
    native_sse_channels(&read_reply(client))
}

/// The native DSML frontend the buffered body renders with, built from the
/// package's own encoder asset.
pub(crate) fn recorded_native_frontend() -> crate::chat_frontend::ChatFrontend {
    crate::chat_frontend::ChatFrontend::select(
        None,
        "<｜Assistant｜>",
        Some(ember_core::dsml::BUILTIN_ENCODER_ASSET),
    )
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
    live.req = request.clone();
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
/// buffered body still reports the preamble as `content`;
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
    live.req = request.clone();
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
    live.req = request.clone();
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
    live.req = native_tool_request(true, "auto");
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
    assert!(!native_close_precedes_tool(fixture));
    let (_, message, _) = native_tool_reply(
        &native_qwen_frontend(),
        &native_tool_request(true, "auto"),
        fixture,
        None,
        true,
        false,
        "r",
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
    live.req = native_tool_request(true, "auto");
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
    )
    .unwrap()
    .unwrap();
    assert_eq!(finish, "length");
    assert_eq!(message["reasoning_content"], "why");
    assert_eq!(message["content"], "");
    assert_eq!(text, "");
}

#[test]
fn a_native_parser_error_fails_only_its_own_lane() {
    let fixture = qwen_one_call();
    let (tokenizer, char_ids) = char_tokenizer(fixture);
    let ids: Vec<u32> = fixture.chars().map(|ch| char_ids[&ch]).collect();
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.req = native_tool_request(true, "auto");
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
    assert!(live.done, "the failed lane is finished");
    let failure = live.failure.as_ref().expect("its own failure").to_string();
    assert!(failure.contains("8 MiB"), "{failure}");
}

/// A cap keeps the partial call and reports `length`; only a stop/EOS
/// inside an emitted call is the typed failure. A held marker prefix with
/// no ToolBegin is content, and a complete call is not a failure either.
#[test]
fn only_a_stop_inside_an_emitted_call_is_a_native_failure() {
    let (tokenizer, char_ids) = replay_tokenizer();
    let native = |text: &str| {
        let mut stream = NativeStream::new(
            ember_core::tool_parser::ParserConfig::new(
                ember_core::tool_parser::NativeToolFormat::QwenCoder {
                    wrapping_newlines: true,
                    terminal_markers: vec!["<tool_call>".into()],
                },
            ),
            "resp",
        );
        let events = stream.parser.feed(text).expect("test text feeds");
        stream.saw_tool = events.iter().any(|event| {
            matches!(
                event,
                ember_core::tool_parser::NativeEvent::ToolBegin { .. }
            )
        });
        stream
    };
    let partial = "<tool_call>\n<function=lookup>\n<parameter=query>\nx";
    let ids: Vec<u32> = partial.chars().map(|ch| char_ids[&ch]).collect();
    let req = serde_json::json!({});
    let capped = native(partial);
    assert!(
        !native_stop_inside_emitted_call(Some(&capped), false, &tokenizer, &ids, &req),
        "a token cap keeps the partial call"
    );
    assert!(
        native_stop_inside_emitted_call(Some(&capped), true, &tokenizer, &ids, &req),
        "a stop id inside an emitted call is a failure"
    );
    let stop_cut = serde_json::json!({"stop": "query"});
    assert!(
        native_stop_inside_emitted_call(Some(&capped), false, &tokenizer, &ids, &stop_cut),
        "a client stop that cuts inside the call is a failure"
    );
    let held = native("prose <tool_ca");
    assert!(!held.saw_tool, "no call began");
    assert!(
        !native_stop_inside_emitted_call(Some(&held), true, &tokenizer, &ids, &req),
        "a held marker prefix is content, not an emitted call"
    );
    let complete = native(qwen_one_call());
    assert!(complete.parser.is_complete());
    assert!(
        !native_stop_inside_emitted_call(Some(&complete), true, &tokenizer, &ids, &req),
        "a complete call is not an incomplete frame"
    );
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
    live.req = native_tool_request(true, "auto");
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
    live.req = request;
    live.out = ids;
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format),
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
/// row: the typed `incomplete_tool_call` terminal frame.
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
    live.req = request;
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format),
        "resp",
    ));
    // Every token but the cap's last one was committed by an earlier step.
    live.budget = ids.len() as u32;
    live.eos = EosPolicy::new(true, 0);
    live.out = ids[..ids.len() - 1].to_vec();
    live.generated = ids.len() - 1;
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
    let lane = done.pop().expect("the ended lane");
    let out = lane.out.clone();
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
fn stopped_native_sse_finish_lane_emits_a_typed_terminal_error() {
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
    live.req = request;
    live.out = ids;
    live.native = Some(NativeStream::new(
        native_parser_config(&plan, format),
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
    assert!(first_error.is_some(), "the stop failure is reported");
    drop(serving);
    let reply = read_reply(client);
    let frames = data_frames(&reply);
    let terminal = frames.last().expect("a terminal frame");
    assert_eq!(terminal["error"]["code"], "incomplete_tool_call", "{reply}");
    assert_eq!(terminal["error"]["message"], "incomplete emitted tool call");
    assert!(
        !reply.contains("data: [DONE]"),
        "a failed stream has no success terminator: {reply}"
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
    let plan = messages_plan(&serde_json::json!({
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
    live.ids = vec![1];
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
    };
    let mut state = plan.stream("replay-model");
    let deltas = state.delta(text);
    let (conn, _client) = pair();
    let mut live = test_live(conn);
    live.reply = LaneReply::Responses {
        plan,
        stream: Some(state),
    };
    live.ids = vec![1];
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
    write_sse_tail(&mut conn.stream, &resp, &meta, true, false, true);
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
    write_sse_tail(&mut conn.stream, &resp, &meta, false, true, false);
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
    write_sse_tail(&mut conn.stream, &resp, &meta, false, false, false);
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
    drop(client);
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

/// The 200 is committed when the admitted request's prefill
/// starts, not at the first token, so a 40 s prefill does not leave the
/// client with no bytes. A client that already left is still marked gone
/// without being prefetched, and its sibling keeps its stream.
#[test]
fn a_streaming_lane_commits_its_header_when_the_prefill_starts() {
    let (first, first_client) = pair();
    let (second, second_client) = pair();
    drop(first_client);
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
    let (conn, mut client) = pair();
    client
        .set_read_timeout(Some(std::time::Duration::from_millis(500)))
        .expect("read timeout");
    let mut lives = vec![test_live(conn)];
    start_batch_streams(&mut lives, std::time::Duration::from_millis(20));
    use std::io::Read as _;
    let mut header = Vec::new();
    let mut chunk = [0u8; 64];
    while !header.windows(4).any(|window| window == b"\r\n\r\n") {
        let n = client.read(&mut chunk).expect("the committed header");
        assert!(n > 0, "the header ended early: {header:?}");
        header.extend_from_slice(&chunk[..n]);
    }
    assert!(
        String::from_utf8_lossy(&header).starts_with("HTTP/1.1 200 OK"),
        "{:?}",
        String::from_utf8_lossy(&header)
    );
    // A keep-alive is the only byte the writer may produce before the first
    // frame.
    let mut comment = [0u8; 64];
    let n = client.read(&mut comment).expect("a pre-token keep-alive");
    assert_eq!(
        &comment[..n],
        SSE_KEEPALIVE_FRAME,
        "{:?}",
        String::from_utf8_lossy(&comment[..n])
    );
    use std::io::Write as _;
    lives[0]
        .sink
        .writer()
        .expect("the writer")
        .write_all(b"data: {}\n\n")
        .expect("the first frame");
    std::thread::sleep(std::time::Duration::from_millis(80));
    drop(lives);
    let mut rest = Vec::new();
    let _ = client.read_to_end(&mut rest);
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

/// The early return at a failed first-byte commit must
/// release the prefix ticket and the snapshot reservation. A leaked row is
/// `503 snapshot_capacity` until restart.
#[test]
fn a_failed_first_byte_commit_releases_the_prefix_and_snapshot() {
    let mut serving = replay_serving(false, &[], false);
    let (conn, client) = pair();
    drop(client);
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
    assert!(
        !serving.reserved_snapshots.contains(&7),
        "the snapshot reservation must not outlive the lane"
    );
    assert!(
        !serving.cached[0].in_use,
        "the pinned prefix source must be unpinned"
    );
}

/// A wave abort must flush a deferred continuous lane's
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
        .set_read_timeout(Some(std::time::Duration::from_millis(600)))
        .expect("read timeout");
    let keepalive = StreamKeepAlive::spawn(
        server.try_clone().expect("socket clone"),
        std::time::Duration::from_millis(100),
        SSE_KEEPALIVE_FRAME,
    );
    let mut comment = [0u8; 64];
    let n = client.read(&mut comment).expect("a keep-alive");
    assert_eq!(&comment[..n], SSE_KEEPALIVE_FRAME);
    keepalive.pause();
    let mut server = server;
    server.write_all(b"data: {}\n\n").expect("the first frame");
    let mut frame = [0u8; 10];
    client.read_exact(&mut frame).expect("the first frame");
    assert_eq!(&frame, b"data: {}\n\n");
    // After `pause` no keep-alive can follow the data frame.
    let mut late = [0u8; 64];
    let error = client
        .read(&mut late)
        .expect_err("no bytes follow the frame");
    assert!(
        matches!(
            error.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ),
        "{error:?}"
    );
}

/// A deferred continuous lane must still get the bounded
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

/// A cohort admitted into freed slots at a decode boundary is its own wave:
/// it carries the count and the oldest admitted job's real wait, and an
/// empty boundary records nothing. This is the second `[4]` of a `[4,4]`
/// barrier burst.
#[test]
fn continuous_admission_cohort_has_its_own_wait() {
    use std::sync::atomic::Ordering::Relaxed;
    let waves_before = ADMISSION_WAVES.load(Relaxed);
    let lanes_before = ADMISSION_WAVE_LANES.load(Relaxed);
    let base = std::time::Instant::now();
    let waited = trace_continuous_cohort(
        4,
        2,
        4,
        Some(base - std::time::Duration::from_micros(1_500)),
        base,
    );
    assert_eq!(waited, std::time::Duration::from_micros(1_500));
    assert!(ADMISSION_WAVES.load(Relaxed) > waves_before);
    assert!(
        ADMISSION_WAVE_LANES.load(Relaxed) >= lanes_before + 2,
        "only the two new lanes are counted; survivors are already counted"
    );
    assert!(ADMISSION_WAITED_US_MAX.load(Relaxed) >= 1_500);

    assert_eq!(
        trace_continuous_cohort(4, 0, 4, None, base),
        std::time::Duration::ZERO
    );
}

/// The admission series are exported in both formats and advance with a
/// recorded wave. Absolute values are not asserted: tests share the
/// process-wide counters and run in parallel.
#[test]
fn admission_waves_are_exported_in_both_metrics_formats() {
    use std::sync::atomic::Ordering::Relaxed;
    let waves_before = ADMISSION_WAVES.load(Relaxed);
    let lanes_before = ADMISSION_WAVE_LANES.load(Relaxed);
    let total_before = ADMISSION_WAITED_US_TOTAL.load(Relaxed);
    let max_before = ADMISSION_WAITED_US_MAX.load(Relaxed);
    record_admission_wave(4, std::time::Duration::from_micros(1_234));

    let body = metrics_body_with_pool(&Metrics::default(), None);
    let value = |name: &str| -> u64 {
        body.lines()
            .find_map(|line| line.strip_prefix(&format!("{name} ")))
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| panic!("missing {name} in\n{body}"))
    };
    assert!(
        body.contains("# TYPE ember_admission_queue_depth gauge"),
        "{body}"
    );
    assert!(
        body.contains("# TYPE ember_admission_waves_total counter"),
        "{body}"
    );
    value("ember_admission_queue_depth");
    assert!(value("ember_admission_waves_total") > waves_before);
    assert!(value("ember_admission_wave_lanes_total") > lanes_before);
    assert!(value("ember_admission_waited_microseconds_total") > total_before);
    assert!(value("ember_admission_waited_microseconds_max") >= max_before.max(1_234));

    let json = metrics_json(&Metrics::default(), None);
    for key in [
        "ember_admission_queue_depth",
        "ember_admission_waves_total",
        "ember_admission_wave_lanes_total",
        "ember_admission_waited_microseconds_total",
        "ember_admission_waited_microseconds_max",
    ] {
        assert!(json.get(key).is_some(), "missing {key} in {json}");
    }
}

/// The epoch witness is one admission series, so a reader of either
/// `/metrics` form sees it under the same name
/// .
#[test]
fn the_epoch_regression_witness_is_exported_in_both_metrics_formats() {
    let metrics = Metrics {
        admission_generation_regressions: 7,
        ..Metrics::default()
    };
    let body = metrics_body(&metrics);
    assert!(
        body.lines()
            .any(|line| line == "ember_admission_generation_regressions_total 7"),
        "missing the epoch witness in\n{body}"
    );
    let json = metrics_json(&metrics, None);
    assert_eq!(
        json["ember_admission_generation_regressions_total"],
        serde_json::json!(7)
    );
}

#[test]
fn front_metrics_are_exported_in_both_formats() {
    let bounded = front::FrontMetrics {
        connections_active: 5,
        connection_rejections: 7,
        connection_rejections_dropped: 2,
        http_timeouts: 3,
        unbounded: false,
    };
    let body = metrics_body_full_with_front(&Metrics::default(), None, None, bounded);
    let json = metrics_json_full_with_front(&Metrics::default(), None, None, bounded);
    for (name, value) in [
        ("ember_connections_active", 5),
        ("ember_connection_rejections_total", 7),
        ("ember_connection_rejections_dropped_total", 2),
        ("ember_http_timeouts_total", 3),
    ] {
        assert!(
            body.lines().any(|line| line == format!("{name} {value}")),
            "missing {name} {value} in\n{body}"
        );
        assert_eq!(json[name], serde_json::json!(value), "json {name}");
    }
    assert!(body.contains("# TYPE ember_connections_active gauge"));
    assert!(!body.contains("limit=\"unbounded\""), "{body}");

    let unbounded = front::FrontMetrics {
        unbounded: true,
        ..bounded
    };
    let body = metrics_body_full_with_front(&Metrics::default(), None, None, unbounded);
    let json = metrics_json_full_with_front(&Metrics::default(), None, None, unbounded);
    assert!(
        body.lines()
            .any(|line| line == "ember_connections_active{limit=\"unbounded\"} 5"),
        "missing unbounded label in\n{body}"
    );
    assert_eq!(
        json["ember_connections_active{limit=\"unbounded\"}"],
        serde_json::json!(5)
    );
}

/// The four G0 metrics are present in both
/// `/metrics` documents from the first scrape and name the source they
/// measure. The class series is emitted for all three classes even when a
/// boot never formed one: a replay reads a delta, and a missing series is
/// indistinguishable from a class that did not occur.
#[test]
fn g0_metrics_are_exported_in_both_formats() {
    let zero = metrics_body(&Metrics::default());
    for class in ["initial", "join", "single"] {
        assert!(
            zero.contains(&format!(
                "ember_admission_class_total{{class=\"{class}\"}} 0"
            )),
            "the zero document is missing {class}:\n{zero}"
        );
    }
    for name in [
        "ember_decode_lanes",
        "ember_step_prefill_turns",
        "ember_step_stall_us",
    ] {
        assert!(
            zero.contains(&format!("# TYPE {name} histogram")),
            "the zero document is missing {name}:\n{zero}"
        );
        assert!(
            zero.contains(&format!("{name}_bucket{{le=\"+Inf\"}} 0")),
            "the zero document is missing {name}'s +Inf: {zero}"
        );
    }

    let mut m = Metrics::default();
    m.decode_lanes.observe(32.0, &DECODE_LANE_BUCKETS);
    m.decode_lanes.observe(8.0, &DECODE_LANE_BUCKETS);
    m.step_prefill_turns
        .observe(2.0, &STEP_PREFILL_TURN_BUCKETS);
    m.step_stall_us.observe(1_500.0, &STEP_STALL_BUCKETS_US);
    m.admission_classes.insert("initial", 4);
    m.admission_classes.insert("join", 1);
    m.admission_classes.insert("single", 2);
    let body = metrics_body(&m);
    let json = metrics_json(&m, None);
    for (name, value) in [
        ("ember_decode_lanes_count", 2_u64),
        ("ember_step_prefill_turns_count", 1),
        ("ember_step_stall_us_count", 1),
        ("ember_admission_class_total{class=\"initial\"}", 4),
        ("ember_admission_class_total{class=\"join\"}", 1),
        ("ember_admission_class_total{class=\"single\"}", 2),
    ] {
        assert!(
            body.contains(&format!("\n{name} {value}\n")),
            "Prometheus is missing {name}={value}:\n{body}"
        );
        assert_eq!(json[name], serde_json::json!(value), "json {name}");
    }
    assert_eq!(
        json["ember_decode_lanes_sum"],
        serde_json::json!(40.0),
        "two steps, 32 + 8 lanes"
    );
    assert!(
        body.contains("ember_decode_lanes_bucket{le=\"16\"} 1"),
        "the 16-lane bucket counts only the 8-lane step:\n{body}"
    );
    assert!(
        body.contains("ember_decode_lanes_bucket{le=\"32\"} 2"),
        "the widest bound holds both steps:\n{body}"
    );
    assert!(
        body.contains("ember_step_stall_us_bucket{le=\"2500\"} 1"),
        "1500 us lands in the 2500 bucket:\n{body}"
    );
    assert_eq!(json["ember_step_stall_us_sum"], serde_json::json!(1_500.0));
}

/// the per-request series are present from the first scrape in both
/// formats, take one observation from one `RequestRecord`, and carry the
/// numbers that record's line prints. The TTFT series is the existing one.
#[test]
fn per_request_series_are_exported_in_both_formats() {
    let zero = metrics_body(&Metrics::default());
    for name in [
        "ember_request_queue_wait_seconds",
        "ember_request_prefill_seconds",
        "ember_request_prefill_tokens_per_second",
        "ember_request_decode_tokens_per_second",
        "ember_request_cached_tokens",
    ] {
        assert!(
            zero.contains(&format!("# TYPE {name} histogram")),
            "the zero document is missing {name}:\n{zero}"
        );
        assert!(
            zero.contains(&format!("{name}_bucket{{le=\"+Inf\"}} 0")),
            "the zero document is missing {name}'s +Inf:\n{zero}"
        );
    }
    assert!(
        zero.contains("# TYPE ember_decode_step_lanes gauge"),
        "the zero document is missing the step-width gauge:\n{zero}"
    );

    let record = crate::serve_log::RequestRecord {
        rank: 0,
        id: "chatcmpl-1",
        prompt: 1_000,
        cached: 800,
        prefill: 200,
        prefill_us: 100_000,
        queue_us: 2_000,
        ttft_us: 150_000,
        out: 51,
        decode_us: 500_000,
        width_min: 4,
        width_max: 8,
        finish: "stop",
    };
    // The line is the record; a reader parses exactly this text.
    assert_eq!(
        record.line(),
        "[ request ] rank 0 id chatcmpl-1 prompt 1000 cached 800 prefill 200 \
             prefill_us 100000 queue_us 2000 ttft_us 150000 out 51 decode_us 500000 \
             widths 4-8 finish stop"
    );
    let mut m = Metrics::default();
    record_request(&mut m, &record);
    let body = metrics_body(&m);
    let json = metrics_json(&m, None);
    for (name, count, sum) in [
        // 2 ms of queue wait, 100 ms of prefill, 200 tokens in that time,
        // 50 decoded tokens in 500 ms.
        ("ember_request_queue_wait_seconds", 1_u64, 0.002_f64),
        ("ember_request_prefill_seconds", 1, 0.1),
        ("ember_request_prefill_tokens_per_second", 1, 2_000.0),
        ("ember_request_decode_tokens_per_second", 1, 100.0),
        ("ember_request_cached_tokens", 1, 800.0),
    ] {
        assert!(
            body.contains(&format!("\n{name}_count {count}\n")),
            "Prometheus is missing {name}_count={count}:\n{body}"
        );
        let count_key = format!("{name}_count");
        let sum_key = format!("{name}_sum");
        assert_eq!(
            json[count_key.as_str()],
            serde_json::json!(count),
            "json {count_key}"
        );
        let observed = json[sum_key.as_str()]
            .as_f64()
            .unwrap_or_else(|| panic!("json {sum_key} is not a number"));
        assert!(
            (observed - sum).abs() < 1e-6,
            "json {sum_key} is {observed}, expected {sum}"
        );
    }
}

/// The sampled step timeline is a first-class part of both documents: the
/// three histograms, their bucket edges, and the snapshot gauge. Idle is
/// deliberately sparser than device/gate because a first sample (or a gap
/// after a dropped launch) has no previous completion to measure from.
#[test]
fn step_timeline_series_are_exported_in_both_formats() {
    let zero = metrics_body(&Metrics::default());
    for name in [
        "ember_step_device_seconds",
        "ember_step_idle_seconds",
        "ember_step_collective_wait_seconds",
    ] {
        assert!(
            zero.contains(&format!("# TYPE {name} histogram")),
            "the zero document is missing {name}:\n{zero}"
        );
        assert!(
            zero.contains(&format!("{name}_bucket{{le=\"+Inf\"}} 0")),
            "the zero document is missing {name}'s +Inf:\n{zero}"
        );
    }
    assert!(
        zero.contains("# TYPE ember_step_collective_wait_share gauge"),
        "the zero document is missing the share gauge:\n{zero}"
    );
    let zero_json = metrics_json(&Metrics::default(), None);
    for key in [
        "ember_step_device_seconds_count",
        "ember_step_device_seconds_sum",
        "ember_step_idle_seconds_count",
        "ember_step_idle_seconds_sum",
        "ember_step_collective_wait_seconds_count",
        "ember_step_collective_wait_seconds_sum",
        "ember_step_collective_wait_share",
    ] {
        assert!(zero_json.get(key).is_some(), "json is missing {key}");
    }

    let mut m = Metrics::default();
    let first = crate::step_timeline::StepSample {
        step: 4,
        lanes: 2,
        device_ns: 12_000_000,
        idle_ns: None,
        gate_ns: 0,
    };
    let second = crate::step_timeline::StepSample {
        step: 8,
        lanes: 4,
        device_ns: 6_000_000,
        idle_ns: Some(300_000),
        gate_ns: 100_000,
    };
    record_step_sample(&mut m, &first);
    record_step_sample(&mut m, &second);
    let body = metrics_body(&m);
    let json = metrics_json(&m, None);
    for (name, count, sum) in [
        ("ember_step_device_seconds", 2_u64, 0.018_f64),
        ("ember_step_idle_seconds", 1, 0.0003),
        ("ember_step_collective_wait_seconds", 2, 0.0001),
    ] {
        assert!(
            body.contains(&format!("\n{name}_count {count}\n")),
            "Prometheus is missing {name}_count={count}:\n{body}"
        );
        assert_eq!(
            json[format!("{name}_count").as_str()],
            serde_json::json!(count)
        );
        let observed = json[format!("{name}_sum").as_str()]
            .as_f64()
            .unwrap_or_else(|| panic!("json {name}_sum"));
        assert!(
            (observed - sum).abs() < 1e-9,
            "json {name}_sum is {observed}, expected {sum}"
        );
    }
    // 0.1 ms of gate inside idle 0.3 ms, over idle + 6 ms of graph.
    let share = json["ember_step_collective_wait_share"].as_f64().unwrap();
    assert!((share - 0.1 / 6.3).abs() < 1e-9, "share {share}");
    assert!(
        body.contains(&format!("\nember_step_collective_wait_share {share}\n")),
        "Prometheus is missing the share gauge:\n{body}"
    );
}

/// `ember_gate_degraded_total` counts completed dense fallbacks: rank 0's
/// increment renders at zero and after the step's moved-out metrics merge back,
/// in both documents.
#[test]
fn the_gate_degrade_counter_renders_in_both_formats_and_survives_the_step_merge() {
    let mut merged = Metrics::default();
    record_gate_degrade(&mut merged);
    let mut stepped = Metrics::default();
    record_gate_degrade(&mut stepped);
    merge_step_metrics(&mut merged, &stepped);
    assert_eq!(merged.gate_degraded_total, 2);

    let baseline = Metrics::default();
    for (metrics, value) in [(&baseline, 0_u64), (&merged, 2)] {
        let text = metrics_body(metrics);
        assert!(text.contains("# TYPE ember_gate_degraded_total counter\n"));
        assert!(
            text.contains(&format!("\nember_gate_degraded_total {value}\n")),
            "{text}"
        );
        let json = metrics_json(metrics, None);
        assert_eq!(json["ember_gate_degraded_total"], serde_json::json!(value));
    }
}

/// The wave driver moves `self.metrics` out before a step, so a sampled
/// step's observations land on the temporary instance. The merge is the
/// only thing that keeps them in `/metrics`.
#[test]
fn the_wave_merge_keeps_the_sampled_step_series() {
    let mut persistent = Metrics::default();
    persistent
        .step_device_seconds
        .observe(0.02, &STEP_DEVICE_BUCKETS);
    let mut stepped = Metrics::default();
    record_step_sample(
        &mut stepped,
        &crate::step_timeline::StepSample {
            step: 16,
            lanes: 8,
            device_ns: 11_000_000,
            idle_ns: Some(20_000),
            gate_ns: 5_000,
        },
    );
    merge_step_metrics(&mut persistent, &stepped);
    assert_eq!(persistent.step_device_seconds.count, 2);
    assert_eq!(persistent.step_idle_seconds.count, 1);
    assert_eq!(persistent.step_collective_wait_seconds.count, 1);
    assert!((persistent.step_device_seconds.sum - 0.031).abs() < 1e-12);
    let expected = 5_000.0 / (20_000.0 + 11_000_000.0);
    assert!((persistent.step_collective_wait_share - expected).abs() < 1e-12);
}

/// The gauge is a snapshot of the last complete interval, so a wave that
/// took no sample must leave it alone. The merge runs on every wave; if it
/// copied the temporary's zero, `/metrics` would read "no gate wait" for
/// every unsampled wave and the last complete reading would disappear.
#[test]
fn the_wave_merge_keeps_the_last_share_when_a_wave_has_no_complete_sample() {
    let mut persistent = Metrics {
        step_collective_wait_share: 0.25,
        ..Metrics::default()
    };
    merge_step_metrics(&mut persistent, &Metrics::default());
    assert_eq!(persistent.step_collective_wait_share, 0.25);

    // A sample whose previous completion is unknown observes device and
    // gate but deliberately publishes no share; it is not a new snapshot.
    let mut stepped = Metrics::default();
    record_step_sample(
        &mut stepped,
        &crate::step_timeline::StepSample {
            step: 32,
            lanes: 4,
            device_ns: 9_000_000,
            idle_ns: None,
            gate_ns: 5_000,
        },
    );
    merge_step_metrics(&mut persistent, &stepped);
    assert_eq!(persistent.step_collective_wait_share, 0.25);
    assert_eq!(persistent.step_device_seconds.count, 1);
    assert_eq!(persistent.step_collective_wait_seconds.count, 1);
    assert_eq!(persistent.step_idle_seconds.count, 0);
}

/// A launch that is armed and then dropped without a drain cannot report
/// an idle gap: its end event is gone, so the next sample must skip idle
/// instead of spanning the unobserved step. Taking the events via `finish`
/// is the normal drain and must not raise the flag.
#[test]
fn a_dropped_timeline_step_marks_the_next_idle_gap_unreliable() {
    let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let gap = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let dropped = DenseTimelineStep {
        begin: Some(DenseEvent::probe(counter.clone())),
        end: Some(DenseEvent::probe(counter)),
        gate_ns: 0,
        events_ok: true,
        gap: gap.clone(),
    };
    drop(dropped);
    assert!(
        gap.load(std::sync::atomic::Ordering::Relaxed),
        "a dropped armed launch must flag the next idle gap"
    );

    let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let gap = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let finished = DenseTimelineStep {
        begin: Some(DenseEvent::probe(counter.clone())),
        end: Some(DenseEvent::probe(counter)),
        gate_ns: 7,
        events_ok: true,
        gap: gap.clone(),
    };
    let (_, _, gate_ns, ok) = finished.finish().expect("the pair was armed");
    assert_eq!(gate_ns, 7);
    assert!(ok);
    assert!(
        !gap.load(std::sync::atomic::Ordering::Relaxed),
        "a drained launch is not a gap"
    );
}

/// The dispatch side's half: one call renders the same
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

/// The serial/prefill seam: an EOS ends the answer by default, is counted
/// and skipped under `ignore_eos`, and cannot end it until `min_tokens`
/// non-terminal tokens have been generated.
#[test]
fn token_holdback_matches_the_official_longest_sequence_and_releases_a_near_match() {
    // `helios/src/server/stops.rs:33-56`: a fully matched sequence takes
    // the longest match and drops every matched id; `finish` releases a
    // suffix that never completed one. `[X]` plus `[A, X]` must prefer the
    // two-token sequence at `X`, not stop on `[X]` alone.
    let mut stops = TokenHoldback::new(&[vec![7], vec![6, 7]]);
    assert_eq!(stops.push(6, None).0, Vec::new(), "6 can start [6, 7]");
    let (visible, matched) = stops.push(7, None);
    assert!(matched, "the longer sequence wins at its last id");
    assert!(
        visible.is_empty(),
        "the matched sequence is not content: {visible:?}"
    );
    assert!(stops.finish().is_empty(), "a match leaves no held suffix");

    let mut stops = TokenHoldback::new(&[vec![1, 2, 3]]);
    assert_eq!(stops.push(1, None).0, Vec::new());
    let (visible, matched) = stops.push(9, None);
    assert!(!matched);
    assert_eq!(visible, vec![(1, None), (9, None)], "near match released");
    assert!(stops.finish().is_empty());

    let mut stops = TokenHoldback::new(&[vec![1, 2, 3]]);
    assert_eq!(stops.push(1, None).0, Vec::new());
    assert_eq!(stops.push(2, None).0, Vec::new());
    assert_eq!(
        stops.finish(),
        vec![(1, None), (2, None)],
        "finalization releases an unmatched held prefix"
    );
}

/// A client token stop and generation logprobs run
/// through the same hold-back. The held ids and their logprob rows release
/// together, so `out.len() == entries.len()` at every publication and at
/// finalization.
#[test]
fn token_holdback_keeps_logprob_rows_parallel_to_the_held_ids() {
    let entry = |token: u32| ember_core::logprobs::TokenLogprob {
        token,
        logprob: -0.5,
        top: Vec::new(),
    };
    let mut holdback = TokenHoldback::new(&[vec![2, 3]]);
    let mut out = Vec::new();
    let mut rows: Vec<ember_core::logprobs::TokenLogprob> = Vec::new();
    let mut matched = false;
    for token in [1u32, 2, 3, 4] {
        let (visible, hit) = holdback.push(token, Some(entry(token)));
        append_answer_tokens(&mut out, Some(&mut rows), visible);
        if hit {
            matched = true;
            break;
        }
    }
    assert!(matched, "the client sequence [2, 3] stops the answer");
    assert_eq!(out, vec![1], "only the token before the prefix is content");
    assert_eq!(rows.len(), out.len(), "one logprob row per visible id");
    assert_eq!(rows[0].token, 1);
    assert!(
        holdback.finish().is_empty(),
        "a matched sequence leaves no held suffix"
    );

    // An unmatched prefix is released at finalization with its rows.
    let mut holdback = TokenHoldback::new(&[vec![2, 3]]);
    let mut out = Vec::new();
    let mut rows: Vec<ember_core::logprobs::TokenLogprob> = Vec::new();
    for token in [1u32, 2] {
        let (visible, hit) = holdback.push(token, Some(entry(token)));
        assert!(!hit);
        append_answer_tokens(&mut out, Some(&mut rows), visible);
    }
    let released = holdback.finish();
    assert_eq!(
        released.iter().map(|(token, _)| *token).collect::<Vec<_>>(),
        vec![2]
    );
    append_answer_tokens(&mut out, Some(&mut rows), released);
    assert_eq!(out, vec![1, 2], "the near match is ordinary content");
    assert_eq!(
        rows.iter().map(|row| row.token).collect::<Vec<_>>(),
        out,
        "the released row is parallel to the released id"
    );
}

#[test]
fn the_sampling_seam_applies_the_eos_policy() {
    let eos = [99u32];
    let mut out = Vec::new();
    let (ended, sampled, suppressed) = extend_answer_with(
        &mut out,
        &[7, 99, 8],
        &eos,
        &mut TokenHoldback::default(),
        EosPolicy::default(),
        0,
    );
    assert!(
        ended,
        "the default path still ends on the package's stop id"
    );
    assert_eq!(out, vec![7], "the terminal id was never content");
    assert_eq!((sampled, suppressed), (2, 0));

    let mut out = Vec::new();
    let (ended, sampled, suppressed) = extend_answer_with(
        &mut out,
        &[7, 99, 8],
        &eos,
        &mut TokenHoldback::default(),
        EosPolicy::new(true, 0),
        0,
    );
    assert!(!ended, "ignore_eos continues past the stop id");
    assert_eq!(out, vec![7, 8], "the suppressed id is not content");
    assert_eq!((sampled, suppressed), (3, 1));

    let mut out = Vec::new();
    let (ended, _, suppressed) = extend_answer_with(
        &mut out,
        &[7, 99, 8],
        &eos,
        &mut TokenHoldback::default(),
        EosPolicy::new(false, 2),
        0,
    );
    assert!(!ended, "EOS at position 1 is inside the min_tokens window");
    assert_eq!((out, suppressed), (vec![7, 8], 1));

    let mut out = Vec::new();
    let (ended, _, suppressed) = extend_answer_with(
        &mut out,
        &[7, 99, 8],
        &eos,
        &mut TokenHoldback::default(),
        EosPolicy::new(false, 1),
        0,
    );
    assert!(
        ended,
        "one token precedes the terminal id: the window is spent"
    );
    assert_eq!((out, suppressed), (vec![7], 0));
}

/// Template replay classifies each new pending token through the same
/// policy: content, a suppressed terminal, or the end.
#[test]
fn the_template_replay_seam_applies_the_eos_policy() {
    let eos = [99u32];
    let mut generated = 0usize;
    assert!(matches!(
        template_sampled_token(7, &eos, EosPolicy::default(), &mut generated),
        TemplateSample::Content(7)
    ));
    assert_eq!(generated, 1);
    assert!(matches!(
        template_sampled_token(99, &eos, EosPolicy::default(), &mut generated),
        TemplateSample::Stop
    ));

    let mut generated = 0usize;
    assert!(matches!(
        template_sampled_token(99, &eos, EosPolicy::new(true, 0), &mut generated),
        TemplateSample::Suppressed
    ));
    assert_eq!(generated, 1, "the suppressed terminal is counted");

    let mut generated = 0usize;
    let minimum = EosPolicy::new(false, 2);
    assert!(matches!(
        template_sampled_token(99, &eos, minimum, &mut generated),
        TemplateSample::Suppressed
    ));
    assert!(matches!(
        template_sampled_token(99, &eos, minimum, &mut generated),
        TemplateSample::Suppressed
    ));
    assert!(matches!(
        template_sampled_token(99, &eos, minimum, &mut generated),
        TemplateSample::Stop
    ));
}

/// Template replay used to de-duplicate a pending
/// token by value, so a model that sampled `A, A` never pushed the second
/// A into the stop hold-back. A launch-kind check distinguishes a
/// snapshot's republished token from a real second sample.
#[test]
fn template_replay_does_not_collapse_a_repeated_token_before_holdback() {
    let eos = [99u32];
    let mut holdback = TokenHoldback::new(&[vec![7, 7]]);
    let mut out = Vec::new();
    let mut generated = 0usize;
    assert_eq!(
        apply_template_pending(
            7,
            true,
            &eos,
            EosPolicy::default(),
            &mut holdback,
            &mut out,
            &mut generated,
        ),
        TemplatePending::Handled,
        "the first 7 can start the stop sequence"
    );
    assert!(out.is_empty(), "the held prefix is not content");
    assert_eq!(
        apply_template_pending(
            7,
            true,
            &eos,
            EosPolicy::default(),
            &mut holdback,
            &mut out,
            &mut generated,
        ),
        TemplatePending::Stop,
        "the second sampled 7 completes [7, 7]"
    );
    assert!(out.is_empty(), "a matched sequence is never content");
    assert_eq!(generated, 2, "both samples were counted");

    // A snapshot/restore launch republishes the pending slot without
    // sampling. Its value must not be consumed as a second sample.
    let mut holdback = TokenHoldback::new(&[vec![7, 7]]);
    let mut out = Vec::new();
    let mut generated = 0usize;
    assert_eq!(
        apply_template_pending(
            7,
            true,
            &eos,
            EosPolicy::default(),
            &mut holdback,
            &mut out,
            &mut generated,
        ),
        TemplatePending::Handled
    );
    assert_eq!(
        apply_template_pending(
            7,
            false,
            &eos,
            EosPolicy::default(),
            &mut holdback,
            &mut out,
            &mut generated,
        ),
        TemplatePending::Ignored,
        "a non-sampling launch republishes, it does not sample"
    );
    assert_eq!(generated, 1);
    assert!(out.is_empty(), "the one real sample is still held");

    // Without a client stop the same value twice is ordinary content.
    let mut holdback = TokenHoldback::default();
    let mut out = Vec::new();
    let mut generated = 0usize;
    for _ in 0..2 {
        assert_eq!(
            apply_template_pending(
                7,
                true,
                &eos,
                EosPolicy::default(),
                &mut holdback,
                &mut out,
                &mut generated,
            ),
            TemplatePending::Handled
        );
    }
    assert_eq!(out, vec![7, 7], "a repeated sample is two tokens");
}

/// The top-of-loop status is about the terminal already counted, so a
/// terminal at the last slot of the `min_tokens` window must keep the loop
/// alive; status 3 is a failure, not a suppressible stop.
#[test]
fn the_template_status_check_applies_the_policy_one_position_back() {
    let minimum = EosPolicy::new(false, 2);
    assert!(!template_status_ends(2, 1, minimum), "terminal at slot 0");
    assert!(!template_status_ends(2, 2, minimum), "terminal at slot 1");
    assert!(
        template_status_ends(2, 3, minimum),
        "the window is spent after two preceding tokens"
    );
    assert!(!template_status_ends(2, 1, EosPolicy::new(true, 0)));
    assert!(template_status_ends(3, 1, EosPolicy::new(true, 0)));
    assert!(template_status_ends(2, 0, EosPolicy::default()));
    assert!(!template_status_ends(1, 3, minimum));
}

/// The pending-slot seam used by the serial and batched prefill paths. A
/// suppressed terminal stays pending as the next input and is counted once;
/// the lane only ends once the policy allows it.
#[test]
fn the_pending_terminal_follows_the_eos_policy() {
    let eos = [99u32];
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.generated = 0;
    lane.pending = 99;

    let ignore = EosPolicy::new(true, 0);
    lane.eos = ignore;
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, ignore);
    assert!(
        !lane.stopped && !lane.done,
        "ignore_eos keeps the lane live"
    );
    assert_eq!(lane.generated, 1, "the suppressed terminal was counted");
    assert_eq!(lane.pending, 99, "and it stays the next input");

    let mut lane = test_live(pair().0);
    lane.generated = 0;
    lane.pending = 99;
    let minimum = EosPolicy::new(false, 2);
    lane.eos = minimum;
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, minimum);
    assert!(!lane.stopped, "first terminal is inside the window");
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, minimum);
    assert!(!lane.stopped, "second terminal is still inside the window");
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, minimum);
    assert!(lane.stopped && lane.done, "two tokens preceded the third");

    // The default policy still ends on the first pending terminal.
    let mut lane = test_live(pair().0);
    lane.generated = 0;
    lane.pending = 99;
    apply_sampled_pending_stop_with(&mut lane, true, &eos, &[], false, EosPolicy::default());
    assert!(lane.stopped && lane.done, "default honours the pending EOS");
    assert_eq!(lane.generated, 1, "the terminal was counted once");
}

/// The dense commit shared by serial, per-lane and batched waves. This is
/// the path a status-2 terminal record takes; the policy decides whether it
/// finishes, and a suppressed id remains the next input.
#[test]
fn the_dense_commit_applies_the_eos_policy() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];

    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.budget = 4;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    for step in 1..=2usize {
        let done = serving
            .commit_dense_publications(&mut live, &[99], &[true], None, &[true])
            .expect("a suppressed terminal commits");
        assert!(done.is_empty(), "step {step}: ignore_eos keeps decoding");
        assert_eq!(live[0].pending, 99);
        assert_eq!(live[0].generated, step);
        assert!(live[0].out.is_empty(), "the terminal id is not content");
    }
    let done = serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("content commits");
    assert!(done.is_empty());
    assert_eq!(live[0].out, vec![7]);

    // Default: a status-2 terminal still finishes on the first step.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[99], &[true], None, &[true])
        .expect("a default terminal commits");
    assert_eq!(done.len(), 1);
    assert!(done[0].stopped && done[0].done);

    // min_tokens = 2: the first two terminals are suppressed, the third
    // (with two tokens already generated) is allowed to finish.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 8;
    lane.eos = EosPolicy::new(false, 2);
    let mut live = vec![lane];
    for step in 0..2usize {
        let done = serving
            .commit_dense_publications(&mut live, &[99], &[true], None, &[true])
            .expect("an in-window terminal commits");
        assert!(done.is_empty(), "step {step} is inside min_tokens");
    }
    let done = serving
        .commit_dense_publications(&mut live, &[99], &[true], None, &[true])
        .expect("the window's terminal commits");
    assert_eq!(done.len(), 1, "two generated tokens precede the terminal");
    assert!(done[0].stopped);
}

/// A status-2 completion row at the request's spent budget is the device's
/// `max_new_tokens` finish, not a model stop: the row's last id is content
/// and the lane ends at `length`. The speculative lane already
/// reads that ending as `End::Length`; reading it as a stop here makes a
/// capped native tool call reach the finalizer as a stop inside an emitted
/// frame, which answers the typed `incomplete_tool_call` error.
#[test]
fn a_dense_status_two_at_the_budget_publishes_its_token_and_ends_at_length() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.budget = 2;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("the first token commits");
    assert!(done.is_empty());
    // The device reaches max_new_tokens on the second token and reports
    // the cap as completion status 2 carrying that token.
    let done = serving
        .commit_dense_publications(&mut live, &[8], &[true], None, &[true])
        .expect("the cap's record commits");
    assert_eq!(done.len(), 1, "the spent budget ends the lane");
    let lane = &done[0];
    assert!(!lane.stopped, "a cap is not a model stop");
    assert!(lane.done);
    assert_eq!(lane.out, vec![7, 8], "the cap's last id is content");
    assert_eq!(lane.generated, 2, "the cap's id is counted once");
}

/// The publications (logprob) arm of the same commit: its status-2 row at
/// the spent budget published its id as content, so it ends at `length`
/// too. Reading the status word as a stop here would answer a capped
/// native tool lane with the same typed error.
#[test]
fn a_dense_logprob_status_two_at_the_budget_is_a_cap_not_a_stop() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.budget = 2;
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("the first token commits");
    assert!(done.is_empty());
    let publication = crate::logprobs_live::LanePublication {
        lane: 0,
        recorded: vec![8],
        tokens: vec![8],
        stopped: false,
        entries: vec![ember_core::logprobs::TokenLogprob {
            token: 8,
            logprob: -0.5,
            top: Vec::new(),
        }],
    };
    let done = serving
        .commit_dense_publications(&mut live, &[8], &[true], Some(&[publication]), &[true])
        .expect("the cap's publication commits");
    assert_eq!(done.len(), 1, "the spent budget ends the lane");
    let lane = &done[0];
    assert!(!lane.stopped, "a cap is not a model stop");
    assert!(lane.done);
    assert_eq!(lane.out, vec![7, 8], "the published id stays content");
    assert_eq!(lane.generated, 2, "the cap's id is counted once");
}

/// A client token stop on the dense decode path: the hold-back is carried
/// by `Live` across steps, a sequence split over two publications matches
/// without ever appending its ids, and a near match is released when the
/// lane reaches its budget.
#[test]
fn the_dense_commit_holds_a_cross_step_token_stop() {
    let (conn, _client) = pair();
    let mut serving = replay_serving(false, &[], false);
    let mut lane = test_live(conn);
    lane.streaming = false;
    lane.budget = 8;
    lane.token_stops = vec![vec![7, 8]];
    lane.holdback = TokenHoldback::new(&lane.token_stops);
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("the prefix of a token stop commits");
    assert!(done.is_empty());
    assert!(live[0].out.is_empty(), "7 was withheld, not published");
    let done = serving
        .commit_dense_publications(&mut live, &[8], &[false], None, &[true])
        .expect("the completing id commits");
    assert_eq!(done.len(), 1);
    assert!(done[0].stopped && done[0].done);
    assert!(
        done[0].out.is_empty(),
        "the matched stop sequence is not content"
    );

    // A near match is released at finalization.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 2;
    lane.token_stops = vec![vec![7, 8]];
    lane.holdback = TokenHoldback::new(&lane.token_stops);
    let mut live = vec![lane];
    serving
        .commit_dense_publications(&mut live, &[7], &[false], None, &[true])
        .expect("prefix commits");
    let done = serving
        .commit_dense_publications(&mut live, &[9], &[false], None, &[true])
        .expect("a different id releases the prefix");
    assert_eq!(done.len(), 1, "the budget ends the lane");
    assert_eq!(done[0].out, vec![7, 9]);
    assert!(!done[0].stopped);
}

/// A status-2 row has an empty token vector; its terminal id is only in
/// the pending page. The drain must recover that id before the prefetch
/// overwrites the page, and a caller that still passes `-1` must not retire
/// a lane whose policy suppresses the terminal.
#[test]
fn the_dense_drain_recovers_a_pending_only_terminal() {
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    let rows = vec![Some((Vec::<u32>::new(), 2))];
    let slots = [0i64];
    let pending = [99i64];
    let (sampled, terminal) = Serving::dense_sampled_rows(&rows, &slots, &pending, &live, &[99]);
    assert_eq!(sampled, vec![99], "the pending terminal id was recovered");
    assert_eq!(terminal, vec![true]);

    let mut serving = replay_serving(false, &[], false);
    serving.eos = vec![99];
    let committed = serving
        .commit_dense_publications(&mut live, &sampled, &terminal, None, &[true])
        .expect("the recovered terminal commits");
    assert!(committed.is_empty(), "ignore_eos keeps the lane live");
    assert_eq!(live[0].pending, 99, "the terminal stays the next input");
    assert_eq!(live[0].generated, 1);

    // The old default policy still stops, and does not recover the id.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    let mut live = vec![lane];
    let (sampled, terminal) = Serving::dense_sampled_rows(&rows, &slots, &pending, &live, &[99]);
    assert_eq!(sampled, vec![-1], "default behaviour is unchanged");
    let done = serving
        .commit_dense_publications(&mut live, &sampled, &terminal, None, &[true])
        .expect("a default terminal commits");
    assert_eq!(done.len(), 1);
    assert!(done[0].stopped && done[0].done);

    // A gate policy whose caller could not recover the id still refuses to
    // retire the lane at the empty record.
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[-1], &[true], None, &[true])
        .expect("an unrecovered gated terminal commits");
    assert!(done.is_empty(), "ignore_eos must not retire on -1");
    assert_eq!(live[0].generated, 1, "the terminal is still counted");

    // The logprob/publications arm has the same empty-vector status row.
    let publication = crate::logprobs_live::LanePublication {
        lane: 0,
        recorded: Vec::new(),
        tokens: Vec::new(),
        stopped: false,
        entries: Vec::new(),
    };
    let mut lane = test_live(pair().0);
    lane.streaming = false;
    lane.budget = 4;
    lane.eos = EosPolicy::new(true, 0);
    let mut live = vec![lane];
    let done = serving
        .commit_dense_publications(&mut live, &[-1], &[true], Some(&[publication]), &[true])
        .expect("an unrecovered gated publication commits");
    assert!(done.is_empty(), "the publication arm also keeps the lane");
    assert_eq!(live[0].generated, 1);
}

/// The planner's per-launch `sample` fact, not the graph name/kind, decides
/// whether the pending row is this launch's token. An intermediate prefill
/// chunk of a chunked graph is `sample: false`.
#[test]
fn an_intermediate_prefill_does_not_sample_a_pending_stop() {
    let reports = [
        crate::contract_stage::Report {
            graph: "init1".into(),
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        },
        crate::contract_stage::Report {
            graph: "prefill64".into(),
            bytes: 0,
            skipped: Vec::new(),
            sample: false,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        },
        crate::contract_stage::Report {
            graph: "prefill64".into(),
            bytes: 0,
            skipped: Vec::new(),
            sample: true,
            pending_input: false,
            prompt_start: 0,
            prompt_end: 0,
            frame: 0,
            sequence: 1,
            boundary: None,
        },
    ];
    assert!(!launch_samples(&reports, 0), "init never samples");
    assert!(
        !launch_samples(&reports, 1),
        "the first prefill chunk of a chunked graph does not sample, despite its name"
    );
    assert!(launch_samples(&reports, 2), "the final chunk samples");
    assert!(
        !launch_samples(&reports, 3),
        "a missing report never samples"
    );

    let eos = [99u32];
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pending = 99;
    lane.generated = 0;
    lane.stopped = false;
    lane.done = false;
    apply_sampled_pending_stop(&mut lane, launch_samples(&reports, 1), &eos, &[], false);
    assert!(
        !lane.stopped && !lane.done && lane.generated == 0,
        "an intermediate prefill must not consume the previous occupant's stop id"
    );
    apply_sampled_pending_stop(&mut lane, launch_samples(&reports, 2), &eos, &[], false);
    assert!(lane.stopped && lane.done, "the final sampling chunk stops");
    assert_eq!(lane.generated, 1, "the pending-only stop is one token");
}

/// A stop id the record/publication already counted is not counted again by
/// the pending row, and an ordinary token never stops a lane.
#[test]
fn a_record_published_stop_is_not_counted_twice() {
    let eos = [99u32];
    let mut out = Vec::new();
    let (hit_stop, sampled) = extend_answer(&mut out, &[99], &eos);
    assert!(hit_stop);
    assert_eq!(sampled, 1);
    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pending = 99;
    lane.generated = sampled;
    apply_sampled_pending_stop(&mut lane, true, &eos, &[], hit_stop);
    assert!(lane.stopped && lane.done);
    assert_eq!(lane.generated, 1, "the pending row is the same stop token");

    let (conn, _client) = pair();
    let mut lane = test_live(conn);
    lane.pending = 7;
    lane.generated = 0;
    apply_sampled_pending_stop(&mut lane, true, &eos, &[], false);
    assert!(!lane.stopped && !lane.done);
    assert_eq!(lane.generated, 0, "an ordinary pending token is not a stop");
}

/// The sampler's fail-closed sentinel under a grammar is completion, not an
/// error and never token 0. It is only decisive for a launch that sampled:
/// init/snapshot pages must not complete a request.
#[test]
fn a_grammar_sampling_launch_with_no_publication_completes_the_lane() {
    assert!(grammar_completed_without_token(true, -1, true));
    assert!(
        !grammar_completed_without_token(false, -1, true),
        "init/snapshot"
    );
    assert!(
        !grammar_completed_without_token(true, -1, false),
        "plain lane"
    );
    assert!(
        !grammar_completed_without_token(true, 7, true),
        "a real token"
    );
    // A zero page is not a sentinel: only the runtime-staged -1 is.
    assert!(!grammar_completed_without_token(true, 0, true));
}

/// A live lane with a real object grammar, for the batched prefill seam.
pub(crate) fn grammar_prefill_lane() -> Live {
    const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {"{": 0, "}": 1}},
            "added_tokens": [{"id": 2, "content": "<|end|>", "special": true}]
        }"#;
    let engine =
        ember_core::grammar::GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 2, 1)
            .expect("fixture tokenizer");
    let mut live = test_live(pair().0);
    live.grammar = Some(
        crate::grammar_serve::GrammarLane::new(&engine, serde_json::json!({"type": "object"}))
            .expect("an object grammar admits its first token"),
    );
    live
}

/// The batched prefill's actual decision: a grammar lane whose sampling
/// prefill left the `-1` sentinel completes with stop and zero tokens, and
/// is finished before the decode wave can be built.
#[test]
fn a_batched_grammar_prefill_completes_before_any_decode() {
    let mut lane = grammar_prefill_lane();
    lane.pending = -1;
    lane.generated = 0;
    assert!(
        settle_sampled_prefill(&mut lane, true, true, "prefill64", false),
        "the grammar lane completes at the prefill seam"
    );
    assert!(lane.done && lane.stopped);
    assert!(lane.grammar.as_ref().expect("grammar lane").complete);
    assert_eq!(lane.generated, 0, "a completed grammar adds no token");
    assert!(lane.failure.is_none());
    let decode: Vec<Live> = vec![lane].into_iter().filter(|lane| !lane.done).collect();
    assert!(
        decode.is_empty(),
        "a grammar-completed prefill lane never reaches decode"
    );
}

/// The batched prefill's plain-lane decision: no publication fails this lane
/// by name and finishes it, rather than aborting the wave or feeding -1 to a
/// decode graph.
#[test]
fn a_batched_plain_prefill_without_publication_fails_its_own_lane() {
    let mut lane = test_live(pair().0);
    lane.pending = -1;
    assert!(!settle_sampled_prefill(
        &mut lane,
        true,
        true,
        "prefill64",
        false
    ));
    let failure = lane
        .failure
        .as_ref()
        .expect("a plain no-publication lane fails closed")
        .to_string();
    assert!(
        failure.contains("prefill launch prefill64 published no token"),
        "{failure}"
    );
    assert!(failure.contains("no grammar to complete"), "{failure}");
    assert!(lane.done && !lane.stopped);
    assert_eq!(lane.generated, 0, "a failed prefill adds no token");
    let decode: Vec<Live> = vec![lane].into_iter().filter(|lane| !lane.done).collect();
    assert!(decode.is_empty(), "the failed lane never reaches decode");
}

/// A prefill that published into the completion record is not a silent
/// sampler even though the pending page still holds `-1`. The real DSV41
/// prefill binds the record row, not `request_pending_token`; treating the
/// page as the only verdict failed its first token.
#[test]
fn a_prefill_that_published_into_the_record_continues_to_decode() {
    let mut lane = test_live(pair().0);
    lane.pending = -1;
    lane.out.push(7);
    assert!(
        !settle_sampled_prefill(&mut lane, true, true, "prefill128", true),
        "a record publication is not the fail-closed return"
    );
    assert!(!lane.done && lane.failure.is_none());
    assert_eq!(lane.pending, -1, "the page keeps the consumed input");
}

/// The empty-`200` shape from the GPU receipt: the lane's `200` SSE header
/// is already committed when the sampling prefill publishes nothing. The
/// lane must end with one terminal frame whose code names the cause
/// (`sampling_no_publication`), never an empty success stream and never the
/// generic `internal_error`.
#[test]
fn a_no_publication_prefill_writes_a_named_terminal_frame() {
    let (server, client) = pair();
    let mut lane = test_live(server);
    lane.streaming = true;
    lane.pending = -1;
    lane.sink.begin_sse().expect("commit the SSE header");
    assert!(!settle_sampled_prefill(
        &mut lane,
        true,
        true,
        "prefill128",
        false
    ));

    let mut serving = replay_serving(false, &[], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    assert!(
        first_error
            .as_ref()
            .is_some_and(|e| e.downcast_ref::<SamplingNoPublication>().is_some()),
        "the lane failure keeps its typed cause"
    );

    let reply = read_reply(client);
    assert!(
        reply.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream"),
        "{reply:?}"
    );
    assert_eq!(
        reply.matches("HTTP/1.1").count(),
        1,
        "a committed stream never gets a second status line: {reply:?}"
    );
    assert!(!reply.contains("[DONE]"), "a failure has no success tail");
    let (_, body) = reply.split_once("\r\n\r\n").expect("headers and body");
    let frame = body
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("a terminal error frame");
    let payload: serde_json::Value = serde_json::from_str(frame).expect("JSON error frame");
    assert_eq!(
        payload["error"]["code"], "sampling_no_publication",
        "{payload}"
    );
    let message = payload["error"]["message"]
        .as_str()
        .expect("an error message");
    assert!(
        message.contains("prefill launch prefill128 published no token"),
        "{message}"
    );
    assert!(message.contains("slot 0"), "{message}");
}

/// A non-streaming lane that has not sent a header is answered with the
/// typed `500 sampling_no_publication` instead of the generic internal
/// error.
#[test]
fn a_no_publication_prefill_before_headers_is_a_typed_500() {
    let (server, client) = pair();
    let mut lane = test_live(server);
    lane.streaming = false;
    lane.pending = -1;
    assert!(!settle_sampled_prefill(
        &mut lane,
        true,
        true,
        "prefill64",
        false
    ));
    let mut serving = replay_serving(false, &[], false);
    let mut first_error = None;
    assert!(
        serving.finish_lane(lane, &mut first_error).is_none(),
        "no pending world fact"
    );
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 500"), "{reply:?}");
    assert_eq!(
        json_body(&reply)["error"]["code"],
        "sampling_no_publication"
    );
}

/// The decode side of the settlement: a lane still holding `-1` when the
/// next step is chosen is split out before the vote. A grammar lane
/// completes with `stop`; a plain lane carries the typed failure; the
/// ordinary lane with a real token stays in the live set. The pre-fix
/// staging path fed the sentinel to `decode_batch` and aborted the world.
#[test]
fn unpublished_decode_lanes_are_settled_without_their_siblings() {
    let mut serving = replay_serving(false, &[], false);
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 4,
            dtype: "int32".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    let mut plain = test_live(pair().0);
    plain.slot = 1;
    plain.pending = -1;
    let mut grammar = grammar_prefill_lane();
    grammar.slot = 3;
    grammar.pending = -1;
    let mut ready = test_live(pair().0);
    ready.slot = 2;
    ready.pending = 7;
    let mut live = vec![plain, grammar, ready];

    let settled = serving.settle_unpublished_decode_lanes(&mut live);
    assert_eq!(live.len(), 1, "the published lane stays for the step");
    assert_eq!(live[0].slot, 2);
    assert_eq!(settled.len(), 2, "both unpublished lanes are settled");

    let plain = settled
        .iter()
        .find(|lane| lane.slot == 1)
        .expect("the plain lane");
    assert!(plain.done && !plain.stopped);
    let failure = plain
        .failure
        .as_ref()
        .expect("the plain lane has a typed failure");
    assert!(
        failure
            .to_string()
            .contains("decode step published no token"),
        "{failure:#}"
    );
    assert!(
        failure.downcast_ref::<SamplingNoPublication>().is_some(),
        "the decode failure is typed: {failure:#}"
    );

    let grammar = settled
        .iter()
        .find(|lane| lane.slot == 3)
        .expect("the grammar lane");
    assert!(grammar.done && grammar.stopped && grammar.failure.is_none());
    assert!(
        grammar.grammar.as_ref().is_some_and(|lane| lane.complete),
        "a grammar lane with no publication completes"
    );
}

/// The boot-1 abort: a typed `sampling_no_publication` terminal frame is
/// part of the SSE body the world front compares byte for byte across ranks.
/// Each rank mints its own lane id for the same streamed lane, so a message
/// that embeds that id makes a request-local failure disagree everywhere and
/// aborts the world. Every variant must render identically on two ranks and
/// pass the real comparator; the decode settlement used to name
/// `lane.chunk.id`.
#[test]
fn every_no_publication_variant_renders_the_same_frame_on_two_ranks() {
    let mut serving = replay_serving(false, &[], false);
    serving
        .plan_override
        .as_mut()
        .expect("replay plan")
        .buffers
        .push(ember_core::plan::BufferBinding {
            name: "request_pending_token".to_string(),
            capacity: 4,
            dtype: "int32".to_string(),
            shape: Vec::new(),
            device: None,
            offset: None,
            arena_selector: None,
        });
    // The same failed request on two ranks. `chunk.id` is the id each rank
    // minted for itself and is the only difference between the two lanes.
    let lane = |id: &str| {
        let mut lane = test_live(pair().0);
        lane.chunk.id = id.to_string();
        lane.slot = 4;
        lane.pending = -1;
        lane
    };
    let render = |failure: &anyhow::Error| {
        stream_failure_frame(WireProtocol::Chat, failure, false).expect("a typed terminal frame")
    };

    // DecodeStep: the real settlement seam.
    let mut decode = vec![lane("chatcmpl-ember-aaaa"), lane("chatcmpl-ember-bbbb")];
    let settled = serving.settle_unpublished_decode_lanes(&mut decode);
    assert_eq!(settled.len(), 2, "both lanes fail their own request");
    let decode0 = render(
        settled[0]
            .failure
            .as_ref()
            .expect("decode lane 0 has a typed failure"),
    );
    let decode1 = render(
        settled[1]
            .failure
            .as_ref()
            .expect("decode lane 1 has a typed failure"),
    );

    // PrefillLaunch: the real settlement seam. A plain lane returns `false`
    // (the bool is "the grammar completed") and carries the typed failure.
    let mut prefill0 = lane("chatcmpl-ember-aaaa");
    let mut prefill1 = lane("chatcmpl-ember-bbbb");
    settle_sampled_prefill(&mut prefill0, true, true, "prefill128", false);
    settle_sampled_prefill(&mut prefill1, true, true, "prefill128", false);
    let prefill0 = render(prefill0.failure.as_ref().expect("prefill failure"));
    let prefill1 = render(prefill1.failure.as_ref().expect("prefill failure"));

    // Ladder: the staging invariant has no lane identity to embed.
    let ladder0 = render(&anyhow::Error::new(SamplingNoPublication::ladder(4)));
    let ladder1 = render(&anyhow::Error::new(SamplingNoPublication::ladder(4)));

    for (stage, rank0, rank1) in [
        ("decode", decode0, decode1),
        ("prefill", prefill0, prefill1),
        ("ladder", ladder0, ladder1),
    ] {
        assert_eq!(
            rank0, rank1,
            "the {stage} frame must be identical on every rank"
        );
        assert!(
            crate::world_proxy::sse_responses_agree(rank0.as_bytes(), rank1.as_bytes()),
            "the real comparator must accept the {stage} frame: {rank0:?}"
        );
        assert!(
            !rank0.contains("-ember-"),
            "the {stage} frame carries no minted lane id: {rank0}"
        );
        assert!(
            rank0.contains("sampling_no_publication"),
            "the {stage} frame names the typed cause: {rank0}"
        );
    }
}

/// The prefill seam applied to a mixed batch: grammar completes, plain fails
/// by name, and only the ordinary sampled lane - here real token 0 - is left
/// for decode. No lane handed to the decode wave carries `-1`.
#[test]
fn a_mixed_batched_prefill_hands_only_published_tokens_to_decode() {
    let mut grammar = grammar_prefill_lane();
    grammar.pending = -1;
    let mut plain = test_live(pair().0);
    plain.pending = -1;
    let mut ordinary = test_live(pair().0);
    ordinary.pending = 0;
    let mut no_sentinel_page = test_live(pair().0);
    no_sentinel_page.pending = -1;

    assert!(settle_sampled_prefill(
        &mut grammar,
        true,
        true,
        "prefill64",
        false,
    ));
    assert!(!settle_sampled_prefill(
        &mut plain,
        true,
        true,
        "prefill64",
        false
    ));
    assert!(!settle_sampled_prefill(
        &mut ordinary,
        true,
        true,
        "prefill64",
        false,
    ));
    assert!(
        !settle_sampled_prefill(&mut no_sentinel_page, true, false, "prefill64", false),
        "without the page, -1 cannot mean no publication"
    );
    assert!(no_sentinel_page.failure.is_none() && !no_sentinel_page.done);

    assert!(grammar.done && grammar.stopped);
    assert!(plain.done && plain.failure.is_some());
    assert!(!ordinary.done && ordinary.failure.is_none());
    let decode: Vec<Live> = [grammar, plain, ordinary]
        .into_iter()
        .filter(|lane| !lane.done)
        .collect();
    assert_eq!(decode.len(), 1, "only the ordinary lane still has work");
    assert_eq!(decode[0].pending, 0, "ordinary token 0 is a publication");
    assert!(
        decode.iter().all(|lane| lane.pending >= 0),
        "no decode lane receives the no-publication sentinel"
    );
}

/// A client stop may not truncate a constrained answer: the response would
/// be invalid JSON with `finish_reason: stop`, indistinguishable from a
/// schema-complete answer. The combination is refused; a plain answer keeps
/// the client stop.
#[test]
fn a_client_stop_is_refused_only_for_constrained_answers() {
    let stop = vec!["}".to_string()];
    assert!(structured_stop_refusal(true, &stop).is_some());
    assert!(structured_stop_refusal(false, &stop).is_none());
    assert!(structured_stop_refusal(true, &[]).is_none());
    let reason = structured_stop_refusal(true, &stop).unwrap();
    assert!(reason.contains("schema-complete"), "{reason}");
}

/// A 68-byte PNG whose IHDR declares 1x100,000,000 pixels. The old path
/// allocated `output_buffer_size()` (400 MB) before reading the first row;
/// the decoded-buffer budget must refuse it from the header alone.
pub(crate) const PIXEL_BOMB_PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEF9eEACAYAAACMguXuAAAAC0lEQVR42mNgAAIAAAUAAen63NgAAAAASUVORK5CYII=";

/// A 65-byte PNG whose IHDR declares 1x33,554,433 RGBA pixels: 134,217,732
/// decoded bytes, inside the per-image 256 MiB budget. Two of them exceed
/// the per-request budget, which must refuse them from the headers alone.
pub(crate) const HALF_BUDGET_PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAECAAABCAYAAAAx4+wPAAAACElEQVR4nAMAAAAAAUgGidIAAAAASUVORK5CYII=";

/// Admission dimensions for a package that can stage images. `max_images`
/// zero is the package's "undeclared", not one image.
pub(crate) fn image_limits(max_images: u64) -> VisionLimits {
    VisionLimits {
        max_images,
        features_per_request: 4096,
        feature_slots: 1,
    }
}

#[test]
fn an_image_above_the_decoded_buffer_budget_is_refused_before_decoding() {
    use base64::Engine as _;
    let png = base64::engine::general_purpose::STANDARD
        .decode(PIXEL_BOMB_PNG)
        .expect("fixture base64");
    assert_eq!(png.len(), 68, "the bomb is tiny");
    let req = serde_json::json!({"images": [PIXEL_BOMB_PNG]});
    let err = request_images(&req, true, 4, false, "/v1/chat/completions")
        .expect_err("the header exceeds the decoded budget");
    let message = format!("{err:#}");
    assert!(
        message.contains("1x100000000")
            && message.contains("400000000")
            && message.contains("image limit"),
        "the refusal names the header and the byte budget: {message}"
    );
    assert_eq!(
        decoded_image_bytes(1, 100_000_000, png::ColorType::Rgba, png::BitDepth::Eight),
        Some(400_000_000),
        "the guard's arithmetic matches png's output_buffer_size for the bomb"
    );

    // A normal fixture still decodes at the same budget.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let req = serde_json::json!({"image_path": path});
    let images =
        request_images(&req, true, 4, false, "/v1/chat/completions").expect("a 64x64 fixture fits");
    assert_eq!(images.len(), 1);
    assert_eq!((images[0].0, images[0].1), (64, 64));
    assert_eq!(images[0].2.len(), 64 * 64 * 3);
}

/// `max_pixels` is the resize bound, not an input refusal: 5000x4000 is
/// 20,000,000 pixels, and its 80,000,000-byte RGBA buffer is inside the
/// 256 MiB decoded budget, so it still reaches `smart_resize` and is
/// downscaled rather than 400'd.
#[test]
fn a_twenty_megapixel_image_is_inside_the_budget_and_still_downscales() {
    let bytes = decoded_image_bytes(5000, 4000, png::ColorType::Rgba, png::BitDepth::Eight)
        .expect("a 20 MP header fits in u64");
    assert_eq!(bytes, 80_000_000);
    assert!(bytes <= MAX_DECODED_IMAGE_BYTES);
    let (w, h) = ember_core::vision::smart_resize(5000, 4000, 65_536, 16_777_216);
    assert_eq!((w, h), (4576, 3648), "the Qwen resize still runs");
    assert!(w as u64 * h as u64 <= 16_777_216);
}

/// An image larger than every declared vision bucket is refused by name,
/// not as if the package were text-only. The selector returns no graph for
/// it, and the refusal must say the image is past the largest bucket so the
/// operator knows the package and the image disagree on capacity.
#[test]
fn an_image_past_the_largest_bucket_is_refused_by_name() {
    use crate::contract_stage::{vision_capacity, vision_coverage, vision_graph};
    use ember_core::contract::{GraphContract, VisionCapacity};

    let graph = |name: &str| GraphContract {
        pending_token: None,
        name: name.to_string(),
        kind: 7, // VISION
        state_rows_per_request: 1,
        draft_cursor_lag: None,
        inputs: Vec::new(),
    };
    let pkg = crate::contract_stage::PackageContracts {
        path: std::path::PathBuf::from("/test/vision-package"),
        model: ember_core::ModelContract {
            version: 0,
            vocabulary: 32,
            vision: VisionCapacity {
                features_per_request: 1824,
                max_images: 4,
                patches_per_feature: 9,
                patch_capacities: vec![261, 1026, 4104],
                feature_slots: 4,
            },
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs: vec![graph("vision261"), graph("vision1026"), graph("vision4104")],
        },
        frontend: Default::default(),
        max_sequence_tokens: 4096,
        serving_page_tokens: 0,
        serving_concurrency: 0,
        serving_model_id: String::new(),
        serving_snapshots: 0,
        prefill_chunk_size: 0,
    };
    let image = vision_image(4489, 499);

    // 4104 is the largest declared bucket; 4105 is past every bucket.
    assert_eq!(vision_capacity(&pkg, 4104), Some(4104));
    assert_eq!(vision_graph(&pkg, 4104).as_deref(), Some("vision4104"));
    assert_eq!(vision_capacity(&pkg, 4105), None);
    assert_eq!(vision_graph(&pkg, 4105), None);
    assert_eq!(
        vision_coverage(&pkg, 4105, false),
        VisionCoverage::PastCapacity {
            largest: "vision4104".to_string(),
        }
    );

    let message = image_support_error(&[image], VisionLimits::of(&pkg), |patches| {
        vision_coverage(&pkg, patches, false)
    })
    .expect("an image past the largest bucket is refused");
    assert!(message.contains("4489 patches"), "{message}");
    assert!(message.contains("499 image token(s)"), "{message}");
    assert!(
        message.contains("largest vision bucket (vision4104)"),
        "{message}"
    );
    assert!(!message.contains("text-only"), "{message}");
}

/// Two images are a normal request: each publishes into the request's one
/// feature slot at its own offset. Only a package-declared dimension can
/// refuse them, and the message names that dimension.
#[test]
fn two_images_are_accepted_when_the_package_declares_room() {
    let limits = image_limits(4);
    let images = [vision_image(2304, 256), vision_image(2304, 256)];
    let message = image_support_error(&images, limits, |_| {
        VisionCoverage::Graph("vision4104".to_string())
    });
    assert_eq!(message, None, "two images fit the declared limits");

    let five = [
        vision_image(2304, 256),
        vision_image(2304, 256),
        vision_image(2304, 256),
        vision_image(2304, 256),
        vision_image(2304, 256),
    ];
    let message = image_support_error(&five, limits, |_| {
        VisionCoverage::Graph("vision4104".to_string())
    })
    .expect("five images exceed the declared image count");
    assert!(message.contains("maximum of 4"), "{message}");
    assert!(message.contains("5 images"), "{message}");

    // Feature rows are the second dimension: two images fit, but a package
    // whose window is smaller than their sum refuses the request.
    let message = image_support_error(
        &images,
        VisionLimits {
            features_per_request: 100,
            ..limits
        },
        |_| VisionCoverage::Graph("vision4104".to_string()),
    )
    .expect("the feature window is exceeded");
    assert!(message.contains("512 feature rows"), "{message}");
    assert!(message.contains("100-row"), "{message}");

    // The raw reader accepts the same two images and returns them in order.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let req = serde_json::json!({"images": [path, path]});
    let decoded = request_images(&req, true, 4, false, "/v1/chat/completions")
        .expect("two images fit the raw reader");
    assert_eq!(decoded.len(), 2);
}

/// A package's declared `max_images` is refused from the raw JSON, before
/// any entry is read or decoded; a multi-image request inside the limit
/// reaches the decoder. A non-contract server refuses any image before a
/// read, preserving its documented `contract_required` precedence.
#[test]
fn images_above_the_effective_maximum_are_refused_from_the_raw_json_before_decoding() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let five = serde_json::json!({"images": [path, path, path, path, path]});
    let err = request_images(&five, true, 4, false, "/v1/chat/completions")
        .expect_err("five images exceed four");
    let refusal = err
        .downcast_ref::<ImageCountRefusal>()
        .expect("the refusal is the typed 422");
    assert_eq!((refusal.count, refusal.max), (5, 4));
    assert_eq!(refusal.bound, CountBound::Package);
    assert!(refusal.message().contains("maximum of 4"));
    assert!(refusal.message().contains("5 images"));

    // Counted before any path is read: the missing first entry is not the
    // error, and the decoder never sees any entry.
    let dead = serde_json::json!({"images": ["/no/such/image.png", path, path, path, path]});
    let dead_err = request_images(&dead, true, 4, false, "/v1/chat/completions")
        .expect_err("five entries are still refused");
    assert!(dead_err.downcast_ref::<ImageCountRefusal>().is_some());

    // A non-contract server refuses any image before reading it, keeping
    // the documented `contract_required` precedence.
    let contract_err = request_images(&five, false, 4, false, "/v1/chat/completions")
        .expect_err("a non-contract server refuses the image list");
    assert!(contract_err
        .downcast_ref::<ContractRequiredRefusal>()
        .is_some());
    let one = serde_json::json!({"image_path": path});
    let contract_err = request_images(&one, false, 4, false, "/v1/chat/completions")
        .expect_err("a non-contract server refuses one image before reading");
    assert!(contract_err
        .downcast_ref::<ContractRequiredRefusal>()
        .is_some());

    // The typed refusal maps to the established 422 body and counts once.
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    reject_chat_input(&mut conn, &mut metrics, &err);
    assert_eq!(metrics.errors, 1);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "unsupported_image");
}

#[test]
fn a_package_without_vision_graphs_keeps_a_one_image_raw_bound() {
    assert_eq!(raw_image_limit(false, 0), 1, "text-only default");
    assert_eq!(raw_image_limit(false, 4), 1, "no graph can serve four");
    assert_eq!(
        raw_image_limit(true, 0),
        1,
        "vision package: a zero bound is rejected at boot and floored here"
    );
    assert_eq!(raw_image_limit(true, 4), 4, "vision package: declared cap");

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let two = serde_json::json!({"images": [path, path]});
    let err = request_images(
        &two,
        true,
        raw_image_limit(false, 0),
        false,
        "/v1/chat/completions",
    )
    .expect_err("a package without vision graphs reads one image at most");
    let refusal = err
        .downcast_ref::<ImageCountRefusal>()
        .expect("the refusal is the typed 422");
    assert_eq!((refusal.count, refusal.max), (2, 1));
    assert_eq!(refusal.bound, CountBound::Package);
    assert!(refusal.message().contains("per-request maximum of 1"));
}

/// A declared count wider than the seam's rail is still refused at the rail
/// from the raw JSON, before any entry is read; the rail itself is inclusive.
#[test]
fn a_declared_count_wider_than_the_server_rail_is_bounded_before_reading() {
    // Nonexistent paths prove nothing was read: a read attempt would fail
    // first, so only the counted JSON can produce this refusal.
    let dead = serde_json::json!({
        "images": vec!["/no/such/image.png"; MAX_REQUEST_IMAGES + 1]
    });
    let err = request_images(&dead, true, 64, false, "/v1/chat/completions")
        .expect_err("17 images exceed the rail even when the package declares 64");
    let refusal = err
        .downcast_ref::<ImageCountRefusal>()
        .expect("the refusal is the typed 422");
    assert_eq!(refusal.count, MAX_REQUEST_IMAGES + 1);
    assert_eq!(refusal.max, MAX_REQUEST_IMAGES as u64);
    assert_eq!(
        refusal.bound,
        CountBound::Rail,
        "the rail names itself, not the package's wider count"
    );
    assert!(refusal.message().contains("server's maximum"));

    // The rail is inclusive: exactly the rail is not a count refusal.
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let at_rail = serde_json::json!({"images": vec![path; MAX_REQUEST_IMAGES]});
    assert_eq!(
        request_images(&at_rail, true, 64, false, "/v1/chat/completions")
            .expect("the rail is inclusive")
            .len(),
        MAX_REQUEST_IMAGES
    );
}

/// The per-image budget does not multiply with the image count: two
/// headers that are each inside 256 MiB sum past the request budget and are
/// refused while reading headers, before either buffer is allocated.
#[test]
fn a_multi_image_request_above_the_decoded_budget_is_refused_from_headers() {
    let declared = decoded_image_bytes(1, 33_554_433, png::ColorType::Rgba, png::BitDepth::Eight)
        .expect("the header fits in u64");
    assert_eq!(declared, 134_217_732);
    assert!(
        declared <= MAX_DECODED_IMAGE_BYTES,
        "one image is inside the per-image budget"
    );

    let two = serde_json::json!({"images": [HALF_BUDGET_PNG, HALF_BUDGET_PNG]});
    let err = request_images(&two, true, 4, false, "/v1/chat/completions")
        .expect_err("two images exceed the per-request budget");
    let message = format!("{err:#}");
    assert!(message.contains("2 images"), "{message}");
    assert!(message.contains("268435464"), "{message}");
    assert!(message.contains("per-request image budget"), "{message}");

    // One such image is inside the request budget and reaches the decoder;
    // this fixture carries no pixel data, so the decode is what fails.
    let one = serde_json::json!({"images": [HALF_BUDGET_PNG]});
    let err = request_images(&one, true, 4, false, "/v1/chat/completions")
        .expect_err("the fixture has no pixel data");
    assert!(
        !format!("{err:#}").contains("budget"),
        "the header budget admitted one image"
    );
}

#[test]
fn the_early_contract_refusal_maps_to_422_contract_required() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let err: anyhow::Error = ContractRequiredRefusal.into();
    reject_chat_input(&mut conn, &mut metrics, &err);
    assert_eq!(metrics.errors, 1);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"));
    assert_eq!(json_body(&reply)["error"]["code"], "contract_required");
}

#[test]
fn image_paths_are_regular_files_within_the_read_cap() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures/api/quad64.png");
    let bytes = read_image_file(path).expect("the fixture is a regular file");
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

    let err = read_image_file_at_most(path, 4).expect_err("the fixture is over 4 bytes");
    assert!(
        format!("{err:#}").contains("above the 4-byte image limit"),
        "{err:#}"
    );

    #[cfg(target_os = "linux")]
    {
        let err = read_image_file("/dev/zero").expect_err("a character device is not an image");
        assert!(format!("{err:#}").contains("not a regular file"), "{err:#}");
    }
}

#[test]
fn one_to_three_images_are_admitted_within_declared_limits() {
    let limits = VisionLimits {
        max_images: 4,
        features_per_request: 4096,
        feature_slots: 1,
    };
    let second = vision_image(576, 144);
    let third = vision_image(900, 225);
    for images in [
        vec![vision_image(225, 56)],
        vec![vision_image(225, 56), second.clone()],
        vec![vision_image(225, 56), second, third],
    ] {
        assert_eq!(
            image_support_error(&images, limits, |_| VisionCoverage::Graph(
                "vision4096".to_string()
            )),
            None,
            "{} images fit the declared limits",
            images.len()
        );
    }

    // The count is a package-declared dimension, named in the refusal.
    let three = [
        vision_image(225, 56),
        vision_image(576, 144),
        vision_image(900, 225),
    ];
    let message = image_support_error(
        &three,
        VisionLimits {
            max_images: 2,
            ..limits
        },
        |_| VisionCoverage::Graph("vision4096".to_string()),
    )
    .expect("three images exceed a declared maximum of two");
    assert!(message.contains("3 images"), "{message}");
    assert!(message.contains("maximum of 2"), "{message}");

    // The feature window is the second dimension, and it applies to one
    // image too: a single 300-token image past a 200-row window is refused.
    let message = image_support_error(
        &[vision_image(576, 300)],
        VisionLimits {
            features_per_request: 200,
            ..limits
        },
        |_| VisionCoverage::Graph("vision512".to_string()),
    )
    .expect("one 300-token image exceeds a 200-row window");
    assert!(message.contains("300 feature rows"), "{message}");
    assert!(message.contains("200-row"), "{message}");

    // The feature window is the second dimension.
    let two = [vision_image(576, 300), vision_image(576, 300)];
    let message = image_support_error(
        &two,
        VisionLimits {
            features_per_request: 500,
            ..limits
        },
        |_| VisionCoverage::Graph("vision4096".to_string()),
    )
    .expect("two 300-token images exceed a 500-row window");
    assert!(message.contains("600 feature rows"), "{message}");
    assert!(message.contains("500-row"), "{message}");

    // The feature window must be declared for a multi-image request; a
    // package that omits it cannot prove the cumulative rows fit.
    let message = image_support_error(
        &[vision_image(225, 56), vision_image(225, 56)],
        VisionLimits {
            features_per_request: 0,
            ..limits
        },
        |_| VisionCoverage::Graph("vision256".to_string()),
    )
    .expect("two images need a declared feature window");
    assert!(
        message.contains("no per-request image feature window"),
        "{message}"
    );
    assert_eq!(
        image_support_error(
            &[vision_image(225, 56)],
            VisionLimits {
                features_per_request: 0,
                ..limits
            },
            |_| VisionCoverage::Graph("vision256".to_string())
        ),
        None,
        "a single image keeps the legacy path when the window is undeclared"
    );

    // The boundary is inclusive: exactly the declared window fits, one more
    // row refuses.
    let exact = [vision_image(256, 300), vision_image(256, 300)];
    assert_eq!(
        image_support_error(
            &exact,
            VisionLimits {
                features_per_request: 600,
                ..limits
            },
            |_| VisionCoverage::Graph("vision512".to_string())
        ),
        None
    );
    let over = [vision_image(256, 300), vision_image(256, 301)];
    let message = image_support_error(
        &over,
        VisionLimits {
            features_per_request: 600,
            ..limits
        },
        |_| VisionCoverage::Graph("vision512".to_string()),
    )
    .expect("601 rows exceed a 600-row window");
    assert!(message.contains("601 feature rows"), "{message}");

    // A package that declares no count means no count limit.
    assert_eq!(
        image_support_error(
            &[
                vision_image(225, 56),
                vision_image(225, 56),
                vision_image(225, 56)
            ],
            VisionLimits {
                max_images: 0,
                ..limits
            },
            |_| VisionCoverage::Graph("vision256".to_string())
        ),
        None,
        "max_images 0 is the package's 'undeclared', not one image"
    );

    // A package that declares no slot can still serve the legacy single
    // image, but a multi-image request has no proven place to put the rows.
    assert_eq!(
        image_support_error(
            &[vision_image(225, 56)],
            VisionLimits {
                feature_slots: 0,
                ..limits
            },
            |_| VisionCoverage::Graph("vision256".to_string())
        ),
        None
    );
    let message = image_support_error(
        &[vision_image(225, 56), vision_image(225, 56)],
        VisionLimits {
            feature_slots: 0,
            ..limits
        },
        |_| VisionCoverage::Graph("vision256".to_string()),
    )
    .expect("two images need a declared feature slot");
    assert!(message.contains("no vision feature slot"), "{message}");

    // A missing graph is still the first refusal.
    let message = image_support_error(&[vision_image(225, 56)], limits, |_patches| {
        VisionCoverage::Absent
    })
    .expect("a text-only package has no vision graph");
    assert!(message.contains("no vision graph"), "{message}");
}

#[test]
fn a_non_contract_server_rejects_images() {
    let (mut conn, client) = pair();
    let mut metrics = Metrics::default();
    let images = [vision_image(256, 64)];

    assert!(reject_images_without_contract(
        &mut conn,
        &mut metrics,
        false,
        &images
    ));
    assert_eq!(metrics.errors, 1);
    drop(conn);
    let reply = read_reply(client);
    assert!(status_line(&reply).starts_with("HTTP/1.1 422"));
    let body = json_body(&reply);
    assert_eq!(body["error"]["code"], "contract_required");

    // A contract server passes this seam; the package lookup decides next.
    let (mut conn, _client) = pair();
    assert!(!reject_images_without_contract(
        &mut conn,
        &mut metrics,
        true,
        &images
    ));
    assert!(!reject_images_without_contract(
        &mut conn,
        &mut metrics,
        false,
        &[]
    ));
    assert_eq!(metrics.errors, 1);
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

    record_answer(&mut metrics, 3, 2, 1, 1);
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
    record_answer(&mut metrics, 1, 1, 0, usize::from(!images.is_empty()));
    assert_eq!(metrics.requests, 1);
    assert_eq!(
        metrics.image_requests, 1,
        "two images in one request still mean one image request"
    );

    let no_images: [ember_core::VisionInputs; 0] = [];
    record_answer(&mut metrics, 1, 1, 0, usize::from(!no_images.is_empty()));
    assert_eq!(metrics.requests, 2);
    assert_eq!(
        metrics.image_requests, 1,
        "a text request adds no image count"
    );
}

#[test]
fn an_inline_tower_invalidates_only_the_queued_text_prefix_hits_it_overwrites() {
    let miss = crate::contract_stage::Resume {
        prefix_len: 0,
        prefix_slot: 0,
        snapshot_slot: 7,
        generation: 11,
        page_base: 0,
    };
    let hit = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 4,
        snapshot_slot: 8,
        generation: 12,
        page_base: 240,
    };
    let disjoint = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 5,
        snapshot_slot: 9,
        generation: 13,
        page_base: 320,
    };
    let mut resumes = [hit, miss, disjoint];
    let mut calls = 0;
    let mut released = Vec::new();
    // Only the lane whose source the tower window overwrote is repaired.
    let failed = clear_resume_hits_after_tower(&mut resumes, &[true, true, false], |stale| {
        calls += 1;
        released.push(stale.prefix_slot);
        Some(crate::contract_stage::Resume {
            prefix_len: 0,
            prefix_slot: 0,
            snapshot_slot: 40 + calls,
            generation: 20 + calls,
            page_base: 0,
        })
    });
    assert!(failed.is_empty());
    assert_eq!(calls, 1, "only the overwritten hit is reallocated");
    assert_eq!(released, [4], "the stale source lease is released");
    assert_eq!(resumes[0].prefix_len, 0);
    assert_eq!(
        resumes[0].page_base, 0,
        "a tower hit no longer owns its pages"
    );
    assert_eq!(resumes[0].snapshot_slot, 41);
    assert_eq!(resumes[1].snapshot_slot, miss.snapshot_slot);
    assert_eq!(resumes[1].generation, miss.generation);
    assert_eq!(
        (resumes[2].prefix_len, resumes[2].prefix_slot),
        (disjoint.prefix_len, disjoint.prefix_slot),
        "a hit whose stored bytes and state the tower window never touched keeps its resume"
    );
    assert_eq!(resumes[2].snapshot_slot, disjoint.snapshot_slot);
}

/// First half: a paged boot must not run the
/// static-slice base-0 tower test over a composed id list. The entry holds
/// ids 0..2 through its own lease, the hit's suffix ids are leased by the
/// lane, and the tower's own lease is disjoint, so no lane is stale. The
/// same fixture is repaired on a static-slice boot, which is why the gate
/// has to be the allocator, not the page ids.
#[test]
fn a_pooled_tower_never_repairs_a_hit_against_a_composed_page_list() {
    let mut entry = cached(&[1u32; 32], 9, 0, 4);
    entry.pages = vec![0, 1];
    entry.stored_pages = 2;
    let entries = std::collections::VecDeque::from([entry]);

    let (hit_conn, _hit_client) = pair();
    let mut hit = test_live(hit_conn);
    hit.resume = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 9,
        snapshot_slot: 8,
        generation: 2,
        page_base: 0,
    };
    hit.pages = vec![0, 1, 4, 5];
    let (miss_conn, _miss_client) = pair();
    let mut miss = test_live(miss_conn);
    miss.pages = vec![6, 7];
    let lanes = [hit, miss];

    assert_eq!(
        tower_repair_plan(false, &entries, &lanes, 2),
        vec![(0, 9)],
        "the legacy base-0 hull test sees the stored ids and repairs the hit"
    );
    assert!(
        tower_repair_plan(true, &entries, &lanes, 2).is_empty(),
        "a pooled tower's lease cannot overlap an entry's or a hit's suffix"
    );
}

#[test]
fn a_tower_hit_without_a_free_row_is_refused() {
    let hit = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 4,
        snapshot_slot: 8,
        generation: 12,
        page_base: 240,
    };
    let mut resumes = [hit];
    let failed = clear_resume_hits_after_tower(&mut resumes, &[true], |_| None);
    assert_eq!(failed, [0], "an unallocatable replacement names its lane");
    assert_eq!(
        resumes[0].prefix_len, hit.prefix_len,
        "a failed reset keeps the hit visible to the caller's refusal path"
    );
    assert_eq!(resumes[0].prefix_slot, hit.prefix_slot);
    assert_eq!(resumes[0].snapshot_slot, hit.snapshot_slot);
}

#[test]
fn audio_bypasses_the_template_only_through_chat_messages() {
    assert!(audio_requires_template_chat(
        true,
        true,
        "/v1/chat/completions"
    ));
    assert!(audio_requires_template_chat(true, false, "/v1/completions"));
    assert!(!audio_requires_template_chat(
        true,
        false,
        "/v1/chat/completions"
    ));
    assert!(!audio_requires_template_chat(
        false,
        true,
        "/v1/completions"
    ));
}

#[test]
fn images_bypass_the_template_only_through_chat_messages() {
    assert!(images_require_template_chat(
        true,
        true,
        "/v1/chat/completions"
    ));
    assert!(images_require_template_chat(true, false, "/v1/completions"));
    assert!(!images_require_template_chat(
        true,
        false,
        "/v1/chat/completions"
    ));
    assert!(!images_require_template_chat(
        false,
        true,
        "/v1/completions"
    ));
}

#[test]
fn images_on_raw_routes_are_refused_before_any_read() {
    // Both raw routes are refused by `request_images` itself, before it
    // opens a path or decodes base64. The missing path proves the refusal
    // wins over the read error, and the loop drives the production seam
    // `chat_input` calls rather than hand-writing a refusal string.
    let missing = "/no/such/image.png";
    for (req, has_raw_ids, path) in [
        (
            serde_json::json!({"image": missing}),
            false,
            "/v1/completions",
        ),
        (
            serde_json::json!({"image": missing, "prompt": [1, 2, 3]}),
            true,
            "/v1/chat/completions",
        ),
    ] {
        let err = request_images(&req, true, 4, has_raw_ids, path)
            .expect_err("an image on a raw route is refused");
        assert!(
            err.downcast_ref::<ImageRouteRefusal>().is_some(),
            "the typed route refusal precedes the read: {err:#}"
        );
        let (mut conn, client) = pair();
        let mut metrics = Metrics::default();
        reject_chat_input(&mut conn, &mut metrics, &err);
        drop(conn);
        let reply = read_reply(client);
        assert!(status_line(&reply).starts_with("HTTP/1.1 400"), "{reply}");
        let body = json_body(&reply);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["code"], "invalid_request");
        assert_eq!(
            body["error"]["message"], IMAGE_ROUTE_REQUIRED_MESSAGE,
            "the documented sentence survives safe_request_message"
        );
        assert_eq!(metrics.errors, 1, "the refusal is counted once");
    }
}

#[test]
fn media_pages_invalidate_only_the_entries_they_overwrite() {
    assert_eq!(cache_ownership(false, false), CacheOwnership::TextPrefix);
    assert_eq!(cache_ownership(true, false), CacheOwnership::MediaPages);
    assert_eq!(cache_ownership(false, true), CacheOwnership::MediaPages);
    assert_eq!(cache_ownership(true, true), CacheOwnership::MediaPages);
    let mut entries = std::collections::VecDeque::from([
        cached(&[1, 2, 3], 4, 0, 1),
        cached(&[4, 5, 6], 5, 240, 1),
    ]);
    assert_eq!(
        invalidate_prefix_cache_for_media(&mut entries, 0, 2).unwrap(),
        1,
        "only the entry whose stored page 0 is overwritten is invalidated"
    );
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].page_base, 240,
        "an entry outside the media window survives"
    );

    // A pinned entry is a live restore source: the media request must be
    // refused rather than write the pages under the reader.
    let mut pinned = std::collections::VecDeque::from([CachedPrefix {
        in_use: true,
        ..cached(&[4, 5, 6], 9, 0, 1)
    }]);
    assert!(invalidate_prefix_cache_for_media(&mut pinned, 0, 2).is_err());
    assert_eq!(pinned.len(), 1, "the pinned entry survives the refusal");
    assert!(pinned[0].in_use);
}

/// One already-read row as `handle_batch` hands it to the wave helpers.
pub(crate) fn wave_row(method: &str, path: &str) -> WaveRow {
    (
        pair().0.stream,
        method.to_string(),
        path.to_string(),
        Vec::new(),
        String::new(),
    )
}

/// The initial-wave route/drain seam `handle_batch` uses (helper-level, not an
/// end-to-end server test): a media POST behind an admitted lane is parked, a GET
/// is not, and the parked row runs only after the lane's release unpins its source
/// entry, so its page-0 cache drop succeeds.
#[test]
fn deferred_wave_holds_a_media_post_until_its_lane_releases_the_prefix_pin() {
    let mut lane = test_live(pair().0);
    lane.resume = crate::contract_stage::Resume {
        prefix_len: 32,
        prefix_slot: 4,
        snapshot_slot: 6,
        generation: 3,
        page_base: 64,
    };
    let lives = [lane];
    let mut entries = std::collections::VecDeque::from([CachedPrefix {
        in_use: true,
        ..cached(&[7, 8], 4, 64, 1)
    }]);
    let mut reserved = std::collections::BTreeSet::from([6i64]);
    let mut wave = DeferredWave::default();
    let mut answered: Vec<String> = Vec::new();

    assert!(
        wave.route(&lives, wave_row("POST", "/v1/responses"))
            .is_none(),
        "a media POST behind an admitted lane must be parked"
    );
    assert_eq!(wave.rows.len(), 1);
    assert!(answered.is_empty(), "parking answers nothing yet");

    let empty_wave_post = wave.route(&[], wave_row("POST", "/v1/responses"));
    assert!(
        empty_wave_post.is_some(),
        "a POST with no admitted lane still answers inline"
    );
    let inline_get = wave
        .route(&lives, wave_row("GET", "/v1/models"))
        .expect("a read-only GET claims no pages and answers inline");
    answered.push(inline_get.1);
    assert_eq!(answered, ["GET"]);
    assert_eq!(
        wave.rows.len(),
        1,
        "the GET is not parked and the media POST still is"
    );

    assert!(
        invalidate_prefix_cache_for_media(&mut entries, 64, 2).is_err(),
        "the lane's admission pin still refuses the media drop"
    );

    release_lease_pairs(&lane_leases(&lives), &mut entries, &mut reserved);
    let error = wave.drain(|(_, method, _, _, _)| {
        assert_eq!(
            invalidate_prefix_cache_for_media(&mut entries, 64, 2)
                .expect("the parked media row ran while its lane still pinned the prefix"),
            1,
            "the released source is the one page range the media write overwrites"
        );
        answered.push(method);
        Ok(())
    });
    assert!(error.is_none(), "every row drained without an error");
    assert_eq!(answered, ["GET", "POST"]);
    assert!(wave.rows.is_empty());
    assert!(
        entries.is_empty(),
        "the drained media row invalidated the one entry it overwrote"
    );
    assert!(
        reserved.is_empty(),
        "the lane release dropped its snapshot reservation"
    );
}

/// A mixed initial wave runs its text rows as lanes and parks the POSTs
/// behind them; parked rows drain in arrival order. "Batchable" is the
/// admitted-lane count, not the path: with no lane admitted a POST answers
/// inline, behind a lane it is deferred until that lane releases its pin.
#[test]
fn a_mixed_wave_defers_media_rows_in_arrival_order_and_runs_text_rows_batchable() {
    // The chat row is the admitted text lane; the media row behind it cannot
    // rewrite page 0 while the lane reads its pinned prefix.
    let lives = [test_live(pair().0)];
    let mut wave = DeferredWave::default();
    assert!(
        wave.route(&lives, wave_row("POST", "/v1/responses"))
            .is_none(),
        "a media POST behind an admitted text lane is parked"
    );
    assert!(
        wave.route(&lives, wave_row("POST", "/v1/chat/completions"))
            .is_none(),
        "a later POST cannot join the running wave either"
    );
    assert_eq!(wave.rows.len(), 2);
    let inline = wave
        .route(&[], wave_row("POST", "/v1/chat/completions"))
        .expect("with no admitted lane a text POST is batchable and answers inline");
    assert_eq!(inline.2, "/v1/chat/completions");

    let mut order = Vec::new();
    let error = wave.drain(|(_, _, path, _, _)| {
        order.push(path);
        Ok(())
    });
    assert!(error.is_none());
    assert_eq!(
        order,
        ["/v1/responses", "/v1/chat/completions"],
        "parked rows drain oldest first"
    );
}

/// A failure is reported once, but it never skips the rows behind it: the
/// abort path's `take` and `run_deferred`'s drain both rely on that.
#[test]
fn deferred_wave_reports_the_first_failure_and_runs_later_rows() {
    let mut wave = DeferredWave::default();
    wave.push(wave_row("POST", "/v1/responses?first"));
    wave.push(wave_row("POST", "/v1/responses?second"));
    let mut ran: Vec<String> = Vec::new();
    let error = wave
        .drain(|(_, method, path, _, _)| {
            ran.push(format!("{method} {path}"));
            if path.ends_with("first") {
                Err(anyhow::anyhow!("first row failed"))
            } else {
                Ok(())
            }
        })
        .expect("the first row's failure is returned");
    assert_eq!(error.to_string(), "first row failed");
    assert_eq!(
        ran,
        ["POST /v1/responses?first", "POST /v1/responses?second"],
        "the failed row does not skip the one behind it"
    );
    assert!(wave.rows.is_empty());
}

#[test]
fn audio_placeholder_lands_in_its_own_user_message() {
    let req = serde_json::json!({
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": [
                {"type": "text", "text": "second"},
                {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
            ]}
        ]
    });
    let messages = request_messages_with_audio(&req, "fallback", Some(2), false).expect("messages");
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].content, "first");
    assert_eq!(
        messages[2].content,
        format!("second{}", ember_core::chat::AUDIO_PLACEHOLDER)
    );

    let audio_only = serde_json::json!({
        "messages": [{"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
        ]}]
    });
    let messages =
        request_messages_with_audio(&audio_only, "fallback", Some(0), false).expect("messages");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].content, ember_core::chat::AUDIO_PLACEHOLDER);
}

pub(crate) fn audio_capacity(samples: u64) -> ember_core::AudioCapacity {
    let padded = samples.div_ceil(128) * 128;
    let frames = (padded + 160 - 321) / 160 + 1;
    ember_core::AudioCapacity {
        version: 1,
        feature_slots: 1,
        soft_tokens_per_request: 750,
        mel_frames_per_request: frames,
        mel_bins: 128,
        samples_per_request: samples,
        sample_rate: 16_000,
        soft_token_buckets: vec![64, 128, 256, 512, 750],
        audio_token: 258_881,
        boa_token: 256_000,
        eoa_token: 258_883,
    }
}

pub(crate) fn audio_wav(samples: usize, rate: u32, channels: u16) -> Vec<u8> {
    audio_wav_pcm(&vec![0i16; samples], rate, channels)
}

pub(crate) fn audio_wav_pcm(pcm: &[i16], rate: u32, channels: u16) -> Vec<u8> {
    let data_len = (pcm.len() * 2) as u32;
    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    out.extend_from_slice(&(channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in pcm {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// A voiced 220 Hz tone under a syllable envelope: sustained AC energy,
/// the property the no-speech gate must not mistake for silence.
pub(crate) fn audible_pcm(samples: usize) -> Vec<i16> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let envelope = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * 3.0 * t).cos();
            (8_000.0 * envelope * (2.0 * std::f32::consts::PI * 220.0 * t).sin()) as i16
        })
        .collect()
}

pub(crate) fn audio_part(wav: &[u8], format: &str) -> serde_json::Value {
    use base64::Engine as _;
    serde_json::json!({
        "type": "input_audio",
        "input_audio": {
            "data": base64::engine::general_purpose::STANDARD.encode(wav),
            "format": format
        }
    })
}

pub(crate) fn audio_request(parts: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({
        "messages": [{"role": "user", "content": parts}]
    })
}

#[test]
fn audio_uploads_are_strictly_gated() {
    let cap = audio_capacity(1_600);
    let wav = audio_wav_pcm(&audible_pcm(1_600), 16_000, 1);
    let good = audio_request(vec![audio_part(&wav, "wav")]);
    assert_eq!(
        request_audio(&good, Some(&cap))
            .unwrap()
            .unwrap()
            .inputs
            .num_tokens,
        3
    );
    assert!(request_audio(&good, None)
        .unwrap_err()
        .to_string()
        .contains("no audio surface"));
    let mut data_url = good.clone();
    let raw = data_url["messages"][0]["content"][0]["input_audio"]["data"]
        .as_str()
        .unwrap();
    data_url["messages"][0]["content"][0]["input_audio"]["data"] =
        serde_json::json!(format!("data:audio/wav;base64,{raw}"));
    assert!(
        request_audio(&data_url, Some(&cap)).unwrap().is_some(),
        "data URL"
    );

    assert!(
        request_audio(&audio_request(vec![audio_part(&wav, "mp3")]), Some(&cap)).is_err(),
        "format"
    );
    let mut bad = good.clone();
    bad["messages"][0]["content"][0]["input_audio"]["data"] = serde_json::json!("!!!not base64!!!");
    assert!(
        request_audio(&bad, Some(&cap))
            .unwrap_err()
            .to_string()
            .contains("base64"),
        "base64"
    );
    assert!(
        request_audio(
            &audio_request(vec![audio_part(&wav, "wav"), audio_part(&wav, "wav")]),
            Some(&cap)
        )
        .is_err(),
        "segment count"
    );
    assert!(
        request_audio(
            &audio_request(vec![audio_part(&audio_wav(17_601, 16_000, 1), "wav")]),
            Some(&cap)
        )
        .is_err(),
        "over cap"
    );
    assert!(
        request_audio(
            &audio_request(vec![audio_part(&audio_wav(1_600, 8_000, 1), "wav")]),
            Some(&cap)
        )
        .is_err(),
        "unsupported rate"
    );
    let mut unknown = cap.clone();
    unknown.version = 2;
    assert!(request_audio(&good, Some(&unknown)).is_err(), "version");
    assert!(
        request_audio(
            &serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
            Some(&cap)
        )
        .unwrap()
        .is_none(),
        "text is unchanged"
    );
    assert!(
        request_audio(
            &serde_json::json!({"audio": "not-a-content-part", "messages": []}),
            Some(&cap)
        )
        .is_err(),
        "top-level shape cannot be silently treated as text"
    );
    assert!(
        request_audio(
            &audio_request(vec![serde_json::json!({
                "type": "audio",
                "audio": "x"
            })]),
            Some(&cap)
        )
        .is_err(),
        "unsupported content type"
    );
    assert!(
        request_audio(
            &serde_json::json!({
                "messages": [{"role": "assistant", "content": [audio_part(&wav, "wav")]}]
            }),
            Some(&cap)
        )
        .is_err(),
        "assistant audio"
    );
    let mut extra = audio_part(&wav, "wav");
    extra["foo"] = serde_json::json!(1);
    assert!(
        request_audio(&audio_request(vec![extra]), Some(&cap)).is_err(),
        "unknown part field"
    );
    // The audio front end no longer owns the combination decision: a mixed
    // request parses its one audio segment, and `modality::admit_request`
    // decides whether both surfaces exist. The mixed admission itself is
    // pinned by `modality::tests`.
    let mixed = audio_request(vec![
        audio_part(&wav, "wav"),
        serde_json::json!({"type": "image_url", "image_url": {"url": "x"}}),
    ]);
    assert!(
        request_audio(&mixed, Some(&cap)).unwrap().is_some(),
        "one audio segment in a mixed request still stages"
    );
    assert!(
        crate::modality::admit_request(&mixed, true, true).is_ok(),
        "both surfaces admit the mixed request"
    );
}
