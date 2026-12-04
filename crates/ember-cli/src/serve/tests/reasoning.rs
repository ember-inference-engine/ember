use super::*;
use serde_json::json;

/// The frozen checkpoint tokenizer: `</think>` is added token 128822,
/// `special = false`, exactly as the fleet package carries it.
fn checkpoint_tokenizer() -> ember_core::Tokenizer {
    let bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/deepseek/recipe/tokenizer.json.zst"
    ))
    .expect("the frozen recipe tokenizer");
    let json = zstd::stream::decode_all(&bytes[..]).expect("decompress the recipe tokenizer");
    ember_core::Tokenizer::from_json(&json).expect("parse the recipe tokenizer")
}

fn tool_body(names: &[String]) -> serde_json::Value {
    let tools: Vec<serde_json::Value> = names
        .iter()
        .map(|name| {
            json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": "declared test tool",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}}
                    }
                }
            })
        })
        .collect();
    json!({
        "messages": [{"role": "user", "content": "run it"}],
        "tools": tools,
        "tool_choice": "auto",
        "thinking": {"type": "enabled"},
        "max_tokens": 512
    })
}

/// A close inside a closed fence and a close in backticks are citations; a
/// close in plain prose is not (the documented limit of a text-only rule).
#[test]
fn the_serving_split_rejects_cited_closes_but_not_prose() {
    let tokenizer = checkpoint_tokenizer();
    for (text, want_reasoning, want_answer) in [
        (
            "thought `</think>` cited, then the real close</think>answer",
            Some("thought `</think>` cited, then the real close"),
            "answer",
        ),
        (
            "example:\n```\n</think>\n```\nreal</think>answer",
            Some("example:\n```\n</think>\n```\nreal"),
            "answer",
        ),
        (
            "prose says </think> here, then the real close</think>answer",
            Some("prose says"),
            " here, then the real close</think>answer",
        ),
    ] {
        let ids = tokenizer.encode(text).expect("encodes");
        let (reasoning, answer) = split_answer(&tokenizer, &ids).expect("split");
        assert_eq!(answer, want_answer, "{text:?}");
        assert_eq!(reasoning.as_deref(), want_reasoning, "{text:?}");
    }
}

/// Concatenate the tool-call deltas of one SSE run by index.
fn streamed_calls(frames: &[serde_json::Value]) -> Vec<(String, String)> {
    let mut calls: Vec<(String, String)> = Vec::new();
    for frame in frames {
        for call in frame["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let index = call["index"].as_u64().unwrap_or(0) as usize;
            if calls.len() <= index {
                calls.resize(index + 1, (String::new(), String::new()));
            }
            if let Some(name) = call["function"]["name"].as_str() {
                calls[index].0.push_str(name);
            }
            if let Some(arguments) = call["function"]["arguments"].as_str() {
                calls[index].1.push_str(arguments);
            }
        }
    }
    calls
}

/// Buffered calls as `(name, arguments)`.
fn buffered_calls(body: &serde_json::Value) -> Vec<(String, String)> {
    body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|call| {
            (
                call["function"]["name"].as_str().unwrap_or("").to_owned(),
                call["function"]["arguments"]
                    .as_str()
                    .unwrap_or("")
                    .to_owned(),
            )
        })
        .collect()
}

/// A literal `</think>` inside a native call argument is argument text, not a
/// reasoning boundary. The buffered reply and the SSE lane must carry the same
/// bytes: the old projection moved `parse_from` past the close after the
/// parser had already consumed the argument prefix, and the stream published
/// `ab` for `a</think>b`.
#[test]
fn a_close_inside_one_call_argument_stays_in_the_argument() {
    let raw = "<｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"declared_1\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">a</think>b</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let tokenizer = checkpoint_tokenizer();
    let tokens = tokenizer.encode(raw).expect("the call encodes");
    let mut serving = replay_dsv41_serving(&tokens, true);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.render.enable_thinking = Some(true);
    let names = vec!["declared_1".to_owned()];
    let (buffered, _, finish, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", tool_body(&names));
    assert_eq!(finish.as_deref(), Some("tool_calls"), "{buffered}");
    let calls = buffered_calls(&buffered);
    assert_eq!(calls.len(), 1, "{buffered}");
    assert_eq!(calls[0].1, "{\"query\": \"a</think>b\"}", "{buffered}");
    assert_eq!(streamed_calls(&frames), calls, "{frames:?}");
}

/// The same close in the first of two calls: the later opener is not a reason
/// to split inside the first argument, so both calls survive on both lanes.
#[test]
fn a_close_inside_the_first_of_two_call_arguments_keeps_both_calls() {
    let raw = "<｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"declared_1\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">a</think>b</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        <｜DSML｜ invoke name=\"declared_2\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">c</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let tokenizer = checkpoint_tokenizer();
    let tokens = tokenizer.encode(raw).expect("the calls encode");
    let mut serving = replay_dsv41_serving(&tokens, true);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.render.enable_thinking = Some(true);
    let names = vec!["declared_1".to_owned(), "declared_2".to_owned()];
    let (buffered, _, finish, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", tool_body(&names));
    assert_eq!(finish.as_deref(), Some("tool_calls"), "{buffered}");
    let calls = buffered_calls(&buffered);
    assert_eq!(calls.len(), 2, "{buffered}");
    assert_eq!(calls[0].1, "{\"query\": \"a</think>b\"}", "{buffered}");
    assert_eq!(calls[1].1, "{\"query\": \"c\"}", "{buffered}");
    assert_eq!(streamed_calls(&frames), calls, "{frames:?}");
}

/// A frame opener written inside the call's argument value is text in that
/// value, not a later call: the close before it is still argument text, so one
/// call keeps the whole argument on both lanes.
#[test]
fn a_nested_frame_opener_inside_a_call_argument_is_argument_text() {
    let raw = "<｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"declared_1\">\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">a</think><｜DSML｜ calls> b</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let tokenizer = checkpoint_tokenizer();
    let tokens = tokenizer.encode(raw).expect("the call encodes");
    let mut serving = replay_dsv41_serving(&tokens, true);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.render.enable_thinking = Some(true);
    let names = vec!["declared_1".to_owned()];
    let (buffered, _, finish, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", tool_body(&names));
    assert_eq!(finish.as_deref(), Some("tool_calls"), "{buffered}");
    let calls = buffered_calls(&buffered);
    assert_eq!(calls.len(), 1, "{buffered}");
    assert_eq!(
        calls[0].1, "{\"query\": \"a</think><｜DSML｜ calls> b\"}",
        "{buffered}"
    );
    assert_eq!(streamed_calls(&frames), calls, "{frames:?}");
}

/// A real close whose answer prose names a value-close marker is still the
/// reasoning boundary: no argument is open at the close, so the call after the
/// prose is a call.
#[test]
fn prose_naming_a_value_close_after_the_real_close_still_splits() {
    let raw = "<think>The format:\n\
        <｜DSML｜ calls>\n\
        </think>\n\
        The parameter tag closes with </｜DSML｜ parameter> then:\n\
        <｜DSML｜ calls><｜DSML｜ invoke name=\"declared_1\">\
        <｜DSML｜ parameter name=\"query\" string=\"true\">c</｜DSML｜ parameter>\
        </｜DSML｜ invoke></｜DSML｜ calls>";
    let tokenizer = checkpoint_tokenizer();
    let tokens = tokenizer.encode(raw).expect("the turn encodes");
    let mut serving = replay_dsv41_serving(&tokens, true);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.render.enable_thinking = Some(true);
    let names = vec!["declared_1".to_owned()];
    let (buffered, _, finish, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", tool_body(&names));
    assert_eq!(finish.as_deref(), Some("tool_calls"), "{buffered}");
    let calls = buffered_calls(&buffered);
    assert_eq!(calls.len(), 1, "{buffered}");
    assert_eq!(calls[0].1, "{\"query\": \"c\"}", "{buffered}");
    assert_eq!(streamed_calls(&frames), calls, "{frames:?}");
}

/// An unclosed example parameter tag in reasoning is not an open argument: the
/// outer frame never opened an invoke, so the grammar parses the parameter as
/// text and the real close still splits. The call after it is a call.
#[test]
fn an_unclosed_example_parameter_tag_does_not_contain_the_close() {
    let raw = "<think>The format:\n\
        <｜DSML｜ calls>\n\
        <｜DSML｜ parameter name=\"query\" string=\"true\">x</think>\n\
        <｜DSML｜ calls><｜DSML｜ invoke name=\"declared_1\">\
        <｜DSML｜ parameter name=\"query\" string=\"true\">c</｜DSML｜ parameter>\
        </｜DSML｜ invoke></｜DSML｜ calls>";
    let tokenizer = checkpoint_tokenizer();
    let tokens = tokenizer.encode(raw).expect("the turn encodes");
    let mut serving = replay_dsv41_serving(&tokens, true);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.render.enable_thinking = Some(true);
    let names = vec!["declared_1".to_owned()];
    let (buffered, _, finish, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", tool_body(&names));
    assert_eq!(finish.as_deref(), Some("tool_calls"), "{buffered}");
    let calls = buffered_calls(&buffered);
    assert_eq!(calls.len(), 1, "{buffered}");
    assert_eq!(calls[0].1, "{\"query\": \"c\"}", "{buffered}");
    assert_eq!(streamed_calls(&frames), calls, "{frames:?}");
}

/// The replay helper and the serving split call the same function, so the two
/// projections cannot disagree again: the answer the buffered split publishes
/// is exactly the text after the replay's close.
#[test]
fn the_replay_projection_is_the_serving_presplit() {
    let tokenizer = checkpoint_tokenizer();
    for text in [
        "reasoning `</think>` citation</think><｜DSML｜ calls>",
        "reasoning\n```\n</think>\n```\n</think><｜DSML｜ calls>",
        "plain</think>answer",
    ] {
        let ids = tokenizer.encode(text).expect("encodes");
        let (_, answer) = split_answer(&tokenizer, &ids).expect("split");
        let close = ember_core::reasoning::reasoning_close(text).expect("a close");
        let replay = text[close.end()..].trim_start_matches(['\n', '\r']);
        assert_eq!(answer, replay, "{text:?}");
    }
}
