//! The reasoning split at the serving seam (#1147 round 3).
//!
//! Bundle 15's skeleton is replayed through the production handler, not through
//! the offline parser helper: the same close rule (`ember_core::reasoning`)
//! decides the chat body, the SSE projection and the native parser's start.
use super::*;
use serde_json::json;

/// The frozen checkpoint tokenizer: `</think>` is added token 128822,
/// `special = false`, exactly as the fleet package carries it.
fn checkpoint_tokenizer() -> ember_core::Tokenizer {
    let bytes = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/deepseek-recipe/tokenizer.json.zst"
    ))
    .expect("the frozen recipe tokenizer");
    let json = zstd::stream::decode_all(&bytes[..]).expect("decompress the recipe tokenizer");
    ember_core::Tokenizer::from_json(&json).expect("parse the recipe tokenizer")
}

/// The builder's content-free skeleton for one bundle.
fn skeleton(id: u32) -> String {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../ember-core/tests/tool_frame_skeletons.txt");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    let mut body = String::new();
    let mut inside = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("### ") {
            let found = rest
                .split_whitespace()
                .next()
                .and_then(|id| id.parse::<u32>().ok())
                .expect("skeleton id");
            inside = found == id;
            continue;
        }
        if inside {
            body.push_str(line);
            body.push('\n');
        }
    }
    assert!(!body.is_empty(), "skeleton {id}");
    body
}

/// A skeleton with its typed placeholders expanded into a valid request and
/// model output. The markers and their order are untouched; only identifiers
/// (`⟨name:…⟩`, `⟨param:…⟩`) and the counted text runs are spelled out.
fn expand(body: &str) -> (String, Vec<String>) {
    let mut out = String::new();
    let mut names: Vec<String> = Vec::new();
    let mut rest = body;
    while let Some(at) = rest.find('⟨') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find('⟩').expect("closed placeholder") + '⟩'.len_utf8();
        let inner = &rest['⟨'.len_utf8()..end - '⟩'.len_utf8()];
        rest = &rest[end..];
        let replacement = if let Some(spelled) = inner.strip_prefix("name:") {
            let name = if spelled.contains("declared") {
                let number = spelled
                    .split('#')
                    .nth(1)
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(1);
                format!("declared_{number}")
            } else {
                "example_tool".to_owned()
            };
            if spelled.contains("declared") && !names.contains(&name) {
                names.push(name.clone());
            }
            name
        } else if inner.starts_with("param:") {
            "query".to_owned()
        } else if let Some(count) = inner
            .strip_prefix("reasoning:")
            .or_else(|| inner.strip_prefix("prose:"))
            .or_else(|| inner.strip_prefix("unclosed-tag:"))
        {
            // The counted runs only need to be long enough to keep the
            // citation away from the real close; capping them keeps the
            // scripted turn inside the replay boot's request window.
            "x".repeat(count.parse().unwrap_or(0).min(20))
        } else {
            // `value:…` runs and any placeholder this test does not model.
            "x".to_owned()
        };
        out.push_str(&replacement);
    }
    out.push_str(rest);
    (out, names)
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

/// Bundle 15's reasoning quotes `` `</think>` `` about 8,500 characters before
/// the real close. The old first-`</think>` split started the parser inside the
/// reasoning and returned structural text; the shared rule skips the citation
/// and the real call is the turn's one call on both transports.
#[test]
fn bundle_15_parses_as_one_call_through_the_serving_entry_point() {
    let (raw, names) = expand(&skeleton(15));
    assert!(!names.is_empty(), "skeleton 15 declares a tool");
    let tokenizer = checkpoint_tokenizer();
    let tokens = tokenizer.encode(&raw).expect("skeleton 15 encodes");
    let mut serving = replay_dsv41_serving(&tokens, true);
    serving.tokenizer = std::sync::Arc::new(tokenizer);
    serving.render.enable_thinking = Some(true);
    let (buffered, _, finish, frames) =
        handle_buffered_and_stream(&mut serving, "/v1/chat/completions", tool_body(&names));
    assert_eq!(
        finish.as_deref(),
        Some("tool_calls"),
        "bundle 15: {buffered}"
    );
    let calls = buffered["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap_or_else(|| panic!("bundle 15 has one call: {buffered}"));
    assert_eq!(calls.len(), 1, "bundle 15: {buffered}");
    assert_eq!(calls[0]["function"]["name"], names[0].as_str());
    assert!(
        frames.iter().any(|frame| {
            frame["choices"][0]["delta"]["tool_calls"]
                .as_array()
                .is_some_and(|calls| {
                    calls
                        .iter()
                        .any(|call| call["function"]["name"] == names[0].as_str())
                })
        }),
        "the SSE lane publishes the same call: {frames:?}"
    );
    assert_eq!(sse_finish(&frames), Some("tool_calls"));
}

/// An exact single-backtick citation (`` `</think>` ``) is skipped; code
/// fences in reasoning (inline `` ```go `` or unclosed scratchpad fences) and
/// inline code directly before ``</think>```rust`` never suppress the real
/// close (#2008). An unquoted prose mention still splits (documented limit).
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
            "Opening fence ```go. SEARCH exact. Good.</think>```go\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n```",
            Some("Opening fence ```go. SEARCH exact. Good."),
            "```go\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n```",
        ),
        (
            "draft:\n```java\nclass A {}\nLet's produce.</think>```java\nclass A { int x; }\n```",
            Some("draft:\n```java\nclass A {}\nLet's produce."),
            "```java\nclass A { int x; }\n```",
        ),
        (
            "edit `lib.rs`</think>```rust\nfn f() {}\n```",
            Some("edit `lib.rs`"),
            "```rust\nfn f() {}\n```",
        ),
        // No citation around the first marker: the text rule cannot tell it
        // from a real close. This is the input that still defeats it, and it
        // is listed in the PR and docs/1147 §9.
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
        "Opening fence ```go. Good.</think>```go\nfn\n```",
        "draft\n```rust\nfn a() {}\nFinal.</think>```rust\nfn b() {}\n```",
        "plain</think>answer",
    ] {
        let ids = tokenizer.encode(text).expect("encodes");
        let (_, answer) = split_answer(&tokenizer, &ids).expect("split");
        let close = ember_core::reasoning::reasoning_close(text).expect("a close");
        let replay = text[close.end()..].trim_start_matches(['\n', '\r']);
        assert_eq!(answer, replay, "{text:?}");
    }
}

/// Regression for #2008: stock aider replies whose thinking contains an odd
/// number of triple-backtick fences (inline `` ```go `` or unclosed scratchpad
/// fence) followed by fenced SEARCH/REPLACE blocks in the answer must split at
/// the model's real `</think>` token 128822 on both buffered and SSE paths.
#[test]
fn aider_fenced_code_answer_after_odd_thinking_fences_splits_cleanly() {
    let tokenizer = checkpoint_tokenizer();
    for (raw, want_reasoning, want_answer) in [
        (
            "Opening fence ```go. Check SEARCH exact. Good.</think>book_store.go\n```go\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n```",
            "Opening fence ```go. Check SEARCH exact. Good.",
            "book_store.go\n```go\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n```",
        ),
        (
            "Draft:\n```java\nclass WordProblemSolver {\n// abandoned draft\nLet's produce.</think>```java\nWordProblemSolver.java\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n```",
            "Draft:\n```java\nclass WordProblemSolver {\n// abandoned draft\nLet's produce.",
            "```java\nWordProblemSolver.java\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n```",
        ),
        (
            "Edit `lib.rs`</think>```rust\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n```",
            "Edit `lib.rs`",
            "```rust\n<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n```",
        ),
    ] {
        let tokens = tokenizer.encode(raw).expect("encodes");
        let mut serving = replay_dsv41_serving(&tokens, true);
        serving.tokenizer = std::sync::Arc::new(checkpoint_tokenizer());
        serving.render.enable_thinking = Some(true);
        let (buffered, content, finish, frames) = handle_buffered_and_stream(
            &mut serving,
            "/v1/chat/completions",
            json!({
                "messages": [{"role": "user", "content": "fix it"}],
                "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": 100},
                "max_tokens": 512,
                "stream_options": {"include_usage": true}
            }),
        );
        assert_eq!(finish.as_deref(), Some("stop"), "{raw}");
        let msg = &buffered["choices"][0]["message"];
        assert_eq!(msg["reasoning_content"], want_reasoning, "{buffered}");
        assert_eq!(msg["content"], want_answer, "{buffered}");
        assert!(
            !msg["content"].as_str().unwrap_or("").contains("</think>"),
            "buffered content leaked </think>: {buffered}"
        );
        let streamed_reasoning: String = frames
            .iter()
            .filter_map(|f| f["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        assert_eq!(streamed_reasoning, want_reasoning, "{frames:?}");
        assert!(
            !streamed_reasoning.contains("</think>"),
            "streamed reasoning leaked </think>: {frames:?}"
        );
        assert_eq!(content, want_answer, "{frames:?}");
        let buffered_rt = buffered["usage"]["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap();
        assert!(buffered_rt > 0, "reasoning_tokens must be nonzero: {buffered}");
        let streamed_rt = frames
            .iter()
            .rev()
            .find_map(|f| f["usage"]["completion_tokens_details"]["reasoning_tokens"].as_u64())
            .expect("terminal usage chunk");
        assert_eq!(streamed_rt, buffered_rt, "{raw}");
    }
}

/// Regression for #2008: when the prompt opens thinking (`enable_thinking: true`)
/// and generation hits `max_tokens` (`finish_reason = "length"`) before emitting
/// `</think>`, both buffered (`stream: false`) and SSE (`stream: true`) must
/// keep the unclosed reasoning in `reasoning_content` with empty `content` and
/// count all generated tokens in `reasoning_tokens`. With `enable_thinking: false`,
/// plain output without `</think>` stays in `content` with zero `reasoning_tokens`.
#[test]
fn unclosed_prompt_opened_thinking_hitting_max_tokens_stays_in_reasoning_content() {
    let tokenizer = checkpoint_tokenizer();
    let raw = "Let's analyze the edge cases for all_your_base step by step...";
    let tokens = tokenizer.encode(raw).expect("encodes");

    // Thinking ON + max_tokens hit (stopped_by_id = false -> finish_reason = "length").
    let mut serving = replay_dsv41_serving(&tokens, false);
    serving.tokenizer = std::sync::Arc::new(checkpoint_tokenizer());
    serving.render.enable_thinking = Some(true);
    let (buffered, content, finish, frames) = handle_buffered_and_stream(
        &mut serving,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "implement convert"}],
            "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": 100},
            "max_tokens": tokens.len(),
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(
        buffered["choices"][0]["finish_reason"], "length",
        "{buffered}"
    );
    assert_eq!(finish.as_deref(), Some("length"), "{frames:?}");
    let msg = &buffered["choices"][0]["message"];
    assert_eq!(
        msg["content"], "",
        "unclosed thinking must not leak into content: {buffered}"
    );
    assert_eq!(msg["reasoning_content"], raw, "{buffered}");
    assert_eq!(
        buffered["usage"]["completion_tokens_details"]["reasoning_tokens"],
        tokens.len() as u64,
        "{buffered}"
    );
    let streamed_reasoning: String = frames
        .iter()
        .filter_map(|f| f["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(streamed_reasoning, raw, "{frames:?}");
    assert_eq!(content, "", "{frames:?}");
    let streamed_usage = frames
        .iter()
        .rev()
        .find(|f| f["usage"]["completion_tokens"].is_u64())
        .and_then(|f| f["usage"].as_object())
        .expect("terminal usage chunk");
    assert_eq!(Some(streamed_usage), buffered["usage"].as_object());

    // Thinking OFF + max_tokens hit: text stays in `content`, no `reasoning_content`.
    let mut off_serving = replay_dsv41_serving(&tokens, false);
    off_serving.tokenizer = std::sync::Arc::new(checkpoint_tokenizer());
    off_serving.render.enable_thinking = Some(false);
    let (off_buffered, off_content, off_finish, off_frames) = handle_buffered_and_stream(
        &mut off_serving,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "implement convert"}],
            "chat_template_kwargs": {"enable_thinking": false},
            "max_tokens": tokens.len(),
            "stream_options": {"include_usage": true}
        }),
    );
    assert_eq!(off_buffered["choices"][0]["finish_reason"], "length");
    assert_eq!(off_finish.as_deref(), Some("length"));
    assert_eq!(off_buffered["choices"][0]["message"]["content"], raw);
    assert!(off_buffered["choices"][0]["message"]
        .get("reasoning_content")
        .is_none());
    assert_eq!(
        off_buffered["usage"]["completion_tokens_details"]["reasoning_tokens"],
        0
    );
    assert_eq!(off_content, raw, "{off_frames:?}");
}
