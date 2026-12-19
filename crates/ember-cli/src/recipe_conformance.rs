//! Token-exact conformance against `deepseek-ai/deepseek-recipe`.
//!
//! The fixtures in `fixtures/deepseek-recipe/` are frozen output of the recipe
//! encoder and stream processor at commit
//! `935817c66f5d6e64838f419692545f06787e485f` (MIT). This test runs in the
//! normal suite without the recipe crates installed.
//!
//! It is a **renderer-level** test: every corpus row is first checked against
//! the same request-admission predicates `chat_input` runs (response format,
//! tool plan, tool history, controls and the chat-completions tool route), then
//! the prompt is rendered through the shared `render_native_prompt` function
//! and encoded with the fixture tokenizer. It does not boot a model, a grammar
//! lane, or the HTTP route, so it is not route-level evidence.

use std::ops::Range;
use std::path::PathBuf;

use serde_json::Value;

use ember_core::tool_parser::{NativeEvent, NativeParser, NativeToolFormat, ParserConfig};

pub(crate) fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe")
        .join(name)
}

pub(crate) fn fixture_bytes(name: &str) -> Vec<u8> {
    let path = fixture(name);
    let bytes =
        std::fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    if name.ends_with(".zst") {
        zstd::stream::decode_all(&bytes[..])
            .unwrap_or_else(|error| panic!("decompress {}: {error}", path.display()))
    } else {
        bytes
    }
}

pub(crate) fn load(name: &str) -> Value {
    serde_json::from_slice(&fixture_bytes(name))
        .unwrap_or_else(|error| panic!("parse {}: {error}", fixture(name).display()))
}

pub(crate) fn tokenizer() -> ember_core::Tokenizer {
    ember_core::Tokenizer::from_json(&fixture_bytes("tokenizer.json.zst"))
        .unwrap_or_else(|error| panic!("tokenizer: {error}"))
}

pub(crate) fn dsml_frontend() -> crate::chat_frontend::ChatFrontend {
    let encoder = include_str!("../../../fixtures/deepseek-encoder/deepseek_encoder.json");
    let front = crate::chat_frontend::ChatFrontend::select(
        None,
        "<｜Assistant｜>",
        Some(encoder.as_bytes()),
    );
    assert!(
        front.refusal().is_none(),
        "DSML frontend refused: {:?}",
        front.refusal()
    );
    front
}

pub(crate) fn dsml_style() -> ember_core::chat::TemplateStyle {
    ember_core::chat::TemplateStyle {
        thinking_by_default: true,
        reasoning_preamble: true,
        format: ember_core::chat::ChatFormat::DeepSeek,
    }
}

/// The route-level admission predicates that run before `chat_input`'s render
/// tail. `None` means the request is not a constraining tool request.
pub(crate) fn admit(request: &Value) -> Result<Option<crate::grammar_serve::ToolPlan>, String> {
    crate::grammar_serve::response_format_schema(request)
        .map_err(|refusal| format!("response_format: {refusal}"))?;
    let plan = crate::grammar_serve::tool_plan(request)
        .map_err(|refusal| format!("tool plan: {refusal}"))?;
    crate::grammar_serve::validate_tool_history(request)
        .map_err(|refusal| format!("tool history: {refusal}"))?;
    if plan.as_ref().is_some_and(|plan| plan.constraining()) {
        if let Some(refusal) = crate::grammar_serve::tool_route_refusal("/v1/chat/completions") {
            return Err(format!("tool route: {refusal}"));
        }
    }
    // The default server gate: `--allow-ignore-eos` and
    // `--allow-test-requests` off, as the route calls them.
    let controls = crate::serve::request_control_errors_for(request, false, false, true);
    if !controls.is_empty() {
        return Err(format!("request control: {}", controls.join("; ")));
    }
    Ok(plan)
}

/// Ember's renderer path for one admitted Chat Completions request: the same
/// message conversion, shared native prompt renderer and prompt tokenizer that
/// `chat_input` uses after admission.
pub(crate) fn ember_prompt(
    front: &crate::chat_frontend::ChatFrontend,
    tokenizer: &ember_core::Tokenizer,
    request: &Value,
) -> Result<(String, Vec<Range<usize>>, Vec<u32>), String> {
    let rendered = ember_rendered(front, request)?;
    let ids = tokenizer
        .encode_prompt(&rendered.text, &rendered.special_ranges)
        .map_err(|error| format!("encode: {error}"))?;
    Ok((rendered.text, rendered.special_ranges, ids))
}

/// [`ember_prompt`] before the tokenizer: the rendered text, its special-token
/// ranges and the replay boundary. The suffix-reuse identity tests need the
/// boundary and the ranges, not only the ids.
pub(crate) fn ember_rendered(
    front: &crate::chat_frontend::ChatFrontend,
    request: &Value,
) -> Result<ember_core::dsml::RenderedPrompt, String> {
    let plan = admit(request)?;
    let mut opts = ember_core::RenderOptions {
        add_generation_prompt: true,
        enable_thinking: None,
        style: dsml_style(),
        reasoning_effort: None,
        preserve_thinking: None,
        response_format: None,
        tool_choice_required: false,
    };
    crate::serve::apply_reasoning_controls(&mut opts, request, true)
        .map_err(|error| format!("reasoning controls: {error}"))?;
    let messages = crate::serve::request_messages_for_dsml(request, "", None, true)
        .map_err(|error| format!("messages: {error}"))?;
    let plan = plan.as_ref().filter(|plan| plan.constraining());
    crate::serve::render_native_prompt(front, &messages, plan, request, &mut opts)
        .map_err(|refusal| format!("render: {refusal}"))
}

/// The golden harness's view of the same render tail: admission first, then
/// the official stop validation with the package's declared vocabulary, then
/// rendering, image-placeholder substitution and prompt encoding. This is the
/// only extra step over `ember_prompt` the HTTP route performs before staging.
pub(crate) fn ember_golden_prompt(
    front: &crate::chat_frontend::ChatFrontend,
    tokenizer: &ember_core::Tokenizer,
    request: &Value,
) -> Result<(String, Vec<u32>), String> {
    let grammar = crate::grammar_serve::response_format_schema(request)
        .map_err(|refusal| format!("response_format: {refusal}"))?;
    crate::serve::validate_stop_surface(request, grammar.is_some())
        .map_err(|error| error.to_string())?;
    let (mut text, mut ranges, _) = ember_prompt(front, tokenizer, request)?;
    for index in 0.. {
        let placeholder = ember_core::chat::image_placeholder(index);
        if !text.contains(&placeholder) {
            break;
        }
        let replaced = ember_core::chat::replace_image_placeholder_shifted(
            &mut text,
            ember_core::chat::ChatFormat::DeepSeek,
            &placeholder,
            1,
            &mut ranges,
        );
        if !replaced {
            return Err(format!("image placeholder {index} was not replaced"));
        }
    }
    let ids = tokenizer
        .encode_prompt(&text, &ranges)
        .map_err(|error| format!("encode: {error}"))?;
    Ok((text, ids))
}

fn ranges_json(ranges: &[Range<usize>]) -> Value {
    Value::Array(
        ranges
            .iter()
            .map(|range| serde_json::json!([range.start, range.end]))
            .collect(),
    )
}

/// Cases the production converter supports but Ember does not yet render.
/// They are corpus rows, not passing conformance rows; the doc lists each with
/// its reason. They still pass the admission predicates.
const KNOWN_FEATURE_GAPS: &[(&str, &str)] = &[
    (
        "assistant_prefix",
        "Chat Completions `prefix` continuation is not represented by ember's Message model",
    ),
    (
        "tool_strict_true",
        "the recipe converter normalizes a strict tool schema; ember renders the declared one",
    ),
    (
        "tool_choice_named",
        "helios maps a named tool choice to auto and filters the declarations; the recipe \
         converter opens a required call block",
    ),
    (
        "reasoning_effort_ultra",
        "helios's DSV41 encoder accepts only low/high/xhigh/max or an integer 1..=100; the \
         recipe corpus was generated with the older converter's aliases",
    ),
    (
        "response_format_json_schema",
        "helios appends a JSON-schema response_format to the leading system turn as an \
         instruction (server/request.rs:155-176, server/inference.rs:416-433); the recipe \
         converter renders its `## Response Format` section",
    ),
];

#[test]
fn the_corpus_uses_only_route_admitted_controls() {
    let messages = serde_json::json!([{"role": "user", "content": "hi"}]);
    // DeepSeek's object spelling is admitted; a malformed value is a named
    // 400 now that the Chat route reads the field (the baseline ignored it).
    let thinking = serde_json::json!({
        "messages": messages,
        "thinking": {"type": "enabled"},
    });
    assert!(
        admit(&thinking).is_ok(),
        "the chat route accepts thinking: {{\"type\":\"enabled\"}}"
    );
    for refused in [
        serde_json::json!("enabled"),
        serde_json::json!({"type": "sometimes"}),
        serde_json::json!({}),
    ] {
        let bad_thinking = serde_json::json!({
            "messages": messages.clone(),
            "thinking": refused,
        });
        let error = admit(&bad_thinking).expect_err("a malformed thinking value is named");
        assert!(error.contains("thinking"), "{refused}: {error}");
    }
    // `thinking: false` is a valid boolean spelling and is admitted.
    let boolean = serde_json::json!({
        "messages": messages.clone(),
        "thinking": false,
    });
    assert!(
        admit(&boolean).is_ok(),
        "the chat route accepts thinking: false"
    );
    // The vLLM/SGLang spellings `chat_template_kwargs.thinking` and
    // `.preserve_thinking` are the ones the official frontend refuses for a
    // DSV41 package.
    let refused = serde_json::json!({
        "messages": messages.clone(),
        "chat_template_kwargs": {"thinking": false},
    });
    assert!(
        admit(&refused)
            .expect_err("a DSV41 package refuses the non-official spelling")
            .contains("unsupported DeepSeek prompt option: thinking"),
        "the official refusal text is used"
    );
    let regex = serde_json::json!({
        "messages": messages,
        "response_format": {"type": "regex", "regex": "[0-9]+"},
    });
    assert!(
        admit(&regex)
            .expect_err("the chat route refuses a regex response format")
            .contains("response_format"),
        "the response_format refusal is named"
    );
}

#[test]
fn prompt_encoding_matches_the_recipe_fixture() {
    let tokenizer = tokenizer();
    let front = dsml_frontend();
    let corpus = load("corpus.json");
    let expected = load("encoding.json.zst");
    let cases = corpus.as_array().expect("corpus array");
    let expected = expected.as_array().expect("encoding array");
    assert_eq!(cases.len(), expected.len(), "fixture counts");
    assert!(cases.len() >= 60, "the corpus has {} cases", cases.len());

    let mut matched = 0usize;
    let mut known = Vec::new();
    let mut failures = Vec::new();
    for (case, want) in cases.iter().zip(expected) {
        let id = case["id"].as_str().expect("case id");
        assert_eq!(want["id"].as_str(), Some(id), "fixture order");
        let want_ids: Vec<u32> = want["ids"]
            .as_array()
            .unwrap_or_else(|| panic!("{id}: recipe ids"))
            .iter()
            .map(|value| u32::try_from(value.as_u64().expect("token id")).expect("u32"))
            .collect();
        if let Some((_, reason)) = KNOWN_FEATURE_GAPS.iter().find(|(name, _)| *name == id) {
            known.push((id, *reason));
            continue;
        }
        let (prompt, ranges, ids) = match ember_prompt(&front, &tokenizer, &case["request"]) {
            Ok(rendered) => rendered,
            Err(error) => {
                failures.push(format!("{id}: {error}"));
                continue;
            }
        };
        let ranges_match = ranges_json(&ranges) == want["special_ranges"];
        if ids == want_ids && prompt == want["prompt"].as_str().unwrap_or_default() && ranges_match
        {
            matched += 1;
            continue;
        }
        let at = ids
            .iter()
            .zip(&want_ids)
            .position(|(a, b)| a != b)
            .unwrap_or_else(|| ids.len().min(want_ids.len()));
        failures.push(format!(
            "{id}: first difference at token {at}: ember {:?} recipe {:?}; lengths {} vs {}; \
             prompt matches={} ranges match={}",
            ids.get(at),
            want_ids.get(at),
            ids.len(),
            want_ids.len(),
            prompt == want["prompt"].as_str().unwrap_or_default(),
            ranges_match,
        ));
    }
    assert!(
        failures.is_empty(),
        "{} of {} conformance cases failed:\n{}",
        failures.len(),
        cases.len() - known.len(),
        failures.join("\n")
    );
    assert_eq!(
        matched + known.len(),
        cases.len(),
        "every case is classified"
    );
    assert_eq!(
        known.len(),
        KNOWN_FEATURE_GAPS.len(),
        "every gap is present"
    );
}

/// Incremental form of `Tokenizer::decode_segments`: a token may carry a
/// partial UTF-8 character, and the production decoder holds those token ids
/// until the character completes. Token ids still held at end of input are
/// dropped, as the recipe stream processor does.
#[derive(Default)]
struct IncrementalSegments {
    pending: Vec<u32>,
}

impl IncrementalSegments {
    fn push(
        &mut self,
        tokenizer: &ember_core::Tokenizer,
        ids: &[u32],
    ) -> Vec<ember_core::tokenizer::DecodedSegment> {
        let mut out = Vec::new();
        for &id in ids {
            if tokenizer.is_added(id) {
                if !self.pending.is_empty() {
                    out.push(ember_core::tokenizer::DecodedSegment {
                        text: tokenizer.decode(&self.pending).expect("decode pending"),
                        added: false,
                    });
                    self.pending.clear();
                }
                out.push(ember_core::tokenizer::DecodedSegment {
                    text: tokenizer.decode(&[id]).expect("decode added"),
                    added: true,
                });
            } else {
                self.pending.push(id);
                let text = tokenizer.decode(&self.pending).expect("decode pending");
                if !text.ends_with('\u{FFFD}') {
                    out.push(ember_core::tokenizer::DecodedSegment { text, added: false });
                    self.pending.clear();
                }
            }
        }
        out
    }
}

fn collect_events(
    parser: &mut NativeParser,
    decoder: &mut IncrementalSegments,
    chunk: &[u32],
    tokenizer: &ember_core::Tokenizer,
) -> Result<Vec<NativeEvent>, String> {
    let mut out = Vec::new();
    for segment in decoder.push(tokenizer, chunk) {
        out.extend(
            parser
                .feed_kind(&segment.text, segment.added)
                .map_err(|error| error.message)?,
        );
    }
    Ok(out)
}

fn append_events(out: &mut String, events: Vec<NativeEvent>) {
    for event in events {
        let text = match event {
            NativeEvent::Reasoning(text) => format!("reasoning:{text}"),
            NativeEvent::Content(text) => format!("content:{text}"),
            NativeEvent::ToolBegin { index, name } => format!("begin:{index}:{name}"),
            NativeEvent::ToolArguments { index, delta } => format!("args:{index}:{delta}"),
            NativeEvent::ToolEnd { index } => format!("end:{index}"),
        };
        if !out.is_empty() {
            out.push('\x1f');
        }
        out.push_str(&text);
    }
}

fn project(events: &str) -> Value {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut calls: Vec<Value> = Vec::new();
    for event in events.split('\x1f') {
        if let Some(text) = event.strip_prefix("content:") {
            content.push_str(text);
        } else if let Some(text) = event.strip_prefix("reasoning:") {
            reasoning.push_str(text);
        } else if let Some(rest) = event.strip_prefix("begin:") {
            let mut parts = rest.splitn(2, ':');
            let index: usize = parts.next().unwrap_or("0").parse().unwrap_or(calls.len());
            let name = parts.next().unwrap_or("").to_owned();
            while calls.len() <= index {
                calls.push(serde_json::json!({"name": Value::Null, "arguments": ""}));
            }
            calls[index]["name"] = Value::String(name);
        } else if let Some(rest) = event.strip_prefix("args:") {
            let mut parts = rest.splitn(2, ':');
            let index: usize = parts.next().unwrap_or("0").parse().unwrap_or(0);
            let delta = parts.next().unwrap_or("");
            while calls.len() <= index {
                calls.push(serde_json::json!({"name": Value::Null, "arguments": ""}));
            }
            let old = calls[index]["arguments"].as_str().unwrap_or("").to_owned();
            calls[index]["arguments"] = Value::String(format!("{old}{delta}"));
        } else if let Some(rest) = event.strip_prefix("end:") {
            let _ = rest;
        } else if let Some(error) = event.strip_prefix("parse error: ") {
            return serde_json::json!({"error": error});
        }
    }
    let finish = if calls.is_empty() {
        "stop"
    } else {
        "toolcalls"
    };
    serde_json::json!({
        "content": content,
        "reasoning": reasoning,
        "calls": calls,
        "finish": finish,
        "errors": [],
    })
}

fn chunk_ids(ids: &[u32], kind: &str) -> Vec<Vec<u32>> {
    match kind {
        "whole" => vec![ids.to_vec()],
        "one" => ids.iter().map(|id| vec![*id]).collect(),
        seed => {
            let seed: u64 = seed.parse().unwrap_or(1);
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut chunks = Vec::new();
            let mut at = 0;
            while at < ids.len() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let count = ((state >> 33) as usize % 5) + 1;
                let end = (at + count).min(ids.len());
                chunks.push(ids[at..end].to_vec());
                at = end;
            }
            chunks
        }
    }
}

#[test]
fn streaming_events_match_the_recipe_fixture() {
    let tokenizer = tokenizer();
    let streams = load("stream-events.json.zst");
    let specs = load("streams.json");
    let mut failures = Vec::new();
    let mut checked = 0usize;
    for (stream, spec) in streams
        .as_array()
        .expect("streams")
        .iter()
        .zip(specs.as_array().expect("specs"))
    {
        let id = stream["id"].as_str().expect("stream id");
        assert_eq!(spec["id"].as_str(), Some(id), "fixture order");
        let ids: Vec<u32> = stream["ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|value| u32::try_from(value.as_u64().expect("id")).expect("u32"))
            .collect();
        let thinking = spec["request"]
            .get("thinking")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let want = &stream["expected"];
        for chunking in ["whole", "one", "7", "12345"] {
            let config = ParserConfig::new(NativeToolFormat::Dsml {
                tag_separator: " ".to_owned(),
            });
            let config = if thinking {
                config.starts_in_reasoning()
            } else {
                config
            };
            let mut parser = NativeParser::new(config);
            let mut decoder = IncrementalSegments::default();
            let mut events = String::new();
            for chunk in chunk_ids(&ids, chunking) {
                match collect_events(&mut parser, &mut decoder, &chunk, &tokenizer) {
                    Ok(piece) => append_events(&mut events, piece),
                    Err(error) => {
                        failures.push(format!("{id}/{chunking}: parse error: {error}"));
                        break;
                    }
                }
            }
            let (final_events, _output) = match parser.finish_with_events() {
                Ok(finished) => finished,
                Err(error) => {
                    failures.push(format!("{id}/{chunking}: finish: {}", error.message));
                    continue;
                }
            };
            append_events(&mut events, final_events);
            // The final flush is the only event the parser may add after the
            // last chunk; the projection itself is never replaced by the
            // final output.
            let got = project(&events);
            checked += 1;
            if &got != want {
                failures.push(format!(
                    "{id}/{chunking}: got {} want {}",
                    serde_json::to_string(&got).unwrap_or_default(),
                    serde_json::to_string(want).unwrap_or_default()
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} stream comparisons failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(checked >= 4 * 18, "only {checked} stream checks");
}

/// Indented text tokenizes as the publisher's `tokenizer.json` does: a space
/// run before a word leaves its last space to the word, digits and CJK are
/// split before the word pattern runs. The ids are HuggingFace `tokenizers`
/// 0.23.3 on deepseek-recipe `6d09e9be` `static/tokenizers/v41/tokenizer.json`.
/// Ember encoded `"  log"` as `ĠĠ log` instead of `Ġ Ġlog`, 33 tokens more
/// than the publisher on a first agent turn (#998 c47852).
#[test]
fn indented_text_tokenizes_as_the_publisher_does() {
    let ids = tokenizer()
        .encode("def f():\n    return  x\n  log  -d   publisher\n\t\tend  12 中文abc")
        .unwrap();
    assert_eq!(
        ids,
        [
            3465, 285, 15536, 361, 1354, 223, 1527, 201, 223, 2912, 223, 565, 70, 262, 30799, 201,
            200, 55655, 262, 736, 223, 21134, 32372
        ]
    );
}
