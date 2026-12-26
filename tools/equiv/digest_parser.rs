//! The parser stages of the equivalence digest, moved out of `digest.rs` so the
//! harness stays under the source-file limit. Injected beside `equiv_digest.rs`
//! by `tools/equiv/run.sh`; it reads the frozen 258-row corpus and the 25
//! skeletons and hashes each native parse.

use super::*;

fn native_format(family: &str) -> Option<ember_core::tool_parser::NativeToolFormat> {
    use ember_core::tool_parser::NativeToolFormat;
    match family {
        "qwen38-27b" | "qwen38-flash-next" => {
            hit("parser.family.qwen");
            Some(NativeToolFormat::QwenCoder {
                wrapping_newlines: true,
                terminal_markers: vec!["<tool_call>".into()],
            })
        }
        "glm53-nvfp4" => {
            hit("parser.family.glm");
            Some(NativeToolFormat::GlmArgumentTags)
        }
        "deepseek-v41-x4t" => {
            hit("parser.family.dsml");
            Some(NativeToolFormat::Dsml {
                tag_separator: String::new(),
            })
        }
        _ => {
            hit("parser.family.unknown");
            None
        }
    }
}

fn corpus_config(
    row: &Value,
    format: ember_core::tool_parser::NativeToolFormat,
) -> ember_core::tool_parser::ParserConfig {
    let mut config = ember_core::tool_parser::ParserConfig::new(format);
    config.declared_tools = row
        .get("declared_tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        });
    config.selected_tool = row
        .get("selected_tool")
        .and_then(Value::as_str)
        .map(str::to_owned);
    config.require_call = row
        .get("require_call")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    config.allow_parallel = row
        .get("allow_parallel")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    config.max_call_bytes = Some(ember_core::tool_parser::DSML_MAX_CALL_BYTES);
    config
}

fn stop_cut<'a>(row: &Value, text: &'a str) -> &'a str {
    let stops = row.get("stop").and_then(Value::as_array);
    let Some(stops) = stops else {
        return text;
    };
    stops
        .iter()
        .filter_map(Value::as_str)
        .filter(|stop| !stop.is_empty())
        .filter_map(|stop| text.find(stop))
        .min()
        .map(|at| &text[..at])
        .unwrap_or(text)
}

fn parsed_events(parsed: &ember_core::tool_parser::ParsedOutput) -> Vec<Value> {
    let mut events = Vec::new();
    if let Some(reasoning) = &parsed.reasoning {
        events.push(json!({"kind": "reasoning", "sha256": text_hash(reasoning)}));
    }
    if let Some(content) = &parsed.content {
        events.push(json!({"kind": "content", "sha256": text_hash(content)}));
    }
    for (index, call) in parsed.calls.iter().enumerate() {
        events.push(json!({
            "kind": "call",
            "index": index,
            "name": call.name,
            "arguments_sha256": text_hash(&call.arguments),
        }));
    }
    events
}

fn parse_result_fields(
    result: Result<
        ember_core::tool_parser::ParsedOutput,
        ember_core::tool_parser::NativeParseError,
    >,
) -> Value {
    match result {
        Ok(parsed) => {
            hit("parser.parse.ok");
            json!({
                "events_sha256": hash_value(&json!(parsed_events(&parsed))),
                "calls": parsed.calls.len(),
                "anomaly": parsed.anomaly.map(|anomaly| format!("{anomaly:?}")),
            })
        }
        Err(error) => {
            hit("parser.parse.refused");
            json!({
                "refused": true,
                "stage": format!("{:?}", error.stage),
                "message_sha256": text_hash(&error.message),
            })
        }
    }
}

fn skeleton_declared_names(body: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut rest = body;
    while let Some(at) = rest.find("name=\"") {
        rest = &rest[at + "name=\"".len()..];
        let Some(end) = rest.find('"') else { break };
        let name = &rest[..end];
        if name.contains("declared") && !names.iter().any(|seen| seen == name) {
            names.push(name.to_owned());
        }
        rest = &rest[end..];
    }
    names
}

pub(crate) fn parser_corpus_fields(cfg: &Config) -> Value {
    let corpus = match std::fs::read(&cfg.parser_corpus)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
    {
        Some(corpus) => corpus,
        None => {
            hit("parser.corpus.absent");
            return json!({"skipped": "no_parser_corpus"});
        }
    };
    hit("parser.corpus.present");
    let mut rows = Vec::new();
    let mut parsed_rows = 0usize;
    let mut skipped = 0usize;
    if let Some(cases) = corpus.get("rows").and_then(Value::as_array) {
        for row in cases {
            let family = row
                .get("family")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let Some(format) = native_format(family) else {
                hit("parser.corpus.row_skipped");
                skipped += 1;
                continue;
            };
            parsed_rows += 1;
            hit("parser.corpus.row_native");
            let id = row
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let result = with_case(&format!("parser:{id}"), || {
                let text = stop_cut(
                    row,
                    row.get("text").and_then(Value::as_str).unwrap_or_default(),
                );
                ember_core::tool_parser::parse_native(corpus_config(row, format), text)
            });
            rows.push(json!({
                "id": id,
                "result": parse_result_fields(result),
            }));
        }
    }
    let mut skeletons = Vec::new();
    let skeleton_text = std::fs::read_to_string(&cfg.parser_skeletons).unwrap_or_default();
    let mut current: Option<(u64, String)> = None;
    let mut sections: Vec<(u64, String)> = Vec::new();
    for line in skeleton_text.lines() {
        if let Some(rest) = line.strip_prefix("### ") {
            if let Some(section) = current.take() {
                sections.push(section);
            }
            let id = rest
                .split_whitespace()
                .next()
                .and_then(|id| id.parse().ok())
                .unwrap_or_default();
            current = Some((id, String::new()));
        } else if let Some((_, body)) = current.as_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some(section) = current.take() {
        sections.push(section);
    }
    for (id, body) in &sections {
        // The skeleton's shared reasoning close, when it has one: the serving
        // projection starts after the example's close. A scan is used rather
        // than a newer helper so this digest compiles at older bases.
        let projected = body
            .rfind("</think>")
            .map(|at| &body[at + "</think>".len()..])
            .unwrap_or(body)
            .trim_start_matches(['\n', '\r']);
        let mut config = ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::Dsml {
                tag_separator: " ".to_owned(),
            },
        );
        config.declared_tools = Some(skeleton_declared_names(body));
        config.max_call_bytes = Some(ember_core::tool_parser::DSML_MAX_CALL_BYTES);
        hit("parser.skeleton");
        let result = with_case(&format!("parser:skeleton:{id}"), || {
            ember_core::tool_parser::parse_native(config, projected)
        });
        skeletons.push(json!({"id": id, "result": parse_result_fields(result)}));
    }
    json!({
        "corpus_rows": rows.len(),
        "corpus_parsed": parsed_rows,
        "corpus_skipped": skipped,
        "rows_sha256": hash_value(&json!(rows)),
        "skeletons": skeletons.len(),
        "skeletons_sha256": hash_value(&json!(skeletons)),
    })
}

pub(crate) fn parser_fields(body: &Value, raw: &str) -> Value {
    let declared: Option<Vec<String>> = body.get("tools").and_then(Value::as_array).map(|tools| {
        tools
            .iter()
            .filter_map(|tool| {
                tool.get("function")
                    .and_then(|f| f.get("name"))
                    .or_else(|| tool.get("name"))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect()
    });
    let mut config = ember_core::tool_parser::ParserConfig::new(
        ember_core::tool_parser::NativeToolFormat::Dsml {
            tag_separator: " ".to_owned(),
        },
    );
    config.declared_tools = declared;
    config.max_call_bytes = Some(ember_core::tool_parser::DSML_MAX_CALL_BYTES);
    config.allow_parallel = body
        .get("parallel_tool_calls")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    match ember_core::tool_parser::parse_native(config, raw) {
        Ok(parsed) => {
            hit("parser.request.ok");
            json!({
            "events_sha256": hash_value(&json!(parsed_events(&parsed))),
            "content_sha256": parsed.content.as_deref().map(text_hash),
            "content_bytes": parsed.content.as_ref().map(String::len),
            "reasoning_sha256": parsed.reasoning.as_deref().map(text_hash),
            "calls": parsed.calls.len(),
            "calls_sha256": hash_value(&json!(parsed.calls
                .iter()
                .map(|call| json!({"name": call.name, "arguments_sha256": text_hash(&call.arguments)}))
                .collect::<Vec<_>>())),
            "anomaly": parsed.anomaly.map(|anomaly| format!("{anomaly:?}")),
            })
        }
        Err(error) => {
            hit("parser.request.refused");
            json!({
                "refused": true,
                "stage": format!("{:?}", error.stage),
                "message_sha256": text_hash(&error.message),
            })
        }
    }
}
