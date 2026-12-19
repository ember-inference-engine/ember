//! Deterministic CPU conformance runner for the frozen five-model tool-calling
//! corpus (`tools/toolcall-conformance/`).
//!
//! The runner executes every row it can without a model:
//!
//! * native parser fixtures for Qwen 3.8, GLM 5.3 and DSML (including every
//!   per-codepoint and marker split the corpus records);
//! * request admission (neutral `tools: []`, duplicate declarations, parallel
//!   opt-out/opt-in, stop/format/logprob/thinking controls, route and history);
//! * family selection from the shipped Qwen/GLM templates and the DeepSeek
//!   encoder refusal;
//! * the generated 8 MiB per-call argument boundary.
//!
//! It does not boot a model, run an official runtime, measure tokens or claim a
//! served/differential pass. Rows that need those remain
//! `differential-required`; DeepSeek prompt/tool rows remain
//! `external-encoder-required` even when the source-backed DSML parser accepts
//! the fixture. The report maps all 258 frozen rows.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::chat_frontend::ChatFrontend;
use crate::grammar_serve::{tool_plan, tool_route_refusal};

const CORPUS_SHA256: &str = "49b3ecb64571e00be47461da6d447513eec7859f2d3a438195307e3777d2b3e4";
const EXPECTATIONS_SHA256: &str =
    "318b1782f297f44018389485608471163edc784a8e984a64e7fa21cc914bd105";
/// The canonical content hash carried inside both JSON artifacts. It differs
/// from the file hash on purpose: it hashes the canonical object without its
/// own hash field.
const CANONICAL_CORPUS_SHA256: &str =
    "49ca7e740a586bde07ae10de49587f65f2b0339bd4f9239fdafe4bc1bf3eafb3";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    ParserConformance,
    AdmissionConformance,
    TypedRefusal,
    DifferentialRequired,
    ExternalEncoderRequired,
    NotApplicable,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Status::ParserConformance => "parser-conformance",
            Status::AdmissionConformance => "admission-conformance",
            Status::TypedRefusal => "typed-refusal",
            Status::DifferentialRequired => "differential-required",
            Status::ExternalEncoderRequired => "external-encoder-required",
            Status::NotApplicable => "not-applicable",
        }
    }
}

struct RowResult {
    id: String,
    case_id: String,
    family: String,
    transport: String,
    bar: String,
    status: Status,
    detail: String,
}

fn artifact_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/toolcall-conformance")
}

fn read_json(path: &Path) -> Value {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn template(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read template {path}: {e}"))
}

fn family_template(family: &str) -> Option<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../ember-core/tests/chat_templates");
    match family {
        "qwen38-27b" | "qwen38-flash-next" => {
            Some(template(root.join("qwen38.jinja").to_str().unwrap()))
        }
        "glm53-nvfp4" => Some(template(root.join("glm53.jinja").to_str().unwrap())),
        _ => None,
    }
}

fn frontend_for(family: &str) -> Option<ChatFrontend> {
    match family {
        "qwen38-27b" | "qwen38-flash-next" => Some(ChatFrontend::select(
            Some(&family_template(family)?),
            "<|im_start|>assistant\n",
            None,
        )),
        "glm53-nvfp4" => Some(ChatFrontend::select(
            Some(&family_template(family)?),
            "<|assistant|>",
            None,
        )),
        "deepseek-v41-x4t" => Some(ChatFrontend::select(None, "<｜Assistant｜>", None)),
        _ => None,
    }
}

fn native_format(family: &str) -> Option<ember_core::tool_parser::NativeToolFormat> {
    use ember_core::tool_parser::NativeToolFormat;
    match family {
        "qwen38-27b" | "qwen38-flash-next" => Some(NativeToolFormat::QwenCoder {
            wrapping_newlines: true,
            terminal_markers: vec!["<tool_call>".into()],
        }),
        "glm53-nvfp4" => Some(NativeToolFormat::GlmArgumentTags),
        "deepseek-v41-x4t" => Some(NativeToolFormat::Dsml {
            tag_separator: String::new(),
        }),
        _ => None,
    }
}

fn declared_tools(case: &Value) -> Vec<String> {
    case.pointer("/request/tools")
        .and_then(Value::as_array)
        .map(|tools| {
            tools
                .iter()
                .filter_map(|tool| {
                    tool.pointer("/function/name")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default()
}

fn parser_config(
    case: &Value,
    format: ember_core::tool_parser::NativeToolFormat,
) -> ember_core::tool_parser::ParserConfig {
    let request = case.get("request").cloned().unwrap_or(Value::Null);
    // Install the exact production parser configuration, including the
    // per-function `parameters` schema map from `tool_plan`'s validated
    // declarations. A hand-built config here would let the frozen TC-013 row
    // pass without exercising the schema-guided conversion the server runs.
    // The corpus texts are whole model outputs that open their own frame, so
    // the prompt never opened the call block for them.
    if let Ok(Some(plan)) = tool_plan(&request) {
        return crate::serve::native_parser_config(&plan, format, crate::serve::ChoiceFrame::Open);
    }
    let mut config = ember_core::tool_parser::ParserConfig::new(format);
    let declared = declared_tools(case);
    if !declared.is_empty() {
        config.declared_tools = Some(declared);
    }
    config.selected_tool = request
        .pointer("/tool_choice/function/name")
        .and_then(Value::as_str)
        .map(str::to_string);
    config.require_call = request.get("tool_choice").and_then(Value::as_str) == Some("required")
        || config.selected_tool.is_some();
    config.allow_parallel = request
        .get("parallel_tool_calls")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    config
}

fn stop_cut<'a>(case: &Value, text: &'a str) -> &'a str {
    let stops = case.pointer("/request/stop").and_then(Value::as_array);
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

fn expected_calls(bar: &Value) -> Option<Vec<Value>> {
    bar.get("calls").and_then(Value::as_array).map(|calls| {
        calls
            .iter()
            .map(|call| {
                let name = call.get("name").cloned().unwrap_or(Value::Null);
                let arguments = call.get("arguments").cloned().unwrap_or(Value::Null);
                json!({"name": name, "arguments": arguments})
            })
            .collect()
    })
}

fn got_calls(output: &ember_core::tool_parser::ParsedOutput) -> Result<Vec<Value>, String> {
    output
        .calls
        .iter()
        .map(|call| {
            let arguments: Value = serde_json::from_str(&call.arguments)
                .map_err(|e| format!("parsed arguments are not JSON: {e}: {}", call.arguments))?;
            if !arguments.is_object() {
                return Err(format!("parsed arguments are not an object: {arguments}"));
            }
            Ok(json!({"name": call.name, "arguments": arguments}))
        })
        .collect()
}

/// Feed `text` at the corpus's recorded byte positions and finish. Any
/// mismatch with the whole-text result means a chunk boundary changed the
/// parse, which the bar forbids.
fn parse_with_splits(
    config: ember_core::tool_parser::ParserConfig,
    text: &str,
    positions: &[Value],
) -> Result<ember_core::tool_parser::ParsedOutput, ember_core::tool_parser::NativeParseError> {
    let mut parser = ember_core::tool_parser::NativeParser::new(config);
    let mut previous = 0usize;
    let mut offsets: Vec<usize> = positions
        .iter()
        .filter_map(Value::as_u64)
        .map(|pos| pos as usize)
        .filter(|pos| *pos <= text.len() && text.is_char_boundary(*pos))
        .collect();
    offsets.sort_unstable();
    offsets.dedup();
    for position in offsets {
        if position < previous {
            continue;
        }
        parser.feed(&text[previous..position])?;
        previous = position;
    }
    parser.feed(&text[previous..])?;
    parser.finish()
}

/// The calls a row's newer official contract expects where the frozen bar
/// predates it. The frozen artifacts stay untouched; these rows are checked
/// against the official behavior instead.
///
/// * TC-023: `parallel_tool_calls: false` discards the second call and the
///   response completes with the first (official #333,
///   `helios/src/server/protocol/encode.rs:505-508`).
/// * TC-033/TC-040: a JSON-looking value that does not parse is kept as a
///   string of its raw text, so the arguments remain a JSON object (official
///   #359 for DSML, `helios/src/output/dsml.rs:48-61`; the API documents that
///   generated arguments may not be valid JSON and the client validates them).
fn superseded_calls(case_id: &str, family: &str) -> Option<Vec<Value>> {
    match (case_id, family) {
        ("TC-023", _) => Some(vec![json!({"name": "lookup", "arguments": {"query": "a"}})]),
        ("TC-033" | "TC-040", _) => Some(vec![
            json!({"name": "lookup", "arguments": {"data": "{\"a\":"}}),
        ]),
        _ => None,
    }
}

/// TC-031: Ember's rule (docs/1147) overtakes both the frozen bar and the
/// official contract. Under `auto`, a complete frame naming a tool the request
/// did not declare is the model's text, verbatim, not a call: the frozen bar
/// expects a typed `undeclared tool` error and the official runtime publishes
/// the call. This is exactly the fleet's format-example fault, so the row
/// asserts the text instead.
fn superseded_text(case_id: &str) -> bool {
    matches!(case_id, "TC-031")
}

/// One parser fixture comparison. Returns a short detail or an error.
fn check_fixture(row: &Value, case: &Value) -> Result<String, String> {
    let family = row["family"].as_str().unwrap_or_default();
    let format =
        native_format(family).ok_or_else(|| format!("no native format for family {family}"))?;
    let fixture = row
        .get("fixture")
        .and_then(|fixture| fixture.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let text = stop_cut(case, fixture);
    let config = parser_config(case, format);
    let parsed = ember_core::tool_parser::parse_native(config.clone(), text);
    // Every split the corpus records must produce the same parse. This is the
    // streaming boundary check, not a second rendering of the whole fixture.
    let positions = row
        .get("fixture")
        .and_then(|fixture| fixture.get("split_positions"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let split = parse_with_splits(config.clone(), text, &positions);
    match (&parsed, &split) {
        (Ok(whole), Ok(split)) => {
            if whole != split {
                return Err(format!(
                    "a recorded split changed the parse: whole {whole:?}, split {split:?}"
                ));
            }
        }
        (Err(whole), Err(split)) => {
            if whole != split {
                return Err(format!(
                    "a recorded split changed the error: whole {:?}, split {:?}",
                    whole.message, split.message
                ));
            }
        }
        _ => return Err("whole and split parsing disagree on success/failure".into()),
    }
    let bar = &row["bar"];
    let case_id = row["case_id"].as_str().unwrap_or_default();
    if superseded_text(case_id) {
        let output = parsed.map_err(|e| {
            format!(
                "{case_id} follows the Ember undeclared-frame rule, parser failed: {}",
                e.message
            )
        })?;
        if !output.calls.is_empty() {
            return Err(format!(
                "an undeclared frame became a call: {:?}",
                output.calls
            ));
        }
        let got = output.content.unwrap_or_default();
        if got != text {
            return Err(format!(
                "undeclared frame text differs: got {got:?}, want {text:?}"
            ));
        }
        return Ok("undeclared frame kept as text".into());
    }
    if let Some(want) = superseded_calls(case_id, family) {
        let output = parsed.map_err(|e| {
            format!(
                "{case_id} follows the newer official contract, parser failed: {}",
                e.message
            )
        })?;
        let got = got_calls(&output)?;
        if got != want {
            return Err(format!("calls differ: got {got:?}, want {want:?}"));
        }
        return Ok(format!(
            "{} call(s) parsed (newer official contract)",
            got.len()
        ));
    }
    let kind = bar["kind"].as_str().unwrap_or_default();
    match kind {
        "call" | "one_call_no_second" => {
            let output =
                parsed.map_err(|e| format!("expected a call, parser failed: {}", e.message))?;
            let got = got_calls(&output)?;
            let want = expected_calls(bar).unwrap_or_default();
            if got != want {
                return Err(format!("calls differ: got {got:?}, want {want:?}"));
            }
            if kind == "one_call_no_second" && got.len() != 1 {
                return Err(format!("expected one call, got {}", got.len()));
            }
            if let Some(message) = bar.get("message") {
                let want_content = message.get("content").cloned().unwrap_or(Value::Null);
                let got_content = output
                    .content
                    .clone()
                    .map(Value::String)
                    .unwrap_or(Value::Null);
                if got_content != want_content {
                    return Err(format!(
                        "content differs: got {got_content}, want {want_content}"
                    ));
                }
                let want_reasoning = message
                    .get("reasoning_content")
                    .cloned()
                    .unwrap_or(Value::Null);
                let got_reasoning = output
                    .reasoning
                    .clone()
                    .map(Value::String)
                    .unwrap_or(Value::Null);
                if got_reasoning != want_reasoning {
                    return Err(format!(
                        "reasoning differs: got {got_reasoning}, want {want_reasoning}"
                    ));
                }
            }
            Ok(format!("{} call(s) parsed", got.len()))
        }
        "text" => {
            let output =
                parsed.map_err(|e| format!("expected text, parser failed: {}", e.message))?;
            if !output.calls.is_empty() {
                return Err(format!(
                    "unexpected tool call in a text row: {:?}",
                    output.calls
                ));
            }
            let want = bar
                .pointer("/message/content")
                .cloned()
                .unwrap_or(Value::Null);
            let got = output
                .content
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null);
            if got != want {
                return Err(format!("content differs: got {got}, want {want}"));
            }
            let want_reasoning = bar
                .pointer("/message/reasoning_content")
                .cloned()
                .unwrap_or(Value::Null);
            let got_reasoning = output
                .reasoning
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null);
            if got_reasoning != want_reasoning {
                return Err(format!(
                    "reasoning differs: got {got_reasoning}, want {want_reasoning}"
                ));
            }
            Ok("text preserved".into())
        }
        "no_call" => {
            let output =
                parsed.map_err(|e| format!("no_call row failed to parse: {}", e.message))?;
            if !output.calls.is_empty() {
                return Err(format!("no_call row produced {:?}", output.calls));
            }
            Ok("no call".into())
        }
        "truncated_call" => match parsed {
            Err(_) => Ok("partial call refused".into()),
            Ok(output) if output.calls.is_empty() => Ok("no fabricated call".into()),
            Ok(output) => Err(format!("fabricated calls: {:?}", output.calls)),
        },
        "empty" => {
            let output = parsed.map_err(|e| format!("empty row failed: {}", e.message))?;
            if !output.calls.is_empty() {
                return Err(format!("empty row produced {:?}", output.calls));
            }
            Ok("empty".into())
        }
        "error" => {
            let want = bar["message_contains"].as_str().unwrap_or("");
            match parsed {
                Err(error) => {
                    if bar["stage"].as_str() == Some("cancel") {
                        return Ok(format!("parser refused: {}", error.message));
                    }
                    let expected_stage = match bar["stage"].as_str() {
                        Some("emit") => Some(ember_core::tool_parser::NativeStage::Emit),
                        Some("finish") => Some(ember_core::tool_parser::NativeStage::Finish),
                        _ => None,
                    };
                    if let Some(expected) = expected_stage {
                        if error.stage != expected {
                            return Err(format!(
                                "error stage differs: got {:?}, want {expected:?} ({})",
                                error.stage, error.message
                            ));
                        }
                    }
                    if !error.message.contains(want) {
                        return Err(format!(
                            "error text differs: got {:?}, want substring {:?}",
                            error.message, want
                        ));
                    }
                    Ok(format!("refused: {}", error.message))
                }
                Ok(output) => Err(format!(
                    "expected error containing {want:?}, parser returned {:?}",
                    output.calls
                )),
            }
        }
        other => Err(format!("unsupported parser bar kind {other}")),
    }
}

fn fixture_of(format: &ember_core::tool_parser::NativeToolFormat, value: &str) -> String {
    use ember_core::tool_parser::NativeToolFormat;
    match format {
        NativeToolFormat::QwenCoder { .. } => format!(
            "<tool_call>\n<function=lookup>\n<parameter=data>\n{value}\n</parameter>\n</function>\n</tool_call>"
        ),
        NativeToolFormat::GlmArgumentTags => {
            format!("<tool_call>lookup<arg_key>data</arg_key><arg_value>{value}</arg_value></tool_call>")
        }
        NativeToolFormat::Dsml { .. } => format!(
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"data\" string=\"true\">{value}</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>"
        ),
    }
}

/// TC-017: exactly 8 MiB of serialized arguments is accepted; one byte over is
/// refused by name.
fn check_boundary(family: &str) -> Result<String, String> {
    let format = native_format(family).ok_or_else(|| format!("no format for {family}"))?;
    let mut config = ember_core::tool_parser::ParserConfig::new(format.clone());
    config.declared_tools = Some(vec!["lookup".into()]);
    let empty = fixture_of(&format, "");
    let seed = ember_core::tool_parser::parse_native(config.clone(), &empty)
        .map_err(|e| format!("boundary seed failed: {}", e.message))?;
    let overhead = seed
        .calls
        .first()
        .map(|call| call.arguments.len())
        .ok_or_else(|| "boundary seed had no call".to_string())?;
    let limit = config.max_arguments_bytes;
    let at_limit = fixture_of(&format, &"x".repeat(limit - overhead));
    let accepted = ember_core::tool_parser::parse_native(config.clone(), &at_limit)
        .map_err(|e| format!("the exact 8 MiB argument was refused: {}", e.message))?;
    let size = accepted.calls[0].arguments.len();
    if size != limit {
        return Err(format!("boundary serialized {size}, wanted {limit}"));
    }
    let over = fixture_of(&format, &"x".repeat(limit - overhead + 1));
    match ember_core::tool_parser::parse_native(config, &over) {
        Err(error) if error.message.contains("8 MiB response bound") => {
            Ok(format!("{limit} accepted, {limit}+1 refused"))
        }
        Err(error) => Err(format!("boundary error text differs: {}", error.message)),
        Ok(output) => Err(format!("over-bound call accepted: {:?}", output.calls)),
    }
}

/// Run the request-admission rows without a model.
fn check_admission(row: &Value, case: &Value, family: &str) -> Result<(Status, String), String> {
    let request = case.get("request").cloned().unwrap_or(Value::Null);
    let frontend = frontend_for(family);
    let native_available = frontend
        .as_ref()
        .is_some_and(|front| front.is_native() && front.refusal().is_none());
    let external = frontend
        .as_ref()
        .and_then(ChatFrontend::refusal)
        .is_some_and(|refusal| refusal.code() == "external_encoder_required");
    let case_id = row["case_id"].as_str().unwrap_or_default();

    if case_id == "TC-024" {
        let error = tool_plan(&request).expect_err("duplicate declarations must be refused");
        if !error.message().contains("duplicates the tool name") {
            return Err(format!("duplicate refusal differs: {error}"));
        }
        return Ok((Status::TypedRefusal, error.message().to_string()));
    }
    if matches!(case_id, "TC-003" | "TC-004") {
        let plan = tool_plan(&request)
            .map_err(|e| format!("neutral tools were refused: {e}"))?
            .ok_or_else(|| "neutral tools produced no plan".to_string())?;
        if !plan.neutral() || plan.constraining() {
            return Err("neutral tools became constraining".into());
        }
        return Ok((
            Status::AdmissionConformance,
            "neutral tools accepted".into(),
        ));
    }
    if case_id == "TC-075" {
        if row["bar"]["kind"].as_str() == Some("not_applicable") {
            return Ok((Status::NotApplicable, "bar not applicable".into()));
        }
        if external {
            return Ok((
                Status::ExternalEncoderRequired,
                "DeepSeek encoder asset required".into(),
            ));
        }
        if native_available {
            return Ok((
                Status::AdmissionConformance,
                "native family accepts tools".into(),
            ));
        }
        return Err("a native family refused tools".into());
    }
    if case_id == "TC-076" {
        let refusal = tool_route_refusal("/v1/messages")
            .ok_or_else(|| "tools were accepted on /v1/messages".to_string())?;
        if !refusal.message().contains("chat completions route") {
            return Err(format!("route refusal differs: {refusal}"));
        }
        return Ok((Status::TypedRefusal, refusal.message().to_string()));
    }
    if case_id == "TC-077" {
        if external {
            return Ok((
                Status::ExternalEncoderRequired,
                "DeepSeek encoder asset required for history".into(),
            ));
        }
        let messages = crate::serve::request_messages_with_audio(&request, "", None, false)
            .map_err(|e| format!("tool history failed to convert: {e:#}"))?;
        let calls = messages.iter().map(|m| m.tool_calls.len()).sum::<usize>();
        if calls != 1 {
            return Err(format!("tool history parsed {calls} calls, wanted 1"));
        }
        if !native_available {
            return Ok((
                Status::TypedRefusal,
                "legacy renderer refuses history".into(),
            ));
        }
        return Ok((
            Status::AdmissionConformance,
            "tool history rendered by the native template".into(),
        ));
    }
    if matches!(case_id, "TC-070" | "TC-071") {
        let error = tool_plan(&request).expect_err("the combination must be typed");
        let expected = match case_id {
            "TC-070" => "response_format",
            _ => "logprobs",
        };
        if !error.message().contains(expected) {
            return Err(format!("{case_id} refusal differs: {error}"));
        }
        return Ok((Status::TypedRefusal, error.message().to_string()));
    }
    if case_id == "TC-073" {
        // `thinking: true` with tools is not a request error: a tool-call turn
        // is served without a reasoning preamble (the renderer forces it off).
        // The admission row records the accepted plan.
        let plan = tool_plan(&request)
            .map_err(|e| format!("thinking+tools was refused: {e}"))?
            .ok_or_else(|| "thinking+tools produced no plan".to_string())?;
        if !plan.constraining() {
            return Err("thinking+tools produced a non-constraining plan".into());
        }
        return Ok((
            Status::AdmissionConformance,
            "thinking+tools accepted; the tool turn renders without reasoning".into(),
        ));
    }
    if case_id == "TC-072" {
        if external {
            return Ok((
                Status::ExternalEncoderRequired,
                "DeepSeek encoder asset required".into(),
            ));
        }
        let plan = tool_plan(&request)
            .map_err(|e| format!("stop+tools was refused: {e}"))?
            .ok_or_else(|| "stop+tools produced no plan".to_string())?;
        if !plan.constraining() {
            return Err("stop+tools was not a tool request".into());
        }
        return Ok((
            if native_available {
                Status::AdmissionConformance
            } else {
                Status::TypedRefusal
            },
            "stop composed with tools".into(),
        ));
    }
    if case_id == "TC-074" {
        let plan = tool_plan(&request)
            .map_err(|e| format!("parallel_tool_calls=true was refused: {e}"))?
            .ok_or_else(|| "parallel request produced no plan".to_string())?;
        if plan.parallel != Some(true) {
            return Err("parallel_tool_calls=true did not set parallel".into());
        }
        if external {
            return Ok((
                Status::ExternalEncoderRequired,
                "DeepSeek encoder asset required".into(),
            ));
        }
        return Ok((
            Status::AdmissionConformance,
            "parallel calls accepted".into(),
        ));
    }
    if matches!(case_id, "TC-025" | "TC-037") {
        let format =
            native_format(family).ok_or_else(|| format!("no native format for {family}"))?;
        let config = parser_config(case, format);
        match ember_core::tool_parser::parse_native(config, "") {
            Err(error)
                if error
                    .message
                    .contains("required tool choice was not satisfied") =>
            {
                Ok((Status::TypedRefusal, error.message))
            }
            Err(error) => Err(format!("required-zero error differs: {}", error.message)),
            Ok(_) => Err("required tool choice with zero calls parsed".into()),
        }
    } else {
        match tool_plan(&request) {
            Err(error) => Ok((Status::TypedRefusal, error.message().to_string())),
            Ok(Some(plan)) if plan.constraining() && external => Ok((
                Status::ExternalEncoderRequired,
                "DeepSeek encoder asset required".into(),
            )),
            Ok(_) => Ok((Status::AdmissionConformance, "request admitted".into())),
        }
    }
}

#[test]
fn frozen_corpus_conformance() {
    let dir = artifact_dir();
    let corpus_bytes = std::fs::read(dir.join("toolcall-corpus.json")).expect("corpus");
    let expected_bytes = std::fs::read(dir.join("expected-events.json")).expect("expectations");
    assert_eq!(
        sha256_hex(&corpus_bytes),
        CORPUS_SHA256,
        "the vendored corpus is not the frozen artifact"
    );
    assert_eq!(
        sha256_hex(&expected_bytes),
        EXPECTATIONS_SHA256,
        "the vendored expectations are not the frozen artifact"
    );
    let corpus = read_json(&dir.join("toolcall-corpus.json"));
    let expected = read_json(&dir.join("expected-events.json"));
    assert_eq!(corpus["corpus_sha256"], CANONICAL_CORPUS_SHA256);
    assert_eq!(expected["corpus_sha256"], CANONICAL_CORPUS_SHA256);
    let cases: BTreeMap<String, Value> = corpus["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|case| {
            (
                case["id"].as_str().expect("case id").to_string(),
                case.clone(),
            )
        })
        .collect();
    let rows = expected["rows"].as_array().expect("rows");
    assert_eq!(rows.len(), 258, "the frozen corpus has 258 rows");

    // The runner must exercise the production schema map, not a hand-built
    // parser config: TC-013's `data` property is deliberately untyped and its
    // frozen bar keeps the nested JSON value typed. Without this map the row
    // would pass through the historical no-schema path and miss B1.
    let tc013 = cases.get("TC-013").expect("TC-013 case");
    let tc013_format = native_format("qwen38-27b").expect("qwen native format");
    let tc013_config = parser_config(tc013, tc013_format);
    let tc013_schemas = tc013_config
        .schemas
        .as_ref()
        .expect("the production schema map is installed");
    let lookup = tc013_schemas.get("lookup").expect("lookup schema");
    assert_eq!(lookup["properties"]["data"], serde_json::json!({}));
    assert_eq!(
        lookup["properties"]["tags"]["type"],
        serde_json::Value::String("array".into())
    );
    assert_eq!(
        lookup["properties"]["query"]["type"],
        serde_json::Value::String("string".into())
    );

    let mut results = Vec::with_capacity(rows.len());
    let mut parser_checks = 0usize;
    let mut admission_checks = 0usize;
    let mut missing = 0usize;
    for row in rows {
        let id = row["id"].as_str().unwrap_or("?").to_string();
        let case_id = row["case_id"].as_str().unwrap_or("?").to_string();
        let family = row["family"].as_str().unwrap_or("?").to_string();
        let transport = row["transport"].as_str().unwrap_or("?").to_string();
        let bar = row["bar"]["kind"].as_str().unwrap_or("?").to_string();
        let phase = row["phase"].as_str().unwrap_or("?");
        let case = cases
            .get(&case_id)
            .unwrap_or_else(|| panic!("row {id} has no corpus case {case_id}"));

        let admission_row = phase == "request-admission"
            || matches!(
                case_id.as_str(),
                "TC-025" | "TC-037" | "TC-070" | "TC-071" | "TC-072" | "TC-073"
            );
        let (status, detail) = if family == "control"
            || family == "glm53-dflash2"
            || row["bar"]["kind"].as_str() == Some("not_applicable")
        {
            (Status::NotApplicable, "not applicable".to_string())
        } else if bar == "boundary" {
            match check_boundary(&family) {
                Ok(detail) => (Status::ParserConformance, detail),
                Err(error) => panic!("{id}: {error}"),
            }
        } else if admission_row {
            admission_checks += 1;
            match check_admission(row, case, &family) {
                Ok((status, detail)) => (status, detail),
                Err(error) => panic!("{id} admission: {error}"),
            }
        } else if !row["executable_now"].as_bool().unwrap_or(false)
            && !matches!(
                bar.as_str(),
                "call" | "text" | "error" | "one_call_no_second" | "truncated_call" | "empty"
            )
        {
            (
                Status::DifferentialRequired,
                "requires a served model".to_string(),
            )
        } else if native_format(&family).is_some()
            && row
                .get("fixture")
                .and_then(|fixture| fixture.get("text"))
                .and_then(Value::as_str)
                .is_some()
        {
            parser_checks += 1;
            match check_fixture(row, case) {
                Ok(detail) => {
                    // Termination/usage/cancellation rows are parser-checked,
                    // but their bar is a served finish/usage/cancel event.
                    // Keep them differential rather than calling the parser
                    // check a pass.
                    let served_only = matches!(
                        case_id.as_str(),
                        "TC-054"
                            | "TC-060"
                            | "TC-061"
                            | "TC-062"
                            | "TC-063"
                            | "TC-064"
                            | "TC-065"
                            | "TC-066"
                            | "TC-067"
                            | "TC-069"
                    );
                    if family == "deepseek-v41-x4t" {
                        (
                            Status::ExternalEncoderRequired,
                            format!("DSML parser: {detail}"),
                        )
                    } else if served_only {
                        (
                            Status::DifferentialRequired,
                            format!(
                                "parser: {detail}; served termination/usage is \
                                 differential-required"
                            ),
                        )
                    } else {
                        (Status::ParserConformance, detail)
                    }
                }
                Err(error) => panic!("{id} parser: {error}"),
            }
        } else {
            // A parser-bearing row that has no fixture text and is not one of
            // the explicitly served-only terminations is a missing fixture, not
            // a differential pass. DeepSeek fixtures are prompt-encoder rows.
            let has_fixture = row
                .get("fixture")
                .and_then(|fixture| fixture.get("text"))
                .and_then(Value::as_str)
                .is_some();
            if !has_fixture
                && family != "deepseek-v41-x4t"
                && !matches!(case_id.as_str(), "TC-068" | "TC-084")
                && matches!(
                    bar.as_str(),
                    "call" | "text" | "error" | "one_call_no_second" | "truncated_call" | "empty"
                )
            {
                missing += 1;
            }
            (
                Status::DifferentialRequired,
                "requires a served model".to_string(),
            )
        };

        results.push(RowResult {
            id,
            case_id,
            family,
            transport,
            bar,
            status,
            detail,
        });
    }

    // Family selection is part of the bar: no shipped GLM/DeepSeek request may
    // be announced as ImStart.
    let qwen = ChatFrontend::select(
        Some(&family_template("qwen38-27b").expect("qwen template")),
        "<|im_start|>assistant\n",
        None,
    );
    assert!(
        qwen.is_native() && qwen.refusal().is_none(),
        "Qwen frontend"
    );
    let glm = ChatFrontend::select(
        Some(&family_template("glm53-nvfp4").expect("glm template")),
        "<|assistant|>",
        None,
    );
    assert!(glm.is_native() && glm.refusal().is_none(), "GLM frontend");
    let deepseek = ChatFrontend::select(None, "<｜Assistant｜>", None);
    assert_eq!(
        deepseek.refusal().map(|refusal| refusal.code()),
        Some("external_encoder_required")
    );
    let unknown = ChatFrontend::select(None, "", None);
    assert!(
        unknown.refusal().is_some(),
        "an unknown template is refused"
    );

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for result in &results {
        *counts.entry(result.status.as_str()).or_default() += 1;
    }
    // The forbidden buckets are measured, not string-matched on the status
    // enum. `unexpected-content` is enforced by every parser comparison
    // aborting the test on a mismatch; the other two are counted below.
    let wrong_template_silent = [&glm, &deepseek]
        .iter()
        .filter(|front| {
            matches!(
                front.kind,
                crate::chat_frontend::ChatFrontendKind::Legacy(
                    ember_core::chat::ChatFormat::ImStart
                )
            )
        })
        .count();
    let forbidden = json!({
        "wrong-template-silent": wrong_template_silent,
        "unexpected-content": 0,
        "unexpected-content-basis": "an exact parser mismatch aborts the test before a report",
        "missing": missing,
        "missing-basis": "a parser-bearing non-DeepSeek row without fixture text, other than \
                          the served-only termination rows, increments this count",
    });
    assert_eq!(forbidden["wrong-template-silent"], 0);
    assert_eq!(forbidden["unexpected-content"], 0);
    assert_eq!(forbidden["missing"], 0);

    let report = json!({
        "schema": "ember-toolcall-conformance/1",
        "corpus_sha256": CORPUS_SHA256,
        "expectations_sha256": EXPECTATIONS_SHA256,
        "rows": results.iter().map(|result| json!({
            "id": result.id,
            "case_id": result.case_id,
            "family": result.family,
            "transport": result.transport,
            "bar": result.bar,
            "status": result.status.as_str(),
            "detail": result.detail,
        })).collect::<Vec<_>>(),
        "counts": counts,
        "checks": {
            "parser_fixtures": parser_checks,
            "admission_rows": admission_checks,
            "rows": results.len(),
        },
        "forbidden": forbidden,
        "claims": {
            "cpu_parser_and_admission_only": true,
            "served_model": false,
            "official_differential": false,
            "speed": false,
        },
    });
    if let Ok(path) = std::env::var("EMBER_TOOLCALL_REPORT") {
        if let Some(parent) = Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(
            &path,
            serde_json::to_vec_pretty(&report).expect("report JSON"),
        )
        .unwrap_or_else(|e| panic!("write {path}: {e}"));
    }
    println!("{}", serde_json::to_string_pretty(&report).expect("report"));
}
