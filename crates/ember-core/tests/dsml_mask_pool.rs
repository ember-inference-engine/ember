//! The packed DSML mask must never veto a recorded, schema-valid tool call.
//!
//! A false veto removes the token the model actually emitted from the sampler's
//! row, so the turn either truncates at that position or continues down a
//! different spelling. That is the accuracy cost the DP4-EP4 ladder measures as
//! invalid tool turns, and the mask producer changes often (`closed_keys`,
//! `dsml_gap`, the header-end indexes), so the property is pinned over the whole
//! committed agent replay pool rather than one fixture.
//!
//! Inputs are the recorded calls in `tools/agent-replay/traces`, rendered back
//! into the DSML wire spelling (string values `string="true"`, everything else
//! JSON with `string="false"`) and tokenized with the checked-in
//! `fixtures/deepseek-recipe/tokenizer.json.zst`. The drafts are the recorded
//! continuation itself, so the check is exact at every position; it is a
//! producer conformance check, not a sample of model drafts.
//!
//! Calls that omit a property their schema lists as required are excluded: the
//! mask deliberately vetoes an invoke close that would make a required key
//! unrecoverable, so their recorded close is not a legal continuation. This test
//! counts them and prints the split with `--nocapture`; it asserts only the
//! schema-valid ones.

use ember_core::tool_parser::{
    DraftMaskRows, DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig,
    DSML_MAX_CALL_BYTES,
};
use ember_core::Tokenizer;
use flate2::read::GzDecoder;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs::File;
use std::hint::black_box;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// The signed split-verifier width this checkout serves (`W = 8`, eight draft
/// rows plus the bonus row). Every window the producer sees is this shape.
const WIDTH: usize = 8;

static TOKENIZER: LazyLock<Tokenizer> = LazyLock::new(|| {
    let path = repo_path("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let file = File::open(&path).expect("the checked-in recipe tokenizer");
    let bytes = zstd::stream::decode_all(file).expect("zstd tokenizer");
    let tokenizer = Tokenizer::from_json(&bytes).expect("tokenizer json");
    eprintln!(
        "mask pool tokenizer sha256={} ids={}",
        hex::encode(Sha256::digest(&bytes)),
        tokenizer.id_bound()
    );
    tokenizer
});

struct Frame {
    ids: Vec<u32>,
    /// True when every call in the frame supplies all of its schema's
    /// `required` properties, i.e. the recorded call may legally close.
    schema_valid: bool,
    trace: usize,
    call: usize,
}

fn repo_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

fn render_config(trace: &Value) -> ParserConfig {
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    let mut names = Vec::new();
    let mut schemas = Map::new();
    for tool in trace["request"]["tools"].as_array().expect("trace tools") {
        let function = &tool["function"];
        let name = function["name"].as_str().expect("tool name").to_owned();
        names.push(name.clone());
        schemas.insert(
            name,
            function
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new())),
        );
    }
    config.declared_tools = Some(names);
    config.schemas = Some(schemas.into());
    config.reject_duplicate_parameters = true;
    config.max_call_bytes = Some(DSML_MAX_CALL_BYTES);
    config
}

/// Whether every property the call's schema requires is present. The mask
/// refuses a close that leaves a `required` key absent, so a recorded call that
/// omits one is not a false veto when its close row fails.
fn call_is_closeable(
    schemas: &serde_json::Map<String, Value>,
    name: &str,
    args: &Map<String, Value>,
) -> bool {
    let Some(required) = schemas
        .get(name)
        .and_then(|schema| schema.get("required"))
        .and_then(Value::as_array)
    else {
        return true;
    };
    required
        .iter()
        .filter_map(Value::as_str)
        .all(|key| args.contains_key(key))
}

fn load_frames(
    path: &Path,
    trace: &Value,
    config: &ParserConfig,
    trace_index: usize,
    tokenizer: &Tokenizer,
) -> Vec<Frame> {
    let schemas = config.schemas.as_ref().expect("schemas");
    let history = trace["turns"]
        .as_array()
        .and_then(|turns| turns.last())
        .expect("last turn")
        .get("messages")
        .and_then(Value::as_array)
        .expect("history");
    let mut frames = Vec::new();
    let mut call_index = 0usize;
    for message in history {
        if message["role"] != "assistant" {
            continue;
        }
        let calls = message["tool_calls"].as_array().expect("tool calls");
        if calls.is_empty() {
            continue;
        }
        // The recorded message opens the call block after its text; the two
        // newlines match the official decoder's section separator.
        let mut text = String::from("\n\n<｜DSML｜ calls>\n");
        let mut schema_valid = true;
        for call in calls {
            let function = &call["function"];
            let name = function["name"].as_str().expect("function name");
            writeln!(text, "<｜DSML｜ invoke name=\"{name}\">").expect("text");
            let args: Map<String, Value> =
                serde_json::from_str(function["arguments"].as_str().expect("arguments"))
                    .expect("argument object");
            if !call_is_closeable(schemas, name, &args) {
                schema_valid = false;
            }
            for (key, value) in args {
                if let Some(value) = value.as_str() {
                    write!(text, "<｜DSML｜ parameter name=\"{key}\" string=\"true\">")
                        .expect("text");
                    text.push_str(value);
                } else {
                    write!(text, "<｜DSML｜ parameter name=\"{key}\" string=\"false\">")
                        .expect("text");
                    text.push_str(&serde_json::to_string(&value).expect("json value"));
                }
                text.push_str("</｜DSML｜ parameter>\n");
            }
            text.push_str("</｜DSML｜ invoke>\n");
            call_index += 1;
        }
        text.push_str("</｜DSML｜ calls>");
        let ids = tokenizer.encode(&text).expect("encode frame");
        // Tokenization must be lossless or the position check is meaningless.
        let mut offset = 0;
        for &id in &ids {
            let piece = tokenizer.token_bytes_slice(id).expect("token bytes");
            assert!(
                text.as_bytes()[offset..].starts_with(piece),
                "{path:?}: token {id} does not reproduce the frame bytes"
            );
            offset += piece.len();
        }
        assert_eq!(offset, text.len(), "{path:?}: frame bytes lost");
        frames.push(Frame {
            ids,
            schema_valid,
            trace: trace_index,
            call: call_index,
        });
    }
    frames
}

#[test]
fn packed_dsml_mask_never_vetoes_a_recorded_schema_valid_call_token() {
    let tokenizer = &*TOKENIZER;
    let words = tokenizer.id_bound().div_ceil(32);
    let traces_dir = repo_path("../../tools/agent-replay/traces");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&traces_dir)
        .expect("the committed agent replay traces")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext == "gz"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no traces under {traces_dir:?}");

    let mut frames = Vec::new();
    let mut configs = Vec::new();
    for (index, path) in paths.iter().enumerate() {
        let mut bytes = Vec::new();
        GzDecoder::new(File::open(path).expect("trace file"))
            .read_to_end(&mut bytes)
            .expect("trace gzip");
        let trace: Value = serde_json::from_slice(&bytes).expect("trace json");
        let tools = trace["request"]["tools"].as_array();
        if tools.is_none_or(|tools| tools.is_empty()) {
            continue;
        }
        let config = render_config(&trace);
        frames.append(&mut load_frames(path, &trace, &config, index, tokenizer));
        configs.push((index, config));
    }
    assert!(
        frames.len() > 100,
        "trace pool shrank to {} call frames",
        frames.len()
    );

    let vocab = DsmlMaskVocabulary::new(tokenizer);
    let stops = tokenizer.encode("<｜end▁of▁sentence｜>").expect("stop id");
    assert_eq!(stops.len(), 1, "expected a single stop id");
    let mut rows = vec![0u32; WIDTH * words];

    let mut invalid_vetoes = 0usize;
    let mut windows = 0usize;
    let mut classes = [0usize; 3];
    let mut class_time = [Duration::ZERO; 3];
    let mut total = Duration::ZERO;

    for frame in &frames {
        let (_, config) = configs
            .iter()
            .find(|(index, _)| *index == frame.trace)
            .expect("trace config");
        let mut live = NativeParser::new(config.clone());
        let mut tail = Vec::new();
        for window in frame.ids.chunks(WIDTH) {
            let drafts = &window[..window.len() - 1];
            let active = &mut rows[..window.len() * words];
            let started = Instant::now();
            let class = vocab
                .prepare_draft_masks(&live, &tail, &stops, drafts, active, words)
                .expect("mask producer");
            class.materialize(active, words, &stops);
            black_box(&*active);
            let elapsed = started.elapsed();
            let class_index = match class {
                DraftMaskRows::AllOnes => 0,
                DraftMaskRows::StopsOnly(_) => 1,
                DraftMaskRows::Written => 2,
            };
            classes[class_index] += 1;
            class_time[class_index] += elapsed;
            total += elapsed;
            windows += 1;
            for (position, &id) in window.iter().enumerate() {
                let row = &active[position * words..(position + 1) * words];
                if row[id as usize / 32] & (1 << (id % 32)) != 0 {
                    continue;
                }
                if frame.schema_valid {
                    let piece =
                        String::from_utf8_lossy(tokenizer.token_bytes_slice(id).expect("bytes"));
                    panic!(
                        "packed mask vetoed recorded token {id} ({piece:?}) at trace {} \
                         call {} position {position}",
                        frame.trace, frame.call
                    );
                }
                invalid_vetoes += 1;
            }
            for &id in window {
                vocab
                    .advance_token(&mut live, &mut tail, id)
                    .expect("advance token");
            }
        }
    }

    let invalid_frames = frames.iter().filter(|frame| !frame.schema_valid).count();
    eprintln!(
        "mask pool traces={} frames={} windows={windows} invalid_frames={invalid_frames} \
         invalid_vetoes={invalid_vetoes}",
        paths.len(),
        frames.len(),
    );
    eprintln!(
        "mask pool written={} stops_only={} all_ones={} \
         written_us={:.2} stops_only_us={:.2} mean_us={:.2} total_us={}",
        classes[2],
        classes[1],
        classes[0],
        class_time[2].as_secs_f64() * 1e6 / classes[2].max(1) as f64,
        class_time[1].as_secs_f64() * 1e6 / classes[1].max(1) as f64,
        total.as_secs_f64() * 1e6 / windows.max(1) as f64,
        total.as_micros(),
    );

    // Non-vacuity: the pool must exercise the constrained path, not only
    // unconstrained windows, or the check would pass without reading a row.
    assert!(windows > 1_000, "only {windows} windows checked");
    assert!(
        classes[2] > 100,
        "only {} fully written windows: the pool no longer exercises the \
         header/name mask path",
        classes[2]
    );
}
