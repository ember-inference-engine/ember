//! CPU-only P8 mask replay. Pass the signed tokenizer.json or the checked-in
//! deepseek-recipe tokenizer.json.zst, and real-03.json.gz.
//! The trace has published calls, not generated token IDs or draft proposals:
//! reconstruct just the DSML call blocks and use the next seven actual tokens
//! as accepted drafts, followed by a bonus. No prompts, reasoning, or GPU work.
use anyhow::{ensure, Context, Result};
use ember_core::tool_parser::{
    DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig, DSML_MAX_CALL_BYTES,
};
use ember_core::Tokenizer;
use flate2::read::GzDecoder;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::fs::File;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

const WIDTH: usize = 8;
const WORDS: usize = 4040;

struct Frame {
    ids: Vec<u32>,
    // True only when all eight mask positions lie within the same raw value.
    value_windows: Vec<bool>,
}

fn load_trace(path: &Path, tokenizer: &Tokenizer) -> Result<(ParserConfig, Vec<Frame>)> {
    let trace: Value = serde_json::from_reader(GzDecoder::new(File::open(path)?))?;
    ensure!(trace["id"] == "real-03", "expected real-03 trace");
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    let mut names = Vec::new();
    let mut schemas = Map::new();
    for tool in trace["request"]["tools"]
        .as_array()
        .context("missing tools")?
    {
        let function = &tool["function"];
        let name = function["name"].as_str().context("missing tool name")?;
        names.push(name.to_owned());
        schemas.insert(
            name.to_owned(),
            function
                .get("parameters")
                .context("missing schema")?
                .clone(),
        );
    }
    config.declared_tools = Some(names);
    config.schemas = Some(schemas.into());
    config.reject_duplicate_parameters = true;
    config.max_call_bytes = Some(DSML_MAX_CALL_BYTES);

    // Request histories are cumulative. The final request has each preceding
    // assistant response exactly once; real-03's final response is not a call.
    let history = trace["turns"]
        .as_array()
        .and_then(|t| t.last())
        .context("missing last turn")?;
    let mut frames = Vec::new();
    let mut call_count = 0;
    for message in history["messages"].as_array().context("missing history")? {
        if message["role"] != "assistant" {
            continue;
        }
        let calls = message["tool_calls"]
            .as_array()
            .context("missing recorded calls")?;
        let mut text = String::from("\n\n<｜DSML｜ calls>\n");
        let mut values = Vec::new();
        for call in calls {
            let function = &call["function"];
            let name = function["name"].as_str().context("missing function name")?;
            writeln!(text, "<｜DSML｜ invoke name=\"{name}\">")?;
            // preserve_order is enabled on workspace serde_json. All recorded
            // values in this fixture are strings, including the long file body.
            let args: Map<String, Value> = serde_json::from_str(
                function["arguments"]
                    .as_str()
                    .context("missing function arguments")?,
            )?;
            for (key, value) in args {
                write!(text, "<｜DSML｜ parameter name=\"{key}\" string=\"true\">")?;
                let start = text.len();
                text.push_str(
                    value
                        .as_str()
                        .context("expected a real-03 string argument")?,
                );
                values.push(start..text.len());
                text.push_str("</｜DSML｜ parameter>\n");
            }
            text.push_str("</｜DSML｜ invoke>\n");
            call_count += 1;
        }
        text.push_str("</｜DSML｜ calls>");
        let ids = tokenizer.encode(&text)?;
        let mut offset = 0;
        let mut value_windows = Vec::new();
        for window in ids.chunks(WIDTH) {
            let start = offset;
            let mut bonus_start = start;
            for &id in window {
                let bytes = tokenizer
                    .token_bytes_slice(id)
                    .context("missing token bytes")?;
                ensure!(
                    text.as_bytes()[offset..].starts_with(bytes),
                    "tokenization lost frame bytes"
                );
                bonus_start = offset;
                offset += bytes.len();
            }
            value_windows.push(
                window.len() == WIDTH
                    && values
                        .iter()
                        .any(|v| v.start <= start && bonus_start <= v.end),
            );
        }
        ensure!(offset == text.len(), "incomplete frame encoding");
        frames.push(Frame { ids, value_windows });
    }
    ensure!(
        frames.len() == 7 && call_count == 11,
        "incomplete real-03 calls"
    );
    Ok((config, frames))
}

// Each frame starts with a fresh live parser; speculative state is never
// committed. Both passes use exactly the same window and commit sequence.
fn replay(
    config: &ParserConfig,
    frames: &[Frame],
    vocab: &DsmlMaskVocabulary<&Tokenizer>,
    stops: &[u32],
    mut observe: impl FnMut(&[u32], &[u32], bool, Duration) -> Result<()>,
) -> Result<()> {
    let mut rows = vec![0; WIDTH * WORDS];
    for frame in frames {
        let mut live = NativeParser::new(config.clone());
        let mut tail = Vec::new();
        for (window, &in_value) in frame.ids.chunks(WIDTH).zip(&frame.value_windows) {
            let active = &mut rows[..window.len() * WORDS];
            let drafts = &window[..window.len() - 1];
            let before = Instant::now();
            vocab
                .write_draft_masks(&live, &tail, stops, drafts, active, WORDS)
                .map_err(|e| anyhow::anyhow!(e.message))?;
            black_box(&*active);
            let elapsed = before.elapsed();
            observe(active, window, in_value, elapsed)?;
            for &id in window {
                vocab
                    .advance_token(&mut live, &mut tail, id)
                    .map_err(|e| anyhow::anyhow!(e.message))?;
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let tokenizer_path = args.next().context("expected tokenizer.json")?;
    let trace_path = args.next().context("expected real-03.json.gz")?;
    ensure!(
        args.next().is_none(),
        "expected tokenizer and trace paths only"
    );
    let bytes = if Path::new(&tokenizer_path)
        .extension()
        .is_some_and(|ext| ext == "zst")
    {
        zstd::stream::decode_all(File::open(tokenizer_path)?)?
    } else {
        std::fs::read(tokenizer_path)?
    };
    let tokenizer_sha = hex::encode(Sha256::digest(&bytes));
    let asset = match tokenizer_sha.as_str() {
        "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b" => "signed",
        "00305388051e68353160b3aac20c23b43654205e1f495b3d7dd9d7c4daabd8c5" => "recipe-fixture",
        _ => anyhow::bail!("expected signed V4.1 or decompressed deepseek-recipe tokenizer"),
    };
    let tokenizer = Tokenizer::from_json(&bytes)?;
    let stops = tokenizer.encode("<｜end▁of▁sentence｜>")?;
    ensure!(
        stops.len() == 1 && tokenizer.is_special(stops[0]),
        "expected a single EOS ID"
    );
    let (config, frames) = load_trace(Path::new(&trace_path), &tokenizer)?;
    let vocab = DsmlMaskVocabulary::new(&tokenizer);

    // Untimed warmup/checksum pass covers *every* little-endian mask word,
    // including padding and bonus rows, not just bits for the actual tokens.
    let mut hash = Sha256::new();
    let mut le = vec![0u8; WIDTH * WORDS * 4];
    replay(&config, &frames, &vocab, &stops, |rows, window, _, _| {
        for (&id, row) in window.iter().zip(rows.chunks_exact(WORDS)) {
            ensure!(
                row[id as usize / 32] & (1 << (id % 32)) != 0,
                "recorded token {id} vetoed"
            );
        }
        let bytes = &mut le[..std::mem::size_of_val(rows)];
        for (&word, dest) in rows.iter().zip(bytes.chunks_exact_mut(4)) {
            dest.copy_from_slice(&word.to_le_bytes());
        }
        hash.update(bytes);
        Ok(())
    })?;
    let checksum = hex::encode(hash.finalize());
    let mut mask = Duration::ZERO;
    let mut value_mask = Duration::ZERO;
    let mut value_windows = 0;
    let mut windows = 0;
    let start = Instant::now();
    replay(
        &config,
        &frames,
        &vocab,
        &stops,
        |_, _, in_value, elapsed| {
            windows += 1;
            mask += elapsed;
            if in_value {
                value_windows += 1;
                value_mask += elapsed;
            }
            Ok(())
        },
    )?;
    let total = start.elapsed();
    println!("tokenizer={asset} tokenizer_sha256={tokenizer_sha}");
    println!(
        "frames={} rows={} windows={windows} value_windows={value_windows} rows_sha256={checksum}",
        frames.len(),
        frames.iter().map(|f| f.ids.len()).sum::<usize>()
    );
    println!(
        "replay_us={} mask_us={} value_mask_us={}",
        total.as_micros(),
        mask.as_micros(),
        value_mask.as_micros()
    );
    Ok(())
}
