//! Local P8 qualification helper. Stdout is reserved for protocol frames.
use anyhow::{ensure, Context, Result};
use ember_core::tool_parser::{
    parse_native_tokens, DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig,
};
use ember_core::Tokenizer;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::{self, BufRead, Write};
use std::sync::Arc;

const WORDS: usize = 4040;
const MAX_DRAFTS: usize = 7;

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Command {
    Reset {
        reset: bool,
        tool: Option<String>,
        starts_in_tool_calls: bool,
        stop_ids: Vec<u32>,
        words: usize,
    },
    Round {
        committed: Vec<u32>,
        drafts: Vec<u32>,
    },
    Inspect {
        completion: Vec<u32>,
        tool: String,
    },
}

fn named_call(name: String) -> ParserConfig {
    let mut config = ParserConfig::new(NativeToolFormat::Dsml {
        tag_separator: " ".into(),
    });
    config.declared_tools = Some(vec![name.clone()]);
    config.selected_tool = Some(name);
    config.require_call = true;
    config.starts_in_tool_calls = true;
    config.reject_duplicate_parameters = true;
    config
}

// An empty image means no preceding reply: even a zero-draft round has one row.
fn encode_span<'a>(wire: &'a mut [u8], previous: &mut Vec<u32>, active: &[u32]) -> &'a [u8] {
    let (start, end) = if previous.len() != active.len() {
        (0, active.len())
    } else if let Some(first) = active.iter().zip(previous.iter()).position(|(a, b)| a != b) {
        let trailing = active[first + 1..]
            .iter()
            .zip(&previous[first + 1..])
            .rev()
            .take_while(|(a, b)| a == b)
            .count();
        (first, active.len() - trailing)
    } else {
        (0, 0)
    };
    let patch = &active[start..end];
    let frame = &mut wire[..12 + patch.len() * 4];
    let (header, payload) = frame.split_at_mut(12);
    let sizes = [active.len(), start, patch.len()];
    for (dst, n) in header.chunks_exact_mut(4).zip(sizes) {
        dst.copy_from_slice(&((n * 4) as u32).to_le_bytes());
    }
    for (dst, &word) in payload.chunks_exact_mut(4).zip(patch) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    if previous.len() != active.len() {
        previous.clear();
        previous.extend_from_slice(active);
    } else {
        previous[start..end].copy_from_slice(&active[start..end]);
    }
    frame
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().context("expected tokenizer.json path")?;
    ensure!(args.next().is_none(), "expected only tokenizer.json path");
    let tokenizer = {
        let bytes = std::fs::read(path)?;
        ensure!(
            hex::encode(Sha256::digest(&bytes))
                == "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
            "expected signed P8 frontend tokenizer"
        );
        Arc::new(Tokenizer::from_json(&bytes)?)
    };
    ensure!(
        tokenizer.id_bound() <= WORDS * 32,
        "tokenizer exceeds P8 row width"
    );
    let vocabulary = DsmlMaskVocabulary::new(Arc::clone(&tokenizer));
    let validate = |id: u32| -> Result<()> {
        ensure!(
            (id as usize) < tokenizer.id_bound()
                && (tokenizer.is_special(id) || tokenizer.token_bytes_slice(id).is_some()),
            "invalid token id {id}"
        );
        Ok(())
    };
    let mut session = None;
    let mut tail = Vec::new();
    let mut rows = vec![0u32; (MAX_DRAFTS + 1) * WORDS];
    let mut previous = Vec::with_capacity(rows.len());
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut wire = vec![0; rows.len() * 4 + 12];
    let mut line = String::new();
    loop {
        line.clear();
        if input.read_line(&mut line)? == 0 {
            break;
        }
        match serde_json::from_str(&line).context("invalid P8 command")? {
            Command::Reset {
                reset,
                tool,
                starts_in_tool_calls,
                stop_ids,
                words,
            } => {
                ensure!(
                    reset && words == WORDS,
                    "expected reset=true and words={WORDS}"
                );
                ensure!(
                    tool.is_some() == starts_in_tool_calls,
                    "tool and parser start mode disagree"
                );
                stop_ids.iter().copied().try_for_each(validate)?;
                let parser = tool.map(|name| NativeParser::new(named_call(name)));
                session = Some((parser, stop_ids));
                tail.clear();
                previous.clear();
                output.write_all(b"p8-span-v1\n")?;
            }
            Command::Round { committed, drafts } => {
                let (parser, stops) = session.as_mut().context("round before reset")?;
                ensure!(drafts.len() <= MAX_DRAFTS, "too many P8 drafts");
                committed
                    .iter()
                    .chain(&drafts)
                    .copied()
                    .try_for_each(validate)?;
                if let Some(live) = parser.as_mut() {
                    for id in committed {
                        if vocabulary.advance_token(live, &mut tail, id).is_err() {
                            // As in serving, a failed committed parser no longer constrains P.
                            *parser = None;
                            tail.clear();
                            break;
                        }
                    }
                }
                let active = &mut rows[..(drafts.len() + 1) * WORDS];
                if let Some(live) = parser.as_ref() {
                    vocabulary
                        .write_draft_masks(live, &tail, stops, &drafts, active, WORDS)
                        .map_err(|e| anyhow::anyhow!(e.message))?;
                } else {
                    active.fill(u32::MAX);
                }
                output.write_all(encode_span(&mut wire, &mut previous, active))?;
            }
            Command::Inspect { completion, tool } => {
                // Replay both arms after stopping the request clock. Inspect the
                // whole completion, including the last verifier's bonus token.
                let result = match parse_native_tokens(named_call(tool), &tokenizer, &completion) {
                    Ok(out) => serde_json::json!({
                        "parsed_calls": out.calls.len(),
                        "tool_parse_error": null,
                        "tool_anomaly": out.anomaly.map(|a| format!("{a:?}")),
                    }),
                    Err(error) => serde_json::json!({
                        "parsed_calls": 0, "tool_parse_error": error.message,
                        "tool_anomaly": null,
                    }),
                };
                writeln!(output, "{result}")?;
            }
        }
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_track_only_the_last_active_reply() {
        let mut previous = Vec::new();
        let frame = |previous: &mut Vec<u32>, active: &[u32]| {
            let mut wire = vec![0; active.len() * 4 + 12];
            encode_span(&mut wire, previous, active)
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let all = u32::MAX;
        assert_eq!(frame(&mut previous, &[0]), [4, 0, 4, 0]);
        assert_eq!(
            frame(&mut previous, &[all; 5]),
            [20, 0, 20, all, all, all, all, all]
        );
        assert_eq!(frame(&mut previous, &[all; 5]), [20, 0, 0]);
        assert_eq!(
            frame(&mut previous, &[all, 1, all, 2, all]),
            [20, 4, 12, 1, all, 2]
        );
        assert_eq!(frame(&mut previous, &[all; 5]), [20, 4, 12, all, all, all]);
        assert_eq!(frame(&mut previous, &[all]), [4, 0, 4, all]);
        previous.clear();
        assert_eq!(frame(&mut previous, &[all]), [4, 0, 4, all]);
    }
}
