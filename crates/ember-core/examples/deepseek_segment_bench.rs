//! CPU A/B on recorded plain message fields; no DSML render or model load.
//! From the repository root:
//! python3 tools/agent-replay/tokenizer_segments.py > /tmp/segments.json
//! EMBER_TOKENIZER_THREADS=1 cargo run --locked --release -p ember-core \
//!   --example deepseek_segment_bench -- /tmp/segments.json 12
use anyhow::{ensure, Context, Result};
use ember_core::Tokenizer;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

fn bench(name: &str, tokenizer: &Tokenizer, texts: &[String], rounds: usize) -> Result<()> {
    ensure!(!texts.is_empty(), "empty {name} corpus");
    let bytes: usize = texts.iter().map(String::len).sum();
    let mut ids = 0;
    let mut edges = 0;
    let mut digest = Sha256::new();
    // Untimed warm pass. Frame each segment's input length, ID vector, and
    // edge vector so a shifted boundary cannot disappear into the next one.
    for text in texts {
        let output = tokenizer.encode_prompt_with_edges(text, &[])?;
        ids += output.ids.len();
        edges += output.edges.len();
        digest.update((text.len() as u64).to_le_bytes());
        digest.update((output.ids.len() as u64).to_le_bytes());
        for id in output.ids {
            digest.update(id.to_le_bytes());
        }
        digest.update((output.edges.len() as u64).to_le_bytes());
        for (byte, token) in output.edges {
            digest.update((byte as u64).to_le_bytes());
            digest.update((token as u64).to_le_bytes());
        }
    }
    let start = Instant::now();
    for _ in 0..rounds {
        for text in texts {
            black_box(tokenizer.encode_prompt_with_edges(black_box(text), &[])?);
        }
    }
    let ns = start.elapsed().as_nanos();
    println!(
        "group={name} segments={} bytes={bytes} ids={ids} edges={edges} sha256={:x} rounds={rounds} total_ns={ns} ns_per_byte={:.3}",
        texts.len(), digest.finalize(), ns as f64 / rounds as f64 / bytes as f64,
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .context("usage: deepseek_segment_bench segments.json [rounds]")?;
    let rounds = args
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(12);
    ensure!(
        rounds > 0 && args.next().is_none(),
        "expected positive rounds and no extra arguments"
    );
    let inputs: Vec<String> = serde_json::from_reader(File::open(path)?)?;
    let (ascii, mixed): (Vec<_>, Vec<_>) = inputs.into_iter().partition(|s| s.is_ascii());
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/deepseek-recipe/tokenizer.json.zst");
    let tokenizer = Tokenizer::from_json(&zstd::stream::decode_all(File::open(fixture)?)?)?;
    bench("mixed", &tokenizer, &mixed, rounds)?;
    bench("ascii", &tokenizer, &ascii, rounds)
}
