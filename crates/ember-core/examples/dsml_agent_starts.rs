//! CPU-only full DSML renders of the 64 recorded session starts, in session order.
//! From the repo root: cargo run --release -p ember-core --example dsml_agent_starts
use anyhow::{ensure, Context, Result};
use ember_core::dsml::{DsmlEncoder, RenderedPrompt};
use ember_core::{Message, RenderOptions};
use flate2::read::GzDecoder;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

struct Start {
    messages: Vec<Message>,
    tools: Vec<Value>,
    opts: RenderOptions,
}

fn load(dir: &Path, n: usize) -> Result<Start> {
    let id = format!("real-{n:02}");
    let file = File::open(dir.join(format!("{id}.json.gz")))?;
    let mut bytes = Vec::new();
    GzDecoder::new(file).read_to_end(&mut bytes)?;
    let mut trace: Value = serde_json::from_slice(&bytes)?;
    ensure!(trace["id"] == id && trace["source"]["turn_range"][0] == 0);
    let mut messages = Vec::new();
    for m in trace["turns"][0]["messages"]
        .as_array()
        .context("messages")?
    {
        ensure!(m.as_object().is_some_and(|obj| obj.len() == 2));
        messages.push(match m["role"].as_str() {
            Some("system") => Message::system(m["content"].as_str().context("system text")?),
            Some("user") => {
                // OfficialDsv41 request lowering separates text blocks with two newlines.
                let mut texts = Vec::new();
                for part in m["content"].as_array().context("user parts")? {
                    ensure!(part["type"] == "text");
                    texts.push(part["text"].as_str().context("part text")?);
                }
                Message::user(texts.join("\n\n"))
            }
            _ => anyhow::bail!("unexpected first-turn role in {id}"),
        });
    }
    let req = &mut trace["request"];
    ensure!(req.as_object().is_some_and(|obj| obj.len() == 3));
    let tools = std::mem::take(req["tools"].as_array_mut().context("tools")?);
    ensure!(tools.len() == 11 && req["thinking"]["type"] == "enabled");
    let opts = RenderOptions {
        enable_thinking: Some(true),
        reasoning_effort: Some(req["reasoning_effort"].as_str().context("effort")?.into()),
        ..Default::default()
    };
    Ok(Start {
        messages,
        tools,
        opts,
    })
}

// Lengths and offsets are little-endian u64; MAX cannot be a prompt offset.
fn digest(hash: &mut Sha256, prompt: &RenderedPrompt) {
    let RenderedPrompt {
        text,
        special_ranges,
        replay_end,
        leading_system_end,
        shared_context_end: _,
        continues_marker,
    } = prompt;
    hash.update((text.len() as u64).to_le_bytes());
    hash.update(text.as_bytes());
    hash.update((special_ranges.len() as u64).to_le_bytes());
    for range in special_ranges {
        hash.update((range.start as u64).to_le_bytes());
        hash.update((range.end as u64).to_le_bytes());
    }
    for end in [replay_end, leading_system_end] {
        hash.update(end.map_or(u64::MAX, |n| n as u64).to_le_bytes());
    }
    hash.update([u8::from(*continues_marker)]);
}

fn main() -> Result<()> {
    let dir = Path::new("tools/agent-replay/traces");
    let starts = (1..=64).map(|n| load(dir, n)).collect::<Result<Vec<_>>>()?;
    let encoder = DsmlEncoder::from_builtin_asset();
    let mut expected = None;
    let mut samples = Vec::new();
    for pass in 0..=16 {
        let mut hash = Sha256::new();
        for start in &starts {
            let begin = Instant::now();
            let result = encoder.render_prompt(&start.messages, Some(&start.tools), &start.opts);
            let elapsed = begin.elapsed();
            if pass > 0 {
                samples.push(elapsed);
            }
            digest(&mut hash, &result?);
        }
        let actual = hash.finalize();
        ensure!(expected.get_or_insert(actual) == &actual, "digest changed");
    }
    samples.sort_unstable();
    let mid = samples.len() / 2;
    let median_us = (samples[mid - 1] + samples[mid]).as_secs_f64() * 500_000.;
    println!(
        "cases={} renders={} median_us={median_us:.3} sha256={}",
        starts.len(),
        samples.len(),
        hex::encode(expected.unwrap())
    );
    Ok(())
}
