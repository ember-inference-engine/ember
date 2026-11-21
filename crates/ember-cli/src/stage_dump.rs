// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0
//
// Derived from `helios/src/model/stage_dump.rs` at commit 18b16e17
// (NVIDIA/flare-local-inference). Modified by The Ember Authors: the dump is
// integrated with Ember's LoadPlan and FrameWrite staging and writes its
// manifest from those records. The dump format is unchanged.
//
//! Full host-staged input dump for one dense decode launch.
//!
//! `EMBER_DUMP_STAGE=<dir>` keeps a cumulative image of every scheduler buffer
//! this process stages and, for the first dense decode launch with at least
//! `EMBER_DUMP_STAGE_MIN_LANES` rows (default 2), writes the full image of every
//! declared contract input plus a manifest of byte ranges. This is a probe
//! facility, not a serving feature: it is off unless the variable is set, it
//! never changes staged values, and a dump failure is reported but does not fail
//! the request. The format matches the official runtime's `FLARE_DUMP_STAGE`
//! dump so the two can be diffed byte for byte.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Write as _;
use std::path::Path;

use ember_core::{FrameWrite, GraphContract, LoadPlan};

// A multi-rank `ember serve` runs every rank as a thread in one process. The
// cumulative image is per rank: one rank's prefill must never appear in another
// rank's dump. The counter is per thread for the same reason, and the thread id
// keeps their output directories apart.
thread_local! {
    static IMAGES: RefCell<HashMap<String, Vec<u8>>> = RefCell::new(HashMap::new());
    static DUMPED: Cell<usize> = const { Cell::new(0) };
}

/// Whether the dump facility is enabled. Read once per call; the variable is a
/// boot-time diagnostic and is not expected to change under a running server.
#[must_use]
pub(crate) fn enabled() -> bool {
    std::env::var_os("EMBER_DUMP_STAGE").is_some()
}

fn number(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Apply one launch's writes to the cumulative image.
pub(crate) fn record(plan: &LoadPlan, writes: &[&FrameWrite]) {
    if !enabled() {
        return;
    }
    IMAGES.with_borrow_mut(|images| {
        for w in writes {
            let Some(data) = w.data.as_deref() else {
                continue;
            };
            let Some(buffer) = plan.buffers.iter().find(|b| b.name == w.buffer) else {
                continue;
            };
            let base = buffer.offset.unwrap_or(0);
            let Ok(rel) = usize::try_from(w.offset.saturating_sub(base)) else {
                continue;
            };
            let end = rel.saturating_add(data.len());
            let image = images.entry(w.buffer.clone()).or_default();
            if image.len() < end {
                image.resize(end, 0);
            }
            image[rel..end].copy_from_slice(data);
        }
    });
}

/// One dump manifest entry: a contract input's cumulative bytes.
#[derive(serde::Serialize)]
struct DumpBuffer {
    name: String,
    dtype: String,
    size: usize,
    sha256: String,
    writes: Vec<DumpWrite>,
}

#[derive(serde::Serialize)]
struct DumpWrite {
    offset: usize,
    len: usize,
}

#[derive(serde::Serialize)]
struct DumpLane {
    slot: i64,
    state_slot: i64,
    generation: i64,
    consumed: i64,
    pending: i64,
    tokens: Vec<u32>,
}

#[derive(serde::Serialize)]
struct Manifest {
    engine: &'static str,
    graph: String,
    sequence: i64,
    lanes: Vec<DumpLane>,
    buffers: Vec<DumpBuffer>,
}

/// Write the full image of every contract input for this launch, when enabled
/// and when this launch is the next one selected by the dump knobs.
pub(crate) fn dump_launch(
    graph: &str,
    sequence: i64,
    lanes: &[crate::contract_stage::BatchLane],
    contract: &GraphContract,
    plan: &LoadPlan,
    writes: &[&FrameWrite],
) -> std::io::Result<()> {
    let Some(root) = std::env::var_os("EMBER_DUMP_STAGE") else {
        return Ok(());
    };
    let min_lanes = number("EMBER_DUMP_STAGE_MIN_LANES", 2);
    if lanes.len() < min_lanes {
        return Ok(());
    }
    let limit = number("EMBER_DUMP_STAGE_LIMIT", 1);
    let Some(index) = DUMPED.with(|cell| {
        let n = cell.get();
        (n < limit).then(|| {
            cell.set(n + 1);
            n
        })
    }) else {
        return Ok(());
    };
    let thread = format!("{:?}", std::thread::current().id())
        .replace(|c: char| !c.is_ascii_alphanumeric(), "-");
    let dir = Path::new(&root)
        .join(thread)
        .join(format!("launch-{index:02}-{graph}"));
    std::fs::create_dir_all(dir.join("buffers"))?;
    IMAGES.with_borrow(|images| {
        let mut manifest = Manifest {
            engine: "ember",
            graph: graph.to_string(),
            sequence,
            lanes: lanes
                .iter()
                .map(|l| DumpLane {
                    slot: l.slot,
                    state_slot: l.state_slot,
                    generation: l.generation,
                    consumed: l.consumed,
                    pending: l.pending,
                    tokens: l.tokens.clone(),
                })
                .collect(),
            buffers: Vec::new(),
        };
        let mut dumped: Vec<String> = Vec::new();
        for input in &contract.inputs {
            if dumped.iter().any(|name| name == &input.name) {
                continue;
            }
            let Some(buffer) = plan.buffers.iter().find(|b| b.name == input.name) else {
                continue;
            };
            let capacity = usize::try_from(buffer.capacity).unwrap_or(0);
            let mut image = images.get(&input.name).cloned().unwrap_or_default();
            image.resize(capacity, 0);
            let mut ranges: Vec<DumpWrite> = writes
                .iter()
                .filter(|w| w.buffer == input.name)
                .filter_map(|w| {
                    let base = buffer.offset.unwrap_or(0);
                    let offset = usize::try_from(w.offset.saturating_sub(base)).ok()?;
                    Some(DumpWrite { offset, len: w.len })
                })
                .collect();
            ranges.sort_by_key(|w| w.offset);
            let sha = sha256(&image);
            write_bytes(&dir, &input.name, &image)?;
            manifest.buffers.push(DumpBuffer {
                name: input.name.clone(),
                dtype: buffer.dtype.clone(),
                size: image.len(),
                sha256: sha,
                writes: ranges,
            });
            dumped.push(input.name.clone());
        }
        // Extra staged pages a contract does not name (frame selector, submission
        // sequence, the pending-token sentinel) still matter to a diff.
        let mut extra: Vec<(String, Vec<u8>)> = images
            .iter()
            .filter(|(name, _)| !dumped.iter().any(|d| d == *name))
            .map(|(name, image)| (name.clone(), image.clone()))
            .collect();
        extra.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, image) in extra {
            let mut ranges: Vec<DumpWrite> = writes
                .iter()
                .filter(|w| w.buffer == name)
                .map(|w| DumpWrite {
                    offset: usize::try_from(w.offset).unwrap_or(0),
                    len: w.len,
                })
                .collect();
            ranges.sort_by_key(|w| w.offset);
            let sha = sha256(&image);
            write_bytes(&dir, &name, &image)?;
            manifest.buffers.push(DumpBuffer {
                name,
                dtype: "bytes".to_string(),
                size: image.len(),
                sha256: sha,
                writes: ranges,
            });
        }
        let json = serde_json::to_vec_pretty(&manifest)?;
        let mut f = std::fs::File::create(dir.join("manifest.json"))?;
        f.write_all(&json)?;
        Ok(())
    })
}

fn write_bytes(dir: &Path, name: &str, bytes: &[u8]) -> std::io::Result<()> {
    let mut f = std::fs::File::create(dir.join("buffers").join(format!("{name}.bin")))?;
    f.write_all(bytes)
}

fn sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}
