//! PP22 rank-0 target rows. A covering bind or sampler can overwrite the fast
//! gather during the same launch, so copy at its rendezvous, not at host sync.
//! On a single submitted lane, verification row `j` conditions on the pending
//! token and the first `j` proposals. The ABI emits accepted proposals followed
//! by the target correction/bonus, not the input pending token (`mtp::round`).

use super::{Buffers, Plan, Site, WORLD_ROW_BYTES};
use ember_core::mtp::{is_speculative_name, SpecGraph};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub(crate) const SNAPSHOT_ROWS: u32 = 8;
const LAST_POS: usize = 18;
const ROW_BYTES: usize = WORLD_ROW_BYTES as usize;

pub(crate) fn enabled() -> bool {
    std::env::var("EMBER_TRACE_REPEAT_LOGITS").is_ok_and(|value| value == "1")
}

pub(crate) fn single_lane_graph(name: &str) -> bool {
    is_speculative_name(name) && SpecGraph::from_name(name).is_some_and(|g| g.batch == 1)
}

pub(crate) struct Trace {
    snapshot: u64,
    // Only graphs that actually installed the target copy can emit a row.
    rows: BTreeMap<String, usize>,
    bytes: Vec<u8>,
}

impl std::fmt::Debug for Trace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Trace")
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

/// Return the tail to which the graph builder attaches the gather's consumers.
/// A requested but unbuildable snapshot must not label stale data from a prior launch.
pub(crate) fn arm_snapshot(
    cuda: &ember_cuda::Cuda,
    buffers: &mut Option<Buffers>,
    graph: u64,
    name: &str,
    plan: &Plan,
    tail: u64,
) -> anyhow::Result<u64> {
    let Some(trace) = buffers.as_mut().and_then(|b| b.repeat.as_mut()) else {
        return Ok(tail);
    };
    if plan.site != Site::Target || !single_lane_graph(name) {
        return Ok(tail);
    }
    anyhow::ensure!(
        (1..=SNAPSHOT_ROWS).contains(&plan.rows),
        "{name}: unsupported target row count {}",
        plan.rows
    );
    let node = cuda.graph_add_memcpy(
        graph,
        &[tail],
        trace.snapshot,
        plan.local,
        u64::from(plan.rows) * WORLD_ROW_BYTES,
    )?;
    trace.rows.insert(name.to_owned(), plan.rows as usize);
    Ok(node)
}

/// Absolute output position is only provable if every generated token has been
/// published. Position 0 was generated at admission, outside the decode tap.
pub(crate) fn visible_base(generated: usize, visible: usize, count: usize) -> Option<u64> {
    let before = generated.checked_sub(count)?;
    (count != 0 && visible == generated && (1..=LAST_POS).contains(&before))
        .then_some(before as u64)
}

// Visit token IDs in ascending order: strict improvement retains the lower ID
// for equal scores (including signed zeros). NaN and the mask floor never win.
fn top_two(row: &[u8]) -> Option<[(usize, f32); 2]> {
    let mut best = [(0, f32::NEG_INFINITY); 2];
    for (id, bytes) in row.chunks_exact(4).enumerate() {
        let score = f32::from_le_bytes(bytes.try_into().unwrap());
        if score > best[0].1 {
            best = [(id, score), best[0]];
        } else if score > best[1].1 {
            best[1] = (id, score);
        }
    }
    best[1].1.is_finite().then_some(best)
}

impl Trace {
    pub(crate) fn allocate(cuda: &ember_cuda::Cuda) -> anyhow::Result<Self> {
        let bytes = u64::from(SNAPSHOT_ROWS) * WORLD_ROW_BYTES;
        let granularity = cuda.granularity()? as u64;
        let size = bytes.div_ceil(granularity) * granularity;
        let snapshot = cuda.reserve(size, 0)?;
        cuda.map_at(snapshot, size)?;
        Ok(Self {
            snapshot,
            rows: BTreeMap::new(),
            bytes: Vec::new(),
        })
    }

    pub(crate) fn snapshot_va(&self) -> u64 {
        self.snapshot
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_round(
        &mut self,
        device: crate::session::readback::Device<'_>,
        id: &str,
        graph: &str,
        path: &str,
        seq: i64,
        offered: usize,
        accepted: usize,
        before: u64,
        committed: &[u32],
    ) {
        let Some(&capacity) = self.rows.get(graph) else {
            return;
        };
        let before = before as usize;
        if !(1..=LAST_POS).contains(&before) || committed.len() > capacity {
            return;
        }
        let count = committed.len().min(LAST_POS + 1 - before);
        self.bytes.resize(count * ROW_BYTES, 0);
        if let Err(error) = device.read(
            crate::session::readback::Site::RepeatLogits,
            &mut self.bytes,
            self.snapshot,
        ) {
            serve_err!("[  warn  ] Repeat logits. graph={graph}: {error:#}");
            return;
        }
        for (j, (row, token)) in self
            .bytes
            .chunks_exact(ROW_BYTES)
            .zip(committed)
            .enumerate()
        {
            let Some([(id1, score1), (id2, score2)]) = top_two(row) else {
                serve_err!("[  warn  ] Repeat logits. {graph} row {j} has no finite runner-up");
                continue;
            };
            let [a, b] = [42399, 16354]
                .map(|k| f32::from_le_bytes(row[k * 4..k * 4 + 4].try_into().unwrap()));
            let digest = Sha256::digest(row);
            serve_out!("[ repeat-logits ] id={id} pos={} graph={graph} path={path} seq={seq} offered={offered} \
                accepted={accepted} row={j} id1={id1} score1={score1:?} id2={id2} score2={score2:?} \
                s42399={a:?} s16354={b:?} sha256={digest:x} committed={token}", before+j);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_two_distinguishes_a_tie_from_one_ulp() {
        let hi = f32::from_bits(1.0f32.to_bits() + 1);
        for (scores, expected) in [
            ([f32::NAN, 1., 1.], [(1, 1.), (2, 1.)]),
            ([f32::NEG_INFINITY, 1., hi], [(2, hi), (1, 1.)]),
        ] {
            let bytes = scores.map(f32::to_le_bytes).concat();
            assert_eq!(top_two(&bytes), Some(expected));
        }
    }

    #[test]
    fn positions_exclude_admission_withheld_tokens_and_late_rounds() {
        assert_eq!(visible_base(19, 19, 3), Some(16));
        assert_eq!(visible_base(19, 18, 2), None);
        assert_eq!(visible_base(1, 1, 1), None);
        assert_eq!(visible_base(21, 21, 2), None);
        assert!(single_lane_graph("packed-speculative1x8-drafts7-tokens3"));
        assert!(!single_lane_graph("packed-speculative4x8-drafts7-tokens32"));
    }
}
