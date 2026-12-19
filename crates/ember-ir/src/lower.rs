//! Lowering: decoded graph records → a typed intermediate representation.
//!
//! The IR keeps addresses (they are the contract) but labels them: a node
//! argument is either a scalar, a device address resolved to `device-NNN+off`,
//! or an opaque descriptor blob.

use crate::analysis::{self, Analysis, Period};
use crate::classify::Classifier;
use ember_core::{Directory, Graph, PayloadIndex};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub enum Arg {
    /// 8-byte argument small enough to be a scalar or a flag.
    Scalar(u64),
    /// 8-byte argument inside a declared allocation.
    Address {
        device: String,
        offset: u64,
        addr: u64,
    },
    /// 8-byte argument that looks like a device pointer but is not in the
    /// manifest's allocation table (runtime arenas: KV, state pool, Engram).
    ArenaPointer(u64),
    /// Descriptor / struct argument, preserved as bytes.
    Blob { len: usize },
}

#[derive(Debug, Clone, Serialize)]
pub struct IrNode {
    pub index: usize,
    pub catalog: u64,
    pub module: String,
    pub function: String,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub smem: u64,
    pub args: Vec<Arg>,
    pub uses: usize,
    pub op: Option<String>,
    pub confidence: crate::op::Confidence,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct IrGraph {
    pub nodes: Vec<IrNode>,
    pub analysis: Analysis,
    pub period: Option<Period>,
}

pub fn lower(graph: &Graph, dir: &Directory, layers: usize) -> IrGraph {
    let index = PayloadIndex::from_directory(dir);
    let a = analysis::analyze_with_index(graph, Some(dir), Some(&index));
    let classifier = Classifier::new(layers);
    let mut uses_dense = vec![0usize; dir.catalog.len()];
    for (&cid, &count) in &a.uses {
        if let Some(slot) = usize::try_from(cid)
            .ok()
            .and_then(|idx| uses_dense.get_mut(idx))
        {
            *slot = count;
        }
    }

    type GuessKey = (u64, [u64; 3], [u64; 3], u64);
    type CachedGuess = (Option<String>, crate::op::Confidence, String);
    let mut guess_cache: std::collections::HashMap<GuessKey, CachedGuess> =
        std::collections::HashMap::with_capacity(a.uses.len());
    let mut nodes = Vec::with_capacity(a.nodes);
    for (i, n) in graph.nodes().enumerate() {
        let idx = usize::try_from(n.catalog).ok();
        let row = idx.and_then(|k| dir.catalog.get(k));
        let uses = idx
            .and_then(|k| uses_dense.get(k).copied())
            .unwrap_or_else(|| *a.uses.get(&n.catalog).unwrap_or(&0));
        let (op, confidence, reason) = guess_cache
            .entry((n.catalog, n.grid, n.block, n.shared))
            .or_insert_with(|| {
                let guess = classifier.classify(n.catalog, row, n, uses);
                (
                    guess.op.map(|o| o.qualname().to_string()),
                    guess.confidence,
                    guess.reason,
                )
            })
            .clone();
        let args = n
            .args
            .iter()
            .map(|b| {
                if b.len() != 8 {
                    return Arg::Blob { len: b.len() };
                }
                let v = u64::from_le_bytes(b.as_slice().try_into().unwrap());
                if v < 0x8_0000_0000 {
                    Arg::Scalar(v)
                } else {
                    match index.resolve_va(v) {
                        Some((dev, off)) => Arg::Address {
                            device: dev.to_string(),
                            offset: off,
                            addr: v,
                        },
                        None => Arg::ArenaPointer(v),
                    }
                }
            })
            .collect();
        nodes.push(IrNode {
            index: i,
            catalog: n.catalog,
            module: row.map(|r| r.module.clone()).unwrap_or_default(),
            function: row.map(|r| r.function.clone()).unwrap_or_default(),
            grid: n.grid,
            block: n.block,
            smem: n.shared,
            args,
            uses,
            op,
            confidence,
            reason,
        });
    }

    IrGraph {
        nodes,
        period: a.period,
        analysis: a,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::Manifest;

    #[test]
    fn decode1_lowers_and_labels_the_fill() {
        let base = concat!(env!("CARGO_MANIFEST_DIR"), "/../../fixtures");
        let man_raw = std::fs::read(format!("{base}/gb202-manifest.bin")).unwrap();
        let g_raw = std::fs::read(format!("{base}/graph-28-decode1.bin")).unwrap();
        let man = Manifest::parse(&man_raw).unwrap();
        let dir = man.directory().unwrap();
        let g = Graph::parse(&g_raw).unwrap();
        let ir = lower(&g, &dir, 96);
        assert_eq!(ir.nodes.len(), 1595);
        let fills = ir
            .nodes
            .iter()
            .filter(|n| n.op.as_deref() == Some("glue.fill_u32"))
            .count();
        assert_eq!(fills, 96, "one fill per layer, as documented");
        // Address attribution must find the weight arena.
        let addr = ir
            .nodes
            .iter()
            .flat_map(|n| n.args.iter())
            .find(|a| matches!(a, Arg::Address { .. }));
        assert!(addr.is_some());
    }

    #[test]
    fn fast_period_and_segmentation_match_naive_across_packed_and_wide_ids() {
        let naive_detect_period = |seq: &[u64]| -> Option<Period> {
            if seq.len() < 32 {
                return None;
            }
            let head = (seq.len() / 20).max(4);
            let tail = (seq.len() / 20).max(4);
            let body = &seq[head..seq.len().saturating_sub(tail)];
            if body.len() < 32 {
                return None;
            }
            let mut scores = Vec::new();
            for p in 4..=512.min(body.len() / 3) {
                let total = body.len() - p;
                if total == 0 {
                    continue;
                }
                let hit = (0..total).filter(|&i| body[i] == body[i + p]).count();
                scores.push((p, hit as f64 / total as f64, body.len() / p));
            }
            let best_ratio = scores.iter().map(|s| s.1).fold(0.0f64, f64::max);
            if best_ratio <= 0.6 {
                return None;
            }
            let (p, ratio, repeats) = scores
                .iter()
                .filter(|(_, r, _)| *r >= best_ratio - 0.01)
                .min_by_key(|(p, _, _)| *p)
                .copied()?;
            Some(Period {
                period: p,
                start: head,
                repeats,
                match_ratio: ratio,
            })
        };

        // 1. Periodic packed (<= u16::MAX), wide (> u16::MAX), noisy near-threshold, and aperiodic.
        let periodic_u16: Vec<u64> = (0..600u64).map(|i| 10 + (i % 16)).collect();
        let periodic_wide: Vec<u64> = (0..600u64).map(|i| 100_000 + (i % 19)).collect();
        let mut noisy = periodic_u16.clone();
        for i in (0..noisy.len()).step_by(3) {
            noisy[i] = 5000 + i as u64;
        }
        let aperiodic: Vec<u64> = (0..400u64)
            .map(|i| i.wrapping_mul(2654435761) & 0x3ff)
            .collect();
        for seq in [&periodic_u16, &periodic_wide, &noisy, &aperiodic] {
            assert_eq!(analysis::detect_period(seq), naive_detect_period(seq));
        }

        // 2. Lexicographical tie-break in segment_layers for both u16 and >u16::MAX.
        // Pattern [5, 6, 1, 2, 9, 8] repeated 12 times: all 2-grams/3-grams/6-grams occur equally
        // often in body, so the lexicographically smallest slice ([1, 2, ...]) must win.
        let mut tied_u16 = Vec::new();
        for _ in 0..16 {
            tied_u16.extend_from_slice(&[5, 6, 1, 2, 9, 8]);
        }
        let seg_u16 = analysis::segment_layers(&tied_u16).expect("tied u16 segmentation");
        let tied_wide: Vec<u64> = tied_u16.iter().map(|&v| v + 100_000).collect();
        let seg_wide = analysis::segment_layers(&tied_wide).expect("tied wide segmentation");
        assert_eq!(
            seg_u16
                .prefix
                .iter()
                .map(|&v| v + 100_000)
                .collect::<Vec<_>>(),
            seg_wide.prefix
        );
        assert_eq!(seg_u16.starts, seg_wide.starts);
        assert_eq!(seg_u16.segment_lengths, seg_wide.segment_lengths);
    }
}
