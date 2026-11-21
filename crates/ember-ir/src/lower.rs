//! Lowering: decoded graph records → a typed intermediate representation.
//!
//! The IR keeps addresses (they are the contract) but labels them: a node
//! argument is either a scalar, a device address resolved to `device-NNN+off`,
//! or an opaque descriptor blob.

use crate::analysis::{self, Analysis, Period};
use crate::classify::Classifier;
use ember_core::{CatalogRow, Directory, Graph, PayloadIndex};
use serde::Serialize;
use std::collections::HashMap;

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
    let a = analysis::analyze(graph, Some(dir));
    let index = PayloadIndex::from_directory(dir);
    let cat: HashMap<u64, &CatalogRow> = dir
        .catalog
        .iter()
        .enumerate()
        .map(|(i, r)| (i as u64, r))
        .collect();
    let classifier = Classifier::new(layers);

    let mut nodes = Vec::with_capacity(a.nodes);
    for (i, n) in graph.nodes().enumerate() {
        let row = cat.get(&n.catalog).copied();
        let uses = *a.uses.get(&n.catalog).unwrap_or(&0);
        let guess = classifier.classify(n.catalog, row, n, uses);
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
            op: guess.op.map(|o| o.qualname().to_string()),
            confidence: guess.confidence,
            reason: guess.reason,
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
}
