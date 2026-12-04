//! Classify MoE phase-2 kernels by their use of order-dependent atomic accumulation.

use std::collections::BTreeSet;

use crate::graph::Record;
use crate::manifest::CatalogRow;
use crate::Graph;

/// The MoE phase-2 kernel family's function marker.
pub const PHASE2: &str = "W4A8MaterializedPhase2Kernel";

/// First tensor offsets of the two phase-2 signatures whose SASS was
/// disassembled and carries no `ATOM`/`REDG` instruction: `o9901..` (decode1,
/// `cubins/0947`) and `o79201..` (decode8, `cubins/0731`) —
/// frames 947 and 731.
///
/// A capacity signature outside this list is refused, not assumed clean: the
/// family's other widths were never disassembled. The list is an allow-list
/// of first offsets, not a proof of signature identity: the classifier keys
/// only on that offset, and `o1`, `o277201` and `o69301` each appear under
/// two second-tensor shapes in the plan table. `o9901` and `o79201` happen
/// to be unique in this payload.
pub const PROVEN_CLEAN: &[u64] = &[9901, 79201];

/// What one phase-2 function name says about its accumulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase2Variant {
    /// A capacity signature proven atom-free by disassembly.
    Clean { first_offset: u64 },
    /// The dynamic signature (first tensor offset `1`). Every exported
    /// instance accumulates with `REDG.E.ADD.BF16x2`.
    DynamicAtomic,
    /// A phase-2 signature this build cannot prove atom-free: a capacity
    /// width never disassembled, or a name whose first offset does not parse.
    Unproven { first_offset: Option<u64> },
}

/// A refusal in the phase-2 classification. Every variant is a `Determinism.`
/// build refusal rather than a degraded launch.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MoeError {
    /// A node's catalog index has no row.
    #[error("graph record {record} has no catalog row")]
    UnknownCatalog { record: usize },
    /// The dynamic phase-2 signature: BF16 atomics, order-dependent.
    #[error(
        "graph record {record}: the MoE phase-2 kernel {function} is the dynamic signature \
         (first tensor offset 1); every exported instance accumulates its routed experts with \
         REDG.E.ADD.BF16x2, so the output depends on CTA order and no departure fence can \
         cover it. Full mode refuses this graph: the two-pass substitute is not built."
    )]
    AtomicScatter { record: usize, function: String },
    /// A phase-2 signature that was never disassembled.
    #[error(
        "graph record {record}: the MoE phase-2 kernel {function} is not in the proven-clean \
         list ({proved}); a capacity width this build has not disassembled may still carry \
         REDG.E.ADD.BF16x2. full refuses variants it cannot prove atom-free — extend \
         PROVEN_CLEAN after a cuobjdump scan of the payload.",
        proved = PROVEN_CLEAN
            .iter()
            .map(|offset| format!("o{offset}"))
            .collect::<Vec<_>>()
            .join(", ")
    )]
    UnprovenVariant { record: usize, function: String },
}

/// The phase-2 population of one graph.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MoePlan {
    nodes: usize,
    clean_offsets: BTreeSet<u64>,
}

/// The first `tensorptri32gmemalign16o<offset>_` value after the phase-2
/// marker, or `None` when the name does not carry the marker at all.
///
/// `None` is the caller's signal that the function is not phase-2, not an
/// error: a phase-2 name whose offset does not parse classifies as
/// [`Phase2Variant::Unproven`] instead.
#[must_use]
pub fn first_tensor_offset(function: &str) -> Option<u64> {
    let start = function.find(PHASE2)?;
    let tail = &function[start + PHASE2.len()..];
    let digits = tail.strip_prefix("_object_at__tensorptri32gmemalign16o")?;
    let end = digits.find('_').unwrap_or(digits.len());
    let offset = digits.get(..end)?;
    offset.parse().ok()
}

/// Classify one function name.
#[must_use]
pub fn variant(function: &str) -> Option<Phase2Variant> {
    if !function.contains(PHASE2) {
        return None;
    }
    let first_offset = first_tensor_offset(function);
    Some(match first_offset {
        Some(1) => Phase2Variant::DynamicAtomic,
        Some(offset) if PROVEN_CLEAN.contains(&offset) => Phase2Variant::Clean {
            first_offset: offset,
        },
        other => Phase2Variant::Unproven {
            first_offset: other,
        },
    })
}

impl MoePlan {
    /// Name every phase-2 node in `graph` and prove it clean.
    ///
    /// `full == false` returns an empty plan without scanning. With
    /// `full == true`, every `Record::Node` whose catalog row is missing is
    /// [`MoeError::UnknownCatalog`]; a dynamic signature is
    /// [`MoeError::AtomicScatter`] and any unproven signature is
    /// [`MoeError::UnprovenVariant`]. A graph without phase-2 nodes builds an
    /// empty plan.
    pub fn build(graph: &Graph, catalog: &[CatalogRow], full: bool) -> Result<Self, MoeError> {
        if !full {
            return Ok(Self::default());
        }
        let mut plan = Self::default();
        let mut ordinal = 0usize;
        for record in &graph.records {
            if matches!(record, Record::Edge(_)) {
                continue;
            }
            if let Record::Node(node) = record {
                let row = catalog
                    .get(usize::try_from(node.catalog).unwrap_or(usize::MAX))
                    .ok_or(MoeError::UnknownCatalog { record: ordinal })?;
                match variant(&row.function) {
                    None => {}
                    Some(Phase2Variant::Clean { first_offset }) => {
                        plan.nodes += 1;
                        plan.clean_offsets.insert(first_offset);
                    }
                    Some(Phase2Variant::DynamicAtomic) => {
                        return Err(MoeError::AtomicScatter {
                            record: ordinal,
                            function: row.function.clone(),
                        });
                    }
                    Some(Phase2Variant::Unproven { .. }) => {
                        return Err(MoeError::UnprovenVariant {
                            record: ordinal,
                            function: row.function.clone(),
                        });
                    }
                }
            }
            ordinal += 1;
        }
        Ok(plan)
    }

    /// How many phase-2 nodes the graph carries.
    #[must_use]
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Whether the graph carries no phase-2 node.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes == 0
    }

    #[must_use]
    pub fn summary(&self) -> String {
        let offsets = self
            .clean_offsets
            .iter()
            .map(|offset| format!("o{offset}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{} node(s) proven clean ({offsets})", self.nodes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The four signatures the payload exports, verbatim shapes from
    //  and.
    const DECODE1_CLEAN: &str = "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a8_phase2\
W4A8MaterializedPhase2Kernel_object_at__tensorptri32gmemalign16o9901_\
tensorptri32gmemalign16o1415577601_tensorptri32gmemalign16o88473_2";
    const DECODE8_CLEAN: &str = "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a8_phase2\
W4A8MaterializedPhase2Kernel_object_at__tensorptri32gmemalign16o79201_\
tensorptri32gmemalign16o1415577601_tensorptri32gmemalign16o8847_1";
    const DYNAMIC_ATOMIC_A: &str = "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a8_phase2\
W4A8MaterializedPhase2Kernel_object_at__tensorptri32gmemalign16o1_\
tensorptri32gmemalign16o1415577601_tensorptri32gmemalign16o88473601_2";
    const DYNAMIC_ATOMIC_B: &str = "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a8_phase2\
W4A8MaterializedPhase2Kernel_object_at__tensorptri32gmemalign16o1_\
tensorptri32gmemalign16o471859201_tensorptri32gmemalign16o29491201__2";
    const DECODE2_NEVER_DISASSEMBLED: &str = "kernel_cutlass_kernel_b12xmoe_sharedkernelsw4a8_\
phase2W4A8MaterializedPhase2Kernel_object_at__tensorptri32gmemalign16o19801_2";
    const GEMV: &str = "kernel_cutlass_kernel_b12xgemmbf16_gemv_kernelSmallNGemvKernel_object";

    #[test]
    fn the_first_offset_parses_the_capacity_arithmetic() {
        assert_eq!(first_tensor_offset(DECODE1_CLEAN), Some(9901));
        assert_eq!(first_tensor_offset(DECODE8_CLEAN), Some(79201));
        assert_eq!(first_tensor_offset(DYNAMIC_ATOMIC_A), Some(1));
        assert_eq!(first_tensor_offset(DYNAMIC_ATOMIC_B), Some(1));
        assert_eq!(first_tensor_offset(DECODE2_NEVER_DISASSEMBLED), Some(19801));
        assert_eq!(first_tensor_offset(GEMV), None);
    }

    #[test]
    fn only_the_two_disassembled_signatures_are_clean() {
        assert_eq!(
            variant(DECODE1_CLEAN),
            Some(Phase2Variant::Clean { first_offset: 9901 })
        );
        assert_eq!(
            variant(DECODE8_CLEAN),
            Some(Phase2Variant::Clean {
                first_offset: 79201
            })
        );
        assert_eq!(
            variant(DYNAMIC_ATOMIC_A),
            Some(Phase2Variant::DynamicAtomic)
        );
        assert_eq!(
            variant(DYNAMIC_ATOMIC_B),
            Some(Phase2Variant::DynamicAtomic)
        );
        assert_eq!(
            variant(DECODE2_NEVER_DISASSEMBLED),
            Some(Phase2Variant::Unproven {
                first_offset: Some(19801)
            })
        );
        assert_eq!(variant(GEMV), None);
        assert_eq!(
            variant("kernel_x_phase2W4A8MaterializedPhase2Kernel_object_at__broken"),
            Some(Phase2Variant::Unproven { first_offset: None }),
            "a phase-2 name whose offset does not parse is unproven, not ignored"
        );
    }

    fn row(function: &str) -> CatalogRow {
        CatalogRow {
            module: "module-58".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        }
    }

    fn node(catalog: u64) -> Record {
        Record::Node(crate::graph::Node {
            catalog,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            args: Vec::new(),
            slots: Vec::new(),
        })
    }

    fn graph_of(functions: &[&str]) -> (Graph, Vec<CatalogRow>) {
        let rows: Vec<CatalogRow> = functions.iter().map(|f| row(f)).collect();
        let graph = Graph {
            records: (0..rows.len() as u64).map(node).collect(),
        };
        (graph, rows)
    }

    #[test]
    fn full_counts_the_clean_phase2_nodes_of_a_decode_shaped_graph() {
        let mut functions: Vec<&str> = vec![GEMV; 73];
        functions.push(DECODE1_CLEAN);
        let (graph, rows) = graph_of(&functions);
        let plan = MoePlan::build(&graph, &rows, true).expect("decode1's variant is proven clean");
        assert_eq!(plan.nodes(), 1);
        assert!(!plan.is_empty());
        assert_eq!(plan.summary(), "1 node(s) proven clean (o9901)");
    }

    #[test]
    fn full_refuses_the_dynamic_signature_a_prefill_graph_binds() {
        let (graph, rows) = graph_of(&[GEMV, DYNAMIC_ATOMIC_A]);
        let error = MoePlan::build(&graph, &rows, true)
            .expect_err("the dynamic signature is the atomic scatter");
        assert!(matches!(error, MoeError::AtomicScatter { record: 1, .. }));
        let text = error.to_string();
        assert!(text.contains("record 1"), "{text}");
        assert!(text.contains("REDG.E.ADD.BF16x2"), "{text}");
        assert!(text.contains("CTA order"), "{text}");

        let (_, rows_b) = graph_of(&[DYNAMIC_ATOMIC_B]);
        let graph_b = Graph {
            records: vec![node(0)],
        };
        assert!(matches!(
            MoePlan::build(&graph_b, &rows_b, true).unwrap_err(),
            MoeError::AtomicScatter { .. }
        ));
    }

    #[test]
    fn full_refuses_a_capacity_width_that_was_never_disassembled() {
        let (graph, rows) = graph_of(&[DECODE2_NEVER_DISASSEMBLED]);
        let error = MoePlan::build(&graph, &rows, true)
            .expect_err("an unproven capacity width must refuse, not assume clean");
        assert!(matches!(error, MoeError::UnprovenVariant { record: 0, .. }));
        assert!(error.to_string().contains("o9901, o79201"), "{error}");
    }

    #[test]
    fn default_and_host_do_not_scan() {
        let (graph, rows) = graph_of(&[DYNAMIC_ATOMIC_A]);
        assert!(MoePlan::build(&graph, &rows, false)
            .expect("no scan")
            .is_empty());
        // A graph with no phase-2 node at all builds an empty plan in full.
        let (plain_graph, plain_rows) = graph_of(&[GEMV, ONESHOT_HELPER]);
        assert!(MoePlan::build(&plain_graph, &plain_rows, true)
            .expect("no phase-2 node")
            .is_empty());
    }

    const ONESHOT_HELPER: &str =
        "kernel_cutlass_kernel_b12xcommpcie_oneshot_cute_OneshotLaunch_object_at__ptri64gmem";

    #[test]
    fn an_unknown_catalog_row_refuses() {
        let rows = [row(GEMV)];
        let graph = Graph {
            records: vec![node(0), node(1)],
        };
        let error = MoePlan::build(&graph, &rows, true).expect_err("must refuse");
        assert!(matches!(error, MoeError::UnknownCatalog { record: 1 }));
    }
}
