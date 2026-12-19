//! Session integration for the experimental, explicitly selected kernel
//! overlay.
//!
//! `crate::overlay` owns the manifest, path isolation, module digests and the
//! CPU binding of replacement nodes. This module owns everything that happens
//! once a device exists: loading each replacement cubin once per rank, keeping
//! the module alive for the life of the session, validating the cubin's
//! parameter layout and every replacement launch against the catalog and the
//! device's own limits, refusing captured launch attributes that cannot be
//! rebound, and proving every target graph before the boot can answer ready.
//!
//! The overlay is require-only: any target that does not bind is a boot
//! failure, never a graph that quietly keeps a mix of package and replacement
//! kernels. With no overlay selected this module is not constructed and every
//! function below is unreachable; the shipped path is unchanged.

use super::*;
use crate::overlay::{GraphPlan, Overlay};
use ember_core::graph::{Graph, Node, Record, Slot};
use ember_core::manifest::CatalogRow;
use std::collections::HashMap;
use std::sync::Arc;

/// One session's installed overlay: the replacement modules, the target graph
/// names and the device launch ceilings.
pub(crate) struct OverlaySession {
    overlay: Arc<Overlay>,
    rank: usize,
    world: usize,
    /// The reserved module keys in [`Session::modules`] this overlay installed.
    modules: Vec<String>,
    /// Unique graph names with at least one edit for this rank, sorted.
    graphs: Vec<String>,
    limits: ember_cuda::LaunchLimits,
    /// The appended catalog row index -> the loaded function's own ceilings.
    functions: HashMap<usize, ember_cuda::FunctionLimits>,
    /// Every target graph after the overlay plan, keyed by graph name.
    ///
    /// The loader returns this graph instead of re-reading and re-planning the
    /// package's copy; only graphs an operator explicitly targeted are held.
    plans: HashMap<String, Graph>,
}

impl OverlaySession {
    /// Load this rank's replacement modules and install its catalog rows.
    ///
    /// Only the modules this rank's edits name are loaded: another rank's
    /// replacement cubin must never enter this rank's module table, and a rank
    /// with no edits loads nothing. Every failure is a boot failure. The
    /// cubin's actual parameter layout is compared byte-for-byte with the
    /// declared `arg_sizes` before any graph is built.
    pub(crate) fn install(
        overlay: &Overlay,
        rank: usize,
        world: usize,
        cuda: &ember_cuda::Cuda,
        modules: &mut HashMap<String, ember_cuda::Module>,
        catalog: &mut Vec<CatalogRow>,
    ) -> Result<Self> {
        let mut installed = Vec::new();
        for image in overlay.modules_for(rank) {
            if modules.contains_key(&image.name) {
                bail!(
                    "overlay module key {} collides with a module this session already loaded",
                    image.name
                );
            }
            let module = cuda.load_module(image.bytes.as_ref()).with_context(|| {
                format!("load overlay module {} ({})", image.name, image.filename)
            })?;
            if modules.insert(image.name.clone(), module).is_some() {
                bail!(
                    "overlay module key {} was loaded twice; refusing the second image",
                    image.name
                );
            }
            installed.push(image.name.clone());
        }
        let appended = overlay
            .install_catalog(rank, catalog)
            .context("install the overlay catalog rows")?;
        let mut seen = std::collections::HashSet::new();
        let mut functions = HashMap::new();
        for index in &appended {
            if !seen.insert(*index) || *index >= catalog.len() {
                bail!(
                    "the overlay catalog installer returned an invalid row index {index} (catalog {} row(s))",
                    catalog.len()
                );
            }
            let row = &catalog[*index];
            if !installed.iter().any(|name| name == &row.module) {
                bail!(
                    "overlay catalog row {index} names module {} which this boot did not load",
                    row.module
                );
            }
            let function = cuda.function(
                modules
                    .get(&row.module)
                    .expect("a row naming an installed module"),
                &row.function,
            )?;
            // `arg_sizes` is the manifest's frozen ABI. The driver's actual
            // parameter widths must equal it exactly: a wider or narrower
            // cubin signature would launch with the wrong argument bytes.
            let widths = cuda.parameter_widths(&function)?;
            if widths.len() != row.kinds.len()
                || widths
                    .iter()
                    .zip(row.kinds.iter())
                    .any(|(actual, declared)| *actual != *declared as usize)
            {
                bail!(
                    "overlay row {}.{}: cubin parameter widths {:?} != declared arg_sizes {:?}",
                    row.module,
                    row.function,
                    widths.as_ref(),
                    row.kinds
                );
            }
            check_function_attrs(&row.module, &row.function, &row.attrs)?;
            functions.insert(*index, cuda.function_limits(&function)?);
        }
        let graphs: Vec<String> = overlay.graphs(rank).map(str::to_string).collect();
        let limits = cuda.launch_limits()?;
        serve_out!(
            "[    OK    ] Overlay.  rank {}/{}, deployment {:?}: {} module(s) [{}], {} catalog \
             row(s), {} target graph(s)",
            rank,
            world,
            overlay.deployment(),
            installed.len(),
            installed.join(", "),
            appended.len(),
            graphs.len()
        );
        Ok(Self {
            overlay: Arc::new(overlay.clone()),
            rank,
            world,
            modules: installed,
            functions,
            graphs,
            limits,
            plans: HashMap::new(),
        })
    }

    /// Prove every target graph for this rank and cache its transformed copy.
    ///
    /// The signed graph is read and lowered exactly as a launch would read it
    /// (the `RankGraph` carries the authenticated, pre-lowering bytes), so the
    /// manifest's `node_sha256` pins the package record bodies while every
    /// copied argument comes from the lowered executable. A target that does
    /// not bind is a boot failure; there is no partial application.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn preflight(
        &mut self,
        pkg: &mut ember_core::Package,
        man_raw: &[u8],
        pk: &[u8; 32],
        namespace: &str,
        rank_ctx: Option<&crate::RankContext>,
        catalog: &[CatalogRow],
    ) -> Result<()> {
        if self.graphs.is_empty() {
            serve_out!(
                "[    OK    ] Overlay.  rank {}/{}: no target graph names this rank; nothing to \
                 validate",
                self.rank,
                self.world
            );
            return Ok(());
        }
        let meta = pkg.metadata_of(man_raw)?;
        let mut receipts = 0usize;
        for name in self.graphs.clone() {
            let rank_graph = pkg
                .graph_for_rank(&meta, pk, namespace, self.rank, &name)
                .with_context(|| format!("overlay target graph {name}"))?;
            // Lowering validates the signed record counts and catalog against
            // this rank's allocations before any replacement is bound. It must
            // not mutate the original blob: the planner hashes that blob, and
            // the executable it rewrites is the lowered graph.
            let executable = match rank_ctx {
                Some(context) => {
                    rank_graph
                        .lower(&ember_core::rank::LowerContext::new(
                            context.rank,
                            &context.directory,
                            &context.rank_zero,
                            &context.schedule,
                            &context.tensors,
                        ))
                        .map_err(|error| anyhow::anyhow!("{error}"))?
                        .graph
                }
                None => rank_graph
                    .parse()
                    .map_err(|error| anyhow::anyhow!("{error}"))?,
            };
            let plan = self
                .overlay
                .plan_graph(self.rank, &name, &rank_graph.bytes, &executable, catalog)
                .with_context(|| format!("overlay rank {} graph {name}", self.rank))?
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "overlay names graph {name} for rank {} but it has no binding target there",
                        self.rank
                    )
                })?;
            self.validate_plan(&name, &plan, catalog)?;
            receipts += plan.receipts.len();
            for receipt in &plan.receipts {
                self.audit(&name, receipt);
            }
            self.plans.insert(name.clone(), plan.graph);
            serve_out!(
                "[    OK    ] Overlay.  rank {}/{} graph {name}: {} edit(s) validated",
                self.rank,
                self.world,
                plan.receipts.len()
            );
        }
        serve_out!(
            "[    OK    ] Overlay.  rank {}/{}: all {} target graph(s), {receipts} edit(s) \
             validated before ready",
            self.rank,
            self.world,
            self.graphs.len()
        );
        Ok(())
    }

    /// The graph this overlay bound for `name`, if it targets that graph.
    ///
    /// The loader returns this copy before reading the package's own blob, so
    /// the graph the preflight validated is the graph a launch instantiates.
    pub(crate) fn graph(&self, name: &str) -> Option<&Graph> {
        self.plans.get(name)
    }

    /// One audit line per replaced record, naming the rank and source nodes.
    fn audit(&self, graph: &str, receipt: &crate::overlay::Receipt) {
        let sources = receipt
            .sources
            .iter()
            .map(|source| format!("{}({})", source.node, source.entry))
            .collect::<Vec<_>>()
            .join(", ");
        serve_out!(
            "[    OK    ] Overlay.  rank {}/{} graph {}: record(s) [{sources}] -> new record {} \
             {}.{} grid {:?} block {:?} smem {}{}",
            self.rank,
            self.world,
            graph,
            receipt.replacement_node,
            receipt.module,
            receipt.entry,
            receipt.grid,
            receipt.block,
            receipt.shared,
            if receipt.fused { ", fused" } else { "" }
        );
    }

    /// The CUDA-side checks every receipt must pass before it is cached.
    fn validate_plan(&self, name: &str, plan: &GraphPlan, catalog: &[CatalogRow]) -> Result<()> {
        if plan.receipts.is_empty() {
            bail!("overlay graph {name} produced no replacement receipt");
        }
        let loaded_modules: std::collections::HashSet<&str> =
            self.modules.iter().map(String::as_str).collect();
        let non_edge_nodes: Vec<Option<&Node>> = plan
            .graph
            .records
            .iter()
            .filter(|record| !matches!(record, Record::Edge(_)))
            .map(|record| match record {
                Record::Node(node) => Some(node),
                _ => None,
            })
            .collect();
        for receipt in &plan.receipts {
            if receipt.rank != self.rank || receipt.graph != name {
                bail!(
                    "overlay receipt names rank {} graph {:?}, expected rank {} graph {name:?}",
                    receipt.rank,
                    receipt.graph,
                    self.rank
                );
            }
            if !loaded_modules.contains(receipt.module.as_str()) {
                bail!(
                    "overlay graph {name}: receipt module {} is not one this rank loaded",
                    receipt.module
                );
            }
            let node = non_edge_nodes
                .get(receipt.replacement_node)
                .copied()
                .flatten()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "overlay graph {name}: replacement record {} is not a kernel node",
                        receipt.replacement_node
                    )
                })?;
            let row = catalog.get(node.catalog as usize).ok_or_else(|| {
                anyhow::anyhow!(
                    "overlay graph {name}: replacement record {} names catalog {} out of range",
                    receipt.replacement_node,
                    node.catalog
                )
            })?;
            if row.module != receipt.module || row.function != receipt.entry {
                bail!(
                    "overlay graph {name}: replacement record {} resolves to {}.{}, but the \
                     receipt names {}.{}",
                    receipt.replacement_node,
                    row.module,
                    row.function,
                    receipt.module,
                    receipt.entry
                );
            }
            // The bound argument bytes must be exactly the replacement ABI the
            // cubin declares; the graph builder reads each parameter's width
            // from the pointer the argument block stores.
            if node.args.len() != row.kinds.len()
                || node
                    .args
                    .iter()
                    .zip(row.kinds.iter())
                    .any(|(argument, width)| argument.len() != *width as usize)
            {
                bail!(
                    "overlay graph {name}: replacement record {} binds argument widths {:?}, \
                     but {}.{} declares {:?}",
                    receipt.replacement_node,
                    node.args.iter().map(Vec::len).collect::<Vec<_>>(),
                    row.module,
                    row.function,
                    row.kinds
                );
            }
            // The planner has already proven record identity and the CPU
            // geometry. What it cannot know is this device and this function:
            // the launch ceiling, the kernel's own thread/static-shared
            // ceilings, and whether a captured attribute can be rebound after
            // the module changed.
            self.limits
                .check(node.grid, node.block, node.shared)
                .with_context(|| {
                    format!(
                        "overlay graph {name}: replacement record {} ({}.{}) launch shape",
                        receipt.replacement_node, row.module, row.function
                    )
                })?;
            let function = self
                .functions
                .get(&(node.catalog as usize))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "overlay graph {name}: replacement record {} names catalog row {} with no \
                     validated function limits",
                        receipt.replacement_node,
                        node.catalog
                    )
                })?;
            function
                .check(&self.limits, node.block, node.shared)
                .with_context(|| {
                    format!(
                        "overlay graph {name}: replacement record {} ({}.{}) function shape",
                        receipt.replacement_node, row.module, row.function
                    )
                })?;
            check_launch_slots(&row.module, &row.function, &node.slots)?;
        }
        Ok(())
    }
}

/// The node at `ordinal` among a graph's non-edge records, the numbering the
/// overlay manifest and `build_graph_with_attn` both use.
///
/// Edge records are not addresses: `record_node` is appended once per
/// non-edge record, and the edge loop indexes it with the edge's endpoints.
#[cfg(test)]
fn non_edge_node(graph: &Graph, ordinal: usize) -> Option<&Node> {
    let mut index = 0usize;
    for record in &graph.records {
        if matches!(record, Record::Edge(_)) {
            continue;
        }
        if index == ordinal {
            return match record {
                Record::Node(node) => Some(node),
                _ => None,
            };
        }
        index += 1;
    }
    None
}

/// Captured launch attributes a replacement node may inherit from its source.
///
/// Ids 7 and 12 carry a `CUevent` handle created by the capture; this runtime
/// has no overlay binding for it, and applying the stale handle would make the
/// node wait on an event nobody records. Id 15 is not a CUDA 13.4
/// `CUkernelNodeAttrID` and is refused by the package path too. Every other id
/// the package path maps is a value the driver can bind from the copied blob.
fn check_launch_slots(module: &str, entry: &str, slots: &[Slot]) -> Result<()> {
    for slot in slots {
        match slot.index {
            7 | 12 => bail!(
                "overlay node {module}.{entry} inherits captured launch attribute {} which names \
                 an event handle the overlay cannot bind",
                slot.index
            ),
            15 => bail!(
                "overlay node {module}.{entry} inherits captured launch attribute 15 which is not \
                 a CUDA 13.4 launch attribute"
            ),
            // Ids 4 and 11 are cluster dimensions. The official package
            // captures them as all-zero on nodes that request no cluster, and
            // a kernel compiled for optional runtime clustering legitimately
            // reports `CLUSTER_SIZE_MUST_BE_SET` 0. The value is therefore
            // passed to the driver exactly as `graph_set_kernel_attribute`
            // does; a nonzero request the replacement cannot take fails at
            // node-attribute application, not here.
            0..=14 | 16 | 17 | 18 => {}
            other => bail!(
                "overlay node {module}.{entry} inherits unknown captured launch attribute \
                 {other}"
            ),
        }
        if slot.blob.is_empty() || slot.blob.len() > 64 {
            bail!(
                "overlay node {module}.{entry} launch attribute {} carries {} B (expected 1..=64)",
                slot.index,
                slot.blob.len()
            );
        }
    }
    Ok(())
}

/// The function-level `cuFuncSetAttribute` ids the official package format
/// admits. The overlay installer copies these from a swapped source row; a
/// value outside the set would be refused by the boot's attribute pass, so it
/// is refused here first, before the module is cited by any graph.
fn check_function_attrs(
    module: &str,
    function: &str,
    attributes: &[ember_core::manifest::Attribute],
) -> Result<()> {
    for attribute in attributes {
        if !matches!(attribute.id, 8 | 9 | 14 | 15) {
            bail!(
                "overlay row {module}.{function} carries function attribute {}; the official \
                 format admits only 8, 9, 14 and 15",
                attribute.id
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_handle_launch_attributes_are_unbindable() {
        let slot = |index| Slot {
            index,
            blob: vec![0u8; 8],
        };
        assert!(check_launch_slots("overlay:m.cubin", "k", &[slot(4), slot(14)]).is_ok());
        assert!(check_launch_slots("overlay:m.cubin", "k", &[slot(7)]).is_err());
        assert!(check_launch_slots("overlay:m.cubin", "k", &[slot(12)]).is_err());
        assert!(check_launch_slots("overlay:m.cubin", "k", &[slot(15)]).is_err());
        assert!(check_launch_slots("overlay:m.cubin", "k", &[slot(99)]).is_err());
        assert!(check_launch_slots(
            "overlay:m.cubin",
            "k",
            &[Slot {
                index: 0,
                blob: Vec::new()
            }]
        )
        .is_err());
    }

    /// The official package's captured slot set includes all-zero cluster
    /// dimensions (ids 4 and 11), which request no cluster. They must not be
    /// refused even though the replacement kernel may report
    /// `CLUSTER_SIZE_MUST_BE_SET` 0.
    #[test]
    fn the_official_captured_slot_set_is_bindable() {
        let slot = |index: u64, blob: Vec<u8>| Slot { index, blob };
        let official = vec![
            slot(1, vec![0u8; 64]),
            slot(2, vec![0u8; 64]),
            slot(4, vec![0u8; 64]),
            slot(5, {
                let mut blob = vec![0u8; 64];
                blob[0] = 1;
                blob
            }),
            slot(8, vec![0u8; 64]),
            slot(9, vec![0u8; 64]),
            slot(10, vec![0u8; 64]),
            slot(11, vec![0u8; 64]),
        ];
        assert!(check_launch_slots("overlay:m.cubin", "k", &official).is_ok());
    }

    #[test]
    fn the_non_edge_ordinal_skips_edge_records() {
        use ember_core::graph::{Bind, Edge};
        let node = Node {
            catalog: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            args: vec![vec![0u8; 8]],
            slots: Vec::new(),
        };
        let graph = Graph {
            records: vec![
                Record::Node(node.clone()),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Bind(Bind {
                    src: "a".into(),
                    src_offset: 0,
                    dst: "b".into(),
                    dst_offset: 0,
                    size: 8,
                }),
                Record::Node(node),
            ],
        };
        assert!(non_edge_node(&graph, 0).is_some());
        assert!(non_edge_node(&graph, 1).is_none());
        assert!(non_edge_node(&graph, 2).is_some());
        assert!(non_edge_node(&graph, 3).is_none());
    }

    #[test]
    fn validate_plan_indexed_lookup_accepts_valid_and_refuses_non_kernel_or_unloaded_module() {
        use ember_core::graph::{Bind, Edge};
        use sha2::{Digest as _, Sha256};

        let dir =
            std::env::temp_dir().join(format!("ember-ovl-validate-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut cubin = vec![0u8; 64];
        cubin[0..4].copy_from_slice(b"\x7fELF");
        cubin[4] = 2;
        cubin[5] = 1;
        cubin[6] = 1;
        cubin[16..18].copy_from_slice(&2u16.to_le_bytes());
        cubin[18..20].copy_from_slice(&190u16.to_le_bytes());
        cubin[20..24].copy_from_slice(&1u32.to_le_bytes());
        cubin[58..60].copy_from_slice(&64u16.to_le_bytes());
        let sha = hex::encode(Sha256::digest(&cubin));
        let base = "11".repeat(32);
        let manifest = format!(
            r#"{{"schema":"ember.kernel-overlay.v1","base_primary_sha256":"{base}","deployment":"dep","edits":[{{"rank":0,"graph":"decode1","sources":[{{"node":0,"entry":"old","node_sha256":"{base}"}}],"module":"m.cubin","module_sha256":"{sha}","entry":"k","arg_sizes":[8],"bindings":"inherit"}}]}}"#
        );
        std::fs::write(dir.join("m.cubin"), &cubin).unwrap();
        std::fs::write(dir.join("overlay.json"), manifest.as_bytes()).unwrap();
        let overlay = Arc::new(Overlay::load(&dir).expect("overlay load"));
        let _ = std::fs::remove_dir_all(&dir);

        let catalog = vec![CatalogRow {
            module: "overlay:m.cubin".into(),
            function: "k".into(),
            kinds: vec![8],
            attrs: Vec::new(),
        }];
        let mut functions = HashMap::new();
        functions.insert(0, ember_cuda::FunctionLimits::conservative());
        let session = OverlaySession {
            overlay,
            rank: 0,
            world: 1,
            modules: vec!["overlay:m.cubin".into()],
            graphs: vec!["decode1".into()],
            limits: ember_cuda::LaunchLimits::conservative(),
            functions,
            plans: HashMap::new(),
        };
        let node = Node {
            catalog: 0,
            grid: [1, 1, 1],
            block: [64, 1, 1],
            shared: 0,
            args: vec![vec![0u8; 8]],
            slots: Vec::new(),
        };
        let graph = Graph {
            records: vec![
                Record::Node(node.clone()),
                Record::Edge(Edge {
                    from: 0,
                    to: 2,
                    tag: [0; 8],
                }),
                Record::Bind(Bind {
                    src: "a".into(),
                    src_offset: 0,
                    dst: "b".into(),
                    dst_offset: 0,
                    size: 8,
                }),
                Record::Node(node),
            ],
        };
        let receipt = |ordinal: usize, module: &str| crate::overlay::Receipt {
            rank: 0,
            graph: "decode1".into(),
            sources: Vec::new(),
            replacement_node: ordinal,
            module: module.into(),
            entry: "k".into(),
            grid: [1, 1, 1],
            block: [64, 1, 1],
            shared: 0,
            fused: false,
        };
        let valid = GraphPlan {
            graph: graph.clone(),
            receipts: vec![receipt(0, "overlay:m.cubin"), receipt(2, "overlay:m.cubin")],
        };
        session.validate_plan("decode1", &valid, &catalog).unwrap();

        let bad_ordinal = GraphPlan {
            graph: graph.clone(),
            receipts: vec![receipt(1, "overlay:m.cubin")],
        };
        assert!(session
            .validate_plan("decode1", &bad_ordinal, &catalog)
            .unwrap_err()
            .to_string()
            .contains("is not a kernel node"));

        let bad_module = GraphPlan {
            graph,
            receipts: vec![receipt(0, "overlay:missing.cubin")],
        };
        assert!(session
            .validate_plan("decode1", &bad_module, &catalog)
            .unwrap_err()
            .to_string()
            .contains("is not one this rank loaded"));
    }
}
