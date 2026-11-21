//! Cohort prefill: one launch for a batch of prompts, and the phase-3 DSV41
//! FP8 GEMV it patches in.
//!
//! The DSV41 package ships `batch_capacity: 1` for every one of its twenty
//! prefill graphs. A `batch_capacity: 1` graph
//! stages one request's prompt rows; handing it two requests' rows writes
//! lane 1 over lane 0 and every later lane decodes from lane 0's state. This
//! module therefore has two halves:
//!
//! * a **gate** that reads the signed execution widths and refuses a cohort
//!   unless the package declares a prefill graph wide enough for the lanes and
//!   the packed tokens. There is no silent fallback: a package with only
//!   `batch_capacity: 1` prefill graphs stays on the serial `prepare_live`
//!   ladder it has today;
//! * the **all-or-nothing node plan** for replacing the package's
//!   `dsv41_fp8_gemv_kernel` nodes with the phase-3
//!   `dsv41_fp8_gemv_batched_kernel`, which computes `lanes × m` rows against
//!   one weight plane. It is a PTX module the package does not carry, loaded
//!   by the driver exactly like `decode_attn`'s M22 module: if the image fails
//!   to load, a node's catalog width is not the frozen eight-argument ABI, or
//!   one node is malformed, no node is patched.
//!
//! The phase-3 kernel is bit-identical to its own batch-1 kernel per row
//! . It
//! is **not** bit-identical to the publisher's tilelang `fp8_gemm` block
//! order, so a patched graph must be compared against the patched serial
//! graph, not against an unpatched one. `--prefill-batch force` is the
//! development arm for that comparison; `auto` only takes a graph the package
//! itself declares wide enough.

use crate::decode_attn::NodeView;

/// Reserved module name in the session's module table.
pub(crate) const MODULE: &str = "ember-prefill-batch";
/// The exported entry point.
pub(crate) const KERNEL: &str = "dsv41_fp8_gemv_batched_kernel";

/// PTX image for `dsv41_fp8_gemv_batched_kernel`, regenerated from
/// `packager/kernels/dsv41_fp8_gemv_phase3.cu` by
/// the PTX build script (nvcc 13.4, `-arch=sm_120`).
const PTX: &str = include_str!("prefill_batch.ptx");

/// The kernel image as a NUL-terminated C string for `cuModuleLoadData`.
pub(crate) fn image() -> Vec<u8> {
    let mut bytes = PTX.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// Operator choice for the cohort prefill.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillBatch {
    /// Use a declared wide prefill graph when the package has one; otherwise
    /// keep the serial ladder and say why once.
    Auto,
    /// Never build or stage a cohort launch.
    Off,
    /// Development arm: require a declared wide graph and refuse to boot the
    /// cohort path otherwise. It does not invent a width the package did not
    /// sign.
    Require,
}

/// One signed prefill graph wide enough to be a cohort candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BatchGraph {
    pub name: String,
    /// The graph's declared `batch_capacity` (prompt rows per launch).
    pub batch: u64,
    /// The graph's packed token capacity: `packed_token_capacity` when the
    /// package states one, else `token_capacity`.
    pub tokens: u64,
}

impl BatchGraph {
    /// Build the candidate list from the signed execution rows. Only a
    /// `prefill` graph with `batch_capacity > 1` is a candidate; a `mixed`
    /// graph mixes prompt and decode rows and is not this path's contract.
    pub(crate) fn from_execution(graphs: &[ember_core::manifest::ExecutionGraphRow]) -> Vec<Self> {
        let mut candidates: Vec<Self> = graphs
            .iter()
            .filter(|row| row.kind == "prefill" && row.batch_capacity > 1)
            .map(|row| Self {
                name: row.name.clone(),
                batch: row.batch_capacity,
                tokens: if row.packed_token_capacity > 0 {
                    row.packed_token_capacity
                } else {
                    row.token_capacity
                },
            })
            .collect();
        candidates.sort_by(|a, b| a.tokens.cmp(&b.tokens).then_with(|| a.name.cmp(&b.name)));
        candidates
    }
}

/// Why a cohort is not being used. The serving path logs this once per boot;
/// it is not a request error, because the serial ladder is a correct answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The package declares no prefill graph with `batch_capacity > 1`.
    NoWidePrefill,
    /// Every wide graph is narrower than this cohort or its packed tokens.
    TooNarrow { lanes: usize, tokens: usize },
    /// This wave contains a lane the cohort stager cannot pack.
    Ineligible(&'static str),
    /// The lanes disagree on a value the graph stages once for the launch.
    SettingsDiffer,
}

impl Refusal {
    /// The operator-facing reason. Short, and it names the missing fact.
    pub(crate) fn reason(&self) -> String {
        match self {
            Self::NoWidePrefill => "the package declares no prefill graph with \
                 batch_capacity > 1 (DSV41 ships batch_capacity: 1 for all twenty); \
                 keeping the serial per-lane ladder"
                .to_string(),
            Self::TooNarrow { lanes, tokens } => format!(
                "no declared wide prefill graph holds {lanes} lanes × {tokens} packed tokens; \
                 keeping the serial per-lane ladder"
            ),
            Self::Ineligible(why) => {
                format!("cohort prefill does not take this wave: {why}")
            }
            Self::SettingsDiffer => "the lanes disagree on sampling or budget, which a \
                 prefill graph stages once for the launch; keeping the serial ladder"
                .to_string(),
        }
    }
}

/// Pick the smallest declared graph that holds the cohort and its packed rows.
///
/// The batch capacity is a hard bound: a graph whose `batch_capacity` is 1
/// cannot take two lanes even when its token capacity is large. The token
/// bound is the graph's packed capacity, not its name: that
/// narrow-capture package's `prefill256` holds 133 rows).
pub(crate) fn select(
    graphs: &[BatchGraph],
    lanes: usize,
    tokens: usize,
) -> Result<BatchGraph, Refusal> {
    if graphs.is_empty() {
        return Err(Refusal::NoWidePrefill);
    }
    graphs
        .iter()
        .filter(|g| g.batch >= lanes as u64 && g.tokens >= tokens as u64)
        .min_by_key(|g| (g.tokens, g.batch))
        .cloned()
        .ok_or(Refusal::TooNarrow { lanes, tokens })
}

/// A cohort launch this wave could make: one graph, one packed chunk per lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub graph: BatchGraph,
    /// Tokens each lane may contribute to this launch's packed run.
    pub chunk: usize,
    /// `min(remaining, chunk)` summed over the lanes: what the launch stages.
    pub tokens: usize,
}

impl Plan {
    /// The chunk a cohort can take from each lane: the graph's packed capacity
    /// split across the lanes, bounded by the operator's prefill chunk.
    pub(crate) fn chunk(graph: &BatchGraph, lanes: usize, prefill_chunk: usize) -> usize {
        let per_lane = graph.tokens / lanes.max(1) as u64;
        let per_lane = usize::try_from(per_lane).unwrap_or(usize::MAX).max(1);
        per_lane.min(prefill_chunk.max(1))
    }
}

/// Rows one block computes. The phase-3 measurement is tile-sensitive: more
/// rows per block reuse the converted weight column, fewer rows give small
/// shapes more blocks. The value changes only the launch shape, never the
/// per-row summation order.
pub(crate) fn rows_per_block(rows: u32, k: u32) -> u32 {
    let cap = rows.clamp(1, 8);
    if k <= 1280 {
        cap.min(4)
    } else {
        cap
    }
}

/// One node's replacement: the same five pointers, the same `rows/n/k`
/// scalars, and the phase-3 kernel's `rows_per_block` appended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GemvPatch {
    pub args: Vec<Vec<u8>>,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub shared: u32,
}

/// Whether a catalog function is the frozen DSV41 FP8 GEMV ABI.
pub(crate) fn is_gemv(function: &str) -> bool {
    function == "dsv41_fp8_gemv_kernel"
}

/// Patch one node, or `None` when its catalog widths/arguments are not the
/// frozen ABI. A `None` anywhere makes the whole plan `None`: a graph with
/// half its GEMVs on the package kernel and half on the phase-3 kernel is a
/// kernel mix the cache key does not describe.
pub(crate) fn patched_gemv(node: &NodeView<'_>) -> Option<GemvPatch> {
    const PTRS: usize = 5;
    const TOTAL: usize = 8;
    if node.args.len() != TOTAL
        || node.kinds.len() != TOTAL
        || !node.kinds[..PTRS].iter().all(|k| *k == 8)
        || !node.kinds[PTRS..].iter().all(|k| *k == 4)
    {
        return None;
    }
    let scalar = |i: usize| -> Option<u32> {
        node.args[i]
            .as_slice()
            .try_into()
            .ok()
            .map(u32::from_le_bytes)
    };
    let rows = scalar(5)?;
    let n = scalar(6)?;
    let k = scalar(7)?;
    if rows == 0 || n == 0 || k == 0 || k % 32 != 0 {
        return None;
    }
    let rpb = rows_per_block(rows, k);
    let mut args = node.args.to_vec();
    args.push(rpb.to_le_bytes().to_vec());
    Some(GemvPatch {
        args,
        grid: [u64::from(n.div_ceil(4)), u64::from(rows.div_ceil(rpb)), 1],
        block: [128, 1, 1],
        shared: 0,
    })
}

/// All-or-nothing selection over a graph's nodes.
///
/// `None` means at least one `dsv41_fp8_gemv_kernel` node could not be
/// patched; the caller must leave every node on the package's kernel. A graph
/// with no GEMV node also returns `None` (nothing to do is not a selection).
pub(crate) fn select_gemvs(nodes: &[NodeView<'_>]) -> Option<Vec<GemvPatch>> {
    let mut patches = Vec::new();
    for node in nodes {
        match patched_gemv(node) {
            Some(p) => patches.push(p),
            None => return None,
        }
    }
    (!patches.is_empty()).then_some(patches)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(rows: u32, n: u32, k: u32) -> Vec<Vec<u8>> {
        vec![
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            rows.to_le_bytes().to_vec(),
            n.to_le_bytes().to_vec(),
            k.to_le_bytes().to_vec(),
        ]
    }

    fn widths() -> Vec<u32> {
        vec![8, 8, 8, 8, 8, 4, 4, 4]
    }

    fn node<'a>(args: &'a [Vec<u8>], kinds: &'a [u32], grid: [u64; 3]) -> NodeView<'a> {
        NodeView {
            args,
            grid,
            block: [128, 1, 1],
            kinds,
        }
    }

    fn execution(
        name: &str,
        kind: &str,
        batch: u64,
        tokens: u64,
        packed: u64,
    ) -> ember_core::manifest::ExecutionGraphRow {
        ember_core::manifest::ExecutionGraphRow {
            name: name.to_string(),
            kind: kind.to_string(),
            sampling_mode: "general".to_string(),
            batch_capacity: batch,
            token_capacity: tokens,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            speculation_enabled: None,
            draft_source: 0,
            confidence_width: 0,
            estimated_duration_ns: 0,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    }

    #[test]
    fn only_a_signed_wide_prefill_row_is_a_candidate() {
        let rows = vec![
            execution("prefill4096", "prefill", 1, 4096, 0),
            execution("decode32", "decode", 32, 1, 0),
            execution("prefill8192", "prefill", 32, 8192, 9000),
            execution("prefill512", "prefill", 8, 512, 0),
        ];
        let candidates = BatchGraph::from_execution(&rows);
        assert_eq!(
            candidates,
            vec![
                BatchGraph {
                    name: "prefill512".to_string(),
                    batch: 8,
                    tokens: 512,
                },
                BatchGraph {
                    name: "prefill8192".to_string(),
                    batch: 32,
                    // packed_token_capacity wins over token_capacity
                    tokens: 9000,
                },
            ],
            "batch_capacity: 1 and decode rows are not prefill cohort candidates"
        );
        assert_eq!(
            BatchGraph::from_execution(&rows[..2]).len(),
            0,
            "a batch-1 package has no candidate at all"
        );
    }

    #[test]
    fn a_batch_one_package_has_no_candidate() {
        let graphs = vec![BatchGraph {
            name: "prefill128".to_string(),
            batch: 1,
            tokens: 128,
        }];
        assert_eq!(
            select(&graphs, 2, 2),
            Err(Refusal::TooNarrow {
                lanes: 2,
                tokens: 2
            })
        );
        assert_eq!(select(&[], 2, 2), Err(Refusal::NoWidePrefill));
    }

    #[test]
    fn the_smallest_graph_that_holds_the_pack_wins() {
        let graphs = vec![
            BatchGraph {
                name: "prefill4096".to_string(),
                batch: 32,
                tokens: 4096,
            },
            BatchGraph {
                name: "prefill8192".to_string(),
                batch: 32,
                tokens: 8192,
            },
            BatchGraph {
                name: "prefill512".to_string(),
                batch: 4,
                tokens: 512,
            },
        ];
        assert_eq!(
            select(&graphs, 32, 4096).expect("fits").name,
            "prefill4096",
            "32 lanes × 128 tokens is the 4096 bucket"
        );
        assert_eq!(
            select(&graphs, 4, 500).expect("fits").name,
            "prefill512",
            "four lanes of 125 tokens fit the 512 bucket"
        );
        assert_eq!(
            select(&graphs, 32, 4097).expect("fits").name,
            "prefill8192",
            "the next bucket holds the overflow"
        );
        assert_eq!(
            select(&graphs, 32, 8193),
            Err(Refusal::TooNarrow {
                lanes: 32,
                tokens: 8193
            })
        );
    }

    #[test]
    fn the_patch_keeps_the_five_pointers_and_appends_the_tile() {
        let a = args(64, 1280, 5120);
        let kinds = widths();
        let n = node(&a, &kinds, [320, 64, 1]);
        let p = patched_gemv(&n).expect("frozen ABI patches");
        assert_eq!(p.args.len(), 9, "the phase-3 kernel takes one more arg");
        assert_eq!(p.args[..5], a[..5], "the five pointers are unchanged");
        assert_eq!(p.args[5], 64u32.to_le_bytes(), "rows stays the graph's M");
        assert_eq!(p.args[6], 1280u32.to_le_bytes(), "n is unchanged");
        assert_eq!(p.args[7], 5120u32.to_le_bytes(), "k is unchanged");
        assert_eq!(
            p.args[8],
            8u32.to_le_bytes(),
            "k > 1280 takes the 8-row tile"
        );
        assert_eq!(p.grid, [320, 8, 1], "ceil(64 / 8) block rows");
        assert_eq!(p.block, [128, 1, 1]);
        assert_eq!(p.shared, 0);
    }

    #[test]
    fn a_small_k_takes_a_four_row_tile_and_short_m_one_row() {
        let a = args(8, 32768, 1280);
        let kinds = widths();
        let p = patched_gemv(&node(&a, &kinds, [8192, 8, 1])).expect("patches");
        assert_eq!(p.args[8], 4u32.to_le_bytes());
        assert_eq!(p.grid, [8192, 2, 1]);

        let a = args(3, 512, 5120);
        let p = patched_gemv(&node(&a, &kinds, [128, 3, 1])).expect("patches");
        assert_eq!(p.args[8], 3u32.to_le_bytes(), "rows clamp to the graph's M");
        assert_eq!(p.grid, [128, 1, 1]);
    }

    #[test]
    fn a_malformed_node_makes_the_whole_plan_fall_back() {
        let good_args = args(8, 1280, 5120);
        let bad_args = args(8, 0, 5120);
        let kinds = widths();
        let mut bad_kinds = kinds.clone();
        bad_kinds[0] = 4;
        let good = node(&good_args, &kinds, [320, 8, 1]);
        let zero_n = node(&bad_args, &kinds, [320, 8, 1]);
        let wrong_width = node(&good_args, &bad_kinds, [320, 8, 1]);
        let short_args = node(&good_args[..7], &kinds, [320, 8, 1]);

        assert!(select_gemvs(&[good]).is_some(), "one valid node is a plan");
        assert!(
            select_gemvs(&[good, zero_n]).is_none(),
            "one malformed node kills the coexisting valid node"
        );
        assert!(select_gemvs(&[wrong_width]).is_none());
        assert!(select_gemvs(&[short_args]).is_none());
        assert!(
            select_gemvs(&[]).is_none(),
            "nothing to patch is not a selection"
        );
    }

    #[test]
    fn eight_prefilling_lanes_share_one_declared_wide_launch() {
        let graphs = vec![
            BatchGraph {
                name: "prefill1024".to_string(),
                batch: 4,
                tokens: 1024,
            },
            BatchGraph {
                name: "prefill8192".to_string(),
                batch: 8,
                tokens: 8192,
            },
        ];
        // Eight lanes, each with an 800-token remaining prompt: 6,400 packed
        // rows. Only the batch-8 graph can take them, so one launch does.
        let plan = select(&graphs, 8, 8 * 800).expect("the batch-8 graph holds the cohort");
        assert_eq!(plan.name, "prefill8192");
        assert_eq!(
            Plan::chunk(&plan, 8, 4096),
            1024,
            "8,192 packed rows split over eight lanes"
        );
        assert_eq!(
            Plan::chunk(&plan, 8, 4096) * 8,
            8192,
            "the planned chunk fills the graph's packed capacity"
        );
    }

    #[test]
    fn eight_lanes_cannot_share_a_batch_one_catalogue() {
        let graphs: Vec<BatchGraph> = [128u64, 256, 512, 1024, 2048, 4096]
            .into_iter()
            .map(|tokens| BatchGraph {
                name: format!("prefill{tokens}"),
                batch: 1,
                tokens,
            })
            .collect();
        assert_eq!(
            select(&graphs, 8, 8),
            Err(Refusal::TooNarrow {
                lanes: 8,
                tokens: 8
            }),
            "a batch_capacity: 1 graph stages one request's rows, never eight"
        );
        let signed = vec![execution("prefill4096", "prefill", 1, 4096, 0)];
        assert!(BatchGraph::from_execution(&signed).is_empty());
    }

    #[test]
    fn the_chunk_is_the_graphs_pack_split_over_the_lanes() {
        let graph = BatchGraph {
            name: "prefill8192".to_string(),
            batch: 32,
            tokens: 8192,
        };
        assert_eq!(Plan::chunk(&graph, 32, 2048), 256);
        assert_eq!(
            Plan::chunk(&graph, 4, 2048),
            2048,
            "the operator chunk caps the per-lane run"
        );
        assert_eq!(
            Plan::chunk(&graph, 64, 2048),
            128,
            "more lanes than the graph can hold still splits the pack"
        );
    }

    #[test]
    fn only_the_frozen_function_name_is_claimed() {
        assert!(is_gemv("dsv41_fp8_gemv_kernel"));
        assert!(!is_gemv("dsv41_fp8_gemv_batched_kernel"));
        assert!(!is_gemv("fp8_gemm_kernel"));
    }
}
