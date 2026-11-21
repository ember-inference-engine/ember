//! Dense decode state-base shift.
//!
//! The signed dense `decodeN` graphs reach the MLA state through
//! `UnifiedDecodeKernel`. The kernel's argument 1 is the state-pool base for
//! that layer (the layer band starts at `state_pool + 0x10800` for layer 1) and
//! argument 8 is the state row stride (`0x2e7200`). The mechanism is
//! that compact row `r` reads `base + r * stride`; the concat writer fills the
//! staged one-based row, so row 0 reads the never-written state row 0. This
//! module moves every `UnifiedDecodeKernel` state base by exactly one row
//! stride so compact row `r` addresses state row `r + 1`, the row the writer
//! filled.
//!
//! **Measured limit:** on the real DSV41 gb202 package the
//! `module-1803` SASS shows `a1`/`a8` form the unified kernel's **state write**
//! address (`UBLKCP.S.G`), not its attention read address. The shift is still
//! the requested all-or-nothing node patch and the live arms confirm it reaches
//! the kernel; it does not change the published compact-row read. The selector
//! is therefore an opt-in experiment, never the default.
//!
//! [`select`] is all-or-nothing and typed: the graph is patched only when every
//! `UnifiedDecodeKernel` node carries the 8-byte base/stride arguments, its
//! stride scalar is exactly one row stride, and the shifted base (plus the
//! launch's last row) stays inside the declared `state_pool`. Any disagreement
//! is a [`Refusal`] and no node in that graph is touched.
//!
//! The default is [`DecodeStateBase::Package`]; the shift is the opt-in
//! `--decode-state-base shift` arm. A graph whose name is not `decodeN` with
//! `N >= 2` is never patched: the single-row `decode1` path is measured
//! correct, and the shift would move its already-correct base to row 2.

/// The dense decode state row stride, from the signed `decode2` attention and
/// concat-writer arguments (`a8`/`a4` on the real DSV41 gb202 package).
pub(crate) const STATE_ROW_STRIDE: u64 = 0x2e7200;

/// `UnifiedDecodeKernel` argument index the design names the state base. The
/// real kernel uses it for the state write, but the all-or-nothing
/// caller still patches the signed argument the design specifies.
const STATE_BASE: usize = 1;
/// `UnifiedDecodeKernel` argument index of the state row stride.
const STATE_STRIDE: usize = 8;
/// The narrowest arguments the base/stride pair needs. The real graph carries
/// nine (`pertok`) or eighteen (the mapped variant) arguments.
const MIN_ARGS: usize = 9;

/// Operator-facing policy for the dense decode state base.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum DecodeStateBase {
    /// Keep every signed node argument byte-for-byte (the default).
    #[default]
    Package,
    /// Move every `UnifiedDecodeKernel` state base by one row stride.
    Shift,
}

impl DecodeStateBase {
    pub(crate) fn shift(self) -> bool {
        matches!(self, Self::Shift)
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Package => "package",
            Self::Shift => "shift",
        }
    }
}

/// The mapped `state_pool` region a shifted base must stay inside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pool {
    pub base: u64,
    pub bytes: u64,
}

/// The plan's `state_pool` buffer and the allocation it lives in.
///
/// The package declares the buffer; the allocation table is the only place its
/// base address is recorded. A package without a state pool has nothing to
/// shift, and the caller keeps the signed arguments.
pub(crate) fn state_pool(plan: &ember_core::LoadPlan) -> Option<Pool> {
    let buffer = plan.buffers.iter().find(|b| b.name == "state_pool")?;
    let device = buffer.device.as_deref()?;
    let allocation = plan.allocations.iter().find(|a| a.name == device)?;
    let base = allocation.va.checked_add(buffer.offset.unwrap_or(0))?;
    Some(Pool {
        base,
        bytes: buffer.capacity.max(plan.state_pool_bytes),
    })
}

/// Why one graph's state base was not shifted. The graph keeps every signed
/// node argument when this is returned; nothing is half-patched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// A launch with no rows cannot address a state row.
    NoRows,
    /// A graph with no `UnifiedDecodeKernel` node: the shift has no target.
    NoAttentionNodes,
    /// A node names a catalog row the package does not carry.
    MissingCatalog(usize),
    /// A `UnifiedDecodeKernel` node does not carry the base/stride pair.
    MalformedNode { index: usize, args: usize },
    /// The node's `a8` is not the measured dense state row stride.
    StrideMismatch { index: usize, stride: u64 },
    /// The signed base, or its one-row shift, is outside the state pool.
    OutOfPool { index: usize, base: u64 },
}

impl Refusal {
    /// Short operator string naming the node and the refused value.
    pub(crate) fn reason(&self) -> String {
        match *self {
            Refusal::NoRows => "rows 0: a decode launch has at least one row".to_string(),
            Refusal::NoAttentionNodes => {
                "no UnifiedDecodeKernel node to shift".to_string()
            }
            Refusal::MissingCatalog(index) => {
                format!("record {index} names a catalog row that does not exist")
            }
            Refusal::MalformedNode { index, args } => format!(
                "UnifiedDecodeKernel record {index} has {args} argument(s), not the \
                 8-byte base at a1 / stride at a8"
            ),
            Refusal::StrideMismatch { index, stride } => format!(
                "UnifiedDecodeKernel record {index} state stride {stride:#x} != {STATE_ROW_STRIDE:#x}"
            ),
            Refusal::OutOfPool { index, base } => format!(
                "UnifiedDecodeKernel record {index} state base {base:#x} (+ one row) is outside \
                 the state pool"
            ),
        }
    }
}

/// One node's rewritten arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Patch {
    /// Node ordinal: the index in `Graph::records` with edge records excluded
    /// (the builder's `record_node` ordinal).
    pub index: usize,
    pub args: Vec<Vec<u8>>,
}

/// The `decodeN` width in a graph name, when the name has one.
pub(crate) fn graph_width(name: &str) -> Option<u32> {
    name.strip_prefix("decode")?.parse().ok()
}

/// Whether this graph is a multi-row dense decode graph the shift may claim.
///
/// `decode1` is deliberately excluded: its measured dense path is correct, and
/// the shift would move its state read from row 1 to row 2.
pub(crate) fn shiftable(name: &str) -> Option<u32> {
    graph_width(name).filter(|width| *width >= 2)
}

fn word(args: &[Vec<u8>], index: usize) -> Option<u64> {
    let bytes: [u8; 8] = args.get(index)?.as_slice().try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// Select every `UnifiedDecodeKernel` node in one graph and shift its state
/// base by one row stride.
///
/// `pool` is the mapped `state_pool` region and `rows` the graph's declared
/// width. Every attention node must agree before any patch is returned.
pub(crate) fn select(
    graph: &ember_core::Graph,
    catalog: &[ember_core::manifest::CatalogRow],
    pool: Pool,
    rows: u32,
) -> Result<Vec<Patch>, Refusal> {
    if rows == 0 {
        return Err(Refusal::NoRows);
    }
    let pool_end = pool
        .base
        .checked_add(pool.bytes)
        .ok_or(Refusal::OutOfPool {
            index: 0,
            base: pool.base,
        })?;
    let mut patches = Vec::new();
    let mut ordinal = 0usize;
    for record in &graph.records {
        if let ember_core::Record::Node(node) = record {
            let row = catalog
                .get(node.catalog as usize)
                .ok_or(Refusal::MissingCatalog(ordinal))?;
            if row.function.contains("UnifiedDecodeKernel") {
                patches.push(patch_node(ordinal, node, row, pool, pool_end, rows)?);
            }
        }
        if !matches!(record, ember_core::Record::Edge(_)) {
            ordinal += 1;
        }
    }
    if patches.is_empty() {
        return Err(Refusal::NoAttentionNodes);
    }
    Ok(patches)
}

fn patch_node(
    index: usize,
    node: &ember_core::graph::Node,
    row: &ember_core::manifest::CatalogRow,
    pool: Pool,
    pool_end: u64,
    rows: u32,
) -> Result<Patch, Refusal> {
    let args = &node.args;
    let kinds = &row.kinds;
    if args.len() < MIN_ARGS
        || kinds.len() < MIN_ARGS
        || kinds[STATE_BASE] != 8
        || kinds[STATE_STRIDE] != 8
        || args[STATE_BASE].len() != 8
        || args[STATE_STRIDE].len() != 8
    {
        return Err(Refusal::MalformedNode {
            index,
            args: args.len(),
        });
    }
    let base = word(args, STATE_BASE).ok_or(Refusal::MalformedNode {
        index,
        args: args.len(),
    })?;
    let stride = word(args, STATE_STRIDE).ok_or(Refusal::MalformedNode {
        index,
        args: args.len(),
    })?;
    if stride != STATE_ROW_STRIDE {
        return Err(Refusal::StrideMismatch { index, stride });
    }
    // The signed base is inside the pool, and the shifted base plus the last
    // compact row's read stays inside it. A pointer elsewhere (another
    // allocation, a descriptor) is refused rather than shifted blindly.
    if base < pool.base || base >= pool_end {
        return Err(Refusal::OutOfPool { index, base });
    }
    let shifted = base
        .checked_add(stride)
        .ok_or(Refusal::OutOfPool { index, base })?;
    let last = u64::from(rows)
        .saturating_sub(1)
        .checked_mul(stride)
        .and_then(|span| shifted.checked_add(span))
        .ok_or(Refusal::OutOfPool { index, base })?;
    if last >= pool_end {
        return Err(Refusal::OutOfPool { index, base });
    }
    let mut args = args.clone();
    args[STATE_BASE] = shifted.to_le_bytes().to_vec();
    Ok(Patch { index, args })
}

#[cfg(test)]
mod tests {
    use super::*;

    const POOL: Pool = Pool {
        base: 0x880_0000_0000,
        bytes: 0x6000_0000,
    };

    fn catalog_row(function: &str, kinds: Vec<u32>) -> ember_core::manifest::CatalogRow {
        ember_core::manifest::CatalogRow {
            module: "packager".to_string(),
            function: function.to_string(),
            kinds,
            attrs: Vec::new(),
        }
    }

    fn attention_args(base: u64, stride: u64) -> Vec<Vec<u8>> {
        // The nine-argument `pertok` variant: a0 descriptor, a1 the state base,
        // a2..a7 descriptors/scalars, a8 the state row stride.
        let mut args = vec![
            vec![0u8; 40],
            base.to_le_bytes().to_vec(),
            vec![0u8; 24],
            vec![0u8; 48],
            vec![0u8; 40],
            0u32.to_le_bytes().to_vec(),
            0u32.to_le_bytes().to_vec(),
            vec![0u8; 16],
            stride.to_le_bytes().to_vec(),
        ];
        args[5] = 1_031_967_726u32.to_le_bytes().to_vec();
        args[6] = 1_065_353_216u32.to_le_bytes().to_vec();
        args
    }

    fn attention_kinds(args: usize) -> Vec<u32> {
        let mut kinds = vec![8u32; args];
        kinds[5] = 4;
        kinds[6] = 4;
        kinds
    }

    fn node(catalog: u64, args: Vec<Vec<u8>>) -> ember_core::Record {
        ember_core::Record::Node(ember_core::graph::Node {
            catalog,
            grid: [2, 1, 2],
            block: [288, 1, 1],
            shared: 97_024,
            args,
            slots: Vec::new(),
        })
    }

    fn catalog(args: &[Vec<u8>]) -> Vec<ember_core::manifest::CatalogRow> {
        vec![catalog_row(
            "kernel_cutlass_kernel_pertok_b12xattention_sharedmlakernelUnifiedDecodeKernel_object",
            attention_kinds(args.len()),
        )]
    }

    fn graph(records: Vec<ember_core::Record>) -> ember_core::Graph {
        ember_core::Graph { records }
    }

    #[test]
    fn the_state_base_moves_by_exactly_one_row_stride() {
        let base = POOL.base + 0x10800;
        let args = attention_args(base, STATE_ROW_STRIDE);
        let g = graph(vec![node(0, args.clone())]);
        let patches = select(&g, &catalog(&args), POOL, 2).expect("the dense node shifts");
        assert_eq!(patches.len(), 1);
        assert_eq!(patches[0].index, 0);
        let mut want = args.clone();
        want[STATE_BASE] = (base + STATE_ROW_STRIDE).to_le_bytes().to_vec();
        assert_eq!(patches[0].args, want);
        // Every other argument, including the per-position scalars, is byte-exact.
        for (at, (got, original)) in patches[0].args.iter().zip(args.iter()).enumerate() {
            if at != STATE_BASE {
                assert_eq!(got, original, "argument {at} changed");
            }
        }
    }

    #[test]
    fn every_attention_node_is_shifted_together() {
        let args = attention_args(POOL.base + 0x10800, STATE_ROW_STRIDE);
        let later = attention_args(POOL.base + 0x21000, STATE_ROW_STRIDE);
        let rows = vec![node(0, args.clone()), node(0, later.clone())];
        let patches = select(&graph(rows), &catalog(&args), POOL, 2).expect("both shift");
        assert_eq!(patches.len(), 2);
        assert_eq!(patches[1].index, 1);
        assert_eq!(
            patches[1].args[STATE_BASE],
            (POOL.base + 0x21000 + STATE_ROW_STRIDE)
                .to_le_bytes()
                .to_vec()
        );
    }

    #[test]
    fn a_stride_other_than_one_row_refuses_the_whole_graph() {
        let good = attention_args(POOL.base + 0x10800, STATE_ROW_STRIDE);
        let bad = attention_args(POOL.base + 0x21000, 0x2000);
        let g = graph(vec![node(0, good.clone()), node(0, bad)]);
        assert_eq!(
            select(&g, &catalog(&good), POOL, 2),
            Err(Refusal::StrideMismatch {
                index: 1,
                stride: 0x2000
            })
        );
    }

    #[test]
    fn a_short_node_is_not_half_patched() {
        let good = attention_args(POOL.base + 0x10800, STATE_ROW_STRIDE);
        let mut short = attention_args(POOL.base + 0x21000, STATE_ROW_STRIDE);
        short.pop();
        let g = graph(vec![node(0, good.clone()), node(0, short)]);
        assert_eq!(
            select(&g, &catalog(&good), POOL, 2),
            Err(Refusal::MalformedNode { index: 1, args: 8 })
        );
    }

    #[test]
    fn a_four_byte_state_pointer_is_the_phase_pair_abi_not_this_one() {
        let mut args = attention_args(POOL.base + 0x10800, STATE_ROW_STRIDE);
        args[STATE_BASE] = vec![0u8; 4];
        let mut kinds = attention_kinds(args.len());
        kinds[STATE_BASE] = 4;
        let catalog = vec![catalog_row("...UnifiedDecodeKernel...", kinds)];
        assert_eq!(
            select(&graph(vec![node(0, args)]), &catalog, POOL, 2),
            Err(Refusal::MalformedNode { index: 0, args: 9 })
        );
    }

    #[test]
    fn a_missing_catalog_row_is_named() {
        let args = attention_args(POOL.base + 0x10800, STATE_ROW_STRIDE);
        assert_eq!(
            select(&graph(vec![node(0, args)]), &[], POOL, 2),
            Err(Refusal::MissingCatalog(0))
        );
    }

    #[test]
    fn a_base_outside_the_state_pool_is_refused() {
        let args = attention_args(0x7f00_0000_0000, STATE_ROW_STRIDE);
        assert_eq!(
            select(
                &graph(vec![node(0, args.clone())]),
                &catalog(&args),
                POOL,
                2
            ),
            Err(Refusal::OutOfPool {
                index: 0,
                base: 0x7f00_0000_0000
            })
        );
    }

    #[test]
    fn the_last_declared_row_must_still_fit_the_pool() {
        // A 32-row graph whose shifted base leaves fewer than 31 rows of room.
        let mut pool = POOL;
        pool.bytes = 0x2e7200 * 8;
        let args = attention_args(pool.base + 0x10800, STATE_ROW_STRIDE);
        assert_eq!(
            select(
                &graph(vec![node(0, args.clone())]),
                &catalog(&args),
                pool,
                32
            ),
            Err(Refusal::OutOfPool {
                index: 0,
                base: pool.base + 0x10800
            })
        );
    }

    #[test]
    fn a_graph_without_attention_nodes_names_that_refusal() {
        let args = vec![vec![0u8; 8]; 9];
        let catalog = vec![catalog_row("something_else", vec![8u32; 9])];
        assert_eq!(
            select(&graph(vec![node(0, args)]), &catalog, POOL, 2),
            Err(Refusal::NoAttentionNodes)
        );
    }

    #[test]
    fn edges_do_not_advance_the_node_ordinal_but_binds_do() {
        let args = attention_args(POOL.base + 0x10800, STATE_ROW_STRIDE);
        let edge = ember_core::Record::Edge(ember_core::graph::Edge {
            from: 0,
            to: 1,
            tag: [0u8; 8],
        });
        let bind = ember_core::Record::Bind(ember_core::graph::Bind {
            src: "device-a".to_string(),
            src_offset: 0,
            dst: "device-b".to_string(),
            dst_offset: 0,
            size: 8,
        });
        let g = graph(vec![
            edge,
            node(0, args.clone()),
            bind,
            node(0, args.clone()),
        ]);
        let patches = select(&g, &catalog(&args), POOL, 2).expect("both shift");
        assert_eq!(
            patches.iter().map(|p| p.index).collect::<Vec<_>>(),
            vec![0, 2]
        );
    }

    #[test]
    fn only_decode_widths_at_least_two_are_shiftable() {
        assert_eq!(graph_width("decode2"), Some(2));
        assert_eq!(graph_width("decode32"), Some(32));
        assert_eq!(graph_width("decode1"), Some(1));
        assert_eq!(graph_width("prefill128"), None);
        assert_eq!(shiftable("decode1"), None);
        assert_eq!(shiftable("decode2"), Some(2));
        assert_eq!(shiftable("decode32"), Some(32));
        assert_eq!(shiftable("prefill128"), None);
    }

    #[test]
    fn the_default_policy_keeps_the_signed_base() {
        assert_eq!(DecodeStateBase::default(), DecodeStateBase::Package);
        assert!(!DecodeStateBase::Package.shift());
        assert!(DecodeStateBase::Shift.shift());
        assert_eq!(DecodeStateBase::Shift.as_str(), "shift");
    }
}
