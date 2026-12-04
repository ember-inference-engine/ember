//! Phase-5 multi-row decode: one launch for a batch of decode rows.
//!
//! A multi-row launch assembled by widening one signed decode graph fails when
//! the rows are addressed through the graph's baked row geometry: the staged
//! bytes are correct but one lane's tokens flip because two rows resolve to
//! the same page-table/state row. This module therefore owns a step whose
//! **row axis is an explicit argument**, not graph geometry:
//!
//! * [`Step`] is the plan: `rows` independent [`Row`]s, each with its own
//!   slot (page-table/state row) and attention position;
//! * [`StepShape`] is the geometry every launch derives from that row count
//!   ([`StepShape::split_grid`], [`StepShape::combine_grid`],
//!   [`StepShape::act_grid`], [`StepShape::gemv_grid`]), so the split/combine
//!   pair, the activation quantizer and the FP8 GEMV always see the same row
//!   count;
//! * [`patch_nodes`] is the integration seam: it checks the package's
//!   `attn_split_kernel`/`attn_combine_kernel` ABI and rewrites only the row
//!   argument and the launch geometry. Any disagreement returns `None`; a
//!   split is never patched without a matching fold.
//!
#![allow(dead_code)] // the step geometry is exercised by the tests and the device harness

use crate::decode_attn::NodeView;

/// Operator choice for the dense decode step.
///
/// `package` is the default and keeps the signed graph's split/combine pair and
/// its FP8 GEMV. `ember` replaces each kernel class independently: the phase-5
/// split/fold pair when it validates, and the final logits GEMV when its ABI
/// and baked row count match. A class that does not match keeps the publisher's
/// kernels without vetoing the other class. The flag never widens a graph's
/// declared width.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodeStep {
    Package,
    Ember,
}

impl DecodeStep {
    /// Whether the Ember-owned step may claim this boot's decode nodes.
    pub(crate) fn ember(self) -> bool {
        matches!(self, Self::Ember)
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Package => "package",
            Self::Ember => "ember",
        }
    }
}

/// Reserved module name in the session's module table.
pub(crate) const MODULE: &str = "ember-decode-batch";
/// The multi-row attention split entry point.
pub(crate) const SPLIT_KERNEL: &str = "dsv41_multirow_attn_split_kernel";
/// The multi-row attention split fold.
pub(crate) const COMBINE_KERNEL: &str = "dsv41_multirow_attn_combine_kernel";
/// The checkpoint's activation quantizer.
pub(crate) const ACT_QUANT_KERNEL: &str = "dsv41_act_quant_kernel";
/// The phase-2 batch-1 FP8 GEMV (the control arm).
pub(crate) const GEMV_KERNEL: &str = "dsv41_fp8_gemv_kernel";
/// The phase-3 batched FP8 GEMV (one weight plane, `rows` output rows).
pub(crate) const GEMV_BATCHED_KERNEL: &str = "dsv41_fp8_gemv_batched_kernel";

const PTX: &str = include_str!("decode_batch.ptx");

/// The kernel image as a NUL-terminated C string for `cuModuleLoadData`.
pub(crate) fn image() -> Vec<u8> {
    let mut bytes = PTX.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

/// One row of a decode step: the slot selects the page table/state row and the
/// position is the row's own attention extent. Both are explicit so two rows
/// can never share a page-table row unless the caller builds one [`Step`] per
/// generated row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Row {
    pub slot: i64,
    pub position: i64,
}

/// Why a step was refused. The strings are operator-facing and name the field
/// and the refused value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// A step with no rows.
    NoRows,
    /// The row vector does not match the shape's declared row count.
    RowCount { rows: usize, declared: u32 },
    /// A negative page-table/state row.
    BadSlot(i64),
    /// A negative attention position.
    BadPosition(i64),
    /// Two rows address the same page-table/state row.
    DuplicateSlot(i64),
    /// `heads` outside the kernel's head groups.
    BadHeads(u32),
    /// `head_dim` outside the 8-multiple tile range.
    BadHeadDim(u32),
    /// Zero page token count.
    BadPage(u32),
    /// Splits outside the measured range.
    BadSplits(u32),
    /// A zero page stride, or a `k` that is not a positive multiple of 32.
    BadWidth(u32),
    /// A zero logit width for the final GEMV.
    BadLogitWidth(u32),
    /// The graph its name declares is not the row set this step would launch.
    GraphWidth { declared: u32, rows: u32 },
    /// The graph has no `attn_split_kernel` node to replace.
    NoSplitNodes,
    /// A split node has no matching fold node.
    UnmatchedSplit(usize),
    /// A fold node is left over after every split was paired.
    UnpairedCombine(usize),
    /// A split/fold pair does not carry the phase-5 ABI.
    MalformedPair(usize),
    /// A `dsv41_fp8_gemv_kernel` node is not the frozen eight-argument ABI.
    MalformedGemv(usize),
    /// A graph node names a catalog row the package does not carry.
    MissingCatalog(usize),
    ForeignAttention(&'static str, usize),
    /// The graph has no GEMV-like node for the final logits projection.
    NoGemvNodes,
}

impl Refusal {
    /// Short operator string naming the field and value.
    pub(crate) fn reason(&self) -> String {
        match *self {
            Refusal::NoRows => "rows 0: a decode step has at least one row".to_string(),
            Refusal::RowCount { rows, declared } if rows > declared as usize => {
                format!("rows {rows} exceed declared {declared}")
            }
            Refusal::RowCount { rows, declared } => {
                format!("rows {rows} != declared {declared}")
            }
            Refusal::BadSlot(slot) => format!("slot {slot} is negative"),
            Refusal::BadPosition(position) => format!("position {position} is negative"),
            Refusal::DuplicateSlot(slot) => format!("slot {slot} is used by two rows"),
            Refusal::BadHeads(heads) => format!("heads {heads} not in 1..=64"),
            Refusal::BadHeadDim(head_dim) => {
                format!("head_dim {head_dim} not an 8-multiple in 8..=512")
            }
            Refusal::BadPage(page_tokens) => format!("page_tokens {page_tokens} == 0"),
            Refusal::BadSplits(splits) => format!("splits {splits} not in 1..=128"),
            // `k` is at least 8 after the head checks, so zero is the page
            // stride and anything else is a misaligned reduction width.
            Refusal::BadWidth(0) => "page_stride 0 == 0".to_string(),
            Refusal::BadWidth(k) => format!("k {k} not a multiple of 32"),
            Refusal::BadLogitWidth(n) => format!("n {n} == 0"),
            Refusal::GraphWidth { declared, rows } => {
                format!("graph declares {declared} row(s), step has {rows}")
            }
            Refusal::NoSplitNodes => "no attn_split_kernel node to replace".to_string(),
            Refusal::UnmatchedSplit(index) => {
                format!("split record {index} has no matching fold")
            }
            Refusal::UnpairedCombine(index) => {
                format!("fold record {index} has no matching split")
            }
            Refusal::MalformedPair(index) => {
                format!("split/fold record {index} is not the phase-5 ABI")
            }
            Refusal::MalformedGemv(index) => {
                format!("dsv41_fp8_gemv_kernel record {index} is not the frozen ABI")
            }
            Refusal::MissingCatalog(index) => {
                format!("record {index} names a catalog row that does not exist")
            }
            Refusal::ForeignAttention(function, args) => {
                format!("{function} takes {args} argument(s), not the phase-5 18/6-argument ABI")
            }
            Refusal::NoGemvNodes => "no GEMV-like node for the final logits projection".to_string(),
        }
    }
}

/// Geometry of one multi-row step. Every launch in the step is derived from
/// these fields, and [`StepShape::validate`] admits exactly the shapes the PTX
/// kernels implement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StepShape {
    pub rows: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub page_tokens: u32,
    pub page_stride: u32,
    pub splits: u32,
    /// Logit width of the final FP8 GEMV.
    pub n: u32,
}

impl StepShape {
    /// Reduction width of one row's attention vector.
    pub(crate) fn k(&self) -> u32 {
        self.heads * self.head_dim
    }

    /// Whether the kernels implement this shape.
    pub(crate) fn validate(&self) -> Result<(), Refusal> {
        if self.rows == 0 {
            return Err(Refusal::NoRows);
        }
        if self.rows > 32 {
            // `declared` is the kernel's row ceiling; the reason reads as an
            // overrun rather than a vector-length mismatch.
            return Err(Refusal::RowCount {
                rows: self.rows as usize,
                declared: 32,
            });
        }
        if !(1..=64).contains(&self.heads) {
            return Err(Refusal::BadHeads(self.heads));
        }
        if !self.head_dim.is_multiple_of(8) || !(8..=512).contains(&self.head_dim) {
            return Err(Refusal::BadHeadDim(self.head_dim));
        }
        if self.page_tokens == 0 {
            return Err(Refusal::BadPage(self.page_tokens));
        }
        if self.page_stride == 0 {
            return Err(Refusal::BadWidth(0));
        }
        if !(1..=128).contains(&self.splits) {
            return Err(Refusal::BadSplits(self.splits));
        }
        let k = self.k();
        if k == 0 || !k.is_multiple_of(32) {
            return Err(Refusal::BadWidth(k));
        }
        if self.n == 0 {
            return Err(Refusal::BadLogitWidth(self.n));
        }
        Ok(())
    }

    /// Split launch: one block per (head group of 8, row, split).
    pub(crate) fn split_grid(&self) -> [u32; 3] {
        [self.heads.div_ceil(8), self.rows, self.splits]
    }

    /// Fold launch: one block per (head, row).
    pub(crate) fn combine_grid(&self) -> [u32; 3] {
        [self.heads, self.rows, 1]
    }

    /// Activation-quantizer launch: one block per (1,024-wide `k` chunk, row).
    pub(crate) fn act_grid(&self) -> [u32; 3] {
        [self.k().div_ceil(1024), self.rows, 1]
    }

    /// FP8 GEMV launch: one block per (4-wide `n` chunk, row block).
    pub(crate) fn gemv_grid(&self) -> [u32; 3] {
        [
            self.n.div_ceil(4),
            self.rows.div_ceil(self.rows_per_block()),
            1,
        ]
    }

    /// Rows one GEMV block computes. The phase-4 tile rule is shared, so
    /// this step and the cohort prefill make the same launch choice.
    pub(crate) fn rows_per_block(&self) -> u32 {
        crate::prefill_batch::rows_per_block(self.rows, self.k())
    }

    /// Dynamic shared memory for the staged K/V tile: both operands, 32
    /// positions of `head_dim`, bf16.
    pub(crate) fn split_smem(&self) -> u32 {
        2 * 32 * self.head_dim * 2
    }

    /// Bytes the split kernel writes and the fold reads: every row, head and
    /// split publishes `head_dim` values plus the online-softmax pair.
    pub(crate) fn partials_bytes(&self) -> u64 {
        u64::from(self.rows)
            * u64::from(self.heads)
            * u64::from(self.splits)
            * u64::from(self.head_dim + 2)
            * 4
    }
}

/// A validated multi-row step: the shape plus one explicit [`Row`] per row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Step {
    pub shape: StepShape,
    pub rows: Vec<Row>,
}

impl Step {
    /// Validate the geometry and the row state. A slot may appear once: two
    /// rows sharing a page-table/state row is exactly the phase-5 failure.
    pub(crate) fn new(shape: StepShape, rows: Vec<Row>) -> Result<Self, Refusal> {
        shape.validate()?;
        if rows.len() != shape.rows as usize {
            return Err(Refusal::RowCount {
                rows: rows.len(),
                declared: shape.rows,
            });
        }
        validate_rows(&rows)?;
        Ok(Self { shape, rows })
    }

    /// The one-row step for `row`, keeping every other shape field. `None` when
    /// `row` is past the step.
    pub(crate) fn batch_one(&self, row: usize) -> Option<(StepShape, Row)> {
        let row = *self.rows.get(row)?;
        let mut shape = self.shape;
        shape.rows = 1;
        Some((shape, row))
    }
}

/// The dense decode graph's declared width, from its `decodeN` name.
pub(crate) fn graph_width(name: &str) -> Option<u32> {
    let digits = name.strip_prefix("decode")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u32>().ok().filter(|n| *n > 0)
}

/// Validate one row set: non-empty, non-negative, and no slot repeated.
fn validate_rows(rows: &[Row]) -> Result<(), Refusal> {
    if rows.is_empty() {
        return Err(Refusal::NoRows);
    }
    let mut small_mask = 0u64;
    let mut large_seen: Option<std::collections::BTreeSet<i64>> = None;
    for row in rows {
        if row.slot < 0 {
            return Err(Refusal::BadSlot(row.slot));
        }
        if row.position < 0 {
            return Err(Refusal::BadPosition(row.position));
        }
        if row.slot < 64 {
            let bit = 1u64 << (row.slot as u32);
            if small_mask & bit != 0 {
                return Err(Refusal::DuplicateSlot(row.slot));
            }
            small_mask |= bit;
        } else if !large_seen
            .get_or_insert_with(std::collections::BTreeSet::new)
            .insert(row.slot)
        {
            return Err(Refusal::DuplicateSlot(row.slot));
        }
    }
    Ok(())
}

/// The per-row state the dense decode stager already publishes: each lane's
/// physical request slot (the page-table/state row) and the position of the
/// token this step consumes.
///
/// `BatchLane::consumed` is the number of tokens the request has processed, so
/// it is exactly the pending token's attention position. The stager writes the
/// same slot into the submission row `row_slot_ids` and the same pages into
/// that physical slot's page-table row, which is what the owned split kernel
/// reads.
#[cfg(test)]
pub(crate) fn rows_for_lanes(
    lanes: &[crate::contract_stage::BatchLane],
) -> Result<Vec<Row>, Refusal> {
    let rows: Vec<Row> = lanes
        .iter()
        .map(|lane| Row {
            slot: lane.slot,
            position: lane.consumed,
        })
        .collect();
    validate_rows(&rows)?;
    Ok(rows)
}

pub(crate) fn rows_for_lane_refs(
    lanes: &[crate::contract_stage::BatchLaneRef<'_>],
) -> Result<Vec<Row>, Refusal> {
    let rows: Vec<Row> = lanes
        .iter()
        .map(|lane| Row {
            slot: lane.slot,
            position: lane.consumed,
        })
        .collect();
    validate_rows(&rows)?;
    Ok(rows)
}

/// The split/combine replacement for one declared decode row set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NodePatch {
    pub split_args: Vec<Vec<u8>>,
    pub split_grid: [u64; 3],
    pub split_block: [u64; 3],
    pub split_shared: u32,
    pub combine_args: Vec<Vec<u8>>,
    pub combine_grid: [u64; 3],
    pub combine_block: [u64; 3],
}

/// `attn_split_kernel`: eight pointers then ten scalars.
const SPLIT_PTRS: usize = 8;
const SPLIT_ARGS: usize = 18;
const SPLIT_PARTIALS: usize = 3;
const SPLIT_SLOT_STEP: usize = 8;
const SPLIT_ROWS: usize = 9;
const SPLIT_HEADS: usize = 10;
const SPLIT_KV_HEADS: usize = 11;
const SPLIT_HEAD_DIM: usize = 12;
const SPLIT_PAGE_TOKENS: usize = 13;
const SPLIT_SCALE: usize = 14;
const SPLIT_POS_STRIDE: usize = 15;
const SPLIT_WINDOW: usize = 16;
const SPLIT_PAGE_STRIDE: usize = 17;

/// `attn_combine_kernel`: two pointers then four scalars.
const COMBINE_ARGS: usize = 6;
const COMBINE_PARTIALS: usize = 0;
const COMBINE_ROWS: usize = 2;
const COMBINE_HEADS: usize = 3;
const COMBINE_HEAD_DIM: usize = 4;
const COMBINE_SPLITS: usize = 5;
const COMBINE_WIDTHS: [u32; COMBINE_ARGS] = [8, 8, 4, 4, 4, 4];

/// Read one scalar argument.
fn word(args: &[Vec<u8>], index: usize) -> Option<u32> {
    let raw = args.get(index)?;
    let bytes: [u8; 4] = raw.as_slice().try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

/// Replace the explicit row argument and the launch geometry of one
/// split/combine pair.
///
/// The package graph must already declare `rows` (the node's own row argument
/// and its grid's row axis); this seam never widens a graph's declared row
/// count. Argument bytes other than the row scalar are untouched, so every
/// edge, page table, window and sampling semantic survives. Any ABI or
/// geometry disagreement returns `None`: a split is never patched without its
/// fold.
pub(crate) fn patch_nodes(
    split: &NodeView<'_>,
    combine: &NodeView<'_>,
    rows: u32,
) -> Option<NodePatch> {
    if split.args.len() != SPLIT_ARGS || split.kinds.len() != SPLIT_ARGS {
        return None;
    }
    if split.kinds[..SPLIT_PTRS].iter().any(|kind| *kind != 8)
        || split.kinds[SPLIT_PTRS..].iter().any(|kind| *kind != 4)
    {
        return None;
    }
    if combine.args.len() != COMBINE_ARGS
        || combine.kinds.len() != COMBINE_ARGS
        || combine
            .kinds
            .iter()
            .zip(COMBINE_WIDTHS)
            .any(|(kind, width)| *kind != width)
    {
        return None;
    }

    let declared_rows = word(split.args, SPLIT_ROWS)?;
    let heads = word(split.args, SPLIT_HEADS)?;
    let kv_heads = word(split.args, SPLIT_KV_HEADS)?;
    let head_dim = word(split.args, SPLIT_HEAD_DIM)?;
    let page_tokens = word(split.args, SPLIT_PAGE_TOKENS)?;
    let page_stride = word(split.args, SPLIT_PAGE_STRIDE)?;

    if kv_heads != 1 {
        return None;
    }
    if !head_dim.is_multiple_of(8) || !(8..=512).contains(&head_dim) {
        return None;
    }
    if !(1..=64).contains(&heads) {
        return None;
    }
    if page_tokens == 0 || page_stride == 0 {
        return None;
    }
    if !(1..=32).contains(&rows) {
        return None;
    }
    // The graph already declares this row count; a wider request is refused.
    if declared_rows != rows {
        return None;
    }
    if split.grid[0] != u64::from(heads) || split.grid[1] != u64::from(rows) || split.grid[2] < 1 {
        return None;
    }
    let splits = u32::try_from(split.grid[2]).ok()?;
    if !(1..=128).contains(&splits) {
        return None;
    }

    let combine_rows = word(combine.args, COMBINE_ROWS)?;
    let combine_heads = word(combine.args, COMBINE_HEADS)?;
    let combine_head_dim = word(combine.args, COMBINE_HEAD_DIM)?;
    let combine_splits = word(combine.args, COMBINE_SPLITS)?;
    if combine_rows != rows
        || combine_heads != heads
        || combine_head_dim != head_dim
        || combine_splits != splits
    {
        return None;
    }

    let mut split_args = split.args.to_vec();
    split_args[SPLIT_ROWS] = rows.to_le_bytes().to_vec();
    let mut combine_args = combine.args.to_vec();
    combine_args[COMBINE_ROWS] = rows.to_le_bytes().to_vec();

    Some(NodePatch {
        split_args,
        split_grid: [
            u64::from(heads.div_ceil(8)),
            u64::from(rows),
            u64::from(splits),
        ],
        split_block: [256, 1, 1],
        split_shared: 2 * 32 * head_dim * 2,
        combine_args,
        combine_grid: [u64::from(heads), u64::from(rows), 1],
        combine_block: [128, 1, 1],
    })
}

/// One graph node the selection claimed, with the arguments and geometry the
/// owned kernel will launch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Patched {
    /// Node ordinal: the index in `Graph::records` with edge records excluded
    /// (the builder's `record_node` ordinal).
    pub index: usize,
    pub args: Vec<Vec<u8>>,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub shared: u32,
}

/// The complete replacement set for one dense decode graph.
///
/// The two kernel classes are selected independently:
///
/// * `split`/`combine` are the phase-5 attention pair and are always the same
///   length. They are empty when the package's attention stays untouched: a
///   fused TMA `UnifiedDecodeKernel` (the real DSV41 package), or a pair that
///   does not carry the phase-5 ABI/row count.
/// * `gemv` is the final logits GEMV run. It is claimed only when the last
///   GEMV-like node(s) are the frozen `dsv41_fp8_gemv_kernel` ABI and are baked
///   for this row count. Earlier per-layer GEMV nodes are never claimed, so the
///   package's layer math is unchanged.
///
/// `shape` is the attention geometry when the split/fold class was claimed and
/// is `None` for a GEMV-only selection. `n` is the claimed final GEMV width (0
/// when it stayed on the package). `kept_package` carries one operator line per
/// class that stayed on the package's kernel; one or both classes staying is a
/// successful selection, not a refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Selection {
    pub split: Vec<Patched>,
    pub combine: Vec<Patched>,
    pub gemv: Vec<Patched>,
    pub shape: Option<StepShape>,
    pub n: u32,
    pub kept_package: Vec<String>,
}

impl Selection {
    /// Whether at least one kernel class was claimed.
    pub(crate) fn claimed(&self) -> bool {
        !self.split.is_empty() || !self.gemv.is_empty()
    }
}

/// One graph node considered by [`select`], with the catalog's function name.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate<'a> {
    pub index: usize,
    pub function: &'a str,
    pub view: NodeView<'a>,
}

/// The phase-5 attention pair selected for one graph.
struct AttentionSelection {
    split: Vec<Patched>,
    combine: Vec<Patched>,
    heads: u32,
    head_dim: u32,
    page_tokens: u32,
    page_stride: u32,
    splits: u32,
}

/// The final logits GEMV run selected for one graph.
struct GemvSelection {
    patched: Vec<Patched>,
    n: u32,
}

fn pointer(args: &[Vec<u8>], index: usize) -> Option<u64> {
    let raw = args.get(index)?;
    let bytes: [u8; 8] = raw.as_slice().try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

/// The fused attention functions the phase-5 pair does not implement. The
/// catalog string is mangled, so match its stable fragment.
fn foreign_attention(function: &str) -> Option<&'static str> {
    if function.contains("UnifiedDecodeKernel") {
        Some("UnifiedDecodeKernel")
    } else if function.contains("mergeSparseMLASplitDecodeSinkMergeKernel") {
        Some("mergeSparseMLASplitDecodeSinkMergeKernel")
    } else {
        None
    }
}

/// Whether a catalog function is a GEMV. The real DSV41 graph's final logits
/// projection is a mangled cutlass `...gemv_kernelSmallN...`; our own kernel is
/// `dsv41_fp8_gemv_kernel`. Matching the family, not one spelling, is what lets
/// the selection name the final node instead of silently patching an earlier
/// per-layer GEMV when the final one is foreign.
fn gemv_like(function: &str) -> bool {
    function.contains("gemv") || function.contains("Gemv") || function.contains("GEMV")
}

/// The contiguous run of GEMV-like nodes at the graph's producer end: the
/// final logits projection node(s), not every layer's GEMV.
fn final_gemv_run<'a>(candidates: &'a [Candidate<'_>]) -> Vec<&'a Candidate<'a>> {
    let mut run = Vec::new();
    for candidate in candidates.iter().rev() {
        if gemv_like(candidate.function) {
            run.push(candidate);
        } else if !run.is_empty() {
            break;
        }
    }
    run.reverse();
    run
}

/// Select the phase-5 split/fold pair, or name why the package's attention
/// stays. A foreign fused attention is not an error for the GEMV class: the
/// caller keeps the package attention untouched and may still patch the final
/// GEMV.
fn select_attention(
    candidates: &[Candidate<'_>],
    rows: u32,
) -> Result<AttentionSelection, Refusal> {
    let mut splits: Vec<&Candidate<'_>> = Vec::new();
    let mut combines: Vec<&Candidate<'_>> = Vec::new();
    for candidate in candidates {
        if let Some(function) = foreign_attention(candidate.function) {
            return Err(Refusal::ForeignAttention(
                function,
                candidate.view.args.len(),
            ));
        }
        match candidate.function {
            "attn_split_kernel" => splits.push(candidate),
            "attn_combine_kernel" => combines.push(candidate),
            _ => {}
        }
    }
    if splits.is_empty() {
        return Err(Refusal::NoSplitNodes);
    }

    enum CombineIndices {
        One(usize),
        Many { items: Vec<usize>, head: usize },
    }
    impl CombineIndices {
        #[inline]
        fn push(&mut self, at: usize) {
            match self {
                Self::One(first) => {
                    let first = *first;
                    *self = Self::Many {
                        items: vec![first, at],
                        head: 0,
                    };
                }
                Self::Many { items, .. } => items.push(at),
            }
        }
        #[inline]
        fn pop_unused(&mut self, used: &[bool]) -> Option<usize> {
            match self {
                Self::One(at) => (!used[*at]).then_some(*at),
                Self::Many { items, head } => {
                    while *head < items.len() {
                        let at = items[*head];
                        *head += 1;
                        if !used[at] {
                            return Some(at);
                        }
                    }
                    None
                }
            }
        }
    }

    let mut used = vec![false; combines.len()];
    let mut combines_by_partials: std::collections::HashMap<u64, CombineIndices> =
        std::collections::HashMap::with_capacity(combines.len());
    for (at, combine) in combines.iter().enumerate() {
        if let Some(partials) = pointer(combine.view.args, COMBINE_PARTIALS) {
            combines_by_partials
                .entry(partials)
                .and_modify(|entry| entry.push(at))
                .or_insert(CombineIndices::One(at));
        }
    }
    let mut patches = Vec::with_capacity(splits.len());
    for split in &splits {
        let split_partials = pointer(split.view.args, SPLIT_PARTIALS);
        let mut chosen = None;
        let mut cached_patch = None;
        if let Some(partials) = split_partials {
            if let Some(entry) = combines_by_partials.get_mut(&partials) {
                chosen = entry.pop_unused(&used);
            }
        }
        if chosen.is_none() {
            for (at, combine) in combines.iter().enumerate() {
                if !used[at] {
                    if let Some(patch) = patch_nodes(&split.view, &combine.view, rows) {
                        chosen = Some(at);
                        cached_patch = Some(patch);
                        break;
                    }
                }
            }
        }
        let Some(at) = chosen else {
            return Err(Refusal::UnmatchedSplit(split.index));
        };
        let combine = combines[at];
        let patch = match cached_patch {
            Some(patch) => patch,
            None => patch_nodes(&split.view, &combine.view, rows)
                .ok_or(Refusal::MalformedPair(split.index))?,
        };
        used[at] = true;
        patches.push((split, combine, patch));
    }
    for (at, combine) in combines.iter().enumerate() {
        if !used[at] {
            return Err(Refusal::UnpairedCombine(combine.index));
        }
    }

    let first = &patches[0];
    let split_node = first.0.view;
    let heads = word(split_node.args, SPLIT_HEADS).ok_or(Refusal::MalformedPair(first.0.index))?;
    let head_dim =
        word(split_node.args, SPLIT_HEAD_DIM).ok_or(Refusal::MalformedPair(first.0.index))?;
    let page_tokens =
        word(split_node.args, SPLIT_PAGE_TOKENS).ok_or(Refusal::MalformedPair(first.0.index))?;
    let page_stride =
        word(split_node.args, SPLIT_PAGE_STRIDE).ok_or(Refusal::MalformedPair(first.0.index))?;
    let splits_count =
        u32::try_from(split_node.grid[2]).map_err(|_| Refusal::MalformedPair(first.0.index))?;
    StepShape {
        rows,
        heads,
        head_dim,
        page_tokens,
        page_stride,
        splits: splits_count,
        n: 1,
    }
    .validate()?;

    let mut split_patched = Vec::with_capacity(patches.len());
    let mut combine_patched = Vec::with_capacity(patches.len());
    for (split, combine, patch) in patches {
        split_patched.push(Patched {
            index: split.index,
            args: patch.split_args,
            grid: patch.split_grid,
            block: patch.split_block,
            shared: patch.split_shared,
        });
        combine_patched.push(Patched {
            index: combine.index,
            args: patch.combine_args,
            grid: patch.combine_grid,
            block: patch.combine_block,
            shared: 0,
        });
    }
    Ok(AttentionSelection {
        split: split_patched,
        combine: combine_patched,
        heads,
        head_dim,
        page_tokens,
        page_stride,
        splits: splits_count,
    })
}

/// Select the final logits GEMV run, or name why it stays on the package.
fn select_final_gemv(candidates: &[Candidate<'_>], rows: u32) -> Result<GemvSelection, String> {
    let run = final_gemv_run(candidates);
    if run.is_empty() {
        return Err(Refusal::NoGemvNodes.reason());
    }
    for node in &run {
        if node.function != GEMV_KERNEL {
            return Err(format!(
                "final logits GEMV record {} is {} ({} argument(s)), not the frozen \
                 dsv41_fp8_gemv_kernel ABI",
                node.index,
                node.function,
                node.view.args.len()
            ));
        }
        // The phase-3 kernel computes the node's own `rows`; a node baked for a
        // different row count would leave this step's rows stale.
        if word(node.view.args, 5) != Some(rows)
            || crate::prefill_batch::patched_gemv(&node.view).is_none()
        {
            return Err(Refusal::MalformedGemv(node.index).reason());
        }
    }
    let views: Vec<NodeView<'_>> = run.iter().map(|node| node.view).collect();
    let patches = crate::prefill_batch::select_gemvs(&views)
        .ok_or_else(|| Refusal::MalformedGemv(run[0].index).reason())?;
    let n =
        word(run[0].view.args, 6).ok_or_else(|| Refusal::MalformedGemv(run[0].index).reason())?;
    Ok(GemvSelection {
        patched: run
            .iter()
            .zip(patches)
            .map(|(node, patch)| Patched {
                index: node.index,
                args: patch.args,
                grid: patch.grid,
                block: patch.block,
                shared: patch.shared,
            })
            .collect(),
        n,
    })
}

/// Select every node the owned step can claim in one graph, per kernel class.
///
/// The split/fold pair is matched by its partials pointer, falling back to the
/// pair's geometry when a package emits distinct pointer spellings. Matching is
/// one-to-one within the attention class: every split needs a fold and every
/// fold must be paired. The final GEMV class is independent: a fused foreign
/// attention, a missing split pair or a package without a phase-5 attention ABI
/// does not stop the final logits GEMV from being patched, and a foreign final
/// GEMV does not stop a valid phase-5 pair from being patched.
///
/// A graph-wide mismatch (its `decodeN` width vs the launch row count) is still
/// a hard `Err`; everything else is reported in [`Selection::kept_package`] and
/// leaves that class on the package's kernels.
pub(crate) fn select(
    candidates: &[Candidate<'_>],
    declared: u32,
    rows: u32,
) -> Result<Selection, Refusal> {
    if declared != rows {
        return Err(Refusal::GraphWidth { declared, rows });
    }
    let mut kept_package = Vec::new();
    let (split, combine, shape) = match select_attention(candidates, rows) {
        Ok(attention) => (
            attention.split,
            attention.combine,
            Some(StepShape {
                rows,
                heads: attention.heads,
                head_dim: attention.head_dim,
                page_tokens: attention.page_tokens,
                page_stride: attention.page_stride,
                splits: attention.splits,
                n: 1,
            }),
        ),
        Err(refusal) => {
            kept_package.push(format!("attention: {}", refusal.reason()));
            (Vec::new(), Vec::new(), None)
        }
    };
    let (gemv, n) = match select_final_gemv(candidates, rows) {
        Ok(gemv) => (gemv.patched, gemv.n),
        Err(reason) => {
            kept_package.push(format!("final GEMV: {reason}"));
            (Vec::new(), 0)
        }
    };
    let shape = shape.map(|mut shape| {
        shape.n = if n == 0 { 1 } else { n };
        shape
    });
    Ok(Selection {
        split,
        combine,
        gemv,
        shape,
        n,
        kept_package,
    })
}

/// Build the selection from a lowered graph and the package's catalog.
///
/// `declared` is the width in the graph's `decodeN` name. It must equal `rows`:
/// the seam never widens a graph, and a partial group's smaller lane set keeps
/// the package's kernels.
pub(crate) fn select_graph(
    graph: &ember_core::Graph,
    catalog: &[ember_core::manifest::CatalogRow],
    declared: u32,
    rows: u32,
) -> Result<Selection, Refusal> {
    let mut candidates = Vec::new();
    // `build_graph_with_attn` numbers nodes in `record_node`, which holds one
    // entry per non-edge record. Edges occupy record slots but no node ordinal,
    // so the selection must use the same counter or a patch would land on the
    // wrong node.
    let mut ordinal = 0usize;
    for record in &graph.records {
        if let ember_core::Record::Node(node) = record {
            let Some(row) = catalog.get(node.catalog as usize) else {
                return Err(Refusal::MissingCatalog(ordinal));
            };
            candidates.push(Candidate {
                index: ordinal,
                function: row.function.as_str(),
                view: NodeView {
                    args: &node.args,
                    grid: node.grid,
                    block: node.block,
                    kinds: &row.kinds,
                },
            });
        }
        if !matches!(record, ember_core::Record::Edge(_)) {
            ordinal += 1;
        }
    }
    select(&candidates, declared, rows)
}

#[cfg(test)]
mod decode_batch_tests {
    use super::*;

    fn split_node(
        rows: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        grid_splits: u64,
    ) -> (Vec<Vec<u8>>, [u64; 3], [u64; 3], Vec<u32>) {
        // q,k,v,partials,page_table,slots,positions,live then ten scalars.
        let mut args = vec![vec![0u8; 8]; 8];
        args.push(0u32.to_le_bytes().to_vec()); // 8 slot_step
        args.push(rows.to_le_bytes().to_vec()); // 9 rows
        args.push(heads.to_le_bytes().to_vec()); // 10 heads
        args.push(kv_heads.to_le_bytes().to_vec()); // 11 kv_heads
        args.push(head_dim.to_le_bytes().to_vec()); // 12 head_dim
        args.push(64u32.to_le_bytes().to_vec()); // 13 page_tokens
        args.push(1.0f32.to_le_bytes().to_vec()); // 14 scale
        args.push(1u32.to_le_bytes().to_vec()); // 15 pos_stride
        args.push(0u32.to_le_bytes().to_vec()); // 16 window
        args.push(2048u32.to_le_bytes().to_vec()); // 17 page_stride
        let kinds = vec![8u32; SPLIT_PTRS]
            .into_iter()
            .chain(vec![4u32; SPLIT_ARGS - SPLIT_PTRS])
            .collect::<Vec<_>>();
        (
            args,
            [u64::from(heads), u64::from(rows), grid_splits],
            [256, 1, 1],
            kinds,
        )
    }

    fn combine_node(
        rows: u32,
        heads: u32,
        head_dim: u32,
        splits: u32,
    ) -> (Vec<Vec<u8>>, [u64; 3], [u64; 3], Vec<u32>) {
        let args = vec![
            vec![0u8; 8],
            vec![0u8; 8],
            rows.to_le_bytes().to_vec(),
            heads.to_le_bytes().to_vec(),
            head_dim.to_le_bytes().to_vec(),
            splits.to_le_bytes().to_vec(),
        ];
        (
            args,
            [u64::from(heads), u64::from(rows), 1],
            [128, 1, 1],
            COMBINE_WIDTHS.to_vec(),
        )
    }

    fn view<'a>(
        args: &'a [Vec<u8>],
        grid: [u64; 3],
        block: [u64; 3],
        kinds: &'a [u32],
    ) -> NodeView<'a> {
        NodeView {
            args,
            grid,
            block,
            kinds,
        }
    }

    #[test]
    fn the_step_geometry_is_the_row_count_times_the_head_groups() {
        let heads = 16u32;
        let n = 151_936u32;
        // rows, rows_per_block, GEMV row blocks.
        for (rows, rpb, gemv_rows) in [(2u32, 2u32, 1u32), (4, 4, 1), (8, 8, 1), (32, 8, 4)] {
            let shape = StepShape {
                rows,
                heads,
                head_dim: 128,
                page_tokens: 64,
                page_stride: 2048,
                splits: 32,
                n,
            };
            assert_eq!(shape.k(), 2048);
            assert_eq!(shape.validate(), Ok(()));
            assert_eq!(shape.split_grid(), [2, rows, 32]);
            assert_eq!(shape.combine_grid(), [16, rows, 1]);
            assert_eq!(shape.act_grid(), [2, rows, 1]);
            assert_eq!(shape.rows_per_block(), rpb);
            assert_eq!(shape.gemv_grid(), [n.div_ceil(4), gemv_rows, 1]);
            assert_eq!(shape.split_smem(), 2 * 32 * 128 * 2);
            assert_eq!(
                shape.partials_bytes(),
                u64::from(rows) * 16 * 32 * (128 + 2) * 4
            );
        }

        let wide = StepShape {
            rows: 2,
            heads: 16,
            head_dim: 512,
            page_tokens: 64,
            page_stride: 2048,
            splits: 32,
            n,
        };
        assert_eq!(wide.k(), 8192);
        assert_eq!(wide.act_grid(), [8, 2, 1]);
        assert_eq!(wide.split_smem(), 2 * 32 * 512 * 2);
        assert_eq!(wide.partials_bytes(), 2 * 16 * 32 * (512 + 2) * 4);
    }

    #[test]
    fn row_state_is_explicit_and_duplicates_are_refused() {
        let shape = StepShape {
            rows: 3,
            heads: 8,
            head_dim: 128,
            page_tokens: 64,
            page_stride: 2048,
            splits: 16,
            n: 4096,
        };
        // Slots are per-row state and need not be ordered.
        let rows = vec![
            Row {
                slot: 7,
                position: 0,
            },
            Row {
                slot: 3,
                position: 5,
            },
            Row {
                slot: 11,
                position: 9,
            },
        ];
        let step = Step::new(shape, rows.clone()).expect("explicit row state");
        assert_eq!(step.rows, rows);

        // Two rows may not address the same page-table/state row.
        let duplicate = vec![
            Row {
                slot: 0,
                position: 0,
            },
            Row {
                slot: 1,
                position: 1,
            },
            Row {
                slot: 1,
                position: 2,
            },
        ];
        assert_eq!(Step::new(shape, duplicate), Err(Refusal::DuplicateSlot(1)));

        // The row vector must match the declared row count.
        assert_eq!(
            Step::new(
                shape,
                vec![
                    Row {
                        slot: 0,
                        position: 0,
                    },
                    Row {
                        slot: 1,
                        position: 1,
                    },
                ],
            ),
            Err(Refusal::RowCount {
                rows: 2,
                declared: 3,
            })
        );

        // Negative state is refused, not wrapped.
        assert_eq!(
            Step::new(
                shape,
                vec![
                    Row {
                        slot: -1,
                        position: 0,
                    },
                    Row {
                        slot: 1,
                        position: 1,
                    },
                    Row {
                        slot: 2,
                        position: 2,
                    },
                ],
            ),
            Err(Refusal::BadSlot(-1))
        );
        assert_eq!(
            Step::new(
                shape,
                vec![
                    Row {
                        slot: 0,
                        position: 0,
                    },
                    Row {
                        slot: 1,
                        position: -2,
                    },
                    Row {
                        slot: 2,
                        position: 2,
                    },
                ],
            ),
            Err(Refusal::BadPosition(-2))
        );

        // Zero rows is a refusal, not an empty launch.
        let empty = StepShape { rows: 0, ..shape };
        assert_eq!(Step::new(empty, Vec::new()), Err(Refusal::NoRows));
    }

    #[test]
    fn batch_one_keeps_every_row_visible() {
        let shape = StepShape {
            rows: 4,
            heads: 16,
            head_dim: 128,
            page_tokens: 64,
            page_stride: 2048,
            splits: 32,
            n: 151_936,
        };
        let rows = vec![
            Row {
                slot: 4,
                position: 10,
            },
            Row {
                slot: 0,
                position: 11,
            },
            Row {
                slot: 2,
                position: 12,
            },
            Row {
                slot: 7,
                position: 13,
            },
        ];
        let step = Step::new(shape, rows.clone()).unwrap();
        for (i, row) in rows.iter().enumerate() {
            let (one, copied) = step.batch_one(i).expect("row is live");
            assert_eq!(one.rows, 1);
            assert_eq!(copied, *row);
            assert_eq!(one.heads, shape.heads);
            assert_eq!(one.head_dim, shape.head_dim);
            assert_eq!(one.page_tokens, shape.page_tokens);
            assert_eq!(one.page_stride, shape.page_stride);
            assert_eq!(one.splits, shape.splits);
            assert_eq!(one.n, shape.n);
            assert_eq!(one.k(), shape.k());
        }
        assert_eq!(step.batch_one(rows.len()), None);
    }

    #[test]
    fn a_shape_outside_the_kernel_is_refused() {
        let rows = 4u32;
        let heads = 16u32;
        let head_dim = 128u32;
        let splits = 32u32;
        let check = |s: &(Vec<Vec<u8>>, [u64; 3], [u64; 3], Vec<u32>),
                     c: &(Vec<Vec<u8>>, [u64; 3], [u64; 3], Vec<u32>),
                     n: u32| {
            patch_nodes(&view(&s.0, s.1, s.2, &s.3), &view(&c.0, c.1, c.2, &c.3), n)
        };

        // One K/V head: every head group reads the same staged tile.
        let split = split_node(rows, heads, 2, head_dim, u64::from(splits));
        let combine = combine_node(rows, heads, head_dim, splits);
        assert_eq!(check(&split, &combine, rows), None);

        // Wrong catalog widths: eight pointers then ten scalars.
        let mut bad_split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        bad_split.3[SPLIT_KV_HEADS] = 8;
        let combine = combine_node(rows, heads, head_dim, splits);
        assert_eq!(check(&bad_split, &combine, rows), None);

        // Wrong split argument width even with a matching kind.
        let mut narrow = split_node(rows, heads, 1, head_dim, u64::from(splits));
        narrow.0[SPLIT_ROWS] = rows.to_le_bytes().to_vec();
        narrow.0[SPLIT_ROWS].push(0);
        let combine = combine_node(rows, heads, head_dim, splits);
        assert_eq!(check(&narrow, &combine, rows), None);

        // Wrong fold widths.
        let split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        let mut bad_combine = combine_node(rows, heads, head_dim, splits);
        bad_combine.3[COMBINE_ROWS] = 8;
        assert_eq!(check(&split, &bad_combine, rows), None);

        // The tile copy is an 8-multiple and at most 512 wide.
        for dim in [7u32, 520] {
            let split = split_node(rows, heads, 1, dim, u64::from(splits));
            let combine = combine_node(rows, heads, dim, splits);
            assert_eq!(check(&split, &combine, rows), None, "head_dim {dim}");
        }
        // More than the kernel's head groups.
        let split = split_node(rows, 65, 1, head_dim, u64::from(splits));
        let combine = combine_node(rows, 65, head_dim, splits);
        assert_eq!(check(&split, &combine, rows), None);

        // The split count is the node's grid.z, in 1..=128.
        for count in [0u64, 129] {
            let split = split_node(rows, heads, 1, head_dim, count);
            let combine = combine_node(rows, heads, head_dim, count as u32);
            assert_eq!(check(&split, &combine, rows), None, "splits {count}");
        }

        // The package graph must already declare the requested rows.
        let mut split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        split.1[1] = u64::from(rows - 1);
        let combine = combine_node(rows, heads, head_dim, splits);
        assert_eq!(check(&split, &combine, rows), None);
        let split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        let combine = combine_node(rows, heads, head_dim, splits);
        // A node whose row argument is already the requested count passes;
        // asking for another count does not widen it.
        assert_eq!(check(&split, &combine, rows - 1), None);
        // Past the kernel's row ceiling.
        let split = split_node(33, heads, 1, head_dim, u64::from(splits));
        let combine = combine_node(33, heads, head_dim, splits);
        assert_eq!(check(&split, &combine, 33), None);

        // The fold must match the split's heads/head_dim/splits.
        let split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        for combine in [
            combine_node(rows, heads, 512, splits),
            combine_node(rows, heads / 2, head_dim, splits),
            combine_node(rows, heads, head_dim, splits / 2),
            combine_node(rows + 1, heads, head_dim, splits),
        ] {
            assert_eq!(check(&split, &combine, rows), None);
        }

        // The sampled ABI is exactly 18 split arguments and 6 fold arguments.
        let mut short = split_node(rows, heads, 1, head_dim, u64::from(splits));
        short.0.pop();
        let combine = combine_node(rows, heads, head_dim, splits);
        assert_eq!(check(&short, &combine, rows), None);
        let split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        let mut short = combine_node(rows, heads, head_dim, splits);
        short.3.pop();
        assert_eq!(check(&split, &short, rows), None);
    }

    #[test]
    fn the_patch_changes_only_the_row_count_and_the_grid() {
        let rows = 3u32;
        let heads = 16u32;
        let head_dim = 128u32;
        let splits = 32u32;
        let split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        let combine = combine_node(rows, heads, head_dim, splits);
        let patch = patch_nodes(
            &view(&split.0, split.1, split.2, &split.3),
            &view(&combine.0, combine.1, combine.2, &combine.3),
            rows,
        )
        .expect("the declared row count is patchable");

        assert_eq!(patch.split_args.len(), SPLIT_ARGS);
        for (i, arg) in patch.split_args.iter().enumerate() {
            if i != SPLIT_ROWS {
                assert_eq!(*arg, split.0[i], "split arg {i} must be untouched");
            }
        }
        assert_eq!(patch.split_args[SPLIT_ROWS], rows.to_le_bytes().to_vec());
        assert_eq!(
            patch.split_grid,
            [
                u64::from(heads.div_ceil(8)),
                u64::from(rows),
                u64::from(splits)
            ]
        );
        assert_eq!(patch.split_block, [256, 1, 1]);
        assert_eq!(patch.split_shared, 2 * 32 * head_dim * 2);

        assert_eq!(patch.combine_args.len(), COMBINE_ARGS);
        for (i, arg) in patch.combine_args.iter().enumerate() {
            if i != COMBINE_ROWS {
                assert_eq!(*arg, combine.0[i], "fold arg {i} must be untouched");
            }
        }
        assert_eq!(
            patch.combine_args[COMBINE_ROWS],
            rows.to_le_bytes().to_vec()
        );
        assert_eq!(patch.combine_grid, [u64::from(heads), u64::from(rows), 1]);
        assert_eq!(patch.combine_block, [128, 1, 1]);
    }

    #[test]
    fn the_image_exports_every_entry_point() {
        assert_eq!(MODULE, "ember-decode-batch");
        let bytes = image();
        assert!(!bytes.is_empty(), "the PTX image is embedded");
        assert_eq!(bytes.last(), Some(&0), "cuModuleLoadData wants a C string");
        assert_eq!(&bytes[..bytes.len() - 1], PTX.as_bytes());
        for kernel in [
            SPLIT_KERNEL,
            COMBINE_KERNEL,
            ACT_QUANT_KERNEL,
            GEMV_KERNEL,
            GEMV_BATCHED_KERNEL,
        ] {
            assert!(PTX.contains(kernel), "the PTX image exports {kernel}");
            let entry = format!(".visible .entry {kernel}(");
            assert!(PTX.contains(&entry), "the PTX entry is {entry}");
        }
    }

    fn gemv_node(rows: u32, n: u32, k: u32) -> (Vec<Vec<u8>>, Vec<u32>) {
        let args = vec![
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            rows.to_le_bytes().to_vec(),
            n.to_le_bytes().to_vec(),
            k.to_le_bytes().to_vec(),
        ];
        (args, vec![8, 8, 8, 8, 8, 4, 4, 4])
    }

    fn catalog_row(function: &str, kinds: Vec<u32>) -> ember_core::manifest::CatalogRow {
        ember_core::manifest::CatalogRow {
            module: "packager".to_string(),
            function: function.to_string(),
            kinds,
            attrs: Vec::new(),
        }
    }

    fn node(
        catalog: u64,
        grid: [u64; 3],
        block: [u64; 3],
        args: Vec<Vec<u8>>,
    ) -> ember_core::Record {
        ember_core::Record::Node(ember_core::graph::Node {
            catalog,
            grid,
            block,
            shared: 0,
            args,
            slots: Vec::new(),
        })
    }

    #[test]
    fn the_owned_selection_pairs_every_split_and_claims_the_gemv() {
        let rows = 2u32;
        let heads = 16u32;
        let head_dim = 128u32;
        let splits = 16u32;
        let mut split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        // The split/fold partials pointer is the pairing key.
        split.0[SPLIT_PARTIALS] = 0x1000u64.to_le_bytes().to_vec();
        let mut combine = combine_node(rows, heads, head_dim, splits);
        combine.0[COMBINE_PARTIALS] = 0x1000u64.to_le_bytes().to_vec();
        let (gemv_args, gemv_kinds) = gemv_node(rows, 32_768, 2048);
        let catalog = vec![
            catalog_row("attn_split_kernel", split.3.clone()),
            catalog_row("attn_combine_kernel", COMBINE_WIDTHS.to_vec()),
            catalog_row(GEMV_KERNEL, gemv_kinds),
        ];
        let graph = ember_core::Graph {
            records: vec![
                // An edge occupies a record slot but no node ordinal.
                ember_core::Record::Edge(ember_core::graph::Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                node(0, split.1, split.2, split.0),
                node(1, combine.1, combine.2, combine.0),
                node(2, [1, 1, 1], [128, 1, 1], gemv_args),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("valid pair");
        let shape = selection.shape.expect("the attention class was claimed");
        assert_eq!(shape.rows, rows);
        assert_eq!(shape.heads, heads);
        assert_eq!(shape.head_dim, head_dim);
        assert_eq!(shape.n, 32_768);
        assert_eq!(selection.n, 32_768);
        assert_eq!(selection.split.len(), 1);
        assert_eq!(selection.combine.len(), 1);
        assert_eq!(selection.gemv.len(), 1);
        assert!(selection.claimed());
        assert!(selection.kept_package.is_empty());
        // Record ordinals are non-edge ordinals: the split is 0, not 1.
        assert_eq!(selection.split[0].index, 0);
        assert_eq!(selection.combine[0].index, 1);
        assert_eq!(selection.gemv[0].index, 2);
        assert_eq!(selection.split[0].grid, [2, 2, 16]);
        assert_eq!(selection.combine[0].grid, [16, 2, 1]);
        assert_eq!(selection.split[0].shared, 2 * 32 * head_dim * 2);
        assert_eq!(
            selection.gemv[0].args.len(),
            9,
            "rows_per_block is appended"
        );
    }

    fn kept(selection: &Selection) -> String {
        selection.kept_package.join("; ")
    }

    #[test]
    fn a_failed_class_keeps_only_that_class_on_the_package() {
        let rows = 2u32;
        let heads = 16u32;
        let head_dim = 128u32;
        let splits = 16u32;
        let split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        let combine = combine_node(rows, heads, head_dim, splits);
        let (gemv_args, gemv_kinds) = gemv_node(rows, 32_768, 2048);
        let catalog = vec![
            catalog_row("attn_split_kernel", split.3.clone()),
            catalog_row("attn_combine_kernel", COMBINE_WIDTHS.to_vec()),
            catalog_row(GEMV_KERNEL, gemv_kinds.clone()),
        ];
        // A split without its fold keeps the package's attention. There is no
        // GEMV node to claim either, but the selection is not a hard error.
        let graph = ember_core::Graph {
            records: vec![node(0, split.1, split.2, split.0.clone())],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("per-class selection");
        assert!(!selection.claimed());
        assert!(selection.shape.is_none());
        assert_eq!(selection.n, 0);
        assert!(kept(&selection).contains("attention: split record 0 has no matching fold"));
        assert!(kept(&selection).contains("final GEMV: no GEMV-like node"));

        // A malformed final GEMV leaves the attention pair patched but keeps
        // the package's GEMV. The two classes do not veto one another.
        let mut bad = gemv_node(rows, 32_768, 2048);
        bad.0.pop();
        let graph = ember_core::Graph {
            records: vec![
                node(0, split.1, split.2, split.0.clone()),
                node(1, combine.1, combine.2, combine.0.clone()),
                node(2, [1, 1, 1], [128, 1, 1], bad.0),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("attention alone");
        assert!(selection.claimed());
        assert_eq!(selection.split.len(), 1);
        assert_eq!(selection.combine.len(), 1);
        assert!(selection.shape.is_some());
        assert!(selection.gemv.is_empty());
        assert_eq!(selection.n, 0);
        assert!(kept(&selection).contains("final GEMV: dsv41_fp8_gemv_kernel record 2"));

        // A GEMV baked for another row count is the same per-class outcome.
        let (one_row, one_kinds) = gemv_node(1, 32_768, 2048);
        let rows_catalog = vec![
            catalog_row("attn_split_kernel", split.3.clone()),
            catalog_row("attn_combine_kernel", COMBINE_WIDTHS.to_vec()),
            catalog_row(GEMV_KERNEL, one_kinds),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, split.1, split.2, split.0),
                node(1, combine.1, combine.2, combine.0),
                node(2, [1, 1, 1], [128, 1, 1], one_row),
            ],
        };
        let selection = select_graph(&graph, &rows_catalog, rows, rows).expect("attention alone");
        assert!(selection.claimed());
        assert_eq!(selection.split.len(), 1);
        assert!(selection.gemv.is_empty());
        assert!(kept(&selection).contains("final GEMV: dsv41_fp8_gemv_kernel record 2"));
        let _ = (gemv_args, gemv_kinds);
    }

    fn foreign_gemv_args() -> (Vec<Vec<u8>>, Vec<u32>) {
        // The real final GEMV is a cutlass `gemv_kernelSmallN`: four 16-byte
        // descriptors, a 4-byte row count, three 8-byte strides and three
        // 4-byte scalars. None of it is the frozen five-pointer/three-scalar
        // DSV41 ABI.
        let args = vec![
            vec![0u8; 16],
            vec![0u8; 16],
            vec![0u8; 16],
            vec![0u8; 16],
            vec![0u8; 4],
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 8],
            vec![0u8; 4],
        ];
        (args, vec![16, 16, 16, 16, 4, 8, 8, 8, 8, 8, 4])
    }

    #[test]
    fn a_foreign_fused_attention_does_not_block_the_final_gemv() {
        let rows = 2u32;
        let (gemv_args, gemv_kinds) = gemv_node(rows, 32_768, 2048);
        let catalog = vec![
            catalog_row(
                "kernel_cutlass_kernel_mapped_extra_perto_UnifiedDecodeKernel_object",
                vec![8u32; 18],
            ),
            catalog_row(GEMV_KERNEL, gemv_kinds),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, [16, 2, 32], [128, 1, 1], vec![vec![0u8; 8]; 18]),
                node(1, [1, 1, 1], [256, 1, 1], gemv_args),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("the GEMV class");
        assert!(selection.claimed());
        assert!(selection.split.is_empty());
        assert!(selection.combine.is_empty());
        assert!(selection.shape.is_none());
        assert_eq!(selection.gemv.len(), 1);
        assert_eq!(selection.gemv[0].index, 1);
        assert_eq!(selection.gemv[0].args.len(), 9);
        assert_eq!(selection.gemv[0].grid, [8_192, 1, 1]);
        assert_eq!(selection.gemv[0].block, [128, 1, 1]);
        assert_eq!(selection.n, 32_768);
        assert!(kept(&selection).contains("attention: UnifiedDecodeKernel takes 18 argument(s)"));
    }

    #[test]
    fn only_the_final_gemv_run_is_claimed() {
        let rows = 2u32;
        let (layer_args, layer_kinds) = gemv_node(1, 2_048, 2048);
        let (final_args, final_kinds) = gemv_node(rows, 32_768, 2048);
        let catalog = vec![
            catalog_row(GEMV_KERNEL, layer_kinds),
            catalog_row("mla_norm_mxfp8_kernel", vec![8]),
            catalog_row(GEMV_KERNEL, final_kinds),
        ];
        let graph = ember_core::Graph {
            records: vec![
                // An earlier projection baked for one row: it must not be
                // claimed, and it must not veto the final GEMV.
                node(0, [512, 1, 1], [128, 1, 1], layer_args),
                node(1, [1, 1, 1], [64, 1, 1], vec![vec![0u8; 8]]),
                node(2, [8192, 1, 1], [128, 1, 1], final_args),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("final GEMV");
        assert_eq!(
            selection.gemv.len(),
            1,
            "the layer GEMV stays on the package"
        );
        assert_eq!(selection.gemv[0].index, 2);
        assert_eq!(selection.n, 32_768);
    }

    #[test]
    fn the_final_gemv_is_found_behind_the_sampling_tail() {
        let rows = 2u32;
        let (gemv_args, gemv_kinds) = gemv_node(rows, 32_768, 2048);
        let catalog = vec![
            catalog_row(GEMV_KERNEL, gemv_kinds),
            catalog_row("_save_hidden", vec![8, 8, 8]),
            catalog_row(
                "kernel_cutlass_kernel_b12xcommpcie_AllGatherHeadsLaunch",
                vec![8],
            ),
            catalog_row("_sampling_metadata", vec![8, 8]),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, [8192, 1, 1], [128, 1, 1], gemv_args),
                node(1, [1, 1, 1], [128, 1, 1], vec![vec![0u8; 8]; 3]),
                node(2, [32, 1, 1], [256, 1, 1], vec![vec![0u8; 8]]),
                node(3, [1, 1, 1], [128, 1, 1], vec![vec![0u8; 8]; 2]),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("the GEMV class");
        assert_eq!(selection.gemv.len(), 1);
        assert_eq!(selection.gemv[0].index, 0);
    }

    #[test]
    fn a_run_of_two_final_gemvs_is_patched_together() {
        let rows = 2u32;
        let (first_args, first_kinds) = gemv_node(rows, 32_768, 2048);
        let (second_args, second_kinds) = gemv_node(rows, 32_768, 2048);
        let catalog = vec![
            catalog_row(GEMV_KERNEL, first_kinds),
            catalog_row(GEMV_KERNEL, second_kinds),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, [8192, 1, 1], [128, 1, 1], first_args),
                node(1, [8192, 1, 1], [128, 1, 1], second_args),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("the final run");
        assert_eq!(selection.gemv.len(), 2);
        assert_eq!(selection.gemv[0].index, 0);
        assert_eq!(selection.gemv[1].index, 1);
    }

    #[test]
    fn a_foreign_final_gemv_is_named_not_patched() {
        let rows = 2u32;
        let split = split_node(rows, 8, 1, 64, 8);
        let combine = combine_node(rows, 8, 64, 8);
        let (foreign_args, foreign_kinds) = foreign_gemv_args();
        let catalog = vec![
            catalog_row("attn_split_kernel", split.3.clone()),
            catalog_row("attn_combine_kernel", COMBINE_WIDTHS.to_vec()),
            catalog_row(
                "kernel_cutlass_kernel_b12xgemmbf16_gemv_kernelSmallNGemvKernel_object_at",
                foreign_kinds,
            ),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, split.1, split.2, split.0),
                node(1, combine.1, combine.2, combine.0),
                node(2, [8192, 1, 1], [128, 1, 1], foreign_args),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("attention alone");
        assert_eq!(selection.split.len(), 1, "the phase-5 pair still runs");
        assert!(selection.gemv.is_empty());
        let note = kept(&selection);
        assert!(note.contains("gemv_kernelSmallN"), "{note}");
        assert!(
            note.contains("not the frozen dsv41_fp8_gemv_kernel ABI"),
            "{note}"
        );
    }

    #[test]
    fn a_phase5_pair_without_a_gemv_still_patches() {
        let rows = 2u32;
        let split = split_node(rows, 8, 1, 64, 8);
        let combine = combine_node(rows, 8, 64, 8);
        let catalog = vec![
            catalog_row("attn_split_kernel", split.3.clone()),
            catalog_row("attn_combine_kernel", COMBINE_WIDTHS.to_vec()),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, split.1, split.2, split.0),
                node(1, combine.1, combine.2, combine.0),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("attention alone");
        assert!(selection.claimed());
        assert_eq!(selection.split.len(), 1);
        assert!(selection.gemv.is_empty());
        assert_eq!(selection.n, 0);
        assert_eq!(selection.shape.expect("attention shape").n, 1);
        assert!(kept(&selection).contains("final GEMV: no GEMV-like node"));
    }

    #[test]
    fn the_real_dsv41_attention_abi_is_named_not_mistaken_for_the_phase5_pair() {
        let node_args = vec![vec![0u8; 8]; 18];
        let kinds = vec![8u32; 18];
        let catalog = vec![catalog_row(
            "kernel_cutlass_kernel_mapped_extra_perto_UnifiedDecodeKernel_object",
            kinds,
        )];
        let graph = ember_core::Graph {
            records: vec![node(0, [16, 2, 32], [128, 1, 1], node_args)],
        };
        let selection = select_graph(&graph, &catalog, 2, 2).expect("per-class selection");
        assert!(!selection.claimed());
        assert!(selection.shape.is_none());
        assert!(
            kept(&selection).contains("attention: UnifiedDecodeKernel takes 18 argument(s)"),
            "{}",
            kept(&selection)
        );

        // A graph that also carries a phase-5 pair keeps the whole package
        // attention: the foreign fused node means the pair is not a complete
        // attention replacement for this graph.
        let rows = 2u32;
        let split = split_node(rows, 8, 1, 64, 8);
        let combine = combine_node(rows, 8, 64, 8);
        let catalog = vec![
            catalog_row("attn_split_kernel", split.3.clone()),
            catalog_row("attn_combine_kernel", COMBINE_WIDTHS.to_vec()),
            catalog_row(
                "kernel_cutlass_kernel_mapped_extra_perto_UnifiedDecodeKernel_object",
                vec![8u32; 18],
            ),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, split.1, split.2, split.0),
                node(1, combine.1, combine.2, combine.0),
                node(2, [16, 2, 32], [128, 1, 1], vec![vec![0u8; 8]; 18]),
            ],
        };
        let selection = select_graph(&graph, &catalog, rows, rows).expect("per-class selection");
        assert!(!selection.claimed());
        assert!(
            kept(&selection).contains("attention: UnifiedDecodeKernel takes 18 argument(s)"),
            "{}",
            kept(&selection)
        );
    }

    #[test]
    fn a_missing_catalog_row_is_not_silently_skipped() {
        let graph = ember_core::Graph {
            records: vec![node(9, [1, 1, 1], [128, 1, 1], vec![vec![0u8; 4]])],
        };
        assert_eq!(
            select_graph(&graph, &[], 2, 2),
            Err(Refusal::MissingCatalog(0))
        );
    }

    #[test]
    fn the_graph_width_must_be_the_launched_row_count() {
        let rows = 2u32;
        let heads = 8u32;
        let head_dim = 64u32;
        let splits = 8u32;
        let split = split_node(rows, heads, 1, head_dim, u64::from(splits));
        let combine = combine_node(rows, heads, head_dim, splits);
        let catalog = vec![
            catalog_row("attn_split_kernel", split.3.clone()),
            catalog_row("attn_combine_kernel", COMBINE_WIDTHS.to_vec()),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, split.1, split.2, split.0),
                node(1, combine.1, combine.2, combine.0),
            ],
        };
        assert_eq!(
            select_graph(&graph, &catalog, 4, rows),
            Err(Refusal::GraphWidth {
                declared: 4,
                rows: 2
            })
        );
    }

    #[test]
    fn package_is_the_default_arm_and_ember_is_the_owned_one() {
        assert!(!DecodeStep::Package.ember());
        assert!(DecodeStep::Ember.ember());
        assert_eq!(DecodeStep::Package.as_str(), "package");
        assert_eq!(DecodeStep::Ember.as_str(), "ember");
    }

    #[test]
    fn graph_width_reads_only_the_dense_decode_names() {
        assert_eq!(graph_width("decode1"), Some(1));
        assert_eq!(graph_width("decode32"), Some(32));
        assert_eq!(graph_width("decode"), None);
        assert_eq!(graph_width("decodeX"), None);
        assert_eq!(graph_width("decode0"), None);
        assert_eq!(graph_width("prefill64"), None);
        assert_eq!(graph_width("decode32-no-mtp"), None);
    }

    #[test]
    fn the_bridge_keeps_the_physical_slot_and_the_consumed_position() {
        let sampling = ember_core::stage::Sampling {
            seed: 0,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: 1,
        };
        let lane = |slot: i64, consumed: i64| crate::contract_stage::BatchLane {
            slot,
            state_slot: 1 + slot,
            generation: 1,
            consumed,
            pending: 7,
            tokens: vec![7],
            pages: vec![slot as i32 + 1],
            sampling: sampling.clone(),
            budget: 16,
        };
        let rows = rows_for_lanes(&[lane(8, 41), lane(9, 42)]).expect("distinct slots");
        assert_eq!(
            rows,
            vec![
                Row {
                    slot: 8,
                    position: 41
                },
                Row {
                    slot: 9,
                    position: 42
                }
            ]
        );
        assert_eq!(
            rows_for_lanes(&[lane(0, 1), lane(0, 2)]),
            Err(Refusal::DuplicateSlot(0))
        );
        assert_eq!(rows_for_lanes(&[]), Err(Refusal::NoRows));
        assert_eq!(rows_for_lanes(&[lane(-1, 1)]), Err(Refusal::BadSlot(-1)));

        let large = [lane(8, 41), lane(64, 99), lane(128, 200)];
        let large_refs: Vec<crate::contract_stage::BatchLaneRef<'_>> = large
            .iter()
            .map(crate::contract_stage::BatchLane::as_ref)
            .collect();
        assert_eq!(
            rows_for_lane_refs(&large_refs),
            rows_for_lanes(&large),
            "borrowed lane rows match owned rows across small and >=64 slots"
        );
        let dup_large = [lane(64, 1), lane(64, 2)];
        let dup_refs: Vec<crate::contract_stage::BatchLaneRef<'_>> = dup_large
            .iter()
            .map(crate::contract_stage::BatchLane::as_ref)
            .collect();
        assert_eq!(
            rows_for_lane_refs(&dup_refs),
            Err(Refusal::DuplicateSlot(64))
        );
    }

    #[test]
    fn select_attention_pairs_reversed_shared_and_fallback_combines_in_order() {
        let rows = 2u32;
        let heads = 8u32;
        let head_dim = 64u32;
        let splits_n = 8u32;
        let make_split = |partials: u64| {
            let mut s = split_node(rows, heads, 1, head_dim, u64::from(splits_n));
            s.0[SPLIT_PARTIALS] = partials.to_le_bytes().to_vec();
            s
        };
        let make_combine = |partials: u64| {
            let mut c = combine_node(rows, heads, head_dim, splits_n);
            c.0[COMBINE_PARTIALS] = partials.to_le_bytes().to_vec();
            c
        };
        let s0 = make_split(0x1000);
        let s1 = make_split(0x2000);
        let s2 = make_split(0x2000); // shares partials VA with s1
        let s3 = make_split(0x3000); // no combine shares 0x3000 -> fallback match!
        let c_s2_first = make_combine(0x2000);
        let c_s2_second = make_combine(0x2000);
        let c_s0 = make_combine(0x1000);
        let c_fallback = make_combine(0x9999);

        let catalog = vec![
            catalog_row("attn_split_kernel", s0.3.clone()),
            catalog_row("attn_combine_kernel", COMBINE_WIDTHS.to_vec()),
        ];
        let graph = ember_core::Graph {
            records: vec![
                node(0, s0.1, s0.2, s0.0),
                node(0, s1.1, s1.2, s1.0),
                node(0, s2.1, s2.2, s2.0),
                node(0, s3.1, s3.2, s3.0),
                // Combines placed out of order: index 4 & 5 share 0x2000,
                // index 6 is 0x1000, index 7 is fallback 0x9999.
                node(1, c_s2_first.1, c_s2_first.2, c_s2_first.0),
                node(1, c_s2_second.1, c_s2_second.2, c_s2_second.0),
                node(1, c_s0.1, c_s0.2, c_s0.0),
                node(1, c_fallback.1, c_fallback.2, c_fallback.0),
            ],
        };
        let sel = select_graph(&graph, &catalog, rows, rows).expect("all four pairs match");
        let paired: Vec<(usize, usize)> = sel
            .split
            .iter()
            .zip(&sel.combine)
            .map(|(s, c)| (s.index, c.index))
            .collect();
        assert_eq!(paired, vec![(0, 6), (1, 4), (2, 5), (3, 7)]);
    }
}
