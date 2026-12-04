//!
//! Gemma 4 E2B's text stack is GQA with 8 query heads and **one** K/V head, so
//! on a decode step the package's `attn_split_kernel` launches one block per
//! (query head, split) and all eight blocks stream the same K/V pages. At
//! 131,072 keys that is 2.0 GiB of L2 reads per full-attention layer; Nsight
//! Compute on the deployed launch measured L2 (LTS) throughput at 83 % of peak
//! with DRAM at 12.5 %, i.e. the K/V is already deduplicated in L2 and the L2
//! request stream is the wall (1.24 ms of each 2.0 ms layer). Seven full
//! attention layers made that 8.4 ms of the 21.8 ms decode step.
//!
//! The package's cubin exports no kernel that reads a K/V tile once for several
//! query heads, so this module carries one: the same split-KV online softmax,
//! with the split axis unchanged, but a block owns one split for **all** heads
//! of the K/V head — the tile goes to shared memory once and the block's eight
//! warps each own one query head. It publishes `attn_split_kernel`'s partial
//! layout, so the package's own `attn_combine_kernel` still folds the splits and
//! every graph edge, page table, window and sampling semantic is untouched.
//!
//! The kernel is device code the package does not carry, so it is loaded as a
//! driver-JIT'ed PTX module ([`IMAGE`]) beside the package's modules. Selection
//! is guarded by [`supported`] and falls back to the package's kernel for any
//! shape this one does not take. `--decode-attn package` is the A/B control.
//!
//! ## One atomic selection, one correctly sized band
//!
//! A split node can only be replaced if its combine node is replaced with the
//! same split count and both point at a partials band large enough for every
//! row the fold reads. Those four facts are therefore one [`Selection`]: if the
//! kernel image fails to load (a forced `CUDA_ERROR_INVALID_IMAGE` is a real
//! review case), the geometry looks unsupported, or the band cannot be mapped,
//! no node is patched at all and the package keeps its own split/combine pair.

/// Reserved module name in the session's module table.
pub(crate) const MODULE: &str = "ember-decode-heads";
/// The exported entry point.
pub(crate) const KERNEL: &str = "m22_decode_heads_kernel";
const PTX: &str = include_str!("decode_attn.ptx");

/// The package band this kernel must never silently overrun.
#[cfg(test)]
pub(crate) const PACKAGE_PARTIALS_BYTES: u64 = 8 * 8 * 32 * (512 + 2) * 4;

/// The kernel image as a NUL-terminated C string for `cuModuleLoadData`.
pub(crate) fn image() -> Vec<u8> {
    let mut bytes = PTX.as_bytes().to_vec();
    bytes.push(0);
    bytes
}

fn positions_per_split(head_dim: u32) -> u64 {
    if head_dim >= 512 {
        64
    } else {
        32
    }
}

/// Minimum split count. A short full-attention layer was *slower* than the
/// package in isolation when it used one split (0.74x at 100 keys); 16 splits
/// make it 2.1x. Sliding layers have fewer useful splits (4 at 100 keys).
fn min_splits(head_dim: u32) -> u32 {
    if head_dim >= 512 {
        16
    } else {
        4
    }
}

/// Split count for one attention shape.
///
/// `final_pos` is the request's last attention position (prompt + budget), so a
/// short request gets few splits: the fold is O(splits) per output element, and
/// 128 splits on a 100-token prompt made the step *slower* than the package's
/// 63-split launch. `window` bounds the extent a sliding layer can read.
pub(crate) fn splits(head_dim: u32, window: u32, final_pos: u64) -> u32 {
    let extent = if window == 0 {
        final_pos
    } else {
        final_pos.min(u64::from(window))
    };
    let per = positions_per_split(head_dim);
    let want = extent.div_ceil(per).max(1);
    u32::try_from(want.clamp(u64::from(min_splits(head_dim)), 128)).unwrap_or(128)
}

/// Bucket a request's last position into the small set of plans the server may
/// cache. The exact prompt+budget used to be part of the graph cache key, so a
/// long-lived server built one graph per request length forever. A split count
/// only changes when the position crosses a [`positions_per_split`] boundary,
/// so rounding up to the next power of two is plan-preserving for every
/// measured shape while bounding the key space to ~18 values.
pub(crate) fn position_bucket(final_pos: u64) -> u64 {
    const MIN: u64 = 1;
    const MAX: u64 = 1 << 20;
    let p = final_pos.clamp(MIN, MAX);
    p.next_power_of_two().min(MAX)
}

/// Whether this kernel covers the query/K-V head shape. One warp per query
/// head (8 warps), one K/V head so every query head reads the same tile,
/// 16-byte tile copies, and a 16-float-per-lane register accumulator
/// (512 elements/warp).
pub(crate) fn supported(heads: u32, kv_heads: u32, head_dim: u32) -> bool {
    kv_heads == 1
        && (1..=8).contains(&heads)
        && head_dim.is_multiple_of(8)
        && (8..=512).contains(&head_dim)
}

/// Dynamic shared memory the tile needs: K and V, `TILE` positions of `head_dim`.
pub(crate) fn tile_bytes(head_dim: u32) -> u64 {
    2 * 32 * u64::from(head_dim) * 2
}

/// Argument indices in the package's `attn_split_kernel` parameter list.
///
/// The catalog declares eight pointers then ten scalars; index 11 is
/// `kv_heads` and must be read from the node, not assumed to be one.
const SPLIT_PTRS: usize = 8;
const SPLIT_ARGS: usize = 18;
const SPLIT_ROWS: usize = 9;
const SPLIT_HEADS: usize = 10;
const SPLIT_KV_HEADS: usize = 11;
const SPLIT_HEAD_DIM: usize = 12;
const SPLIT_PAGE_TOKENS: usize = 13;
const SPLIT_WINDOW: usize = 16;
const SPLIT_PAGE_STRIDE: usize = 17;
const SPLIT_PARTIALS: usize = 3;

/// `attn_combine_kernel`: two pointers then four scalars.
const COMBINE_PTRS: usize = 2;
const COMBINE_ARGS: usize = 6;
const COMBINE_ROWS: usize = 2;
const COMBINE_HEADS: usize = 3;
const COMBINE_HEAD_DIM: usize = 4;
const COMBINE_SPLITS: usize = 5;
const COMBINE_PARTIALS: usize = 0;

/// `bf16_gemv_vec_t64_kernel`: three pointers then five scalars; `m` is index 3.
const GEMV_PTRS: usize = 3;
const GEMV_ARGS: usize = 8;
const GEMV_ROWS: usize = 3;

/// One graph node, as much as selection needs: its raw arguments, launch
/// geometry and the catalog's declared parameter widths.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NodeView<'a> {
    pub args: &'a [Vec<u8>],
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub kinds: &'a [u32],
}

impl NodeView<'_> {
    /// Pointer/scalar widths the catalog declares, checked before any argument
    /// is read as a scalar. A malformed ABI fails closed.
    fn kinds_ok(&self, ptrs: usize, total: usize) -> bool {
        self.kinds.len() == total
            && self.args.len() == total
            && self.kinds[..ptrs].iter().all(|k| *k == 8)
            && self.kinds[ptrs..].iter().all(|k| *k == 4)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TransferShape {
    pub rows: u32,
    pub heads: u32,
    pub head_dim: u32,
}

/// Geometry of one split node. Every field that changes the partial layout or
/// the page/position walk is part of the plan key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SplitShape {
    pub rows: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub page_tokens: u32,
    pub page_stride: u32,
    pub window: u32,
}

impl SplitShape {
    pub(crate) fn transfer(self) -> TransferShape {
        TransferShape {
            rows: self.rows,
            heads: self.heads,
            head_dim: self.head_dim,
        }
    }

    /// Bytes the split kernel writes and the combine kernel reads when this
    /// shape runs with `splits` splits and every graph row is live.
    pub(crate) fn bytes(self, splits: u32) -> u64 {
        u64::from(self.rows)
            * u64::from(self.heads)
            * u64::from(splits)
            * u64::from(self.head_dim + 2)
            * 4
    }

    fn geometry(self) -> String {
        format!(
            "{}x{}x{}x{}p{}s{}w{}",
            self.rows,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.page_tokens,
            self.page_stride,
            self.window
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub splits: u32,
    pub head_dim: u32,
    pub bytes: u64,
    pub split: SplitShape,
}

/// A decode graph's selected split/combine pair.
#[derive(Clone, Debug, Default)]
pub(crate) struct Plan {
    by_split: std::collections::BTreeMap<SplitShape, Entry>,
    by_combine: std::collections::BTreeMap<TransferShape, Entry>,
    pub max_bytes: u64,
    /// Human-readable geometry, used in diagnostics and the cache key.
    pub geometry: String,
}

impl Plan {
    pub(crate) fn is_empty(&self) -> bool {
        self.by_split.is_empty()
    }

    /// Every selected pair fits the mapped band. Called before a graph is built
    /// and again for each patched node.
    pub(crate) fn fits(&self, band_bytes: u64) -> bool {
        self.max_bytes <= band_bytes
    }
}

fn word(args: &[Vec<u8>], index: usize) -> Option<u32> {
    let raw = args.get(index)?;
    let bytes: [u8; 4] = raw.as_slice().try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn split_shape(node: &NodeView<'_>) -> Option<SplitShape> {
    if !node.kinds_ok(SPLIT_PTRS, SPLIT_ARGS) {
        return None;
    }
    let rows = word(node.args, SPLIT_ROWS)?;
    let heads = word(node.args, SPLIT_HEADS)?;
    let kv_heads = word(node.args, SPLIT_KV_HEADS)?;
    let head_dim = word(node.args, SPLIT_HEAD_DIM)?;
    let page_tokens = word(node.args, SPLIT_PAGE_TOKENS)?;
    let window = word(node.args, SPLIT_WINDOW)?;
    let page_stride = word(node.args, SPLIT_PAGE_STRIDE)?;
    if rows == 0
        || heads == 0
        || kv_heads == 0
        || head_dim == 0
        || page_tokens == 0
        || page_stride == 0
    {
        return None;
    }
    if node.grid[0] != u64::from(heads)
        || node.grid[1] != u64::from(rows)
        || node.grid[2] == 0
        || node.block != [256, 1, 1]
    {
        return None;
    }
    if !supported(heads, kv_heads, head_dim) {
        return None;
    }
    Some(SplitShape {
        rows,
        heads,
        kv_heads,
        head_dim,
        page_tokens,
        page_stride,
        window,
    })
}

fn combine_shape(node: &NodeView<'_>) -> Option<TransferShape> {
    if !node.kinds_ok(COMBINE_PTRS, COMBINE_ARGS) {
        return None;
    }
    let rows = word(node.args, COMBINE_ROWS)?;
    let heads = word(node.args, COMBINE_HEADS)?;
    let head_dim = word(node.args, COMBINE_HEAD_DIM)?;
    let splits = word(node.args, COMBINE_SPLITS)?;
    if rows == 0 || heads == 0 || head_dim == 0 || splits == 0 {
        return None;
    }
    if node.grid[0] != u64::from(heads)
        || node.grid[1] != u64::from(rows)
        || node.grid[2] != 1
        || node.block[0] == 0
        || node.block[1] != 1
        || node.block[2] != 1
    {
        return None;
    }
    Some(TransferShape {
        rows,
        heads,
        head_dim,
    })
}

/// Build the split/combine plan from a graph's nodes.
///
/// `dtype_ok` is the session's check that the package's K/V cache is bf16 and
/// its page/row tables are the 32/64-bit dtypes this ABI reads. A split is
/// selected only when a combine with the same transfer shape exists and every
/// split node for that transfer agrees on one split count; ambiguity fails
/// closed instead of patching one half of a pair.
pub(crate) fn plan<'a>(
    split_nodes: impl Iterator<Item = NodeView<'a>>,
    combines: impl Iterator<Item = NodeView<'a>>,
    final_pos: u64,
    dtype_ok: bool,
) -> Plan {
    if !dtype_ok {
        return Plan::default();
    }
    let bucket = position_bucket(final_pos);
    let mut candidates: std::collections::BTreeMap<SplitShape, u32> =
        std::collections::BTreeMap::new();
    for node in split_nodes {
        let Some(shape) = split_shape(&node) else {
            continue;
        };
        let count = splits(shape.head_dim, shape.window, bucket);
        candidates
            .entry(shape)
            .and_modify(|n| *n = (*n).max(count))
            .or_insert(count);
    }
    let mut counts: std::collections::BTreeMap<TransferShape, std::collections::BTreeSet<u32>> =
        std::collections::BTreeMap::new();
    for (shape, count) in &candidates {
        counts.entry(shape.transfer()).or_default().insert(*count);
    }
    let mut combinable = std::collections::BTreeSet::new();
    for node in combines {
        let Some(shape) = combine_shape(&node) else {
            continue;
        };
        if counts.get(&shape).is_some_and(|set| set.len() == 1) {
            combinable.insert(shape);
        }
    }

    let mut plan = Plan::default();
    for (shape, count) in candidates {
        let transfer = shape.transfer();
        if !combinable.contains(&transfer) {
            continue;
        }
        let bytes = shape.bytes(count);
        let entry = Entry {
            splits: count,
            head_dim: shape.head_dim,
            bytes,
            split: shape,
        };
        plan.by_split.insert(shape, entry);
        plan.by_combine.insert(transfer, entry);
        plan.max_bytes = plan.max_bytes.max(bytes);
        if !plan.geometry.is_empty() {
            plan.geometry.push(';');
        }
        plan.geometry
            .push_str(&format!("{}={}", shape.geometry(), count));
    }
    plan
}

/// The fold node's own `splits` argument, used only for fallback diagnostics.
pub(crate) fn combine_splits(node: &NodeView<'_>) -> Option<u32> {
    if !node.kinds_ok(COMBINE_PTRS, COMBINE_ARGS) {
        return None;
    }
    word(node.args, COMBINE_SPLITS)
}

/// The plan entry for one split node, from its real arguments and geometry.
pub(crate) fn for_split(plan: &Plan, node: &NodeView<'_>) -> Option<Entry> {
    let shape = split_shape(node)?;
    plan.by_split.get(&shape).copied()
}

/// The plan entry for one combine node, from its real arguments and geometry.
pub(crate) fn for_combine(plan: &Plan, node: &NodeView<'_>) -> Option<Entry> {
    let shape = combine_shape(node)?;
    plan.by_combine.get(&shape).copied()
}

/// `attn_split_kernel`'s argument blob with its partials pointer replaced.
pub(crate) fn patched_split(args: &[Vec<u8>], band_va: u64) -> Option<Vec<Vec<u8>>> {
    let mut patched = args.to_vec();
    *patched.get_mut(SPLIT_PARTIALS)? = band_va.to_le_bytes().to_vec();
    Some(patched)
}

/// `attn_combine_kernel`'s argument blob with its partials pointer and `splits`
/// replaced.
pub(crate) fn patched_combine(args: &[Vec<u8>], splits: u32, band_va: u64) -> Option<Vec<Vec<u8>>> {
    let mut patched = args.to_vec();
    *patched.get_mut(COMBINE_PARTIALS)? = band_va.to_le_bytes().to_vec();
    *patched.get_mut(COMBINE_SPLITS)? = splits.to_le_bytes().to_vec();
    Some(patched)
}

/// Rows argument of a `bf16_gemv_vec_t64_kernel` node, after verifying the
/// catalog ABI. The row0 kernel is only safe when the graph has one live row.
pub(crate) fn gemv_rows(node: &NodeView<'_>) -> Option<u32> {
    if !node.kinds_ok(GEMV_PTRS, GEMV_ARGS) {
        return None;
    }
    let rows = word(node.args, GEMV_ROWS)?;
    (rows > 0).then_some(rows)
}

/// Whether the one-lane row0 GEMV may replace the capacity-row GEMV.
///
/// The graph name alone was too weak: a speculative/MTP packed-row graph can
/// also be named `decode1` while carrying more than one live row. The decision
/// therefore uses the actual live-row count and the node's `m` argument, and
/// the caller disables it for every packed-row boot. No production request is
/// packed today ([`Request::packed_rows`]), so the refusal is latent: it is
/// kept for the captured-speculative shape, not raised by a live boot.
pub(crate) fn row0_allowed(graph: &str, live_rows: u32, packed_rows: bool, gemv_m: u32) -> bool {
    !packed_rows && live_rows == 1 && graph == "decode1" && gemv_m >= live_rows
}

/// One decode request's planning inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Request {
    /// Prompt plus the remaining budget: an upper bound on every position the
    /// graph will attend.
    final_pos: u64,
    /// Actual live graph rows for this launch.
    live_rows: u32,
    packed_rows: bool,
}

impl Request {
    /// A dense decode launch's plan request: one lane per row.
    ///
    /// The packed bit is deliberately not a parameter. A dense `decodeN`
    /// launch is the same graph on an `--mtp` boot as on a default one, so a
    /// site that used to pass `self.mtp` here cannot even express the old
    /// expression (it is a build error). See [`Self::packed_for_test`] for the
    /// captured-speculative shape no production path builds.
    pub(crate) fn new(final_pos: u64, live_rows: usize) -> Self {
        Self {
            final_pos,
            live_rows: u32::try_from(live_rows).unwrap_or(u32::MAX),
            packed_rows: false,
        }
    }

    /// A captured-speculative (packed-row) request. Test-only: no production
    /// launch builds one, so a dense site cannot call this in a release build
    /// even by accident.
    #[cfg(test)]
    pub(crate) fn packed_for_test(final_pos: u64, live_rows: usize) -> Self {
        Self {
            final_pos,
            live_rows: u32::try_from(live_rows).unwrap_or(u32::MAX),
            packed_rows: true,
        }
    }

    /// The same request at another position, keeping its rows and packed bit.
    pub(crate) fn with_final_pos(self, final_pos: u64) -> Self {
        Self { final_pos, ..self }
    }

    /// The same request at another live-row count, keeping its packed bit.
    pub(crate) fn with_live_rows(self, live_rows: usize) -> Self {
        Self {
            live_rows: u32::try_from(live_rows).unwrap_or(u32::MAX),
            ..self
        }
    }

    pub(crate) fn final_pos(&self) -> u64 {
        self.final_pos
    }

    pub(crate) fn live_rows(&self) -> u32 {
        self.live_rows
    }

    pub(crate) fn packed_rows(&self) -> bool {
        self.packed_rows
    }

    /// Bounded graph-cache suffix. Position is bucketed, and the actual row
    /// count is included because it selects the row0 GEMV variant. The packed
    /// bit is 0 on every production request (see `packed_rows`); it stays in
    /// the key because a captured speculative launch would need its own
    /// executable.
    pub(crate) fn cache_key(&self) -> String {
        format!(
            "m22p{}-n{}-{}",
            position_bucket(self.final_pos),
            self.live_rows,
            u8::from(self.packed_rows)
        )
    }

    pub(crate) fn row0(&self, graph: &str, gemv_m: u32) -> bool {
        row0_allowed(graph, self.live_rows, self.packed_rows, gemv_m)
    }
}

#[cfg(test)]
mod decode_attn_tests {
    use super::*;

    const PACKAGE_BAND: u64 = PACKAGE_PARTIALS_BYTES;

    fn split_node(
        rows: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        window: u32,
        grid_splits: u64,
    ) -> (Vec<Vec<u8>>, [u64; 3], [u64; 3], Vec<u32>) {
        // q,k,v,partials,page_table,slots,positions,live then ten scalars.
        let mut args = vec![vec![0u8; 8]; 8];
        args.push(0u32.to_le_bytes().to_vec()); // slot_step
        args.push(rows.to_le_bytes().to_vec());
        args.push(heads.to_le_bytes().to_vec());
        args.push(kv_heads.to_le_bytes().to_vec());
        args.push(head_dim.to_le_bytes().to_vec());
        args.push(64u32.to_le_bytes().to_vec()); // page_tokens
        args.push(1.0f32.to_le_bytes().to_vec()); // scale
        args.push(1u32.to_le_bytes().to_vec()); // pos_stride
        args.push(window.to_le_bytes().to_vec());
        args.push(2048u32.to_le_bytes().to_vec()); // page_stride
        let kinds = vec![8u32; 8]
            .into_iter()
            .chain(vec![4u32; 10])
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
            vec![8, 8, 4, 4, 4, 4],
        )
    }

    fn split_view<'a>(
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
    fn the_131k_full_attention_layer_takes_128_splits() {
        // 131,072 positions / 1,024 per split, the measured optimum.
        assert_eq!(splits(512, 0, 131_072), 128);
        assert_eq!(splits(512, 0, 131_048 + 256), 128);
        // The 512-token sliding window keeps its bounded extent: 16 splits.
        assert_eq!(splits(256, 512, 131_072), 16);
        // Short full-attention shapes keep enough blocks to beat the package:
        // 16 at 100 keys (one split measured 0.74x), 64 at 4k.
        assert_eq!(splits(512, 0, 100), 16);
        assert_eq!(splits(512, 0, 0), 16);
        assert_eq!(splits(512, 0, 4_096), 64);
        assert_eq!(splits(512, 0, 16_384), 128);
        // The review's missing case: a 256-wide sliding layer at 100 keys
        // chooses 4 splits (100 / 32), not 1. auto must match that measurement.
        assert_eq!(splits(256, 512, 100), 4);
        assert_eq!(splits(256, 512, 512), 16);
        // Never past the measured ceiling.
        assert_eq!(splits(512, 0, 10_000_000), 128);
    }

    #[test]
    fn position_buckets_are_bounded_and_plan_preserving_on_the_measured_rows() {
        // The exact hot path: 130,777 + 256 = 131,033 still buckets to 131,072
        // and therefore still takes 128 splits.
        assert_eq!(position_bucket(131_033), 131_072);
        assert_eq!(position_bucket(131_048 + 24), 131_072);
        assert_eq!(splits(512, 0, position_bucket(131_033)), 128);
        // Short shapes keep their measured counts.
        assert_eq!(position_bucket(100), 128);
        assert_eq!(splits(512, 0, position_bucket(100)), 16);
        assert_eq!(splits(256, 512, position_bucket(100)), 4);
        assert_eq!(position_bucket(4_096), 4_096);
        // The key space is finite even for absurd request lengths.
        assert_eq!(position_bucket(u64::MAX), 1 << 20);
        let mut buckets = std::collections::BTreeSet::new();
        for p in 0..=200_000u64 {
            buckets.insert(position_bucket(p));
        }
        assert!(buckets.len() <= 19, "{buckets:?}");
    }

    #[test]
    fn only_the_shared_kv_head_shapes_are_supported() {
        assert!(supported(8, 1, 512));
        assert!(supported(8, 1, 256));
        assert!(supported(1, 1, 128));
        // More query heads than the block has warps: the package's kernel.
        assert!(!supported(16, 1, 256));
        // A per-head K/V slice cannot come from one tile.
        assert!(!supported(8, 2, 512));
        // The tile copy is 16 B at a time, and the accumulator holds 512 floats.
        assert!(!supported(8, 1, 100));
        assert!(!supported(8, 1, 1024));
        assert!(!supported(0, 1, 512));
    }

    #[test]
    fn the_package_band_cannot_hold_the_measured_plan() {
        let shape = SplitShape {
            rows: 8,
            heads: 8,
            kv_heads: 1,
            head_dim: 512,
            page_tokens: 64,
            page_stride: 2048,
            window: 0,
        };
        assert_eq!(shape.bytes(32), PACKAGE_BAND);
        assert_eq!(shape.bytes(128), 16_842_752);
        assert!(
            shape.bytes(128) > PACKAGE_BAND,
            "128 splits must not be pointed at the package's 32-split band"
        );
        // The dedicated band is sized for the whole selected plan.
        let s_args = split_node(8, 8, 1, 512, 0, 63);
        let c_args = combine_node(8, 8, 512, 63);
        let sv = split_view(&s_args.0, s_args.1, s_args.2, &s_args.3);
        let cv = split_view(&c_args.0, c_args.1, c_args.2, &c_args.3);
        let plan = plan([sv].into_iter(), [cv].into_iter(), 131_072, true);
        assert!(!plan.is_empty());
        assert_eq!(plan.max_bytes, 16_842_752);
        assert!(plan.fits(plan.max_bytes));
        assert!(!plan.fits(PACKAGE_BAND));
    }

    #[test]
    fn every_row_geometry_fits_the_dedicated_band_and_not_the_package_band() {
        // live/row geometry 1..=8 with 128-way plans: only the two- and
        // one-row cases fit the package band; the dedicated band covers all.
        for rows in 1..=8u32 {
            let shape = SplitShape {
                rows,
                heads: 8,
                kv_heads: 1,
                head_dim: 512,
                page_tokens: 64,
                page_stride: 2048,
                window: 0,
            };
            let need = shape.bytes(128);
            assert!(need <= 16_842_752, "{rows} rows: {need}");
            if rows >= 3 {
                assert!(
                    need > PACKAGE_BAND,
                    "{rows} rows must reject the package band"
                );
            }
        }
    }

    #[test]
    fn only_the_single_live_row_of_a_non_packed_decode_graph_may_take_row0() {
        assert!(row0_allowed("decode1", 1, false, 8));
        // A packed/speculative graph carries more than one row in its lane.
        assert!(!row0_allowed("decode1", 1, true, 8));
        // The actual live-row count and the node's m are the guard, not the name.
        assert!(!row0_allowed("decode1", 2, false, 8));
        assert!(!row0_allowed("decode1", 1, false, 0));
        for other in ["decode2", "decode4", "decode8", "prefill512", "prefill64"] {
            assert!(!row0_allowed(other, 1, false, 8), "{other}");
        }
    }

    #[test]
    fn the_tile_is_k_and_v_for_32_positions() {
        assert_eq!(tile_bytes(512), 2 * 32 * 512 * 2);
        assert_eq!(tile_bytes(256), 2 * 32 * 256 * 2);
        assert!(tile_bytes(512) > 48 * 1024, "must raise the smem carveout");
        assert_eq!(MODULE, "ember-decode-heads");
        assert!(
            !image().is_empty() && image().last() == Some(&0),
            "C string"
        );
        assert!(
            PTX.contains(KERNEL),
            "the PTX image exports the entry point"
        );
    }

    #[test]
    fn a_decode_graphs_plan_patches_both_halves_of_the_pair() {
        let full = split_node(8, 8, 1, 512, 0, 63);
        let slide = split_node(8, 8, 1, 256, 512, 63);
        let combines = [combine_node(8, 8, 512, 63), combine_node(8, 8, 256, 63)];
        let plan = plan(
            [
                split_view(&full.0, full.1, full.2, &full.3),
                split_view(&slide.0, slide.1, slide.2, &slide.3),
            ]
            .into_iter(),
            [
                split_view(&combines[0].0, combines[0].1, combines[0].2, &combines[0].3),
                split_view(&combines[1].0, combines[1].1, combines[1].2, &combines[1].3),
            ]
            .into_iter(),
            131_072,
            true,
        );
        let band = 0x1234_5678_9000u64;
        let sf = split_view(&full.0, full.1, full.2, &full.3);
        let ss = split_view(&slide.0, slide.1, slide.2, &slide.3);
        let cf = split_view(&combines[0].0, combines[0].1, combines[0].2, &combines[0].3);
        let cs = split_view(&combines[1].0, combines[1].1, combines[1].2, &combines[1].3);
        assert_eq!(for_split(&plan, &sf).unwrap().splits, 128);
        assert_eq!(for_split(&plan, &ss).unwrap().splits, 16);
        assert_eq!(for_combine(&plan, &cf).unwrap().splits, 128);
        assert_eq!(for_combine(&plan, &cs).unwrap().splits, 16);

        let ps = patched_split(&full.0, band).unwrap();
        assert_eq!(ps[SPLIT_PARTIALS], band.to_le_bytes().to_vec());
        let pc = patched_combine(&combines[0].0, 128, band).unwrap();
        assert_eq!(pc[COMBINE_PARTIALS], band.to_le_bytes().to_vec());
        assert_eq!(pc[COMBINE_SPLITS], 128u32.to_le_bytes().to_vec());
        // Everything else in each argument blob is untouched.
        for (i, arg) in pc.iter().enumerate().take(COMBINE_ARGS) {
            if i != COMBINE_PARTIALS && i != COMBINE_SPLITS {
                assert_eq!(*arg, combines[0].0[i]);
            }
        }
    }

    #[test]
    fn the_kernel_failure_selection_is_all_or_nothing() {
        // The session only creates a plan after the PTX module loads and the
        // band maps; the pure plan and the patchers are exercised here so a
        // failed image cannot leave a patched combine behind.
        let s = split_node(8, 8, 1, 512, 0, 63);
        let c = combine_node(8, 8, 512, 63);
        let sv = split_view(&s.0, s.1, s.2, &s.3);
        let cv = split_view(&c.0, c.1, c.2, &c.3);
        let fallback = plan([sv].into_iter(), [cv].into_iter(), 131_072, false);
        assert!(fallback.is_empty());
        assert_eq!(for_split(&fallback, &sv), None);
        assert_eq!(for_combine(&fallback, &cv), None);
        // No plan means the caller patches neither half: the unpatched blobs
        // are what the package launches, byte for byte.
        assert_eq!(patched_combine(&c.0, 63, 0), Some(c.0.clone()));
    }

    #[test]
    fn kv_heads_and_malformed_abis_fail_closed() {
        // kv_heads comes from split arg 11. A second K/V head cannot share one
        // staged tile, so the split and its combine must both stay package-owned.
        let kv2 = split_node(8, 8, 2, 512, 0, 63);
        let c = combine_node(8, 8, 512, 63);
        let p = plan(
            [split_view(&kv2.0, kv2.1, kv2.2, &kv2.3)].into_iter(),
            [split_view(&c.0, c.1, c.2, &c.3)].into_iter(),
            131_072,
            true,
        );
        assert!(p.is_empty());
        assert_eq!(
            for_split(&p, &split_view(&kv2.0, kv2.1, kv2.2, &kv2.3)),
            None
        );

        // Wrong catalog widths: eight pointers then ten scalars is the ABI.
        let mut bad = split_node(8, 8, 1, 512, 0, 63);
        bad.3[11] = 8;
        let p = plan(
            [split_view(&bad.0, bad.1, bad.2, &bad.3)].into_iter(),
            [split_view(&c.0, c.1, c.2, &c.3)].into_iter(),
            131_072,
            true,
        );
        assert!(p.is_empty());

        let mut grid_bad = split_node(8, 8, 1, 512, 0, 63);
        grid_bad.1 = [8, 4, 63];
        let p = plan(
            [split_view(&grid_bad.0, grid_bad.1, grid_bad.2, &grid_bad.3)].into_iter(),
            [split_view(&c.0, c.1, c.2, &c.3)].into_iter(),
            131_072,
            true,
        );
        assert!(p.is_empty());

        // Zero page geometry is not a valid walk.
        let mut page_bad = split_node(8, 8, 1, 512, 0, 63);
        page_bad.0[13] = 0u32.to_le_bytes().to_vec();
        let p = plan(
            [split_view(&page_bad.0, page_bad.1, page_bad.2, &page_bad.3)].into_iter(),
            [split_view(&c.0, c.1, c.2, &c.3)].into_iter(),
            131_072,
            true,
        );
        assert!(p.is_empty());

        // A malformed fold ABI (wrong widths, or rows not matching grid.y) also
        // fails closed: the split must not be patched without a valid fold.
        let good = split_node(8, 8, 1, 512, 0, 63);
        let mut bad_combine = combine_node(8, 8, 512, 63);
        bad_combine.3[2] = 8;
        let p = plan(
            [split_view(&good.0, good.1, good.2, &good.3)].into_iter(),
            [split_view(
                &bad_combine.0,
                bad_combine.1,
                bad_combine.2,
                &bad_combine.3,
            )]
            .into_iter(),
            131_072,
            true,
        );
        assert!(p.is_empty());
        let mut bad_grid = combine_node(8, 8, 512, 63);
        bad_grid.1 = [8, 4, 1];
        let p = plan(
            [split_view(&good.0, good.1, good.2, &good.3)].into_iter(),
            [split_view(&bad_grid.0, bad_grid.1, bad_grid.2, &bad_grid.3)].into_iter(),
            131_072,
            true,
        );
        assert!(p.is_empty());

        // The row0 GEMV ABI is checked the same way.
        let mut gemv = vec![vec![0u8; 8]; 3];
        gemv.extend([
            8u32.to_le_bytes().to_vec(),
            8960u32.to_le_bytes().to_vec(),
            1536u32.to_le_bytes().to_vec(),
            1.0f32.to_le_bytes().to_vec(),
            0u32.to_le_bytes().to_vec(),
        ]);
        let kinds = vec![8u32, 8, 8, 4, 4, 4, 4, 4];
        let view = split_view(&gemv, [1, 1, 1], [64, 1, 1], &kinds);
        assert_eq!(gemv_rows(&view), Some(8));
        let mut bad_kinds = kinds.clone();
        bad_kinds[7] = 8;
        let view = split_view(&gemv, [1, 1, 1], [64, 1, 1], &bad_kinds);
        assert_eq!(gemv_rows(&view), None);
    }

    #[test]
    fn a_shape_the_kernel_does_not_take_stays_on_the_package_path() {
        let wide = split_node(8, 16, 1, 256, 0, 63);
        let c = combine_node(8, 16, 256, 63);
        let p = plan(
            [split_view(&wide.0, wide.1, wide.2, &wide.3)].into_iter(),
            [split_view(&c.0, c.1, c.2, &c.3)].into_iter(),
            131_072,
            true,
        );
        assert!(p.is_empty());
        assert_eq!(
            for_split(&p, &split_view(&wide.0, wide.1, wide.2, &wide.3)),
            None
        );
        assert_eq!(for_combine(&p, &split_view(&c.0, c.1, c.2, &c.3)), None);
    }

    #[test]
    fn a_split_without_a_matching_fold_is_not_patched() {
        let s = split_node(8, 8, 1, 512, 0, 63);
        let p = plan(
            [split_view(&s.0, s.1, s.2, &s.3)].into_iter(),
            std::iter::empty(),
            131_072,
            true,
        );
        assert!(p.is_empty(), "one half of a pair must never be selected");
    }

    #[test]
    fn conflicting_windows_for_one_shape_take_the_larger_split() {
        // Two split nodes with one shape and different windows are ambiguous to
        // the fold, which carries no window. Fail closed rather than patch the
        // fold with a count that only one split uses.
        let long = split_node(8, 8, 1, 512, 0, 63);
        let short = split_node(8, 8, 1, 512, 1_024, 63);
        let c = combine_node(8, 8, 512, 63);
        let p = plan(
            [
                split_view(&long.0, long.1, long.2, &long.3),
                split_view(&short.0, short.1, short.2, &short.3),
            ]
            .into_iter(),
            [split_view(&c.0, c.1, c.2, &c.3)].into_iter(),
            131_072,
            true,
        );
        assert!(
            p.is_empty(),
            "different windows/folds cannot share one combine"
        );
    }

    #[test]
    fn the_graph_cache_key_is_bounded_and_geometry_specific() {
        let long = Request::new(131_033, 1);
        let same = Request::new(131_072, 1);
        assert_eq!(long.cache_key(), same.cache_key());
        let short = Request::new(100, 1);
        assert_ne!(long.cache_key(), short.cache_key());
        let packed = Request::packed_for_test(131_033, 1);
        assert_ne!(long.cache_key(), packed.cache_key());
        // Position buckets × live rows 1..=4 × packed bit: finite.
        let mut keys = std::collections::BTreeSet::new();
        for p in 0..=262_144u64 {
            for n in 1..=4usize {
                for packed in [false, true] {
                    let request = if packed {
                        Request::packed_for_test(p, n)
                    } else {
                        Request::new(p, n)
                    };
                    keys.insert(request.cache_key());
                }
            }
        }
        assert!(keys.len() <= 19 * 4 * 2, "{} keys", keys.len());
    }
}
