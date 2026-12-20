//! Graph blobs: the execution plan the package ships.
//!
//! A decrypted graph file is a flat stream of `[u32_le len][protobuf]` records
//! that consumes the file exactly. Five record shapes exist, distinguished by
//! which top-level fields they carry:
//!
//! ```text
//! node  { 1: NodeMsg }        NodeMsg { 1: catalog idx, 2: grid, 3: block,
//!                                        4: smem, 5: {1: arg bytes}*,
//!                                        6: {1: slot, 2: {1: 64B}}* }
//! edge  { 1: from, 2: to, 3: 8-byte tag }
//! bind  { 3: { 1: {1: src dev, 2: src elem off},
//!              2: {1: dst dev, 2: dst elem off}, 3: byte size } }
//! wait  { 5: { 1: event name } }   (the Node oneof's `event_wait`, emitted by
//!                                   the runtime for each captured Engram wait)
//! meta  anything else (flags / fences)
//! ```
//!
//! Grid and block each carry up to three packed coordinates. Omitted axes
//! decode as zero; any bytes after the third coordinate invalidate the graph.
//!
//! Node arguments are raw bytes whose width is declared by the kernel catalog
//! entry, so an 8-byte argument is a scalar or a device address and a 128-byte
//! argument is a TMA descriptor. The encoder here reproduces a real blob
//! byte-for-byte, which is the property the exporter depends on.

use crate::pb::{self, Msg, Val};
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub catalog: u64,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub shared: u64,
    pub args: Vec<Vec<u8>>,
    pub slots: Vec<Slot>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    pub index: u64,
    pub blob: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub from: u64,
    pub to: u64,
    pub tag: [u8; 8],
}

#[derive(Debug, Clone, PartialEq)]
pub struct Bind {
    pub src: String,
    pub src_offset: u64,
    pub dst: String,
    pub dst_offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Record {
    Node(Node),
    Edge(Edge),
    Bind(Bind),
    /// A memset node: the package's own way of resetting a device word (the
    /// cross-block counters in the sampler) between its users. Field 2 of the
    /// record is `{dst, value, element_size, count}`; the raw body is kept so
    /// re-encoding stays byte-exact.
    Memset(Memset),
    /// A captured external readiness wait: the runtime's `cuGraphAddEventWaitNode`
    /// for one Engram layer. Field 5 of the record is `{1: event name}`; the raw
    /// body is kept so re-encoding stays byte-exact.
    EventWait(EventWait),
    /// Unidentified record, preserved verbatim so re-encoding is lossless.
    Meta(Vec<u8>),
}

/// A graph memset node. `dst` is a device name plus element offset, exactly as
/// binds are addressed.
///
/// The six fields are the official `Memset` message verbatim
/// (`helios/proto/runtime_package.proto`: `destination=1, pitch=2, value=3,
/// element_size=4, width=5, height=6`), not a reshaped subset: the record is
/// lowered with the same `CUDA_MEMSET_NODE_PARAMS` the official runtime passes
/// (`helios/src/runtime_package/mod.rs:885-911`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Memset {
    pub dst: String,
    pub dst_offset: u64,
    pub pitch: u64,
    /// A `uint32` on the wire, not a 64-bit word.
    pub value: u32,
    pub element_size: u32,
    pub width: u64,
    pub height: u64,
    /// The original record body, so `encode` reproduces it byte for byte.
    pub raw: Vec<u8>,
}

/// A captured event wait on an external readiness event (an Engram layer's
/// ready event, or the PLE one). `event` is the name the package's event table
/// declares.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EventWait {
    pub event: String,
    /// The original record body, so `encode` reproduces it byte for byte.
    pub raw: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct Graph {
    pub records: Vec<Record>,
}

/// Compact 8-byte record handle inside [`CompactGraph`], referencing into the
/// corresponding typed flat slab (`nodes`, `edges`, `binds`, `memsets`,
/// `event_waits`, or `metas`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactRecord {
    Node(u32),
    Edge(u32),
    Bind(u32),
    Memset(u32),
    EventWait(u32),
    Meta(u32),
}

/// Fixed-size `Copy` kernel-node header inside [`CompactGraph`].
///
/// Arguments live contiguously in [`CompactGraph::arg_data`] indexed by
/// `arg_start..arg_start + arg_count`, and launch-attribute slots live
/// contiguously in [`CompactGraph::slot_data`], eliminating per-node and
/// per-argument heap allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactNode {
    pub catalog: u64,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub shared: u64,
    pub arg_start: u32,
    pub arg_count: u32,
    pub slot_start: u32,
    pub slot_count: u32,
}

/// Flat-arena representation of a decoded [`Graph`] blob with zero per-node
/// `Vec` or per-argument `Vec<u8>` heap allocations.
///
/// Designed for boot-time lowering and direct `CUgraph` template construction:
/// a 10,700-node / 150,000-argument graph allocates ~8 flat slabs instead of
/// ~170,000 tiny `Vec<u8>`s, provides O(1) [`Self::counts`], contiguous
/// [`Self::edges`] / [`Self::event_waits`] slices, and lossless conversion back
/// to [`Graph`] via [`Self::to_graph`] / [`Self::into_graph`].
///
/// # Arena Bounds
/// Internal slab indices and byte offsets are stored as `u32` (for 2× denser
/// cache lines): a [`CompactGraph`] holds at most `u32::MAX` records per slab
/// and at most `u32::MAX` bytes (~4 GiB) each in its flattened argument and
/// launch-attribute slabs. Graphs exceeding those bounds fail closed with
/// `Error::Graph`.
#[derive(Debug, Clone)]
pub struct CompactGraph {
    pub records: Vec<CompactRecord>,
    pub nodes: Vec<CompactNode>,
    arg_data: Vec<u8>,
    arg_offsets: Vec<u32>,
    slot_indices: Vec<u64>,
    slot_data: Vec<u8>,
    slot_offsets: Vec<u32>,
    pub edges: Vec<Edge>,
    pub binds: Vec<Bind>,
    pub memsets: Vec<Memset>,
    pub event_waits: Vec<EventWait>,
    pub metas: Vec<Vec<u8>>,
    live_metas: usize,
}

/// Zero-allocation iterator over one [`CompactNode`]'s raw argument byte slices.
#[derive(Clone)]
pub struct CompactArgIter<'a> {
    data: &'a [u8],
    offsets: &'a [u32],
}

impl<'a> Iterator for CompactArgIter<'a> {
    type Item = &'a [u8];

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        if self.offsets.len() < 2 {
            return None;
        }
        let start = self.offsets[0] as usize;
        let end = self.offsets[1] as usize;
        self.offsets = &self.offsets[1..];
        Some(&self.data[start..end])
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.offsets.len().saturating_sub(1);
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for CompactArgIter<'_> {}

/// Zero-allocation iterator over one [`CompactNode`]'s `(attribute_id, blob)`
/// launch-attribute slots.
#[derive(Clone)]
pub struct CompactSlotIter<'a> {
    indices: &'a [u64],
    data: &'a [u8],
    offsets: &'a [u32],
}

impl<'a> Iterator for CompactSlotIter<'a> {
    type Item = (u64, &'a [u8]);

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        let (&index, rest_indices) = self.indices.split_first()?;
        let start = self.offsets[0] as usize;
        let end = self.offsets[1] as usize;
        self.indices = rest_indices;
        self.offsets = &self.offsets[1..];
        Some((index, &self.data[start..end]))
    }

    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.indices.len();
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for CompactSlotIter<'_> {}

/// Single-pass streaming visitor used by [`crate::rank::graph::LowerPlan`] to
/// fuse catalog validation, bind/memset extent checks, and VA-interval argument
/// auditing directly into [`CompactGraph::parse_with_visitor`].
pub(crate) trait CompactGraphVisitor {
    fn on_node(&mut self, node_index: usize, catalog: u64);
    fn on_node_arg_u64(&mut self, node_index: usize, arg_index: usize, value: u64);
    fn on_bind(&mut self, record_index: usize, bind: &Bind);
    fn on_memset(&mut self, record_index: usize, memset: &Memset);
}

impl CompactGraphVisitor for () {
    #[inline(always)]
    fn on_node(&mut self, _node_index: usize, _catalog: u64) {}
    #[inline(always)]
    fn on_node_arg_u64(&mut self, _node_index: usize, _arg_index: usize, _value: u64) {}
    #[inline(always)]
    fn on_bind(&mut self, _record_index: usize, _bind: &Bind) {}
    #[inline(always)]
    fn on_memset(&mut self, _record_index: usize, _memset: &Memset) {}
}

impl CompactGraph {
    /// Parse a signed graph blob into a flat-arena [`CompactGraph`] in a single
    /// pass with zero per-argument or per-slot heap allocations.
    ///
    /// Matches [`Graph::parse`] framing and error-precedence semantics (including
    /// upfront framing validation for blobs `>= PARALLEL_PARSE_MIN_BYTES`),
    /// subject to [`CompactGraph`]'s `u32::MAX` slab-count and 4 GiB arg/slot
    /// byte bounds.
    pub fn parse(blob: &[u8]) -> Result<Self> {
        Self::parse_with_visitor(blob, &mut ())
    }

    pub(crate) fn parse_with_visitor<V: CompactGraphVisitor>(
        blob: &[u8],
        visitor: &mut V,
    ) -> Result<Self> {
        // Match `Graph::parse_with_workers` framing precedence: for blobs at or
        // above `PARALLEL_PARSE_MIN_BYTES`, validate every record length and
        // trailing-byte check before decoding any record body so dual-corrupt
        // blobs report identical `Error::Graph` diagnostics. Also recovers the
        // exact record count to pre-size `out.records` with zero span Vec.
        let record_cap = if blob.len() >= PARALLEL_PARSE_MIN_BYTES {
            let mut scan = 0usize;
            let mut count = 0usize;
            while scan + 4 <= blob.len() {
                let n = u32::from_le_bytes(blob[scan..scan + 4].try_into().unwrap()) as usize;
                if n == 0 || scan + 4 + n > blob.len() {
                    return Err(Error::Graph(format!(
                        "bad record length {n} at byte {scan} (remaining {})",
                        blob.len() - scan
                    )));
                }
                scan += 4 + n;
                count += 1;
            }
            if scan != blob.len() {
                return Err(Error::Graph(format!(
                    "{} trailing bytes after last record",
                    blob.len() - scan
                )));
            }
            count
        } else {
            blob.len() / 64
        };

        let mut out = Self {
            records: Vec::with_capacity(record_cap),
            nodes: Vec::with_capacity(blob.len() / 200),
            arg_data: Vec::with_capacity(blob.len() / 2),
            arg_offsets: {
                let mut v = Vec::with_capacity(blob.len() / 24 + 1);
                v.push(0);
                v
            },
            slot_indices: Vec::new(),
            slot_data: Vec::new(),
            slot_offsets: vec![0],
            edges: Vec::with_capacity(blob.len() / 128),
            binds: Vec::new(),
            memsets: Vec::new(),
            event_waits: Vec::new(),
            metas: Vec::new(),
            live_metas: 0,
        };

        let mut off = 0usize;
        while off + 4 <= blob.len() {
            let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
            if n == 0 || off + 4 + n > blob.len() {
                return Err(Error::Graph(format!(
                    "bad record length {n} at byte {off} (remaining {})",
                    blob.len() - off
                )));
            }
            let body = &blob[off + 4..off + 4 + n];
            parse_record_compact_into(body, &mut out, visitor)?;
            off += 4 + n;
        }
        if off != blob.len() {
            return Err(Error::Graph(format!(
                "{} trailing bytes after last record",
                blob.len() - off
            )));
        }
        Ok(out)
    }

    /// O(1) `(nodes, edges, binds, meta)` record census matching [`Graph::counts`].
    #[inline]
    pub fn counts(&self) -> (usize, usize, usize, usize) {
        (
            self.nodes.len(),
            self.edges.len(),
            self.binds.len(),
            self.memsets.len() + self.event_waits.len() + self.live_metas,
        )
    }

    #[inline]
    pub fn live_meta_count(&self) -> usize {
        self.live_metas
    }

    /// Borrow all raw argument byte slices of `node` without allocation.
    #[inline]
    pub fn node_args(&self, node: &CompactNode) -> CompactArgIter<'_> {
        let start = node.arg_start as usize;
        let end = start + node.arg_count as usize;
        CompactArgIter {
            data: &self.arg_data,
            offsets: &self.arg_offsets[start..=end],
        }
    }

    /// Borrow argument `index` of `node`, or `None` if out of bounds.
    #[inline]
    pub fn node_arg(&self, node: &CompactNode, index: usize) -> Option<&[u8]> {
        if index >= node.arg_count as usize {
            return None;
        }
        let pos = node.arg_start as usize + index;
        let start = self.arg_offsets[pos] as usize;
        let end = self.arg_offsets[pos + 1] as usize;
        Some(&self.arg_data[start..end])
    }

    /// Borrow all launch-attribute `(index, blob)` pairs of `node` without allocation.
    #[inline]
    pub fn node_slots(&self, node: &CompactNode) -> CompactSlotIter<'_> {
        let start = node.slot_start as usize;
        let end = start + node.slot_count as usize;
        CompactSlotIter {
            indices: &self.slot_indices[start..end],
            data: &self.slot_data,
            offsets: &self.slot_offsets[start..=end],
        }
    }

    #[inline]
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    #[inline]
    pub fn event_waits(&self) -> &[EventWait] {
        &self.event_waits
    }

    #[inline]
    pub fn meta_bytes(&self, meta_idx: u32) -> &[u8] {
        &self.metas[meta_idx as usize]
    }

    /// Reclassify `records[record_index]` from `Meta` to `Edge` (used by
    /// `reconcile_compact_record_types` when a signed census disambiguates a
    /// default-endpoint edge). Callers that reclassify one or more records
    /// should call [`Self::rebuild_edge_order`] afterwards so [`Self::edges`]
    /// stays in exact `records` stream order.
    pub(crate) fn reclassify_meta_as_edge(&mut self, record_index: usize, edge: Edge) {
        debug_assert!(matches!(self.records[record_index], CompactRecord::Meta(_)));
        let edge_idx = self.edges.len() as u32;
        self.edges.push(edge);
        self.records[record_index] = CompactRecord::Edge(edge_idx);
        self.live_metas = self.live_metas.saturating_sub(1);
    }

    /// Re-order `self.edges` into exact `self.records` stream order after
    /// `reclassify_meta_as_edge` inserted edges out of order.
    pub(crate) fn rebuild_edge_order(&mut self) {
        let mut ordered = Vec::with_capacity(self.edges.len());
        for rec in &mut self.records {
            if let CompactRecord::Edge(idx) = rec {
                let new_idx = ordered.len() as u32;
                ordered.push(self.edges[*idx as usize].clone());
                *idx = new_idx;
            }
        }
        self.edges = ordered;
    }

    /// Materialize a full [`Graph`] matching [`Graph::parse`] bit-for-bit.
    pub fn to_graph(&self) -> Graph {
        let mut records = Vec::with_capacity(self.records.len());
        for &rec in &self.records {
            match rec {
                CompactRecord::Node(idx) => {
                    let n = &self.nodes[idx as usize];
                    let args: Vec<Vec<u8>> = self.node_args(n).map(|s| s.to_vec()).collect();
                    let slots: Vec<Slot> = self
                        .node_slots(n)
                        .map(|(index, blob)| Slot {
                            index,
                            blob: blob.to_vec(),
                        })
                        .collect();
                    records.push(Record::Node(Node {
                        catalog: n.catalog,
                        grid: n.grid,
                        block: n.block,
                        shared: n.shared,
                        args,
                        slots,
                    }));
                }
                CompactRecord::Edge(idx) => {
                    records.push(Record::Edge(self.edges[idx as usize].clone()));
                }
                CompactRecord::Bind(idx) => {
                    records.push(Record::Bind(self.binds[idx as usize].clone()));
                }
                CompactRecord::Memset(idx) => {
                    records.push(Record::Memset(self.memsets[idx as usize].clone()));
                }
                CompactRecord::EventWait(idx) => {
                    records.push(Record::EventWait(self.event_waits[idx as usize].clone()));
                }
                CompactRecord::Meta(idx) => {
                    records.push(Record::Meta(self.metas[idx as usize].clone()));
                }
            }
        }
        Graph { records }
    }

    /// Consume this [`CompactGraph`] into a full [`Graph`], moving non-node
    /// payloads without cloning them.
    pub fn into_graph(self) -> Graph {
        let mut edges: Vec<Option<Edge>> = self.edges.into_iter().map(Some).collect();
        let mut binds: Vec<Option<Bind>> = self.binds.into_iter().map(Some).collect();
        let mut memsets: Vec<Option<Memset>> = self.memsets.into_iter().map(Some).collect();
        let mut event_waits: Vec<Option<EventWait>> =
            self.event_waits.into_iter().map(Some).collect();
        let mut metas: Vec<Option<Vec<u8>>> = self.metas.into_iter().map(Some).collect();
        let mut records = Vec::with_capacity(self.records.len());
        for rec in self.records {
            match rec {
                CompactRecord::Node(idx) => {
                    let n = &self.nodes[idx as usize];
                    let a_start = n.arg_start as usize;
                    let a_end = a_start + n.arg_count as usize;
                    let mut args = Vec::with_capacity(n.arg_count as usize);
                    for w in self.arg_offsets[a_start..=a_end].windows(2) {
                        args.push(self.arg_data[w[0] as usize..w[1] as usize].to_vec());
                    }
                    let s_start = n.slot_start as usize;
                    let s_end = s_start + n.slot_count as usize;
                    let mut slots = Vec::with_capacity(n.slot_count as usize);
                    for (k, &slot_idx) in self.slot_indices[s_start..s_end].iter().enumerate() {
                        let lo = self.slot_offsets[s_start + k] as usize;
                        let hi = self.slot_offsets[s_start + k + 1] as usize;
                        slots.push(Slot {
                            index: slot_idx,
                            blob: self.slot_data[lo..hi].to_vec(),
                        });
                    }
                    records.push(Record::Node(Node {
                        catalog: n.catalog,
                        grid: n.grid,
                        block: n.block,
                        shared: n.shared,
                        args,
                        slots,
                    }));
                }
                CompactRecord::Edge(idx) => {
                    records.push(Record::Edge(
                        edges[idx as usize].take().expect("edge index used once"),
                    ));
                }
                CompactRecord::Bind(idx) => {
                    records.push(Record::Bind(
                        binds[idx as usize].take().expect("bind index used once"),
                    ));
                }
                CompactRecord::Memset(idx) => {
                    records.push(Record::Memset(
                        memsets[idx as usize]
                            .take()
                            .expect("memset index used once"),
                    ));
                }
                CompactRecord::EventWait(idx) => {
                    records.push(Record::EventWait(
                        event_waits[idx as usize]
                            .take()
                            .expect("event wait index used once"),
                    ));
                }
                CompactRecord::Meta(idx) => {
                    records.push(Record::Meta(
                        metas[idx as usize].take().expect("meta index used once"),
                    ));
                }
            }
        }
        Graph { records }
    }
}

/// Minimum graph blob size / record count before spawning worker threads in
/// [`Graph::parse`] and [`Graph::encode`]. Below these thresholds the
/// single-threaded path avoids framing-table / thread-spawn overhead.
const PARALLEL_PARSE_MIN_BYTES: usize = 256 << 10;
const PARALLEL_CODEC_MIN_RECORDS: usize = 1024;
const PARALLEL_CODEC_MAX_WORKERS: usize = 16;

#[inline]
fn graph_codec_workers(records: usize) -> usize {
    if records < PARALLEL_CODEC_MIN_RECORDS {
        return 1;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(PARALLEL_CODEC_MAX_WORKERS);
    cpus.min((records / 512).max(1))
}

/// Write-only sink shared by `Vec<u8>` and fixed-size `MaybeUninit<u8>` slices
/// so `Graph::encode` writes straight into its final buffer in parallel with
/// zero intermediate allocations or reallocations.
trait ByteSink {
    fn push_byte(&mut self, b: u8);
    fn extend_bytes(&mut self, src: &[u8]);
}

impl ByteSink for Vec<u8> {
    #[inline(always)]
    fn push_byte(&mut self, b: u8) {
        self.push(b);
    }

    #[inline(always)]
    fn extend_bytes(&mut self, src: &[u8]) {
        self.extend_from_slice(src);
    }
}

struct UninitSliceWriter<'a> {
    buf: &'a mut [std::mem::MaybeUninit<u8>],
    pos: usize,
}

impl ByteSink for UninitSliceWriter<'_> {
    #[inline(always)]
    fn push_byte(&mut self, b: u8) {
        self.buf[self.pos].write(b);
        self.pos += 1;
    }

    #[inline(always)]
    fn extend_bytes(&mut self, src: &[u8]) {
        let end = self.pos + src.len();
        let dst = &mut self.buf[self.pos..end];
        // SAFETY: `MaybeUninit<u8>` has size 1 and alignment 1 (identical to `u8`),
        // `dst` is bounds-checked to `src.len()` bytes via slice indexing, and
        // `src` and `dst` cannot overlap because `dst` is uniquely borrowed.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len());
        }
        self.pos = end;
    }
}

/// Drops any initialized prefix of a `&mut [MaybeUninit<Record>]` chunk on
/// error or unwind so parallel `Graph::parse` never leaks memory when a sibling
/// chunk fails.
struct RecordInitGuard<'a> {
    slice: &'a mut [std::mem::MaybeUninit<Record>],
    init: usize,
}

impl Drop for RecordInitGuard<'_> {
    fn drop(&mut self) {
        for slot in &mut self.slice[..self.init] {
            // SAFETY: `0..self.init` are the exact slots initialized via `write`
            // by the worker that owns this guard.
            unsafe {
                slot.assume_init_drop();
            }
        }
    }
}

fn encode_records_into_uninit(records: &[Record], dst: &mut [std::mem::MaybeUninit<u8>]) -> usize {
    let mut w = UninitSliceWriter { buf: dst, pos: 0 };
    for r in records {
        let body_len = encoded_record_len(r);
        w.extend_bytes(&(body_len as u32).to_le_bytes());
        encode_record_sink(r, &mut w);
    }
    w.pos
}

impl Graph {
    pub fn parse(blob: &[u8]) -> Result<Self> {
        Self::parse_with_workers(blob, PARALLEL_CODEC_MAX_WORKERS)
    }

    /// Parse a graph blob while capping inner worker threads to `max_workers`.
    ///
    /// Batch loaders that already parallelize across graphs pass `1` (or
    /// `cpus / batch_workers`) so workers do not oversubscribe the CPU, while
    /// keeping the exact framing and lowest-record-index error semantics of
    /// [`Self::parse`].
    pub fn parse_with_workers(blob: &[u8], max_workers: usize) -> Result<Self> {
        if blob.len() < PARALLEL_PARSE_MIN_BYTES {
            let mut records = Vec::with_capacity(blob.len() / 256);
            let mut off = 0usize;
            while off + 4 <= blob.len() {
                let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
                if n == 0 || off + 4 + n > blob.len() {
                    return Err(Error::Graph(format!(
                        "bad record length {n} at byte {off} (remaining {})",
                        blob.len() - off
                    )));
                }
                let body = &blob[off + 4..off + 4 + n];
                records.push(parse_record(body)?);
                off += 4 + n;
            }
            if off != blob.len() {
                return Err(Error::Graph(format!(
                    "{} trailing bytes after last record",
                    blob.len() - off
                )));
            }
            return Ok(Graph { records });
        }

        // First validate framing across the whole blob and collect `(start, end)`
        // record spans. Framing errors keep identical byte-offset messages; body
        // decode errors below preserve lowest-record-index precedence.
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(blob.len() / 128);
        let mut off = 0usize;
        while off + 4 <= blob.len() {
            let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
            if n == 0 || off + 4 + n > blob.len() {
                return Err(Error::Graph(format!(
                    "bad record length {n} at byte {off} (remaining {})",
                    blob.len() - off
                )));
            }
            let start = off + 4;
            let end = start + n;
            spans.push((start, end));
            off = end;
        }
        if off != blob.len() {
            return Err(Error::Graph(format!(
                "{} trailing bytes after last record",
                blob.len() - off
            )));
        }

        let workers = graph_codec_workers(spans.len()).min(max_workers.max(1));
        if workers <= 1 {
            let mut records = Vec::with_capacity(spans.len());
            for &(start, end) in &spans {
                records.push(parse_record(&blob[start..end])?);
            }
            return Ok(Graph { records });
        }

        use std::sync::atomic::{AtomicUsize, Ordering};
        let total_recs = spans.len();
        let chunk_len = total_recs.div_ceil(workers);
        let lowest_err = AtomicUsize::new(usize::MAX);
        let mut records: Vec<Record> = Vec::with_capacity(total_recs);
        let mut first_err: Option<Error> = None;
        {
            let mut rest = &mut records.spare_capacity_mut()[..total_recs];
            let mut dst_chunks: Vec<&mut [std::mem::MaybeUninit<Record>]> =
                Vec::with_capacity(workers);
            for span_chunk in spans.chunks(chunk_len) {
                let (head, tail) = rest.split_at_mut(span_chunk.len());
                dst_chunks.push(head);
                rest = tail;
            }
            let results: Vec<(RecordInitGuard<'_>, Result<()>)> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(dst_chunks.len());
                for (chunk_idx, (span_chunk, dst_chunk)) in
                    spans.chunks(chunk_len).zip(dst_chunks).enumerate()
                {
                    let err_ref = &lowest_err;
                    handles.push(scope.spawn(move || {
                        let mut guard = RecordInitGuard {
                            slice: dst_chunk,
                            init: 0,
                        };
                        for &(start, end) in span_chunk {
                            if chunk_idx >= err_ref.load(Ordering::Relaxed) {
                                return (guard, Ok(()));
                            }
                            match parse_record(&blob[start..end]) {
                                Ok(rec) => {
                                    guard.slice[guard.init].write(rec);
                                    guard.init += 1;
                                }
                                Err(e) => {
                                    err_ref.fetch_min(chunk_idx, Ordering::AcqRel);
                                    return (guard, Err(e));
                                }
                            }
                        }
                        (guard, Ok(()))
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("graph parse worker panicked"))
                    .collect()
            });
            for (_, res) in &results {
                if res.is_err() {
                    // Break on the lowest chunk index error; all guards drop on scope exit.
                    break;
                }
            }
            if results.iter().all(|(_, res)| res.is_ok()) {
                let mut initialized = 0usize;
                for (guard, _) in results {
                    initialized += guard.init;
                    std::mem::forget(guard);
                }
                debug_assert_eq!(initialized, total_recs);
                // SAFETY: every chunk succeeded without early abort, so every
                // element in `0..total_recs` was initialized via `write` and
                // its guard was forgotten to transfer ownership to `records`.
                unsafe {
                    records.set_len(total_recs);
                }
            } else {
                for (guard, res) in results {
                    drop(guard);
                    if first_err.is_none() {
                        if let Err(e) = res {
                            first_err = Some(e);
                        }
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(Graph { records })
    }

    /// Stream-validate a graph blob and invoke `visit` with each kernel node's
    /// catalogue index in record order without allocating the `Graph` AST.
    ///
    /// Returns the total record count (`Graph::parse(blob)?.records.len()`)
    /// after validating framing and every record with the same wire and
    /// dimension rules as [`Self::parse`]. Canonical edges and canonical kernel
    /// nodes run completely allocation-free; rare non-canonical or non-node
    /// records delegate to `parse_record`.
    pub fn scan_kernel_catalogs(blob: &[u8], mut visit: impl FnMut(u64)) -> Result<usize> {
        let mut records = 0usize;
        let mut off = 0usize;
        while off + 4 <= blob.len() {
            let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
            if n == 0 || off + 4 + n > blob.len() {
                return Err(Error::Graph(format!(
                    "bad record length {n} at byte {off} (remaining {})",
                    blob.len() - off
                )));
            }
            let end = off + 4 + n;
            let body = &blob[off + 4..end];
            // Fast path 1: canonical Edge `{ 1: from, 2: to, 3: 8-byte tag }`.
            let mut handled = false;
            if body.first() == Some(&0x08) {
                let mut p = 1usize;
                if pb::read_varint(body, &mut p).is_ok() && body.get(p) == Some(&0x10) {
                    p += 1;
                    if pb::read_varint(body, &mut p).is_ok()
                        && body.len() == p + 10
                        && body[p] == 0x1a
                        && body[p + 1] == 0x08
                    {
                        handled = true;
                    }
                }
            }
            // Fast path 2: canonical Node wrapper `{ 1: NodeMsg }` covering all of `body`.
            if !handled && body.first() == Some(&0x0a) {
                let mut p = 1usize;
                if let Ok(node_len) = pb::read_varint(body, &mut p) {
                    if usize::try_from(node_len)
                        .ok()
                        .is_some_and(|len| p + len == body.len())
                    {
                        let catalog = scan_node_catalog(&body[p..])?;
                        visit(catalog);
                        handled = true;
                    }
                }
            }
            if !handled {
                if let Record::Node(node) = parse_record(body)? {
                    visit(node.catalog);
                }
            }
            records += 1;
            off = end;
        }
        if off != blob.len() {
            return Err(Error::Graph(format!(
                "{} trailing bytes after last record",
                blob.len() - off
            )));
        }
        Ok(records)
    }

    pub fn encode(&self) -> Vec<u8> {
        let workers = graph_codec_workers(self.records.len());
        if workers <= 1 {
            let total: usize = self.records.iter().map(|r| 4 + encoded_record_len(r)).sum();
            let mut out = Vec::with_capacity(total);
            let written =
                encode_records_into_uninit(&self.records, &mut out.spare_capacity_mut()[..total]);
            assert_eq!(written, total, "graph encode byte length mismatch");
            // SAFETY: `encode_records_into_uninit` wrote exactly `total` bytes
            // across `0..total` of `out`'s spare capacity.
            unsafe {
                out.set_len(total);
            }
            return out;
        }
        let chunk_len = self.records.len().div_ceil(workers);
        let chunk_sizes: Vec<usize> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for chunk in self.records.chunks(chunk_len) {
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|r| 4 + encoded_record_len(r))
                        .sum::<usize>()
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("graph size worker panicked"))
                .collect()
        });
        let total: usize = chunk_sizes.iter().sum();
        let mut out = Vec::with_capacity(total);
        {
            let mut rest = &mut out.spare_capacity_mut()[..total];
            let mut dst_chunks: Vec<&mut [std::mem::MaybeUninit<u8>]> =
                Vec::with_capacity(chunk_sizes.len());
            for &sz in &chunk_sizes {
                let (head, tail) = rest.split_at_mut(sz);
                dst_chunks.push(head);
                rest = tail;
            }
            let written_total: usize = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(dst_chunks.len());
                for (chunk, dst) in self.records.chunks(chunk_len).zip(dst_chunks) {
                    handles.push(scope.spawn(move || encode_records_into_uninit(chunk, dst)));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("graph encode worker panicked"))
                    .sum()
            });
            assert_eq!(written_total, total, "parallel graph encode byte mismatch");
        }
        // SAFETY: every disjoint chunk slice of `out[..total]` was filled to its
        // exact precomputed length (`written_total == total`).
        unsafe {
            out.set_len(total);
        }
        out
    }

    pub fn nodes(&self) -> impl Iterator<Item = &Node> {
        self.records.iter().filter_map(|r| match r {
            Record::Node(n) => Some(n),
            _ => None,
        })
    }

    pub fn edges(&self) -> impl Iterator<Item = &Edge> {
        self.records.iter().filter_map(|r| match r {
            Record::Edge(e) => Some(e),
            _ => None,
        })
    }

    /// The edges to add beside the signed ones when the `skipped` records are
    /// left out of a build.
    ///
    /// A captured graph orders most kernels through their stream predecessor
    /// alone, so dropping a record together with its edges also frees
    /// everything behind it to start with the launch: such a build answers
    /// "what if the graph were cut here", not "what if this kernel did no
    /// work". Every signed edge from a skipped record to a kept one is
    /// therefore re-rooted at the skipped record's nearest kept ancestors and
    /// keeps its tag. An edge the graph already signs is not repeated. Empty,
    /// without reading the graph, when nothing is skipped.
    pub fn bridges(&self, skipped: &[usize]) -> Vec<Edge> {
        use std::collections::{HashMap, HashSet};
        use std::rc::Rc;
        if skipped.is_empty() {
            return Vec::new();
        }
        enum SkipLookup {
            Dense(Vec<u32>),
            Sparse(HashMap<u64, u32>),
        }
        impl SkipLookup {
            #[inline]
            fn get(&self, id: u64) -> Option<usize> {
                match self {
                    Self::Dense(table) => usize::try_from(id)
                        .ok()
                        .and_then(|idx| table.get(idx).copied())
                        .filter(|&v| v != u32::MAX)
                        .map(|v| v as usize),
                    Self::Sparse(map) => map.get(&id).map(|&v| v as usize),
                }
            }
        }

        let max_skip = skipped.iter().copied().max().unwrap_or(0);
        let mut num_skipped = 0usize;
        let skip_lookup = if max_skip < (1 << 20) {
            let mut table = vec![u32::MAX; max_skip + 1];
            for &record in skipped {
                if table[record] == u32::MAX {
                    table[record] = num_skipped as u32;
                    num_skipped += 1;
                }
            }
            SkipLookup::Dense(table)
        } else {
            let mut map = HashMap::with_capacity(skipped.len());
            for &record in skipped {
                let id = record as u64;
                if let std::collections::hash_map::Entry::Vacant(slot) = map.entry(id) {
                    slot.insert(num_skipped as u32);
                    num_skipped += 1;
                }
            }
            SkipLookup::Sparse(map)
        };

        let mut parents: Vec<Vec<u64>> = vec![Vec::new(); num_skipped];
        let mut leaving: Vec<&Edge> = Vec::new();
        let mut leaving_targets: HashSet<u64> = HashSet::new();
        for edge in self.edges() {
            let from_skip = skip_lookup.get(edge.from);
            let to_skip = skip_lookup.get(edge.to);
            if let Some(to_idx) = to_skip {
                parents[to_idx].push(edge.from);
            } else if from_skip.is_some() {
                leaving.push(edge);
                leaving_targets.insert(edge.to);
            }
        }
        if leaving.is_empty() {
            return Vec::new();
        }

        // Only edges targeting a kept node that receives a leaving edge can
        // collide with a generated bridge `(parent, edge.to)`.
        let mut present: HashSet<(u64, u64)> = HashSet::with_capacity(leaving_targets.len() * 4);
        for edge in self.edges() {
            if leaving_targets.contains(&edge.to) && skip_lookup.get(edge.from).is_none() {
                present.insert((edge.from, edge.to));
            }
        }

        // Iterative memoized post-order traversal over the skipped subgraph.
        // Uses `Rc<[u64]>` so serial chains inside a skipped block share their
        // kept-ancestor set in O(1) without copying. Falls back to per-edge
        // DFS if a malformed graph contains a cycle among skipped nodes.
        let mut state: Vec<u8> = vec![0; num_skipped];
        let mut memo: Vec<Rc<[u64]>> = vec![Rc::from([]); num_skipped];
        let mut stack: Vec<(usize, usize)> = Vec::new();
        let mut scratch: Vec<u64> = Vec::new();
        let mut has_cycle = false;

        'memo: for edge in &leaving {
            let root = skip_lookup
                .get(edge.from)
                .expect("leaving edge starts at a skipped record");
            if state[root] == 2 {
                continue;
            }
            state[root] = 1;
            stack.push((root, 0));
            while let Some((u, pos)) = stack.last_mut() {
                let u_idx = *u;
                if *pos < parents[u_idx].len() {
                    let parent = parents[u_idx][*pos];
                    *pos += 1;
                    if let Some(p_idx) = skip_lookup.get(parent) {
                        if state[p_idx] == 0 {
                            state[p_idx] = 1;
                            stack.push((p_idx, 0));
                        } else if state[p_idx] == 1 {
                            has_cycle = true;
                            break 'memo;
                        }
                    }
                } else {
                    // All skipped parents are computed; build or share `memo[u_idx]`.
                    let mut single_shared: Option<Rc<[u64]>> = None;
                    let mut need_merge = false;
                    for &parent in &parents[u_idx] {
                        if let Some(p_idx) = skip_lookup.get(parent) {
                            let p_anc = &memo[p_idx];
                            if p_anc.is_empty() {
                                continue;
                            }
                            match &single_shared {
                                None => single_shared = Some(Rc::clone(p_anc)),
                                Some(prev)
                                    if Rc::ptr_eq(prev, p_anc)
                                        || prev.as_ref() == p_anc.as_ref() => {}
                                Some(_) => {
                                    need_merge = true;
                                    break;
                                }
                            }
                        } else {
                            need_merge = true;
                            break;
                        }
                    }
                    memo[u_idx] = if !need_merge {
                        single_shared.unwrap_or_else(|| Rc::from([]))
                    } else {
                        scratch.clear();
                        for &parent in &parents[u_idx] {
                            if let Some(p_idx) = skip_lookup.get(parent) {
                                scratch.extend_from_slice(&memo[p_idx]);
                            } else {
                                scratch.push(parent);
                            }
                        }
                        scratch.sort_unstable();
                        scratch.dedup();
                        Rc::from(scratch.as_slice())
                    };
                    state[u_idx] = 2;
                    stack.pop();
                }
            }
        }

        let mut bridges = Vec::new();
        if !has_cycle {
            for edge in leaving {
                let from_idx = skip_lookup
                    .get(edge.from)
                    .expect("leaving edge starts at a skipped record");
                for &parent in memo[from_idx].iter() {
                    if present.insert((parent, edge.to)) {
                        bridges.push(Edge {
                            from: parent,
                            to: edge.to,
                            tag: edge.tag,
                        });
                    }
                }
            }
            return bridges;
        }

        // Cyclic skipped subgraph fallback: exact per-leaving-edge DFS.
        let mut seen: Vec<u32> = vec![0; num_skipped];
        let mut stamp: u32 = 0;
        let mut pending: Vec<usize> = Vec::new();
        for edge in leaving {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen.fill(0);
                stamp = 1;
            }
            let root = skip_lookup
                .get(edge.from)
                .expect("leaving edge starts at a skipped record");
            pending.clear();
            pending.push(root);
            while let Some(record_idx) = pending.pop() {
                if seen[record_idx] == stamp {
                    continue;
                }
                seen[record_idx] = stamp;
                for &parent in &parents[record_idx] {
                    if let Some(p_idx) = skip_lookup.get(parent) {
                        pending.push(p_idx);
                    } else if present.insert((parent, edge.to)) {
                        bridges.push(Edge {
                            from: parent,
                            to: edge.to,
                            tag: edge.tag,
                        });
                    }
                }
            }
        }
        bridges
    }

    /// The 12-byte shadow meta the emitter writes after the node block. The
    /// builder lowers it to the record 0 -> 1 dependency no signed edge carries.
    pub const SHADOW: [u8; 12] = [0x10, 0x01, 0x1a, 0x08, 0, 0, 0, 0, 0, 0, 0, 0];

    /// Every edge a build adds beside the signed ones: [`Self::bridges`].
    pub fn ordering(&self, skipped: &[usize]) -> Result<Vec<Edge>> {
        Ok(self.bridges(skipped))
    }

    pub fn binds(&self) -> impl Iterator<Item = &Bind> {
        self.records.iter().filter_map(|r| match r {
            Record::Bind(b) => Some(b),
            _ => None,
        })
    }

    pub fn meta(&self) -> impl Iterator<Item = &[u8]> {
        self.records.iter().filter_map(|r| match r {
            Record::Meta(m) => Some(m.as_slice()),
            _ => None,
        })
    }

    pub fn event_waits(&self) -> impl Iterator<Item = &EventWait> {
        self.records.iter().filter_map(|r| match r {
            Record::EventWait(w) => Some(w),
            _ => None,
        })
    }

    pub fn counts(&self) -> (usize, usize, usize, usize) {
        let (mut n, mut e, mut b, mut m) = (0usize, 0usize, 0usize, 0usize);
        for r in &self.records {
            match r {
                Record::Node(_) => n += 1,
                Record::Edge(_) => e += 1,
                Record::Bind(_) => b += 1,
                // Event waits count as meta: the signed census the manifest records
                // calls them meta.
                Record::Memset(_) | Record::EventWait(_) | Record::Meta(_) => m += 1,
            }
        }
        (n, e, b, m)
    }
}

fn parse_dims(bytes: &[u8]) -> Result<[u64; 3]> {
    let mut d = [0u64; 3];
    let mut i = 0usize;
    let mut k = 0;
    while i < bytes.len() && k < 3 {
        d[k] = pb::read_varint(bytes, &mut i)?;
        k += 1;
    }
    if i != bytes.len() {
        return Err(Error::Graph(
            "trailing bytes after three launch dimensions".into(),
        ));
    }
    Ok(d)
}

fn parse_record(body: &[u8]) -> Result<Record> {
    // Fast path 1: canonical Edge `{ 1: from, 2: to, 3: 8-byte tag }`.
    if body.first() == Some(&0x08) {
        let mut p = 1usize;
        if let Ok(from) = pb::read_varint(body, &mut p) {
            if body.get(p) == Some(&0x10) {
                p += 1;
                if let Ok(to) = pb::read_varint(body, &mut p) {
                    if body.len() == p + 10 && body[p] == 0x1a && body[p + 1] == 0x08 {
                        let tag: [u8; 8] = body[p + 2..p + 10].try_into().unwrap();
                        return Ok(Record::Edge(Edge { from, to, tag }));
                    }
                }
            }
        }
    }
    // Fast path 2: canonical Node wrapper `{ 1: NodeMsg }` covering all of `body`.
    if body.first() == Some(&0x0a) {
        let mut p = 1usize;
        if let Ok(n) = pb::read_varint(body, &mut p) {
            if usize::try_from(n)
                .ok()
                .is_some_and(|len| p + len == body.len())
            {
                return parse_node(&body[p..]);
            }
        }
    }
    let mut mask: u8 = 0;
    let mut has_other = false;
    let mut first: Option<pb::Field<'_>> = None;
    let mut f1: Option<pb::Field<'_>> = None;
    let mut f2: Option<pb::Field<'_>> = None;
    let mut f3: Option<pb::Field<'_>> = None;
    for field in pb::iter_fields(body) {
        let field = field?;
        if first.is_none() {
            first = Some(field);
        }
        match field.num {
            1 => {
                mask |= 1 << 1;
                if f1.is_none() {
                    f1 = Some(field);
                }
            }
            2 => {
                mask |= 1 << 2;
                if f2.is_none() {
                    f2 = Some(field);
                }
            }
            3 => {
                mask |= 1 << 3;
                if f3.is_none() {
                    f3 = Some(field);
                }
            }
            5 => mask |= 1 << 5,
            6 => mask |= 1 << 6,
            _ => has_other = true,
        }
    }
    if has_other {
        return Ok(Record::Meta(body.to_vec()));
    }
    match mask {
        // node wrapper: only field 1, first occurrence is a message
        0b0000_0010 if first.is_some_and(|f| f.wire == 2) => {
            parse_node(first.unwrap().as_bytes().unwrap())
        }
        // binding: only field 3, first occurrence is a message
        0b0000_1000 if first.is_some_and(|f| f.wire == 2) => {
            parse_bind(first.unwrap().as_bytes().unwrap())
        }
        // memset: only field 2, the official `Memset` message:
        // destination=1, pitch=2, value=3, element_size=4, width=5, height=6.
        0b0000_0100 if first.is_some_and(|f| f.wire == 2) => {
            parse_memset(first.unwrap().as_bytes().unwrap(), body)
        }
        // edge: exact field set {1, 2, 3}
        0b0000_1110 => {
            let tag = f3.and_then(|f| f.as_bytes()).unwrap_or(&[]);
            let mut t = [0u8; 8];
            let copy = tag.len().min(8);
            t[..copy].copy_from_slice(&tag[..copy]);
            Ok(Record::Edge(Edge {
                from: f1.and_then(|f| f.as_u64()).unwrap_or(0),
                to: f2.and_then(|f| f.as_u64()).unwrap_or(0),
                tag: t,
            }))
        }
        // event wait: only field 5 (the Node oneof's `event_wait`, which is what
        // the signed graphs carry) or field 6 (the CUDA node kind the capture
        // path switches on), a message {1: event name}
        0b0010_0000 | 0b0100_0000 if first.is_some_and(|f| f.wire == 2) => {
            let field = first.unwrap().as_bytes().unwrap();
            match event_wait_name(field) {
                Some(event) => Ok(Record::EventWait(EventWait {
                    event,
                    raw: body.to_vec(),
                })),
                // Unrecognised payload: stay lossless rather than invent a name.
                None => Ok(Record::Meta(body.to_vec())),
            }
        }
        _ => Ok(Record::Meta(body.to_vec())),
    }
}

fn parse_endpoint(buf: &[u8]) -> Result<(String, u64)> {
    let mut name: Option<pb::Field<'_>> = None;
    let mut offset: Option<pb::Field<'_>> = None;
    for field in pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if name.is_none() => name = Some(field),
            2 if offset.is_none() => offset = Some(field),
            _ => {}
        }
    }
    let name = name
        .and_then(|f| f.as_bytes())
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();
    let offset = offset.and_then(|f| f.as_u64()).unwrap_or(0);
    Ok((name, offset))
}

fn parse_bind(buf: &[u8]) -> Result<Record> {
    let mut f1: Option<pb::Field<'_>> = None;
    let mut f2: Option<pb::Field<'_>> = None;
    let mut f3: Option<pb::Field<'_>> = None;
    for field in pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if f1.is_none() => f1 = Some(field),
            2 if f2.is_none() => f2 = Some(field),
            3 if f3.is_none() => f3 = Some(field),
            _ => {}
        }
    }
    let (src, src_offset) = parse_endpoint(f1.and_then(|f| f.as_bytes()).unwrap_or(&[]))?;
    let (dst, dst_offset) = parse_endpoint(f2.and_then(|f| f.as_bytes()).unwrap_or(&[]))?;
    let size = f3.and_then(|f| f.as_u64()).unwrap_or(0);
    Ok(Record::Bind(Bind {
        src,
        src_offset,
        dst,
        dst_offset,
        size,
    }))
}

fn parse_memset(buf: &[u8], raw_body: &[u8]) -> Result<Record> {
    let mut f1: Option<pb::Field<'_>> = None;
    let mut f2: Option<pb::Field<'_>> = None;
    let mut f3: Option<pb::Field<'_>> = None;
    let mut f4: Option<pb::Field<'_>> = None;
    let mut f5: Option<pb::Field<'_>> = None;
    let mut f6: Option<pb::Field<'_>> = None;
    for field in pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if f1.is_none() => f1 = Some(field),
            2 if f2.is_none() => f2 = Some(field),
            3 if f3.is_none() => f3 = Some(field),
            4 if f4.is_none() => f4 = Some(field),
            5 if f5.is_none() => f5 = Some(field),
            6 if f6.is_none() => f6 = Some(field),
            _ => {}
        }
    }
    let (dst, dst_offset) = parse_endpoint(f1.and_then(|f| f.as_bytes()).unwrap_or(&[]))?;
    let memset = Memset {
        dst,
        dst_offset,
        pitch: f2.and_then(|f| f.as_u64()).unwrap_or(0),
        // `uint32` fields: a varint wider than 32 bits is not a value
        // the official decoder can hold either.
        value: u32::try_from(f3.and_then(|f| f.as_u64()).unwrap_or(0))
            .map_err(|_| Error::Graph("memset value exceeds uint32".into()))?,
        element_size: u32::try_from(f4.and_then(|f| f.as_u64()).unwrap_or(0))
            .map_err(|_| Error::Graph("memset element size exceeds uint32".into()))?,
        width: f5.and_then(|f| f.as_u64()).unwrap_or(0),
        height: f6.and_then(|f| f.as_u64()).unwrap_or(0),
        raw: raw_body.to_vec(),
    };
    // The official package validator refuses these dimensions
    // (`helios/src/runtime_package/format.rs:581-603`); a record that
    // reaches a launch with a zero element size cannot be issued.
    if !matches!(memset.element_size, 1 | 2 | 4)
        || memset
            .width
            .checked_mul(u64::from(memset.element_size))
            .is_none_or(|n| n == 0)
        || memset.height == 0
        || (memset.height > 1 && memset.pitch < memset.width * u64::from(memset.element_size))
    {
        return Err(Error::Graph(
            "invalid memset dimensions (element_size must be 1, 2 or 4; \
             width*element_size and height must be non-zero; pitch must \
             cover one row when height > 1)"
                .into(),
        ));
    }
    Ok(Record::Memset(memset))
}

/// The event name in an event-wait record's field: `{1: name}`, or a bare
/// string for records whose field holds the name directly.
fn event_wait_name(field: &[u8]) -> Option<String> {
    if let Ok(Some(name)) = Msg::new(field).string(1) {
        if !name.is_empty() {
            return Some(name);
        }
    }
    let bare = !field.is_empty() && field.iter().all(|b| (0x20..0x7f).contains(b));
    if bare {
        return String::from_utf8(field.to_vec()).ok();
    }
    None
}

#[inline]
fn parse_node_arg(buf: &[u8]) -> Result<Vec<u8>> {
    // Fast path for the common `{ 1: <bytes> }` argument wrapper whose length
    // is a single-byte varint covering the entire submessage.
    if buf.len() >= 2 && buf[0] == 0x0a {
        let b1 = buf[1];
        if b1 < 0x80 && 2 + usize::from(b1) == buf.len() {
            return Ok(buf[2..].to_vec());
        }
    }
    let mut f1: Option<Val<'_>> = None;
    for field in pb::iter_fields(buf) {
        let field = field?;
        if f1.is_none() && field.num == 1 {
            f1 = Some(field.value);
        }
    }
    Ok(match f1 {
        Some(Val::Bytes(b)) => b.to_vec(),
        Some(Val::Varint(v)) => v.to_le_bytes().to_vec(),
        _ => Vec::new(),
    })
}

fn parse_node_slot(buf: &[u8]) -> Result<Slot> {
    let mut f1: Option<pb::Field<'_>> = None;
    let mut f2: Option<pb::Field<'_>> = None;
    for field in pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if f1.is_none() => f1 = Some(field),
            2 if f2.is_none() => f2 = Some(field),
            _ => {}
        }
    }
    let blob = f2
        .and_then(|f| f.as_bytes())
        .and_then(|b| Msg::new(b).bytes(1).ok().flatten())
        .unwrap_or(&[])
        .to_vec();
    Ok(Slot {
        index: f1.and_then(|f| f.as_u64()).unwrap_or(0),
        blob,
    })
}

fn parse_node(buf: &[u8]) -> Result<Record> {
    let mut f1: Option<pb::Field<'_>> = None;
    let mut f2: Option<pb::Field<'_>> = None;
    let mut f3: Option<pb::Field<'_>> = None;
    let mut f4: Option<pb::Field<'_>> = None;
    let mut args = Vec::new();
    let mut slots = Vec::new();
    for field in pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if f1.is_none() => f1 = Some(field),
            2 if f2.is_none() => f2 = Some(field),
            3 if f3.is_none() => f3 = Some(field),
            4 if f4.is_none() => f4 = Some(field),
            5 => {
                if let Val::Bytes(b) = field.value {
                    if args.is_empty() {
                        args.reserve(8);
                    }
                    args.push(parse_node_arg(b)?);
                }
            }
            6 => {
                if let Val::Bytes(b) = field.value {
                    slots.push(parse_node_slot(b)?);
                }
            }
            _ => {}
        }
    }
    let grid = parse_dims(f2.and_then(|f| f.as_bytes()).unwrap_or(&[]))?;
    let block = parse_dims(f3.and_then(|f| f.as_bytes()).unwrap_or(&[]))?;
    Ok(Record::Node(Node {
        catalog: f1.and_then(|f| f.as_u64()).unwrap_or(0),
        grid,
        block,
        shared: f4.and_then(|f| f.as_u64()).unwrap_or(0),
        args,
        slots,
    }))
}

#[inline]
fn compact_u32_idx(len: usize, what: &str) -> Result<u32> {
    u32::try_from(len).map_err(|_| Error::Graph(format!("compact graph {what} exceeds u32::MAX")))
}

#[inline]
fn parse_node_arg_compact_into<V: CompactGraphVisitor>(
    buf: &[u8],
    out: &mut CompactGraph,
    node_index: usize,
    arg_index: usize,
    visitor: &mut V,
) -> Result<()> {
    // Fast path for the common `{ 1: <bytes> }` argument wrapper whose length
    // is a single-byte varint covering the entire submessage.
    if buf.len() >= 2 && buf[0] == 0x0a {
        let b1 = buf[1];
        if b1 < 0x80 && 2 + usize::from(b1) == buf.len() {
            let payload = &buf[2..];
            if payload.len() == 8 {
                let word = u64::from_le_bytes(payload.try_into().unwrap());
                visitor.on_node_arg_u64(node_index, arg_index, word);
            }
            out.arg_data.extend_from_slice(payload);
            out.arg_offsets
                .push(compact_u32_idx(out.arg_data.len(), "arg_data")?);
            return Ok(());
        }
    }
    let mut f1: Option<Val<'_>> = None;
    for field in pb::iter_fields(buf) {
        let field = field?;
        if f1.is_none() && field.num == 1 {
            f1 = Some(field.value);
        }
    }
    match f1 {
        Some(Val::Bytes(b)) => {
            if b.len() == 8 {
                let word = u64::from_le_bytes(b.try_into().unwrap());
                visitor.on_node_arg_u64(node_index, arg_index, word);
            }
            out.arg_data.extend_from_slice(b);
        }
        Some(Val::Varint(v)) => {
            visitor.on_node_arg_u64(node_index, arg_index, v);
            out.arg_data.extend_from_slice(&v.to_le_bytes());
        }
        _ => {}
    }
    out.arg_offsets
        .push(compact_u32_idx(out.arg_data.len(), "arg_data")?);
    Ok(())
}

fn parse_node_slot_compact_into(buf: &[u8], out: &mut CompactGraph) -> Result<()> {
    let mut f1: Option<pb::Field<'_>> = None;
    let mut f2: Option<pb::Field<'_>> = None;
    for field in pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if f1.is_none() => f1 = Some(field),
            2 if f2.is_none() => f2 = Some(field),
            _ => {}
        }
    }
    let blob: &[u8] = f2
        .and_then(|f| f.as_bytes())
        .and_then(|b| Msg::new(b).bytes(1).ok().flatten())
        .unwrap_or(&[]);
    out.slot_indices
        .push(f1.and_then(|f| f.as_u64()).unwrap_or(0));
    out.slot_data.extend_from_slice(blob);
    out.slot_offsets
        .push(compact_u32_idx(out.slot_data.len(), "slot_data")?);
    Ok(())
}

fn parse_node_compact_into<V: CompactGraphVisitor>(
    buf: &[u8],
    out: &mut CompactGraph,
    visitor: &mut V,
) -> Result<()> {
    let node_index = out.nodes.len();
    let node_idx = compact_u32_idx(node_index, "nodes")?;
    let arg_start = compact_u32_idx(out.arg_offsets.len() - 1, "args")?;
    let slot_start = compact_u32_idx(out.slot_indices.len(), "slots")?;
    let mut f1: Option<pb::Field<'_>> = None;
    let mut f2: Option<pb::Field<'_>> = None;
    let mut f3: Option<pb::Field<'_>> = None;
    let mut f4: Option<pb::Field<'_>> = None;
    let mut arg_count = 0u32;
    let mut slot_count = 0u32;
    for field in pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if f1.is_none() => f1 = Some(field),
            2 if f2.is_none() => f2 = Some(field),
            3 if f3.is_none() => f3 = Some(field),
            4 if f4.is_none() => f4 = Some(field),
            5 => {
                if let Val::Bytes(b) = field.value {
                    parse_node_arg_compact_into(b, out, node_index, arg_count as usize, visitor)?;
                    arg_count = arg_count
                        .checked_add(1)
                        .ok_or_else(|| Error::Graph("node arg_count exceeds u32::MAX".into()))?;
                }
            }
            6 => {
                if let Val::Bytes(b) = field.value {
                    parse_node_slot_compact_into(b, out)?;
                    slot_count = slot_count
                        .checked_add(1)
                        .ok_or_else(|| Error::Graph("node slot_count exceeds u32::MAX".into()))?;
                }
            }
            _ => {}
        }
    }
    let grid = parse_dims(f2.and_then(|f| f.as_bytes()).unwrap_or(&[]))?;
    let block = parse_dims(f3.and_then(|f| f.as_bytes()).unwrap_or(&[]))?;
    let catalog = f1.and_then(|f| f.as_u64()).unwrap_or(0);
    let shared = f4.and_then(|f| f.as_u64()).unwrap_or(0);
    visitor.on_node(node_index, catalog);
    out.nodes.push(CompactNode {
        catalog,
        grid,
        block,
        shared,
        arg_start,
        arg_count,
        slot_start,
        slot_count,
    });
    out.records.push(CompactRecord::Node(node_idx));
    Ok(())
}

fn parse_record_compact_into<V: CompactGraphVisitor>(
    body: &[u8],
    out: &mut CompactGraph,
    visitor: &mut V,
) -> Result<()> {
    // Fast path 1: canonical Edge `{ 1: from, 2: to, 3: 8-byte tag }`.
    if body.first() == Some(&0x08) {
        let mut p = 1usize;
        if let Ok(from) = pb::read_varint(body, &mut p) {
            if body.get(p) == Some(&0x10) {
                p += 1;
                if let Ok(to) = pb::read_varint(body, &mut p) {
                    if body.len() == p + 10 && body[p] == 0x1a && body[p + 1] == 0x08 {
                        let tag: [u8; 8] = body[p + 2..p + 10].try_into().unwrap();
                        let idx = compact_u32_idx(out.edges.len(), "edges")?;
                        out.edges.push(Edge { from, to, tag });
                        out.records.push(CompactRecord::Edge(idx));
                        return Ok(());
                    }
                }
            }
        }
    }
    // Fast path 2: canonical Node wrapper `{ 1: NodeMsg }` covering all of `body`.
    if body.first() == Some(&0x0a) {
        let mut p = 1usize;
        if let Ok(n) = pb::read_varint(body, &mut p) {
            if usize::try_from(n)
                .ok()
                .is_some_and(|len| p + len == body.len())
            {
                return parse_node_compact_into(&body[p..], out, visitor);
            }
        }
    }

    let mut mask: u8 = 0;
    let mut has_other = false;
    let mut first: Option<pb::Field<'_>> = None;
    let mut f1: Option<pb::Field<'_>> = None;
    let mut f2: Option<pb::Field<'_>> = None;
    let mut f3: Option<pb::Field<'_>> = None;
    for field in pb::iter_fields(body) {
        let field = field?;
        if first.is_none() {
            first = Some(field);
        }
        match field.num {
            1 => {
                mask |= 1 << 1;
                if f1.is_none() {
                    f1 = Some(field);
                }
            }
            2 => {
                mask |= 1 << 2;
                if f2.is_none() {
                    f2 = Some(field);
                }
            }
            3 => {
                mask |= 1 << 3;
                if f3.is_none() {
                    f3 = Some(field);
                }
            }
            5 => mask |= 1 << 5,
            6 => mask |= 1 << 6,
            _ => has_other = true,
        }
    }
    let record_index = out.records.len();
    if has_other {
        let idx = compact_u32_idx(out.metas.len(), "metas")?;
        out.metas.push(body.to_vec());
        out.live_metas += 1;
        out.records.push(CompactRecord::Meta(idx));
        return Ok(());
    }
    match mask {
        0b0000_0010 if first.is_some_and(|f| f.wire == 2) => {
            parse_node_compact_into(first.unwrap().as_bytes().unwrap(), out, visitor)
        }
        0b0000_1000 if first.is_some_and(|f| f.wire == 2) => {
            let Record::Bind(bind) = parse_bind(first.unwrap().as_bytes().unwrap())? else {
                unreachable!("parse_bind returns Record::Bind");
            };
            visitor.on_bind(record_index, &bind);
            let idx = compact_u32_idx(out.binds.len(), "binds")?;
            out.binds.push(bind);
            out.records.push(CompactRecord::Bind(idx));
            Ok(())
        }
        0b0000_0100 if first.is_some_and(|f| f.wire == 2) => {
            let Record::Memset(memset) = parse_memset(first.unwrap().as_bytes().unwrap(), body)?
            else {
                unreachable!("parse_memset returns Record::Memset");
            };
            visitor.on_memset(record_index, &memset);
            let idx = compact_u32_idx(out.memsets.len(), "memsets")?;
            out.memsets.push(memset);
            out.records.push(CompactRecord::Memset(idx));
            Ok(())
        }
        0b0000_1110 => {
            let tag = f3.and_then(|f| f.as_bytes()).unwrap_or(&[]);
            let mut t = [0u8; 8];
            let copy = tag.len().min(8);
            t[..copy].copy_from_slice(&tag[..copy]);
            let idx = compact_u32_idx(out.edges.len(), "edges")?;
            out.edges.push(Edge {
                from: f1.and_then(|f| f.as_u64()).unwrap_or(0),
                to: f2.and_then(|f| f.as_u64()).unwrap_or(0),
                tag: t,
            });
            out.records.push(CompactRecord::Edge(idx));
            Ok(())
        }
        0b0010_0000 | 0b0100_0000 if first.is_some_and(|f| f.wire == 2) => {
            let field = first.unwrap().as_bytes().unwrap();
            match event_wait_name(field) {
                Some(event) => {
                    let idx = compact_u32_idx(out.event_waits.len(), "event_waits")?;
                    out.event_waits.push(EventWait {
                        event,
                        raw: body.to_vec(),
                    });
                    out.records.push(CompactRecord::EventWait(idx));
                }
                None => {
                    let idx = compact_u32_idx(out.metas.len(), "metas")?;
                    out.metas.push(body.to_vec());
                    out.live_metas += 1;
                    out.records.push(CompactRecord::Meta(idx));
                }
            }
            Ok(())
        }
        _ => {
            let idx = compact_u32_idx(out.metas.len(), "metas")?;
            out.metas.push(body.to_vec());
            out.live_metas += 1;
            out.records.push(CompactRecord::Meta(idx));
            Ok(())
        }
    }
}

/// Allocation-free equivalent of [`parse_node`] that validates every field and
/// dimension identically and returns `node.catalog`.
fn scan_node_catalog(buf: &[u8]) -> Result<u64> {
    let mut seen_f1 = false;
    let mut catalog = 0u64;
    let mut seen_f2 = false;
    let mut grid: &[u8] = &[];
    let mut seen_f3 = false;
    let mut block: &[u8] = &[];
    for field in pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if !seen_f1 => {
                seen_f1 = true;
                catalog = field.as_u64().unwrap_or(0);
            }
            2 if !seen_f2 => {
                seen_f2 = true;
                if let Some(b) = field.as_bytes() {
                    grid = b;
                }
            }
            3 if !seen_f3 => {
                seen_f3 = true;
                if let Some(b) = field.as_bytes() {
                    block = b;
                }
            }
            5 => {
                if let Val::Bytes(b) = field.value {
                    // Match `parse_node_arg`'s fast path without allocating.
                    if b.len() >= 2 && b[0] == 0x0a {
                        let b1 = b[1];
                        if b1 < 0x80 && 2 + usize::from(b1) == b.len() {
                            continue;
                        }
                    }
                    for af in pb::iter_fields(b) {
                        let _ = af?;
                    }
                }
            }
            6 => {
                if let Val::Bytes(b) = field.value {
                    // Match `parse_node_slot`'s field walk without allocating.
                    for sf in pb::iter_fields(b) {
                        let _ = sf?;
                    }
                }
            }
            _ => {}
        }
    }
    if !grid.is_empty() {
        let _ = parse_dims(grid)?;
    }
    if !block.is_empty() {
        let _ = parse_dims(block)?;
    }
    Ok(catalog)
}

#[inline]
fn varint_len(v: u64) -> usize {
    if v < (1 << 7) {
        1
    } else if v < (1 << 14) {
        2
    } else if v < (1 << 21) {
        3
    } else if v < (1 << 28) {
        4
    } else {
        (64 - v.leading_zeros() as usize).div_ceil(7)
    }
}

#[inline]
fn dims_encoded_len(d: [u64; 3]) -> usize {
    varint_len(d[0]) + varint_len(d[1]) + varint_len(d[2])
}

#[inline(always)]
fn put_varint_sink<S: ByteSink>(out: &mut S, mut v: u64) {
    if v < 0x80 {
        out.push_byte(v as u8);
    } else if v < (1 << 14) {
        out.extend_bytes(&[((v & 0x7f) as u8) | 0x80, (v >> 7) as u8]);
    } else {
        let mut tmp = [0u8; 10];
        let mut n = 0usize;
        while v >= 0x80 {
            tmp[n] = ((v as u8) & 0x7f) | 0x80;
            v >>= 7;
            n += 1;
        }
        tmp[n] = v as u8;
        out.extend_bytes(&tmp[..=n]);
    }
}

#[cfg(test)]
#[inline(always)]
fn put_varint_fast(out: &mut Vec<u8>, v: u64) {
    put_varint_sink(out, v);
}

#[inline(always)]
fn put_bytes_sink<S: ByteSink>(out: &mut S, tag_byte: u8, b: &[u8]) {
    out.push_byte(tag_byte);
    put_varint_sink(out, b.len() as u64);
    out.extend_bytes(b);
}

#[inline]
fn put_dims_sink<S: ByteSink>(out: &mut S, tag_byte: u8, d: [u64; 3]) {
    let body_len = dims_encoded_len(d);
    out.push_byte(tag_byte);
    put_varint_sink(out, body_len as u64);
    put_varint_sink(out, d[0]);
    put_varint_sink(out, d[1]);
    put_varint_sink(out, d[2]);
}

#[inline]
fn node_inner_len(n: &Node) -> usize {
    let mut len = 0usize;
    if n.catalog != 0 {
        len += 1 + varint_len(n.catalog);
    }
    let g_len = dims_encoded_len(n.grid);
    len += 1 + varint_len(g_len as u64) + g_len;
    let b_len = dims_encoded_len(n.block);
    len += 1 + varint_len(b_len as u64) + b_len;
    if n.shared != 0 {
        len += 1 + varint_len(n.shared);
    }
    for a in &n.args {
        let arg_inner = 1 + varint_len(a.len() as u64) + a.len();
        len += 1 + varint_len(arg_inner as u64) + arg_inner;
    }
    for s in &n.slots {
        let blob_inner = 1 + varint_len(s.blob.len() as u64) + s.blob.len();
        let slot_inner = 1 + varint_len(s.index) + 1 + varint_len(blob_inner as u64) + blob_inner;
        len += 1 + varint_len(slot_inner as u64) + slot_inner;
    }
    len
}

#[inline]
fn bind_lengths(b: &Bind) -> (usize, usize, usize) {
    let mut src_len = 1 + varint_len(b.src.len() as u64) + b.src.len();
    if b.src_offset != 0 {
        src_len += 1 + varint_len(b.src_offset);
    }
    let mut dst_len = 1 + varint_len(b.dst.len() as u64) + b.dst.len();
    if b.dst_offset != 0 {
        dst_len += 1 + varint_len(b.dst_offset);
    }
    let mut sub_len =
        1 + varint_len(src_len as u64) + src_len + 1 + varint_len(dst_len as u64) + dst_len;
    if b.size != 0 {
        sub_len += 1 + varint_len(b.size);
    }
    (src_len, dst_len, sub_len)
}

pub fn encoded_record_len(r: &Record) -> usize {
    match r {
        Record::Node(n) => {
            let inner = node_inner_len(n);
            1 + varint_len(inner as u64) + inner
        }
        Record::Edge(e) => 1 + varint_len(e.from) + 1 + varint_len(e.to) + 2 + e.tag.len(),
        Record::Bind(b) => {
            let (_, _, sub_len) = bind_lengths(b);
            1 + varint_len(sub_len as u64) + sub_len
        }
        Record::Memset(m) => m.raw.len(),
        Record::EventWait(w) => w.raw.len(),
        Record::Meta(raw) => raw.len(),
    }
}

fn encode_record_sink<S: ByteSink>(r: &Record, out: &mut S) {
    match r {
        Record::Node(n) => {
            let inner_len = node_inner_len(n);
            out.push_byte(0x0a);
            put_varint_sink(out, inner_len as u64);
            if n.catalog != 0 {
                out.push_byte(0x08);
                put_varint_sink(out, n.catalog);
            }
            put_dims_sink(out, 0x12, n.grid);
            put_dims_sink(out, 0x1a, n.block);
            if n.shared != 0 {
                out.push_byte(0x20);
                put_varint_sink(out, n.shared);
            }
            for a in &n.args {
                let arg_inner = 1 + varint_len(a.len() as u64) + a.len();
                out.push_byte(0x2a);
                put_varint_sink(out, arg_inner as u64);
                put_bytes_sink(out, 0x0a, a);
            }
            for s in &n.slots {
                let blob_inner = 1 + varint_len(s.blob.len() as u64) + s.blob.len();
                let slot_inner =
                    1 + varint_len(s.index) + 1 + varint_len(blob_inner as u64) + blob_inner;
                out.push_byte(0x32);
                put_varint_sink(out, slot_inner as u64);
                out.push_byte(0x08);
                put_varint_sink(out, s.index);
                out.push_byte(0x12);
                put_varint_sink(out, blob_inner as u64);
                put_bytes_sink(out, 0x0a, &s.blob);
            }
        }
        Record::Edge(e) => {
            out.push_byte(0x08);
            put_varint_sink(out, e.from);
            out.push_byte(0x10);
            put_varint_sink(out, e.to);
            put_bytes_sink(out, 0x1a, &e.tag);
        }
        Record::Bind(b) => {
            let (src_len, dst_len, sub_len) = bind_lengths(b);
            out.push_byte(0x1a);
            put_varint_sink(out, sub_len as u64);
            out.push_byte(0x0a);
            put_varint_sink(out, src_len as u64);
            put_bytes_sink(out, 0x0a, b.src.as_bytes());
            if b.src_offset != 0 {
                out.push_byte(0x10);
                put_varint_sink(out, b.src_offset);
            }
            out.push_byte(0x12);
            put_varint_sink(out, dst_len as u64);
            put_bytes_sink(out, 0x0a, b.dst.as_bytes());
            if b.dst_offset != 0 {
                out.push_byte(0x10);
                put_varint_sink(out, b.dst_offset);
            }
            if b.size != 0 {
                out.push_byte(0x18);
                put_varint_sink(out, b.size);
            }
        }
        Record::Memset(m) => out.extend_bytes(&m.raw),
        Record::EventWait(w) => out.extend_bytes(&w.raw),
        Record::Meta(raw) => out.extend_bytes(raw),
    }
}

pub fn encode_record_into(r: &Record, out: &mut Vec<u8>) {
    encode_record_sink(r, out);
}

pub fn encode_record(r: &Record) -> Vec<u8> {
    let mut out = Vec::with_capacity(encoded_record_len(r));
    encode_record_into(r, &mut out);
    out
}

impl Memset {
    /// Bytes the node writes: `(height - 1) * pitch + width * element_size`,
    /// the extent the official validator bounds
    /// (`helios/src/runtime_package/format.rs:581-603`). Zero means the
    /// dimensions cannot describe a write.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        if !matches!(self.element_size, 1 | 2 | 4) || self.height == 0 {
            return 0;
        }
        let Some(row) = self.width.checked_mul(u64::from(self.element_size)) else {
            return 0;
        };
        if row == 0 || (self.height > 1 && self.pitch < row) {
            return 0;
        }
        (self.height - 1)
            .checked_mul(self.pitch)
            .and_then(|head| head.checked_add(row))
            .unwrap_or(0)
    }
}

impl Node {
    /// Decode argument `i` as a little-endian u64 (returns `None` for descriptor
    /// blobs, i.e. any width other than 8).
    pub fn arg_u64(&self, i: usize) -> Option<u64> {
        let a = self.args.get(i)?;
        if a.len() == 8 {
            Some(u64::from_le_bytes(a.as_slice().try_into().unwrap()))
        } else {
            None
        }
    }

    /// Every argument that is exactly 8 bytes, as (index, value).
    pub fn u64_args(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.args.iter().enumerate().filter_map(|(i, a)| {
            if a.len() == 8 {
                Some((i, u64::from_le_bytes(a.as_slice().try_into().unwrap())))
            } else {
                None
            }
        })
    }

    pub fn threads(&self) -> u64 {
        self.block.iter().product()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The MTP graphs reset their cross-block counters with memset nodes, which
    /// are *not* kernel nodes, binds or edges: a record whose only top-level
    /// field is f2 is a memset. Dropping them into `Meta` (and so emitting an
    /// empty graph node) is what made the replay accumulate the counter and lose
    /// every publish after the first.
    #[test]
    fn memset_record_is_decoded_and_re_encoded() {
        // Real bytes from prefill128 record 2146:
        //   f2 { f1 { "device-540", 1914368 } f4=1 f5=4 f6=1 }
        let body: Vec<u8> = vec![
            0x12, 0x18, 0x0a, 0x10, 0x0a, 0x0a, b'd', b'e', b'v', b'i', b'c', b'e', b'-', b'5',
            b'4', b'0', 0x10, 0x80, 0xec, 0x74, 0x20, 0x01, 0x28, 0x04, 0x30, 0x01,
        ];
        let mut blob = (body.len() as u32).to_le_bytes().to_vec();
        blob.extend_from_slice(&body);
        let g = Graph::parse(&blob).expect("parse");
        assert_eq!(g.records.len(), 1);
        match &g.records[0] {
            Record::Memset(m) => {
                // The official schema numbers the fields
                // destination=1, pitch=2, value=3, element_size=4, width=5,
                // height=6. This record carries only f4=1, f5=4, f6=1, so it
                // fills four 1-byte elements with the value 0. Ember used to
                // read those as value=1, element_size=4, count=1 and write a
                // one-word 1 instead: the reset wrote the wrong value.
                assert_eq!(m.dst, "device-540");
                assert_eq!(m.dst_offset, 1_914_368); // 0x1d3600, the counter
                assert_eq!(m.value, 0);
                assert_eq!(m.pitch, 0);
                assert_eq!(m.element_size, 1);
                assert_eq!(m.width, 4);
                assert_eq!(m.height, 1);
                assert_eq!(m.bytes(), 4);
            }
            other => panic!("expected a memset record, got {other:?}"),
        }
        // Re-encoding must be byte-exact: the package is signed over these bytes.
        assert_eq!(g.encode(), blob);
    }

    fn record(body: &[u8]) -> Vec<u8> {
        let mut blob = (body.len() as u32).to_le_bytes().to_vec();
        blob.extend_from_slice(body);
        blob
    }

    #[test]
    fn launch_and_bind_are_independent_of_wire_field_order() {
        let catalog = b"\x08\x11";
        let grid = b"\x12\x04\x81\x01\x03\x05"; // packed [129, 3, 5]
        let block = b"\x1a\x03\x04\x02\x08";
        let shared = b"\x20\x60";
        let arg = b"\x2a\x06\x0a\x04\xff\0\x80\x7f";
        // The second argument (300) may be eight literal bytes or a varint.
        let bytes = b"\x2a\x0a\x0a\x08\x2c\x01\0\0\0\0\0\0";
        let varint = b"\x2a\x03\x08\xac\x02";
        let layouts: [([&[u8]; 6], &[u8]); 2] = [
            (
                [catalog, grid, block, shared, arg, bytes],
                b"\x1a\x14\x0a\x07\x0a\x03src\x10\x0b\x12\x07\x0a\x03dst\x10\x0d\x18\x40",
            ),
            (
                [arg, shared, block, varint, catalog, grid],
                b"\x1a\x14\x18\x40\x12\x07\x10\x0d\x0a\x03dst\x0a\x07\x10\x0b\x0a\x03src",
            ),
        ];
        let expected = [
            Record::Node(Node {
                catalog: 17,
                grid: [129, 3, 5],
                block: [4, 2, 8],
                shared: 96,
                args: vec![vec![0xff, 0, 0x80, 0x7f], 300u64.to_le_bytes().to_vec()],
                slots: vec![],
            }),
            Record::Bind(Bind {
                src: "src".into(),
                src_offset: 11,
                dst: "dst".into(),
                dst_offset: 13,
                size: 64,
            }),
        ];
        for (fields, bind) in layouts {
            let inner = fields.concat();
            let node = [&[0x0a, inner.len() as u8][..], &inner].concat();
            let blob = [record(&node), record(bind)].concat();
            assert_eq!(Graph::parse(&blob).unwrap().records, expected);
        }
    }

    /// A record whose only top-level field is 5 is the runtime's event-wait
    /// node: `{5: {1: name}}`. The signed graphs carry one per Engram layer
    /// (`engram_1_ready`, `engram_14_ready`); the dense decode graph carries
    /// `ple_ready`.
    #[test]
    fn event_wait_record_is_decoded_and_re_encoded() {
        let mut inner = Vec::new();
        pb::put_bytes(&mut inner, 1, b"engram_1_ready");
        let mut body = Vec::new();
        pb::put_bytes(&mut body, 5, &inner);
        let blob = record(&body);

        let g = Graph::parse(&blob).expect("parse");
        assert_eq!(g.records.len(), 1);
        match &g.records[0] {
            Record::EventWait(w) => {
                assert_eq!(w.event, "engram_1_ready");
                assert_eq!(w.raw, body);
            }
            other => panic!("expected an event-wait record, got {other:?}"),
        }
        let names: Vec<&str> = g.event_waits().map(|w| w.event.as_str()).collect();
        assert_eq!(names, ["engram_1_ready"]);
        // Re-encoding must be byte-exact: the package is signed over these bytes.
        assert_eq!(g.encode(), blob);
    }

    /// The census in the manifest counts these records as meta, so the fourth
    /// element of `counts()` must keep including them.
    #[test]
    fn event_wait_counts_as_meta() {
        let mut inner = Vec::new();
        pb::put_bytes(&mut inner, 1, b"engram_14_ready");
        let mut wait = Vec::new();
        pb::put_bytes(&mut wait, 5, &inner);
        let node = Node {
            catalog: 7,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            args: Vec::new(),
            slots: Vec::new(),
        };
        let mut blob = Vec::new();
        for body in [encode_record(&Record::Node(node)), wait] {
            blob.extend_from_slice(&record(&body));
        }

        let g = Graph::parse(&blob).expect("parse");
        assert_eq!(g.nodes().count(), 1);
        assert_eq!(g.event_waits().count(), 1);
        assert_eq!(g.counts(), (1, 0, 0, 1));
    }

    /// The capture path switches on CUDA node kind 6, so a field-6 record with
    /// the same inner shape is accepted too.
    #[test]
    fn field_six_event_wait_is_accepted() {
        let mut inner = Vec::new();
        pb::put_bytes(&mut inner, 1, b"engram_1_ready");
        let mut body = Vec::new();
        pb::put_bytes(&mut body, 6, &inner);
        let blob = record(&body);

        let g = Graph::parse(&blob).expect("parse");
        match &g.records[0] {
            Record::EventWait(w) => assert_eq!(w.event, "engram_1_ready"),
            other => panic!("expected an event-wait record, got {other:?}"),
        }
        assert_eq!(g.encode(), blob);
    }

    /// Records with no nested event name are not event waits: they stay opaque
    /// meta so nothing is lost.
    #[test]
    fn unknown_field_six_payload_stays_meta() {
        let mut inner = Vec::new();
        pb::put_u64(&mut inner, 2, 1);
        let mut body = Vec::new();
        pb::put_bytes(&mut body, 6, &inner);
        let blob = record(&body);

        let g = Graph::parse(&blob).expect("parse");
        assert!(matches!(&g.records[0], Record::Meta(m) if *m == body));
        assert_eq!(g.event_waits().count(), 0);
        assert_eq!(g.counts(), (0, 0, 0, 1));
    }

    /// A bare string in the field is the name; the signed graphs use the nested
    /// form, but the direct one is unambiguous.
    #[test]
    fn bare_event_name_is_accepted() {
        let mut body = Vec::new();
        pb::put_bytes(&mut body, 6, b"engram_1_ready");
        let blob = record(&body);

        let g = Graph::parse(&blob).expect("parse");
        match &g.records[0] {
            Record::EventWait(w) => {
                assert_eq!(w.event, "engram_1_ready");
                assert_eq!(w.raw, body);
            }
            other => panic!("expected an event-wait record, got {other:?}"),
        }
    }

    /// The full official `Memset` message: `destination=1, pitch=2, value=3,
    /// element_size=4, width=5, height=6`. Every field survives the parse and
    /// `bytes()` is the extent the official validator bounds.
    #[test]
    fn every_official_memset_field_is_decoded() {
        let body: Vec<u8> = vec![
            0x12, 0x1a, // field 2, 26 bytes
            0x0a, 0x0e, 0x0a, 0x09, b'd', b'e', b'v', b'i', b'c', b'e', b'-', b'7', b'7', 0x10,
            0x80, 0x01, // destination offset 128
            0x10, 0x40, // pitch 64
            0x18, 0x05, // value 5
            0x20, 0x02, // element_size 2
            0x28, 0x10, // width 16
            0x30, 0x03, // height 3
        ];
        let mut blob = (body.len() as u32).to_le_bytes().to_vec();
        blob.extend_from_slice(&body);
        let graph = Graph::parse(&blob).expect("parse");
        match &graph.records[0] {
            Record::Memset(m) => {
                assert_eq!(m.dst, "device-77");
                assert_eq!(m.dst_offset, 128);
                assert_eq!(m.pitch, 64);
                assert_eq!(m.value, 5);
                assert_eq!(m.element_size, 2);
                assert_eq!(m.width, 16);
                assert_eq!(m.height, 3);
                assert_eq!(m.bytes(), 2 * 64 + 32);
            }
            other => panic!("expected a memset record, got {other:?}"),
        }
        assert_eq!(graph.encode(), blob, "re-encoding must stay byte-exact");
    }

    /// The official validator refuses dimensions that describe no write
    /// (`helios/src/runtime_package/format.rs:581-603`); a zero element size
    /// would otherwise reach `cuGraphAddMemsetNode`.
    #[test]
    fn an_invalid_memset_dimension_is_refused_at_parse() {
        for (name, pitch, element_size, width, height) in [
            ("zero element size", 64u64, 0u64, 16u64, 3u64),
            ("element size 3", 64, 3, 16, 1),
            ("zero width", 64, 4, 0, 1),
            ("zero height", 64, 4, 16, 0),
            ("pitch below one row", 8, 4, 16, 2),
        ] {
            let mut sub = Vec::new();
            let mut dst = Vec::new();
            pb::put_str(&mut dst, 1, "device-0");
            pb::put_msg(&mut sub, 1, &dst);
            pb::put_u64(&mut sub, 2, pitch);
            pb::put_u64(&mut sub, 4, element_size);
            pb::put_u64(&mut sub, 5, width);
            pb::put_u64(&mut sub, 6, height);
            let mut body = Vec::new();
            pb::put_msg(&mut body, 2, &sub);
            let mut blob = (body.len() as u32).to_le_bytes().to_vec();
            blob.extend_from_slice(&body);
            let error = Graph::parse(&blob).expect_err(name);
            assert!(
                error.to_string().contains("invalid memset dimensions"),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn launch_dimensions_refuse_trailing_bytes() {
        for field in [2, 3] {
            for tail in [1, 0x80] {
                let mut node = Vec::new();
                pb::put_bytes(&mut node, field, &[1, 1, 1, tail]);
                let mut body = Vec::new();
                pb::put_msg(&mut body, 1, &node);
                let mut blob = (body.len() as u32).to_le_bytes().to_vec();
                blob.extend_from_slice(&body);

                let error = Graph::parse(&blob).unwrap_err().to_string();
                assert!(error.contains("trailing bytes after three launch dimensions"));
                assert_eq!(CompactGraph::parse(&blob).unwrap_err().to_string(), error);
                let scan = Graph::scan_kernel_catalogs(&blob, |_| panic!("visited invalid node"));
                assert_eq!(scan.unwrap_err().to_string(), error);
            }
        }
    }

    fn fixture(name: &str) -> Vec<u8> {
        std::fs::read(format!(
            "{}/../../fixtures/{}",
            env!("CARGO_MANIFEST_DIR"),
            name
        ))
        .expect("fixture")
    }

    #[test]
    fn decode_counts_match_the_manifest() {
        let blob = fixture("graph-0-vision16384.bin");
        let g = Graph::parse(&blob).unwrap();
        let (n, e, b, m) = g.counts();
        assert_eq!((n, e, b, m), (503, 582, 81, 1));
    }

    #[test]
    fn reencode_is_byte_identical() {
        for f in ["graph-0-vision16384.bin", "graph-28-decode1.bin"] {
            let blob = fixture(f);
            let g = Graph::parse(&blob).unwrap();
            assert_eq!(g.encode(), blob, "{f} did not round-trip");
        }
    }

    /// The dense decode graph's opaque meta record is the PLE readiness wait,
    /// kept verbatim so the signed bytes survive re-encoding.
    #[test]
    fn decode1_carries_the_ple_ready_wait() {
        let blob = fixture("graph-28-decode1.bin");
        let g = Graph::parse(&blob).unwrap();
        let waits: Vec<&EventWait> = g.event_waits().collect();
        assert_eq!(waits.len(), 1);
        assert_eq!(waits[0].event, "ple_ready");
        assert_eq!(waits[0].raw, b"*\x0b\n\tple_ready".to_vec());

        // The vision graph has no event wait; its one meta record is a fence.
        let vision = Graph::parse(&fixture("graph-0-vision16384.bin")).unwrap();
        assert_eq!(vision.event_waits().count(), 0);
    }

    #[test]
    fn decode1_has_the_documented_record_counts() {
        let blob = fixture("graph-28-decode1.bin");
        let g = Graph::parse(&blob).unwrap();
        let (n, e, b, m) = g.counts();
        // docs/11: 1595 nodes / 90 binds / 1878 edges / 5 meta
        assert_eq!((n, b, e), (1595, 90, 1878));
        assert_eq!(m, 5);
    }

    #[test]
    fn bind_table_reads_the_staging_windows() {
        let blob = fixture("graph-28-decode1.bin");
        let g = Graph::parse(&blob).unwrap();
        let sizes: std::collections::BTreeSet<u64> = g.binds().map(|b| b.size).collect();
        assert!(sizes.contains(&5120), "expected the 5120 B staging window");
        assert!(sizes.contains(&20480));
        assert!(sizes.contains(&12288));
        assert!(sizes.contains(&1024));
    }

    #[test]
    fn args_carry_device_addresses() {
        let blob = fixture("graph-28-decode1.bin");
        let g = Graph::parse(&blob).unwrap();
        let mut n_addr = 0usize;
        for node in g.nodes() {
            for (_, v) in node.u64_args() {
                if v >= 0x8_0000_0000 {
                    n_addr += 1;
                }
            }
        }
        // 8-byte arguments that look like device addresses (the sibling counts
        // 12 764 address arguments in decode1 across all widths; descriptors
        // are excluded here by construction).
        assert!(n_addr > 5_000, "only {n_addr} address-like 8-byte args");
    }

    fn bridged(edges: &[(u64, u64, u8)], skipped: &[usize]) -> Vec<(u64, u64, u8)> {
        let records = edges.iter().map(|&(from, to, tag)| {
            Record::Edge(Edge {
                from,
                to,
                tag: [tag; 8],
            })
        });
        let graph = Graph {
            records: records.collect(),
        };
        let mut bridged: Vec<_> = graph
            .bridges(skipped)
            .iter()
            .map(|edge| (edge.from, edge.to, edge.tag[0]))
            .collect();
        bridged.sort_unstable();
        bridged
    }

    #[test]
    fn a_run_of_skipped_kernels_keeps_its_successor_behind_its_predecessor() {
        let chain = [(0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 4, 4)];
        assert_eq!(bridged(&chain, &[1, 2]), [(0, 3, 3)]);
        assert_eq!(bridged(&chain, &[]), []);
        // A skipped root has no order to carry, a skipped leaf nothing to hold back.
        assert_eq!(bridged(&chain, &[0]), []);
        assert_eq!(bridged(&chain, &[4]), []);
    }

    #[test]
    fn a_skipped_join_bridges_every_parent_to_every_child_once() {
        // 0 and 1 join at 2, which forks to 3 and 4; the graph also signs 0 -> 3.
        let graph = [(0, 2, 1), (1, 2, 1), (2, 3, 5), (2, 4, 6), (0, 3, 7)];
        assert_eq!(bridged(&graph, &[2]), [(0, 4, 6), (1, 3, 5), (1, 4, 6)]);
    }

    #[test]
    fn memoized_bridges_matches_naive_oracle_on_dags_diamonds_sparse_ids_and_cycles() {
        use std::collections::{HashMap, HashSet};
        fn naive_bridges(graph: &Graph, skipped: &[usize]) -> Vec<(u64, u64, [u8; 8])> {
            if skipped.is_empty() {
                return Vec::new();
            }
            let skip_set: HashSet<u64> = skipped.iter().map(|&r| r as u64).collect();
            let mut parents: HashMap<u64, Vec<u64>> = HashMap::new();
            let mut present: HashSet<(u64, u64)> = HashSet::new();
            for e in graph.edges() {
                present.insert((e.from, e.to));
                if skip_set.contains(&e.to) {
                    parents.entry(e.to).or_default().push(e.from);
                }
            }
            let mut out = Vec::new();
            for e in graph
                .edges()
                .filter(|e| skip_set.contains(&e.from) && !skip_set.contains(&e.to))
            {
                let mut pending = vec![e.from];
                let mut seen = HashSet::new();
                while let Some(r) = pending.pop() {
                    if !seen.insert(r) {
                        continue;
                    }
                    for &p in parents.get(&r).map_or(&[][..], Vec::as_slice) {
                        if skip_set.contains(&p) {
                            pending.push(p);
                        } else if present.insert((p, e.to)) {
                            out.push((p, e.to, e.tag));
                        }
                    }
                }
            }
            out.sort_unstable();
            out
        }

        // 1. Multi-stream DAG with diamonds, duplicate targets and pre-existing edges.
        let mut records = Vec::new();
        let mut rng: u64 = 0x1234_5678_9ABC_DEF1;
        for i in 0..80u64 {
            records.push(Record::Edge(Edge {
                from: i,
                to: i + 1,
                tag: [(i as u8), 1, 0, 0, 0, 0, 0, 0],
            }));
            for k in 0..3u8 {
                rng = rng
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let jump = 2 + (rng % 8);
                if i + jump <= 80 {
                    records.push(Record::Edge(Edge {
                        from: i,
                        to: i + jump,
                        tag: [k, jump as u8, 0, 0, 0, 0, 0, 0],
                    }));
                }
            }
        }
        let dag = Graph { records };
        for skip in [
            vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
            vec![5, 6, 10, 11, 12, 30, 31, 32, 33, 60],
            vec![10, 10, 11, 11], // duplicates in skipped slice
        ] {
            let mut got: Vec<_> = dag
                .bridges(&skip)
                .into_iter()
                .map(|e| (e.from, e.to, e.tag))
                .collect();
            got.sort_unstable();
            assert_eq!(got, naive_bridges(&dag, &skip));
        }

        // 2. Malformed graph with a cycle inside the skipped subgraph (fallback path).
        let cyclic = Graph {
            records: vec![
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [1; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 2,
                    tag: [2; 8],
                }),
                Record::Edge(Edge {
                    from: 2,
                    to: 1,
                    tag: [3; 8],
                }),
                Record::Edge(Edge {
                    from: 2,
                    to: 3,
                    tag: [4; 8],
                }),
                Record::Edge(Edge {
                    from: 5,
                    to: 2,
                    tag: [5; 8],
                }),
            ],
        };
        let mut got_cyc: Vec<_> = cyclic
            .bridges(&[1, 2])
            .into_iter()
            .map(|e| (e.from, e.to, e.tag))
            .collect();
        got_cyc.sort_unstable();
        assert_eq!(got_cyc, naive_bridges(&cyclic, &[1, 2]));

        // 3. Sparse high record ids (>= 1 << 20) exercising the HashMap lookup path.
        let hi = (1usize << 20) + 7;
        let sparse = Graph {
            records: vec![
                Record::Edge(Edge {
                    from: 42,
                    to: hi as u64,
                    tag: [9; 8],
                }),
                Record::Edge(Edge {
                    from: hi as u64,
                    to: 99,
                    tag: [8; 8],
                }),
            ],
        };
        let mut got_sparse: Vec<_> = sparse
            .bridges(&[hi])
            .into_iter()
            .map(|e| (e.from, e.to, e.tag))
            .collect();
        got_sparse.sort_unstable();
        assert_eq!(got_sparse, naive_bridges(&sparse, &[hi]));
    }

    #[test]
    fn zero_alloc_graph_encode_and_counts_match_decode1_and_varint_boundaries() {
        for v in [
            0u64,
            1,
            127,
            128,
            16_383,
            16_384,
            (1u64 << 21) - 1,
            1u64 << 21,
            (1u64 << 28) - 1,
            1u64 << 28,
            u64::from(u32::MAX),
            u64::MAX,
        ] {
            let mut expected = Vec::new();
            pb::put_varint(&mut expected, v);
            assert_eq!(varint_len(v), expected.len(), "varint_len({v})");
            let mut fast = Vec::new();
            put_varint_fast(&mut fast, v);
            assert_eq!(fast, expected, "put_varint_fast({v})");
        }
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let raw = std::fs::read(path).unwrap();
        let g = Graph::parse(&raw).unwrap();
        assert_eq!(g.encode(), raw, "decode1 must re-encode byte-for-byte");
        let (n, e, b, m) = g.counts();
        assert_eq!(n, g.nodes().count());
        assert_eq!(e, g.edges().count());
        assert_eq!(b, g.binds().count());
        assert_eq!(n + e + b + m, g.records.len());
        // Synthetic multi-byte varint Node + Bind + Edge round-trip.
        let synthetic = Graph {
            records: vec![
                Record::Node(Node {
                    catalog: 1 << 29,
                    grid: [128, 16_384, 1 << 22],
                    block: [1, 256, 1],
                    shared: 65_536,
                    args: vec![vec![0xAB; 128], vec![1, 2, 3, 4, 5, 6, 7, 8]],
                    slots: vec![Slot {
                        index: 1024,
                        blob: vec![0xCD; 64],
                    }],
                }),
                Record::Bind(Bind {
                    src: "device-0".into(),
                    src_offset: 0,
                    dst: "device-1".into(),
                    dst_offset: 1 << 20,
                    size: 1 << 16,
                }),
                Record::Edge(Edge {
                    from: 0,
                    to: 16_385,
                    tag: [1, 2, 3, 4, 5, 6, 7, 8],
                }),
            ],
        };
        let encoded = synthetic.encode();
        let reparsed = Graph::parse(&encoded).unwrap();
        assert_eq!(reparsed.records, synthetic.records);
        assert_eq!(synthetic.counts(), (1, 1, 1, 0));
    }

    #[test]
    fn parallel_graph_parse_and_encode_preserve_exact_bytes_and_lowest_error_precedence() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let unit = std::fs::read(path).unwrap();
        let unit_graph = Graph::parse(&unit).unwrap();
        assert!(
            unit.len() >= PARALLEL_PARSE_MIN_BYTES
                && unit_graph.records.len() >= PARALLEL_CODEC_MIN_RECORDS,
            "decode1 fixture must exercise the parallel parse/encode path directly"
        );
        // 2x decode1 guarantees multiple worker chunks across both parse & encode.
        let mut blob = Vec::with_capacity(unit.len() * 2);
        blob.extend_from_slice(&unit);
        blob.extend_from_slice(&unit);
        let parsed = Graph::parse(&blob).unwrap();
        assert_eq!(parsed.records.len(), unit_graph.records.len() * 2);
        assert_eq!(
            parsed.encode(),
            blob,
            "parallel parse+encode must be byte-exact"
        );

        // Verify lowest-record-index error precedence across parallel worker chunks:
        // record 3 has an invalid memset (element_size=3), while a much later record
        // has a truncated protobuf body. The error from record 3 must always win.
        let mut bad_memset_body = Vec::new();
        let mut memset_inner = Vec::new();
        let mut ep = Vec::new();
        pb::put_bytes(&mut ep, 1, b"device-0");
        pb::put_bytes(&mut memset_inner, 1, &ep);
        pb::put_u64(&mut memset_inner, 4, 3); // invalid element_size
        pb::put_u64(&mut memset_inner, 5, 4);
        pb::put_u64(&mut memset_inner, 6, 1);
        pb::put_bytes(&mut bad_memset_body, 2, &memset_inner);

        let mut bad_blob = Vec::with_capacity(blob.len() + 64);
        // Prepend 3 valid edges, then the bad memset at record 3, then `blob`, then a bad varint record.
        let edge_raw = encode_record(&Record::Edge(Edge {
            from: 1,
            to: 2,
            tag: [7; 8],
        }));
        for _ in 0..3 {
            bad_blob.extend_from_slice(&(edge_raw.len() as u32).to_le_bytes());
            bad_blob.extend_from_slice(&edge_raw);
        }
        bad_blob.extend_from_slice(&(bad_memset_body.len() as u32).to_le_bytes());
        bad_blob.extend_from_slice(&bad_memset_body);
        bad_blob.extend_from_slice(&blob);
        // Trailing truncated varint record in the final chunk.
        let trunc_body: [u8; 2] = [0x08, 0x80];
        bad_blob.extend_from_slice(&(trunc_body.len() as u32).to_le_bytes());
        bad_blob.extend_from_slice(&trunc_body);

        let err = Graph::parse(&bad_blob).unwrap_err().to_string();
        assert!(
            err.contains("invalid memset dimensions"),
            "lowest-chunk error must win, got: {err}"
        );

        // Framing errors (zero length and trailing bytes) still fail with exact diagnostics.
        let mut trailing = blob.clone();
        trailing.extend_from_slice(&[0x01, 0x02]);
        let err_tail = Graph::parse(&trailing).unwrap_err().to_string();
        assert!(err_tail.contains("2 trailing bytes"), "{err_tail}");
    }

    #[test]
    fn scan_kernel_catalogs_matches_graph_parse_across_record_shapes_and_errors() {
        let frame_rec = |body: &[u8]| {
            let mut out = Vec::with_capacity(4 + body.len());
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
            out
        };

        let mut memset_inner = Vec::new();
        let mut ep = Vec::new();
        pb::put_bytes(&mut ep, 1, b"device-0");
        pb::put_bytes(&mut memset_inner, 1, &ep);
        pb::put_u64(&mut memset_inner, 4, 4);
        pb::put_u64(&mut memset_inner, 5, 16);
        pb::put_u64(&mut memset_inner, 6, 1);
        let mut memset_raw = Vec::new();
        pb::put_bytes(&mut memset_raw, 2, &memset_inner);

        let mut ew_inner = Vec::new();
        pb::put_bytes(&mut ew_inner, 1, b"ev0");
        let mut ew_raw = Vec::new();
        pb::put_bytes(&mut ew_raw, 5, &ew_inner);

        let mixed = Graph {
            records: vec![
                Record::Node(Node {
                    catalog: 42,
                    grid: [1, 2, 3],
                    block: [128, 1, 1],
                    shared: 4096,
                    args: vec![vec![1, 2, 3, 4, 5, 6, 7, 8], vec![9; 200]],
                    slots: vec![Slot {
                        index: 3,
                        blob: vec![0xaa, 0xbb],
                    }],
                }),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [7; 8],
                }),
                Record::Bind(Bind {
                    src: "a".into(),
                    src_offset: 0,
                    dst: "b".into(),
                    dst_offset: 64,
                    size: 128,
                }),
                Record::Memset(Memset {
                    dst: "device-0".into(),
                    dst_offset: 0,
                    pitch: 0,
                    value: 0,
                    element_size: 4,
                    width: 16,
                    height: 1,
                    raw: memset_raw,
                }),
                Record::EventWait(EventWait {
                    event: "ev0".into(),
                    raw: ew_raw,
                }),
                Record::Meta(vec![0x78, 0x01]),
                Record::Node(Node {
                    catalog: 9001,
                    grid: [4, 1, 1],
                    block: [32, 1, 1],
                    shared: 0,
                    args: Vec::new(),
                    slots: Vec::new(),
                }),
            ],
        }
        .encode();

        // Non-canonical Node wrapper with duplicate field 1 (forces fallback to `parse_record`).
        let mut node_inner = Vec::new();
        pb::put_u64(&mut node_inner, 1, 77);
        let mut dup_wrapper = Vec::new();
        pb::put_bytes(&mut dup_wrapper, 1, &node_inner);
        pb::put_bytes(&mut dup_wrapper, 1, &node_inner);
        let dup_wrapper_blob = frame_rec(&dup_wrapper);

        // NodeMsg with field 5 before field 1, and omitting field 1 (defaults to 0).
        let mut arg_varint = Vec::new();
        pb::put_u64(&mut arg_varint, 1, 1234);
        let mut reordered_node = Vec::new();
        pb::put_bytes(&mut reordered_node, 5, &arg_varint);
        pb::put_u64(&mut reordered_node, 1, 55);
        let mut reordered_rec = Vec::new();
        pb::put_bytes(&mut reordered_rec, 1, &reordered_node);
        let reordered_blob = frame_rec(&reordered_rec);

        let mut omitted_cat_node = Vec::new();
        pb::put_bytes(&mut omitted_cat_node, 5, &arg_varint);
        let mut omitted_cat_rec = Vec::new();
        pb::put_bytes(&mut omitted_cat_rec, 1, &omitted_cat_node);
        let omitted_cat_blob = frame_rec(&omitted_cat_rec);

        // Duplicate field 1 (Bytes first -> catalog 0) and duplicate field 2/3
        // (first is valid Varint / empty Bytes, second is corrupt truncated varint).
        let mut dup_fields_node = Vec::new();
        pb::put_bytes(&mut dup_fields_node, 1, b"not-a-varint");
        pb::put_u64(&mut dup_fields_node, 1, 999);
        pb::put_u64(&mut dup_fields_node, 2, 7);
        pb::put_bytes(&mut dup_fields_node, 2, &[0x80]);
        pb::put_bytes(&mut dup_fields_node, 3, &[]);
        pb::put_bytes(&mut dup_fields_node, 3, &[0x80]);
        let mut dup_fields_rec = Vec::new();
        pb::put_bytes(&mut dup_fields_rec, 1, &dup_fields_node);
        let dup_fields_blob = frame_rec(&dup_fields_rec);

        for (label, blob) in [
            ("empty", Vec::new()),
            ("mixed", mixed.clone()),
            ("dup_wrapper", dup_wrapper_blob),
            ("reordered_fields", reordered_blob),
            ("omitted_catalog", omitted_cat_blob),
            ("dup_first_wins", dup_fields_blob),
            ("fixture_decode1", fixture("graph-28-decode1.bin")),
            ("fixture_vision", fixture("graph-0-vision16384.bin")),
        ] {
            let parsed = Graph::parse(&blob).expect(label);
            let expected_cats: Vec<u64> = parsed.nodes().map(|n| n.catalog).collect();
            let mut got_cats = Vec::new();
            let count = Graph::scan_kernel_catalogs(&blob, |c| got_cats.push(c)).expect(label);
            assert_eq!(
                count,
                parsed.records.len(),
                "record count mismatch: {label}"
            );
            assert_eq!(got_cats, expected_cats, "catalogs mismatch: {label}");
        }

        // Corrupt blobs must fail identically to `Graph::parse`.
        let mut bad_arg_node = Vec::new();
        pb::put_u64(&mut bad_arg_node, 1, 5);
        pb::put_bytes(&mut bad_arg_node, 5, &[0x08, 0x80]); // truncated varint in arg
        let mut bad_arg_rec = Vec::new();
        pb::put_bytes(&mut bad_arg_rec, 1, &bad_arg_node);
        let bad_arg_blob = frame_rec(&bad_arg_rec);

        let mut bad_slot_node = Vec::new();
        pb::put_u64(&mut bad_slot_node, 1, 5);
        pb::put_bytes(&mut bad_slot_node, 6, &[0x08, 0x80]); // truncated varint in slot
        let mut bad_slot_rec = Vec::new();
        pb::put_bytes(&mut bad_slot_rec, 1, &bad_slot_node);
        let bad_slot_blob = frame_rec(&bad_slot_rec);

        let mut bad_grid_node = Vec::new();
        pb::put_u64(&mut bad_grid_node, 1, 5);
        pb::put_bytes(&mut bad_grid_node, 2, &[0x80]); // truncated varint in dims
        let mut bad_grid_rec = Vec::new();
        pb::put_bytes(&mut bad_grid_rec, 1, &bad_grid_node);
        let bad_grid_blob = frame_rec(&bad_grid_rec);

        let mut bad_memset_inner = Vec::new();
        pb::put_u64(&mut bad_memset_inner, 4, 3); // invalid element_size
        pb::put_u64(&mut bad_memset_inner, 5, 4);
        pb::put_u64(&mut bad_memset_inner, 6, 1);
        let mut bad_memset_rec = Vec::new();
        pb::put_bytes(&mut bad_memset_rec, 2, &bad_memset_inner);
        let bad_memset_blob = frame_rec(&bad_memset_rec);

        let mut trailing = mixed.clone();
        trailing.push(0x42);

        for (label, blob) in [
            ("zero_len", vec![0u8, 0, 0, 0]),
            ("short_len", vec![10, 0, 0, 0, 1, 2]),
            ("trailing", trailing),
            ("bad_arg", bad_arg_blob),
            ("bad_slot", bad_slot_blob),
            ("bad_grid", bad_grid_blob),
            ("bad_memset", bad_memset_blob),
        ] {
            let ref_err = Graph::parse(&blob).expect_err(label).to_string();
            let scan_err = Graph::scan_kernel_catalogs(&blob, |_| {})
                .expect_err(label)
                .to_string();
            assert_eq!(scan_err, ref_err, "error mismatch for {label}");
        }
    }

    #[test]
    fn compact_graph_matches_graph_parse_bit_for_bit_across_all_record_types_and_wire_orders() {
        let frame_rec = |body: &[u8]| -> Vec<u8> {
            let mut out = Vec::with_capacity(4 + body.len());
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(body);
            out
        };

        let mut memset_inner = Vec::new();
        let mut dst_ep = Vec::new();
        pb::put_bytes(&mut dst_ep, 1, b"device-0");
        pb::put_u64(&mut dst_ep, 2, 16);
        pb::put_bytes(&mut memset_inner, 1, &dst_ep);
        pb::put_u64(&mut memset_inner, 2, 64);
        pb::put_u64(&mut memset_inner, 3, 0xAB);
        pb::put_u64(&mut memset_inner, 4, 4);
        pb::put_u64(&mut memset_inner, 5, 16);
        pb::put_u64(&mut memset_inner, 6, 1);
        let mut memset_raw = Vec::new();
        pb::put_bytes(&mut memset_raw, 2, &memset_inner);

        let mut ew_inner = Vec::new();
        pb::put_bytes(&mut ew_inner, 1, b"ev0");
        let mut ew_raw = Vec::new();
        pb::put_bytes(&mut ew_raw, 5, &ew_inner);

        let mixed = Graph {
            records: vec![
                Record::Node(Node {
                    catalog: 42,
                    grid: [1, 2, 3],
                    block: [64, 1, 1],
                    shared: 49152,
                    args: vec![
                        vec![1, 2, 3, 4],
                        0x8000_0000_1234u64.to_le_bytes().to_vec(),
                        Vec::new(),
                        vec![0x5a; 128],
                    ],
                    slots: vec![
                        Slot {
                            index: 3,
                            blob: vec![0xaa; 64],
                        },
                        Slot {
                            index: 70,
                            blob: vec![0xbb; 16],
                        },
                    ],
                }),
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [7; 8],
                }),
                Record::Bind(Bind {
                    src: "a".into(),
                    src_offset: 8,
                    dst: "b".into(),
                    dst_offset: 64,
                    size: 128,
                }),
                Record::Memset(Memset {
                    dst: "device-0".into(),
                    dst_offset: 16,
                    pitch: 64,
                    value: 0xAB,
                    element_size: 4,
                    width: 16,
                    height: 1,
                    raw: memset_raw,
                }),
                Record::EventWait(EventWait {
                    event: "ev0".into(),
                    raw: ew_raw,
                }),
                Record::Meta(vec![0x78, 0x01]),
                Record::Node(Node {
                    catalog: 9001,
                    grid: [4, 1, 1],
                    block: [32, 1, 1],
                    shared: 0,
                    args: Vec::new(),
                    slots: Vec::new(),
                }),
            ],
        }
        .encode();

        // Non-canonical Node wrapper with duplicate field 1 and varint-encoded arg.
        let mut arg_varint = Vec::new();
        pb::put_u64(&mut arg_varint, 1, 0x1122_3344_5566_7788);
        let mut reordered_node = Vec::new();
        pb::put_bytes(&mut reordered_node, 5, &arg_varint);
        pb::put_u64(&mut reordered_node, 1, 55);
        let mut reordered_rec = Vec::new();
        pb::put_bytes(&mut reordered_rec, 1, &reordered_node);
        let reordered_blob = frame_rec(&reordered_rec);

        let mut dup_wrapper = Vec::new();
        pb::put_bytes(&mut dup_wrapper, 1, &reordered_node);
        pb::put_bytes(&mut dup_wrapper, 1, &reordered_node);
        let dup_wrapper_blob = frame_rec(&dup_wrapper);

        let mut dup_fields_node = Vec::new();
        pb::put_bytes(&mut dup_fields_node, 1, b"not-a-varint");
        pb::put_u64(&mut dup_fields_node, 1, 999);
        pb::put_u64(&mut dup_fields_node, 2, 7);
        pb::put_bytes(&mut dup_fields_node, 2, &[0x80]);
        pb::put_bytes(&mut dup_fields_node, 3, &[]);
        pb::put_bytes(&mut dup_fields_node, 3, &[0x80]);
        let mut dup_fields_rec = Vec::new();
        pb::put_bytes(&mut dup_fields_rec, 1, &dup_fields_node);
        let dup_fields_blob = frame_rec(&dup_fields_rec);

        for (label, blob) in [
            ("empty", Vec::new()),
            ("mixed", mixed.clone()),
            ("reordered_varint_arg", reordered_blob),
            ("dup_wrapper", dup_wrapper_blob),
            ("dup_first_wins", dup_fields_blob),
            ("fixture_decode1", fixture("graph-28-decode1.bin")),
            ("fixture_vision", fixture("graph-0-vision16384.bin")),
        ] {
            let parsed = Graph::parse(&blob).expect(label);
            let compact = CompactGraph::parse(&blob).expect(label);
            assert_eq!(
                compact.counts(),
                parsed.counts(),
                "counts mismatch: {label}"
            );
            let expected_edges: Vec<Edge> = parsed
                .records
                .iter()
                .filter_map(|r| match r {
                    Record::Edge(e) => Some(e.clone()),
                    _ => None,
                })
                .collect();
            let expected_waits: Vec<EventWait> = parsed.event_waits().cloned().collect();
            assert_eq!(compact.edges(), expected_edges.as_slice(), "edges: {label}");
            assert_eq!(
                compact.event_waits(),
                expected_waits.as_slice(),
                "event_waits: {label}"
            );
            assert_eq!(
                compact.to_graph().records,
                parsed.records,
                "to_graph mismatch: {label}"
            );
            assert_eq!(
                compact.into_graph().records,
                parsed.records,
                "into_graph mismatch: {label}"
            );
        }

        // Verify `reclassify_meta_as_edge` + `rebuild_edge_order` keeps stream order.
        let mut meta_before_edge = CompactGraph::parse(
            &Graph {
                records: vec![
                    Record::Meta(vec![0x10, 0x01]),
                    Record::Edge(Edge {
                        from: 1,
                        to: 2,
                        tag: [9; 8],
                    }),
                ],
            }
            .encode(),
        )
        .expect("parse meta_before_edge");
        assert_eq!(meta_before_edge.counts(), (0, 1, 0, 1));
        assert_eq!(meta_before_edge.live_meta_count(), 1);
        meta_before_edge.reclassify_meta_as_edge(
            0,
            Edge {
                from: 0,
                to: 1,
                tag: [0; 8],
            },
        );
        meta_before_edge.rebuild_edge_order();
        assert_eq!(meta_before_edge.counts(), (0, 2, 0, 0));
        assert_eq!(meta_before_edge.live_meta_count(), 0);
        assert_eq!(
            meta_before_edge.edges(),
            &[
                Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                },
                Edge {
                    from: 1,
                    to: 2,
                    tag: [9; 8],
                },
            ]
        );
        assert_eq!(
            meta_before_edge.into_graph().records,
            vec![
                Record::Edge(Edge {
                    from: 0,
                    to: 1,
                    tag: [0; 8],
                }),
                Record::Edge(Edge {
                    from: 1,
                    to: 2,
                    tag: [9; 8],
                }),
            ]
        );

        // Corrupt blobs must fail identically to `Graph::parse`.
        let mut bad_arg_node = Vec::new();
        pb::put_u64(&mut bad_arg_node, 1, 5);
        pb::put_bytes(&mut bad_arg_node, 5, &[0x08, 0x80]);
        let mut bad_arg_rec = Vec::new();
        pb::put_bytes(&mut bad_arg_rec, 1, &bad_arg_node);
        let bad_arg_blob = frame_rec(&bad_arg_rec);

        let mut bad_slot_node = Vec::new();
        pb::put_u64(&mut bad_slot_node, 1, 5);
        pb::put_bytes(&mut bad_slot_node, 6, &[0x08, 0x80]);
        let mut bad_slot_rec = Vec::new();
        pb::put_bytes(&mut bad_slot_rec, 1, &bad_slot_node);
        let bad_slot_blob = frame_rec(&bad_slot_rec);

        let mut bad_grid_node = Vec::new();
        pb::put_u64(&mut bad_grid_node, 1, 5);
        pb::put_bytes(&mut bad_grid_node, 2, &[0x80]);
        let mut bad_grid_rec = Vec::new();
        pb::put_bytes(&mut bad_grid_rec, 1, &bad_grid_node);
        let bad_grid_blob = frame_rec(&bad_grid_rec);

        let mut bad_memset_inner = Vec::new();
        pb::put_u64(&mut bad_memset_inner, 4, 3);
        pb::put_u64(&mut bad_memset_inner, 5, 4);
        pb::put_u64(&mut bad_memset_inner, 6, 1);
        let mut bad_memset_rec = Vec::new();
        pb::put_bytes(&mut bad_memset_rec, 2, &bad_memset_inner);
        let bad_memset_blob = frame_rec(&bad_memset_rec);

        let mut trailing = mixed;
        trailing.push(0x42);

        for (label, blob) in [
            ("zero_len", vec![0u8, 0, 0, 0]),
            ("short_len", vec![10, 0, 0, 0, 1, 2]),
            ("trailing", trailing),
            ("bad_arg", bad_arg_blob.clone()),
            ("bad_slot", bad_slot_blob),
            ("bad_grid", bad_grid_blob),
            ("bad_memset", bad_memset_blob),
        ] {
            let ref_err = Graph::parse(&blob).expect_err(label).to_string();
            let compact_err = CompactGraph::parse(&blob).expect_err(label).to_string();
            assert_eq!(compact_err, ref_err, "error mismatch for {label}");
        }

        // Dual-corrupt error-precedence parity (`#2470` rev 9750 NOTE 2):
        // - Small (< 256 KiB) blobs decode inline so an early bad record body
        //   wins over a later framing/trailing-byte error.
        // - Large (>= 256 KiB) blobs pre-scan framing first so a later bad
        //   record length or trailing byte wins over an early bad record body.
        let mut small_dual_len = bad_arg_blob.clone();
        small_dual_len.extend_from_slice(&[0u8, 0, 0, 0]);
        assert_eq!(
            CompactGraph::parse(&small_dual_len)
                .expect_err("small_dual_len")
                .to_string(),
            Graph::parse(&small_dual_len)
                .expect_err("small_dual_len ref")
                .to_string(),
            "small dual-corrupt blob must preserve inline body-first precedence"
        );

        let pad_body = vec![0x22, 0x04, b'm', b'e', b't', b'a'];
        let pad_rec = frame_rec(&pad_body);
        let mut large_base = bad_arg_blob;
        while large_base.len() < PARALLEL_PARSE_MIN_BYTES + 1024 {
            large_base.extend_from_slice(&pad_rec);
        }

        let mut large_dual_len = large_base.clone();
        large_dual_len.extend_from_slice(&[0u8, 0, 0, 0]);
        let ref_large_len = Graph::parse(&large_dual_len)
            .expect_err("large_dual_len ref")
            .to_string();
        let cmp_large_len = CompactGraph::parse(&large_dual_len)
            .expect_err("large_dual_len compact")
            .to_string();
        assert_eq!(cmp_large_len, ref_large_len);
        assert!(
            cmp_large_len.contains("bad record length 0"),
            "expected framing error to take precedence on >=256 KiB blob, got: {cmp_large_len}"
        );

        let mut large_dual_trailing = large_base;
        large_dual_trailing.push(0x99);
        let ref_large_tr = Graph::parse(&large_dual_trailing)
            .expect_err("large_dual_trailing ref")
            .to_string();
        let cmp_large_tr = CompactGraph::parse(&large_dual_trailing)
            .expect_err("large_dual_trailing compact")
            .to_string();
        assert_eq!(cmp_large_tr, ref_large_tr);
        assert!(
            cmp_large_tr.contains("trailing bytes"),
            "expected trailing-byte error to take precedence on >=256 KiB blob, got: {cmp_large_tr}"
        );
    }
}
