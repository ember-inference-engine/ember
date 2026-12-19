//! Per-rank graph loading and argument validation (CPU only).
//!
//! A tensor-parallel package carries one signed graph catalogue per rank. A
//! rank's graph may name its own allocations, another rank's PEER views, or
//! rank 0's captured addresses. This module answers the two questions a launcher
//! must answer before it may enqueue a rank-local graph:
//!
//! 1. **Which graph belongs to which rank?** [`crate::payload::Package::graph_for_rank`]
//!    and [`crate::payload::Package::graphs_for_rank`] read the selected rank's
//!    own directory after authentication; rank `r > 0` never falls back to
//!    rank 0's graph rows.
//! 2. **Which argument words are addresses, and which address space do they
//!    name?** [`lower_graph`] validates the graph structurally and audits every
//!    eight-byte argument against the selected rank's own allocations, rank 0's
//!    allocations and the schedule's PEER mappings. The graph itself is
//!    returned byte-identical to the signed bytes: every allocation is mapped
//!    at its recorded VA in the one process and peer memory is read at the
//!    owner's VA, so no argument word needs resolving. See
//!    `docs/375-own-rank-graphs.md` and `docs/own-defaults-2026-11-12.md`.
//!
//! Structural validation is the contract:
//!
//! * the rank's signed record census must match the decoded blob, with an
//!   ambiguous meta record reclassified only when that reaches the signed
//!   counts;
//! * every node's catalog index must name a function in the rank's catalog;
//! * every bind and memset must lie inside an allocation the rank declares, and
//!   a memset's dimensions must describe a real write;
//! * a speculative graph name must use the ABI6
//!   `speculative{batch}x{width}` spelling and must belong to the rank's
//!   ladder.
//!
//! The audit ([`OwnArgumentAudit`]) reads whole eight-byte arguments only: a
//! word inside one of the rank's declared reservations but outside every mapped
//! allocation is counted and reported as a typed warning, never rewritten. A
//! word outside every reservation is a packed scalar (the real DSV41 decoder
//! graphs carry `(8 << 32) | 4` and `0x3c80_0000_0000_0002` in node arguments),
//! and a non-eight-byte argument is never scanned.
//!
//! This is executable validation, not a launcher. It opens no device, maps no
//! peer, and starts no kernel. The GPU-only half remains scheduling and launch.

use std::collections::{HashMap, HashSet};

use thiserror::Error;

use crate::graph::{
    Bind, CompactGraph, CompactGraphVisitor, CompactRecord, Edge, Graph, Memset, Record,
};
use crate::manifest::{Device, Directory, GraphRow};
use crate::mtp::SpecGraph;
use crate::payload2::{RankGraphBinding, RankSpeculationBinding};
use crate::rank::plan::{RankTensorView, TensorStorage};
use crate::rank::schedule::{RankSchedule, ScheduleStep};
use crate::rank::RankId;

/// Sorted, merged inclusive `[start, end_inclusive]` VA intervals so point
/// membership is an O(1) bounds reject for scalars and O(log M) binary search
/// for pointers.
struct VaIntervals {
    ranges: Vec<(u64, u64)>,
    min_va: u64,
    max_va: u64,
}

impl VaIntervals {
    fn from_inclusive(mut ranges: Vec<(u64, u64)>) -> Self {
        ranges.sort_unstable_by_key(|&(start, _)| start);
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for (start, end_inc) in ranges {
            if let Some(last) = merged.last_mut() {
                if start <= last.1.saturating_add(1) {
                    if end_inc > last.1 {
                        last.1 = end_inc;
                    }
                    continue;
                }
            }
            merged.push((start, end_inc));
        }
        let (min_va, max_va) = match (merged.first(), merged.last()) {
            (Some(&(first, _)), Some(&(_, last))) => (first, last),
            _ => (u64::MAX, 0),
        };
        Self {
            ranges: merged,
            min_va,
            max_va,
        }
    }

    #[inline]
    fn contains(&self, value: u64) -> bool {
        if value < self.min_va || value > self.max_va {
            return false;
        }
        let idx = self.ranges.partition_point(|&(start, _)| start <= value);
        idx > 0 && value <= self.ranges[idx - 1].1
    }
}

/// One rank-local graph blob, as loaded from the selected rank's signed
/// directory.
///
/// The blob is kept unparsed: [`crate::payload::Package::graphs_for_rank`] must
/// return the signed graph names even when a package (for example the ABI5
/// test fixtures) ships placeholder bytes. Parsing happens in [`Self::parse`]
/// or [`lower_graph`] and keeps the same rank/graph context in its error.
#[derive(Debug, Clone)]
pub struct RankGraph {
    pub rank: RankId,
    pub name: String,
    /// The signed directory row this blob came from.
    pub row: GraphRow,
    /// The matching ABI5 `RankBody.graphs` binding, when the carrier has one.
    pub binding: Option<RankGraphBinding>,
    /// The authenticated graph bytes (after format-6 zstd decoding).
    pub bytes: Vec<u8>,
}

impl RankGraph {
    /// Parse the graph bytes, keeping rank and graph in the error.
    pub fn parse(&self) -> Result<Graph, RankGraphError> {
        self.parse_with_workers(usize::MAX)
    }

    /// Parse the graph bytes while capping inner parser worker threads to
    /// `max_workers`.
    pub fn parse_with_workers(&self, max_workers: usize) -> Result<Graph, RankGraphError> {
        Graph::parse_with_workers(&self.bytes, max_workers).map_err(|error| {
            RankGraphError::GraphParse {
                rank: self.rank,
                graph: self.name.clone(),
                detail: error.to_string(),
            }
        })
    }

    /// Parse, validate and audit this graph for the rank in `context`.
    pub fn lower(&self, context: &LowerContext<'_>) -> Result<LoweredGraph, RankGraphError> {
        lower_graph(self, context)
    }
}

/// The address spaces a rank-local graph's arguments are audited against.
#[derive(Debug, Clone, Copy)]
pub struct LowerContext<'a> {
    /// The rank whose graph is being validated.
    pub rank: RankId,
    /// That rank's own signed directory.
    pub directory: &'a Directory,
    /// Rank 0's directory, the capture address space named by old arguments.
    pub rank_zero: &'a Directory,
    /// The rank's already-validated schedule, including every PEER mapping.
    pub schedule: &'a RankSchedule,
    /// The rank's tensor views. Payload-backed views are checked but are never
    /// used as allocation pointers.
    pub tensors: &'a [RankTensorView],
}

impl<'a> LowerContext<'a> {
    pub fn new(
        rank: RankId,
        directory: &'a Directory,
        rank_zero: &'a Directory,
        schedule: &'a RankSchedule,
        tensors: &'a [RankTensorView],
    ) -> Self {
        Self {
            rank,
            directory,
            rank_zero,
            schedule,
            tensors,
        }
    }

    /// Build a context from one ABI5 rank view. The view's own directory and
    /// tensor catalog are rank-local; `rank_zero` is passed separately because
    /// it is the capture address space, not the target rank's.
    pub fn from_rank_view(
        view: &'a crate::payload2::Payload2RankView,
        rank_zero: &'a Directory,
        schedule: &'a RankSchedule,
    ) -> Self {
        Self {
            rank: view.rank as RankId,
            directory: &view.directory,
            rank_zero,
            schedule,
            tensors: &view.tensors,
        }
    }
}

/// One eight-byte argument that looks like an address but is not inside any
/// allocation this process maps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnUnmappedArgument {
    /// Zero-based node ordinal in the graph.
    pub node: usize,
    /// Argument index inside the node.
    pub arg: usize,
    /// The recorded little-endian word.
    pub value: u64,
}

/// What [`lower_graph`] found among a graph's eight-byte arguments.
///
/// The audit never scans a by-value block; it examines whole eight-byte
/// arguments only, which is the one shape where a word is unambiguously an
/// argument. A word outside every reservation is a scalar. A word inside a
/// reservation is address-like; it is `mapped` when it lies inside this rank's
/// allocations, rank 0's allocations, or a scheduled PEER mapping, and is
/// listed in `unmapped` otherwise. The audit is a count and a typed warning,
/// not a rewrite and not a refusal (a rank's signed graph may name a buffer
/// this rank cannot see, and the official runtime still launches it).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OwnArgumentAudit {
    /// Every eight-byte argument examined.
    pub eight_byte_arguments: usize,
    /// Address-like arguments inside a mapped allocation.
    pub mapped: usize,
    /// Arguments outside every reservation: packed scalars, not addresses.
    pub outside_reservations: usize,
    /// Address-like arguments inside a reservation but outside every mapped
    /// allocation. Passed to the kernel verbatim.
    pub unmapped: Vec<OwnUnmappedArgument>,
}

impl OwnArgumentAudit {
    /// The number of address-like arguments with no mapped allocation.
    pub fn unmapped_count(&self) -> usize {
        self.unmapped.len()
    }

    /// One line naming the counts and the first few unmapped arguments.
    pub fn receipt(&self) -> String {
        let mut line = format!(
            "{} eight-byte argument(s): {} mapped, {} outside every reservation, {} inside a \
             reservation but outside every mapped allocation",
            self.eight_byte_arguments,
            self.mapped,
            self.outside_reservations,
            self.unmapped.len()
        );
        if !self.unmapped.is_empty() {
            let examples = self
                .unmapped
                .iter()
                .take(4)
                .map(|arg| format!("node {} arg {} {:#x}", arg.node, arg.arg, arg.value))
                .collect::<Vec<_>>()
                .join(", ");
            line.push_str(&format!(" ({examples})"));
            if self.unmapped.len() > 4 {
                line.push_str(", ...");
            }
        }
        line
    }
}

/// A parsed, validated rank graph, byte-identical to the signed blob.
#[derive(Debug, Clone)]
pub struct LoweredGraph {
    pub rank: RankId,
    pub name: String,
    pub graph: Graph,
    /// `(nodes, edges, binds, meta)` as decoded from the blob.
    pub record_counts: (usize, usize, usize, usize),
    /// The read-only whole-argument audit.
    pub own_audit: OwnArgumentAudit,
}

/// A single-pass parsed, validated, and audited rank graph backed by a flat
/// [`CompactGraph`] arena (zero per-node or per-argument heap allocations).
#[derive(Debug, Clone)]
pub struct LoweredCompactGraph {
    pub rank: RankId,
    pub name: String,
    pub graph: CompactGraph,
    /// `(nodes, edges, binds, meta)` as decoded from the blob.
    pub record_counts: (usize, usize, usize, usize),
    /// The read-only whole-argument audit.
    pub own_audit: OwnArgumentAudit,
}

/// Selected kernel nodes and full structural/argument-audit results from a
/// single-pass streaming inspection of a signed rank graph blob.
///
/// Matches [`LowerPlan::lower_with_workers`] on every structural check (record
/// census, catalog bounds, bind/memset extents, speculative ladder) and on
/// [`OwnArgumentAudit`], while materializing [`Node`] payloads only for catalog
/// indices marked `true` in `selected_catalog`.
#[derive(Debug, Clone)]
pub struct SelectedRankGraph {
    pub rank: RankId,
    pub name: String,
    /// `(node_index, node)` pairs in exact `Graph::nodes()` stream order.
    pub selected_nodes: Vec<(usize, crate::Node)>,
    /// The read-only whole-argument audit over every node in the graph.
    pub own_audit: OwnArgumentAudit,
}

/// A typed refusal. Every variant carries the rank and graph.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RankGraphError {
    #[error("rank {rank} graph {graph:?}: signed record counts {expected_non_edge} non-edge/{expected_edges} edge do not match the decoded {actual_non_edge} non-edge/{actual_edges} edge records")]
    RecordCount {
        rank: RankId,
        graph: String,
        expected_non_edge: u64,
        expected_edges: u64,
        actual_non_edge: usize,
        actual_edges: usize,
    },

    #[error("rank {rank} graph {graph:?}: the signed ABI5 binding declares {expected_non_edge} non-edge/{expected_edges} edge records but the blob decodes {actual_non_edge} non-edge/{actual_edges} edge records")]
    BindingCount {
        rank: RankId,
        graph: String,
        expected_non_edge: u64,
        expected_edges: u64,
        actual_non_edge: usize,
        actual_edges: usize,
    },

    #[error("rank {rank} graph {graph:?}: {detail}")]
    GraphParse {
        rank: RankId,
        graph: String,
        detail: String,
    },

    #[error("rank {rank} graph {graph:?} node {node}: catalog index {index} is outside the rank's {entries} catalog entries")]
    CatalogIndex {
        rank: RankId,
        graph: String,
        node: usize,
        index: u64,
        entries: usize,
    },

    #[error("rank {rank} graph {graph:?} node {node}: catalog entry {index} names no function")]
    CatalogEntry {
        rank: RankId,
        graph: String,
        node: usize,
        index: usize,
    },

    #[error("rank {rank} graph {graph:?} record {record}: bind {side} names allocation {name:?}, which the rank does not declare")]
    BindUnknownAllocation {
        rank: RankId,
        graph: String,
        record: usize,
        side: &'static str,
        name: String,
    },

    #[error("rank {rank} graph {graph:?} record {record}: bind {side} range {offset}+{bytes} exceeds allocation {name:?} extent {extent}")]
    BindOutOfRange {
        rank: RankId,
        graph: String,
        record: usize,
        side: &'static str,
        name: String,
        offset: u64,
        bytes: u64,
        extent: u64,
    },

    #[error("rank {rank} graph {graph:?} record {record}: memset names allocation {name:?}, which the rank does not declare")]
    MemsetUnknownAllocation {
        rank: RankId,
        graph: String,
        record: usize,
        name: String,
    },

    #[error("rank {rank} graph {graph:?} record {record}: memset into {name:?} has dimensions that describe no write (element_size must be 1, 2 or 4; width*element_size and height must be non-zero; pitch must cover one row when height > 1)")]
    MemsetInvalidDimensions {
        rank: RankId,
        graph: String,
        record: usize,
        name: String,
    },

    #[error("rank {rank} graph {graph:?} record {record}: memset range {offset}+{bytes} exceeds allocation {name:?} extent {extent}")]
    MemsetOutOfRange {
        rank: RankId,
        graph: String,
        record: usize,
        name: String,
        offset: u64,
        bytes: u64,
        extent: u64,
    },

    #[error("rank {rank} graph {graph:?}: duplicate graph name {name:?}")]
    DuplicateGraph {
        rank: RankId,
        graph: String,
        name: String,
    },

    #[error("rank {rank} graph {graph:?}: speculative graph name {name:?} is not ABI6 speculative{{batch}}x{{width}}[p{{packed}}]")]
    SpeculativeName {
        rank: RankId,
        graph: String,
        name: String,
    },

    #[error("rank {rank} graph {graph:?}: graph set/ladder mismatch: {detail}")]
    GraphSetMismatch {
        rank: RankId,
        graph: String,
        detail: String,
    },

    #[error("rank {rank}: graph {graph:?} belongs to rank {graph_rank}, not the lowering context's rank {context_rank}")]
    RankMismatch {
        rank: RankId,
        graph: String,
        graph_rank: RankId,
        context_rank: RankId,
    },

    #[error("rank {rank}: payload-backed tensor {tensor:?} carries address {va:#x}; a TensorStorage::Payload view is not an allocation pointer")]
    PayloadTensorAddress {
        rank: RankId,
        tensor: String,
        va: u64,
    },
}

/// A record whose byte pattern is an edge with a default (`0`) endpoint, which
/// protobuf omits. The same bytes occur as an opaque meta record in other
/// packages, so the *signed* record census decides which reading is right.
fn ambiguous_edge(body: &[u8]) -> Option<Edge> {
    let mut mask: u8 = 0;
    let mut has_other = false;
    let mut all_varint = true;
    let mut f1: Option<crate::pb::Field<'_>> = None;
    let mut f2: Option<crate::pb::Field<'_>> = None;
    let mut f3: Option<crate::pb::Field<'_>> = None;
    for field in crate::pb::iter_fields(body) {
        let field = field.ok()?;
        if field.wire != 0 {
            all_varint = false;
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
            _ => has_other = true,
        }
    }
    if has_other {
        return None;
    }
    match mask {
        0b0000_1100 if f2.is_some_and(|f| f.wire == 0) => {
            let bytes = f3.and_then(|f| f.as_bytes())?;
            let mut tag = [0u8; 8];
            let copy = bytes.len().min(8);
            tag[..copy].copy_from_slice(&bytes[..copy]);
            Some(Edge {
                from: 0,
                to: f2.and_then(|f| f.as_u64()).unwrap_or(0),
                tag,
            })
        }
        0b0000_0110 if all_varint => Some(Edge {
            from: f1.and_then(|f| f.as_u64()).unwrap_or(0),
            to: f2.and_then(|f| f.as_u64()).unwrap_or(0),
            tag: [0u8; 8],
        }),
        _ => None,
    }
}

fn record_census_matches(graph: &Graph, non_edge: u64, edge: u64) -> bool {
    let (nodes, edges, binds, meta) = graph.counts();
    (nodes + binds + meta) as u64 == non_edge && edges as u64 == edge
}

/// Reclassify an ambiguous `[2,3]`/`[1,2]` meta record as an edge when, and only
/// when, that makes the decoded census equal the signed one.
///
/// DSV41's init graph starts with `0 -> 1`, encoded without the default `from`
/// field; its signed row counts it as an edge. The same bytes are an opaque meta
/// record in the gb202 vision graph, whose signed row counts it as meta. The
/// signed census is the only disambiguator, so it decides; if no conversion
/// reaches the signed counts the graph is left untouched and
/// [`validate_record_counts`] reports the refusal.
fn reconcile_record_types(graph: &mut Graph, non_edge: u64, edge: u64) -> bool {
    if record_census_matches(graph, non_edge, edge) {
        return true;
    }
    let candidates: Vec<(usize, Edge)> = graph
        .records
        .iter()
        .enumerate()
        .filter_map(|(index, record)| match record {
            Record::Meta(body) => ambiguous_edge(body).map(|parsed| (index, parsed)),
            _ => None,
        })
        .collect();
    if candidates.is_empty() {
        return false;
    }
    // One ambiguous record is the common case; try a single conversion first
    // without cloning the whole graph.
    for (index, parsed_edge) in &candidates {
        let prev = std::mem::replace(
            &mut graph.records[*index],
            Record::Edge(parsed_edge.clone()),
        );
        if record_census_matches(graph, non_edge, edge) {
            return true;
        }
        graph.records[*index] = prev;
    }
    // Then all of them (a graph may carry several default-endpoint edges).
    let mut saved: Vec<(usize, Record)> = Vec::with_capacity(candidates.len());
    for (index, parsed_edge) in candidates {
        let prev = std::mem::replace(&mut graph.records[index], Record::Edge(parsed_edge));
        saved.push((index, prev));
    }
    if record_census_matches(graph, non_edge, edge) {
        return true;
    }
    for (index, prev) in saved {
        graph.records[index] = prev;
    }
    false
}

/// Compact-arena counterpart to [`reconcile_record_types`], preserving exact
/// single-candidate-then-all conversion rules and stream-order `edges()`.
fn reconcile_compact_record_types(graph: &mut CompactGraph, non_edge: u64, edge: u64) -> bool {
    let (n, e, b, m) = graph.counts();
    let cur_non_edge = (n + b + m) as u64;
    let cur_edge = e as u64;
    if cur_non_edge == non_edge && cur_edge == edge {
        return true;
    }
    if graph.live_meta_count() == 0 {
        return false;
    }
    let candidates: Vec<(usize, Edge)> = graph
        .records
        .iter()
        .enumerate()
        .filter_map(|(index, &record)| match record {
            CompactRecord::Meta(meta_idx) => {
                ambiguous_edge(graph.meta_bytes(meta_idx)).map(|parsed| (index, parsed))
            }
            _ => None,
        })
        .collect();
    if candidates.is_empty() {
        return false;
    }
    // Single-conversion match: moving one Meta to Edge shifts counts by (-1, +1).
    if cur_non_edge.checked_sub(1) == Some(non_edge) && cur_edge.checked_add(1) == Some(edge) {
        let (index, parsed_edge) = candidates.into_iter().next().expect("non-empty candidates");
        graph.reclassify_meta_as_edge(index, parsed_edge);
        graph.rebuild_edge_order();
        return true;
    }
    // All-candidates conversion: moving K Metas shifts counts by (-K, +K).
    let k = candidates.len() as u64;
    if cur_non_edge.checked_sub(k) == Some(non_edge) && cur_edge.checked_add(k) == Some(edge) {
        for (index, parsed_edge) in candidates {
            graph.reclassify_meta_as_edge(index, parsed_edge);
        }
        graph.rebuild_edge_order();
        return true;
    }
    false
}

/// Precomputed per-rank validation and VA-audit tables reused across a batch of
/// [`RankGraph`]s.
///
/// Building a [`LowerPlan`] validates `context.tensors` once, indexes
/// `context.directory.devices` once for bind/memset checks, and builds the
/// merged mapped/reservation VA interval tables once. Every [`Self::lower`]
/// call is immutable (`Send + Sync`) and returns byte-identical graphs and
/// [`OwnArgumentAudit`] receipts to [`lower_graph`].
pub struct LowerPlan<'a> {
    rank: RankId,
    directory: &'a Directory,
    device_extents: HashMap<&'a str, u64>,
    mapped_intervals: VaIntervals,
    reservation_intervals: VaIntervals,
}

impl<'a> LowerPlan<'a> {
    /// Validate the rank's tensor views and precompute the reusable device and
    /// VA-interval tables for all graphs belonging to `context.rank`.
    pub fn new(context: &LowerContext<'a>) -> Result<Self, RankGraphError> {
        validate_rank_tensors(context.rank, context.tensors)?;
        let device_extents = build_device_extents(context.directory);
        let (mapped_intervals, reservation_intervals) = build_audit_intervals(context);
        Ok(Self {
            rank: context.rank,
            directory: context.directory,
            device_extents,
            mapped_intervals,
            reservation_intervals,
        })
    }

    /// Parse, validate and audit one graph using the precomputed rank tables.
    pub fn lower(&self, graph: &RankGraph) -> Result<LoweredGraph, RankGraphError> {
        self.lower_with_workers(graph, usize::MAX)
    }

    /// Parse, validate and audit one graph while capping inner parser worker
    /// threads to `parse_workers`.
    pub fn lower_with_workers(
        &self,
        graph: &RankGraph,
        parse_workers: usize,
    ) -> Result<LoweredGraph, RankGraphError> {
        if graph.rank != self.rank {
            return Err(RankGraphError::RankMismatch {
                rank: self.rank,
                graph: graph.name.clone(),
                graph_rank: graph.rank,
                context_rank: self.rank,
            });
        }
        let mut parsed = graph.parse_with_workers(parse_workers)?;
        reconcile_record_types(
            &mut parsed,
            graph.row.non_edge_records,
            graph.row.edge_records,
        );
        validate_record_counts(graph, &parsed)?;
        validate_catalog(graph, &parsed, self.directory)?;
        validate_binds_and_memsets_with_extents(graph, &parsed, &self.device_extents)?;
        validate_speculative_graph(graph)?;
        let audit =
            audit_own_arguments(&parsed, &self.mapped_intervals, &self.reservation_intervals);
        Ok(LoweredGraph {
            rank: graph.rank,
            name: graph.name.clone(),
            record_counts: parsed.counts(),
            graph: parsed,
            own_audit: audit,
        })
    }

    /// Single-pass fused parse, structural validation, and whole-argument audit
    /// into a flat-arena [`CompactGraph`], eliminating per-argument heap
    /// allocations and six redundant full-graph record walks while preserving
    /// exact error precedence and bit-identical [`OwnArgumentAudit`] (within
    /// [`CompactGraph`]'s `u32::MAX` slab-count and 4 GiB arg/slot bounds).
    pub fn lower_compact(&self, graph: &RankGraph) -> Result<LoweredCompactGraph, RankGraphError> {
        if graph.rank != self.rank {
            return Err(RankGraphError::RankMismatch {
                rank: self.rank,
                graph: graph.name.clone(),
                graph_rank: graph.rank,
                context_rank: self.rank,
            });
        }
        struct FusedLowerVisitor<'g, 'p> {
            graph: &'g RankGraph,
            directory: &'p Directory,
            device_extents: &'p HashMap<&'p str, u64>,
            mapped_intervals: &'p VaIntervals,
            reservation_intervals: &'p VaIntervals,
            first_catalog_err: Option<RankGraphError>,
            first_bind_err: Option<RankGraphError>,
            audit: OwnArgumentAudit,
        }
        impl CompactGraphVisitor for FusedLowerVisitor<'_, '_> {
            #[inline]
            fn on_node(&mut self, node_index: usize, catalog: u64) {
                if self.first_catalog_err.is_none() {
                    if let Err(err) =
                        validate_node_catalog(self.graph, node_index, catalog, self.directory)
                    {
                        self.first_catalog_err = Some(err);
                    }
                }
            }

            #[inline]
            fn on_node_arg_u64(&mut self, node_index: usize, arg_index: usize, value: u64) {
                audit_u64_arg(
                    value,
                    node_index,
                    arg_index,
                    self.mapped_intervals,
                    self.reservation_intervals,
                    &mut self.audit,
                );
            }

            fn on_bind(&mut self, record_index: usize, bind: &Bind) {
                if self.first_bind_err.is_none() {
                    if let Err(err) =
                        validate_bind_fields(self.graph, self.device_extents, record_index, bind)
                    {
                        self.first_bind_err = Some(err);
                    }
                }
            }

            fn on_memset(&mut self, record_index: usize, memset: &Memset) {
                if self.first_bind_err.is_none() {
                    if let Err(err) = validate_memset_fields(
                        self.graph,
                        self.device_extents,
                        record_index,
                        memset,
                    ) {
                        self.first_bind_err = Some(err);
                    }
                }
            }
        }

        let mut visitor = FusedLowerVisitor {
            graph,
            directory: self.directory,
            device_extents: &self.device_extents,
            mapped_intervals: &self.mapped_intervals,
            reservation_intervals: &self.reservation_intervals,
            first_catalog_err: None,
            first_bind_err: None,
            audit: OwnArgumentAudit::default(),
        };
        let mut parsed =
            CompactGraph::parse_with_visitor(&graph.bytes, &mut visitor).map_err(|error| {
                RankGraphError::GraphParse {
                    rank: graph.rank,
                    graph: graph.name.clone(),
                    detail: error.to_string(),
                }
            })?;
        reconcile_compact_record_types(
            &mut parsed,
            graph.row.non_edge_records,
            graph.row.edge_records,
        );
        let counts = parsed.counts();
        validate_record_counts_raw(graph, counts.0 + counts.2 + counts.3, counts.1)?;
        if let Some(err) = visitor.first_catalog_err {
            return Err(err);
        }
        if let Some(err) = visitor.first_bind_err {
            return Err(err);
        }
        validate_speculative_graph(graph)?;
        Ok(LoweredCompactGraph {
            rank: graph.rank,
            name: graph.name.clone(),
            record_counts: counts,
            graph: parsed,
            own_audit: visitor.audit,
        })
    }

    /// Lower a batch of graphs in parallel across available cores while
    /// preserving exact input order and per-graph error isolation.
    pub fn lower_batch(&self, graphs: &[RankGraph]) -> Vec<Result<LoweredGraph, RankGraphError>> {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(16);
        self.lower_batch_with_max_workers(graphs, cpus)
    }

    /// Lower a batch of graphs in parallel using at most `max_workers` worker
    /// threads, keeping total CPU concurrency bounded without inner parser
    /// oversubscription.
    pub fn lower_batch_with_max_workers(
        &self,
        graphs: &[RankGraph],
        max_workers: usize,
    ) -> Vec<Result<LoweredGraph, RankGraphError>> {
        if graphs.is_empty() {
            return Vec::new();
        }
        let budget = max_workers.max(1);
        if graphs.len() == 1 || budget == 1 {
            return graphs
                .iter()
                .map(|g| self.lower_with_workers(g, budget))
                .collect();
        }
        let workers = budget.min(graphs.len());
        let inner_workers = (budget / workers).max(1);
        let chunk = graphs.len().div_ceil(workers);
        let chunk_count = graphs.len().div_ceil(chunk);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk_count);
            let mut buckets: Vec<Option<Vec<Result<LoweredGraph, RankGraphError>>>> =
                (0..chunk_count).map(|_| None).collect();
            for (worker_idx, slice) in graphs.chunks(chunk).enumerate() {
                let run_chunk = move || -> Vec<Result<LoweredGraph, RankGraphError>> {
                    slice
                        .iter()
                        .map(|g| self.lower_with_workers(g, inner_workers))
                        .collect()
                };
                match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                    Ok(handle) => handles.push((worker_idx, slice, handle)),
                    Err(_) => buckets[worker_idx] = Some(run_chunk()),
                }
            }
            for (worker_idx, slice, handle) in handles {
                let chunk_res = handle.join().unwrap_or_else(|_| {
                    slice
                        .iter()
                        .map(|g| {
                            Err(RankGraphError::GraphParse {
                                rank: g.rank,
                                graph: g.name.clone(),
                                detail: "graph lower worker panicked".into(),
                            })
                        })
                        .collect()
                });
                buckets[worker_idx] = Some(chunk_res);
            }
            buckets.into_iter().flatten().flatten().collect()
        })
    }

    /// Stream-validate one rank graph, compute its exact [`OwnArgumentAudit`],
    /// and materialize only kernel nodes whose catalog index is marked `true`
    /// in `selected_catalog`.
    pub fn extract_selected_nodes(
        &self,
        graph: &RankGraph,
        selected_catalog: &[bool],
    ) -> Result<SelectedRankGraph, RankGraphError> {
        if graph.rank != self.rank {
            return Err(RankGraphError::RankMismatch {
                rank: self.rank,
                graph: graph.name.clone(),
                graph_rank: graph.rank,
                context_rank: self.rank,
            });
        }
        let blob = &graph.bytes;
        let mut nodes = 0usize;
        let mut edges = 0usize;
        let mut binds = 0usize;
        let mut metas = 0usize;
        let mut has_meta_record = false;
        let mut record_index = 0usize;
        let mut first_catalog_err: Option<RankGraphError> = None;
        let mut first_bind_err: Option<RankGraphError> = None;
        let mut audit = OwnArgumentAudit::default();
        let mut selected_nodes: Vec<(usize, crate::Node)> = Vec::new();

        let parse_err = |e: crate::Error| RankGraphError::GraphParse {
            rank: graph.rank,
            graph: graph.name.clone(),
            detail: e.to_string(),
        };

        let mut off = 0usize;
        while off + 4 <= blob.len() {
            let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
            if n == 0 || off + 4 + n > blob.len() {
                return Err(parse_err(crate::Error::Graph(format!(
                    "bad record length {n} at byte {off} (remaining {})",
                    blob.len() - off
                ))));
            }
            let end = off + 4 + n;
            let body = &blob[off + 4..end];
            let mut handled = false;

            // Fast path 1: canonical Edge `{ 1: from, 2: to, 3: 8-byte tag }`.
            if body.first() == Some(&0x08) {
                let mut p = 1usize;
                if crate::pb::read_varint(body, &mut p).is_ok() && body.get(p) == Some(&0x10) {
                    p += 1;
                    if crate::pb::read_varint(body, &mut p).is_ok()
                        && body.len() == p + 10
                        && body[p] == 0x1a
                        && body[p + 1] == 0x08
                    {
                        edges += 1;
                        record_index += 1;
                        handled = true;
                    }
                }
            }

            // Fast path 2: canonical non-selected Node wrapper `{ 1: NodeMsg }`.
            if !handled && body.first() == Some(&0x0a) {
                let mut p = 1usize;
                if let Ok(node_len) = crate::pb::read_varint(body, &mut p) {
                    if usize::try_from(node_len)
                        .ok()
                        .is_some_and(|len| p + len == body.len())
                        && scan_unselected_rank_node(
                            &body[p..],
                            graph,
                            nodes,
                            self.directory,
                            selected_catalog,
                            &self.mapped_intervals,
                            &self.reservation_intervals,
                            &mut first_catalog_err,
                            &mut audit,
                        )
                        .map_err(&parse_err)?
                    {
                        nodes += 1;
                        record_index += 1;
                        handled = true;
                    }
                }
            }

            if !handled {
                let rec_graph = Graph::parse(&blob[off..end]).map_err(&parse_err)?;
                for rec in rec_graph.records {
                    match rec {
                        Record::Node(node) => {
                            if first_catalog_err.is_none() {
                                if let Err(err) = validate_node_catalog(
                                    graph,
                                    nodes,
                                    node.catalog,
                                    self.directory,
                                ) {
                                    first_catalog_err = Some(err);
                                }
                            }
                            audit_parsed_node(
                                &node,
                                nodes,
                                &self.mapped_intervals,
                                &self.reservation_intervals,
                                &mut audit,
                            );
                            if usize::try_from(node.catalog)
                                .ok()
                                .and_then(|idx| selected_catalog.get(idx).copied())
                                .unwrap_or(false)
                            {
                                selected_nodes.push((nodes, node));
                            }
                            nodes += 1;
                        }
                        Record::Edge(_) => edges += 1,
                        Record::Bind(_) => {
                            if first_bind_err.is_none() {
                                if let Err(err) = validate_bind_or_memset_record(
                                    graph,
                                    &self.device_extents,
                                    record_index,
                                    &rec,
                                ) {
                                    first_bind_err = Some(err);
                                }
                            }
                            binds += 1;
                        }
                        Record::Memset(_) => {
                            if first_bind_err.is_none() {
                                if let Err(err) = validate_bind_or_memset_record(
                                    graph,
                                    &self.device_extents,
                                    record_index,
                                    &rec,
                                ) {
                                    first_bind_err = Some(err);
                                }
                            }
                            metas += 1;
                        }
                        Record::EventWait(_) => metas += 1,
                        Record::Meta(_) => {
                            has_meta_record = true;
                            metas += 1;
                        }
                    }
                    record_index += 1;
                }
            }
            off = end;
        }
        if off != blob.len() {
            return Err(parse_err(crate::Error::Graph(format!(
                "{} trailing bytes after last record",
                blob.len() - off
            ))));
        }

        let non_edge = nodes + binds + metas;
        if (graph.row.non_edge_records != non_edge as u64 || graph.row.edge_records != edges as u64)
            && has_meta_record
        {
            // Fall back to full lowering so ambiguous default-endpoint `Meta`
            // records undergo `reconcile_record_types` identically.
            let lowered = self.lower_with_workers(graph, 1)?;
            let fallback_selected = lowered
                .graph
                .nodes()
                .enumerate()
                .filter(|(_, node)| {
                    usize::try_from(node.catalog)
                        .ok()
                        .and_then(|idx| selected_catalog.get(idx).copied())
                        .unwrap_or(false)
                })
                .map(|(idx, node)| (idx, node.clone()))
                .collect();
            return Ok(SelectedRankGraph {
                rank: lowered.rank,
                name: lowered.name,
                selected_nodes: fallback_selected,
                own_audit: lowered.own_audit,
            });
        }
        validate_record_counts_raw(graph, non_edge, edges)?;
        if let Some(err) = first_catalog_err {
            return Err(err);
        }
        if let Some(err) = first_bind_err {
            return Err(err);
        }
        validate_speculative_graph(graph)?;
        Ok(SelectedRankGraph {
            rank: graph.rank,
            name: graph.name.clone(),
            selected_nodes,
            own_audit: audit,
        })
    }

    /// Parallel batch version of [`Self::extract_selected_nodes`], preserving
    /// exact input order and per-graph error isolation.
    pub fn extract_selected_nodes_batch(
        &self,
        graphs: &[RankGraph],
        selected_catalog: &[bool],
        max_workers: usize,
    ) -> Vec<Result<SelectedRankGraph, RankGraphError>> {
        if graphs.is_empty() {
            return Vec::new();
        }
        let workers = max_workers.max(1).min(graphs.len());
        if workers <= 1 {
            return graphs
                .iter()
                .map(|g| self.extract_selected_nodes(g, selected_catalog))
                .collect();
        }
        let chunk = graphs.len().div_ceil(workers);
        let chunk_count = graphs.len().div_ceil(chunk);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk_count);
            let mut buckets: Vec<Option<Vec<Result<SelectedRankGraph, RankGraphError>>>> =
                (0..chunk_count).map(|_| None).collect();
            for (worker_idx, slice) in graphs.chunks(chunk).enumerate() {
                let run_chunk = move || -> Vec<Result<SelectedRankGraph, RankGraphError>> {
                    slice
                        .iter()
                        .map(|g| self.extract_selected_nodes(g, selected_catalog))
                        .collect()
                };
                match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                    Ok(handle) => handles.push((worker_idx, slice, handle)),
                    Err(_) => buckets[worker_idx] = Some(run_chunk()),
                }
            }
            for (worker_idx, slice, handle) in handles {
                let chunk_res = handle.join().unwrap_or_else(|_| {
                    slice
                        .iter()
                        .map(|g| {
                            Err(RankGraphError::GraphParse {
                                rank: g.rank,
                                graph: g.name.clone(),
                                detail: "graph extract worker panicked".into(),
                            })
                        })
                        .collect()
                });
                buckets[worker_idx] = Some(chunk_res);
            }
            buckets.into_iter().flatten().flatten().collect()
        })
    }
}

/// Validate `graph` for `context.rank` and audit its arguments.
///
/// The returned graph is byte-identical to the signed blob: structural
/// validation runs, every eight-byte argument is audited
/// ([`OwnArgumentAudit`]), and nothing is rewritten. Every allocation is mapped
/// at its recorded VA in the one process and peer memory is read at the owner's
/// VA, so no argument word needs resolving.
pub fn lower_graph(
    graph: &RankGraph,
    context: &LowerContext<'_>,
) -> Result<LoweredGraph, RankGraphError> {
    if graph.rank != context.rank {
        return Err(RankGraphError::RankMismatch {
            rank: context.rank,
            graph: graph.name.clone(),
            graph_rank: graph.rank,
            context_rank: context.rank,
        });
    }
    validate_rank_tensors(context.rank, context.tensors)?;

    let mut parsed = graph.parse()?;
    reconcile_record_types(
        &mut parsed,
        graph.row.non_edge_records,
        graph.row.edge_records,
    );
    validate_record_counts(graph, &parsed)?;
    validate_catalog(graph, &parsed, context.directory)?;
    validate_binds_and_memsets(graph, &parsed, context.directory)?;
    validate_speculative_graph(graph)?;

    // Runtime-sized planes (the KV cache and the continuation pool) are
    // declared at size 0; their extent lives in the rank schedule. Build merged
    // sorted VA interval tables directly over the borrowed directories and
    // schedule without cloning either `Directory`.
    let (mapped_intervals, reservation_intervals) = build_audit_intervals(context);

    // The rank's own signed argument bytes are the ones the official runtime
    // hands the driver once every allocation is mapped at its recorded VA. No
    // word is scanned, resolved or rewritten here, so a by-value block cannot
    // be mistaken for a pointer table. A recorded rank-0 pointer is left naming
    // rank 0's mapped allocation, exactly as the reference runtime leaves it.
    // The validations above are structural (record census, catalog, binds,
    // memsets, speculative ladder), so a malformed graph is still refused. The
    // audit reads whole eight-byte arguments only: it counts address-like words
    // that no mapped allocation covers and never changes a byte.
    let audit = audit_own_arguments(&parsed, &mapped_intervals, &reservation_intervals);
    Ok(LoweredGraph {
        rank: graph.rank,
        name: graph.name.clone(),
        record_counts: parsed.counts(),
        graph: parsed,
        own_audit: audit,
    })
}

/// Build the merged VA interval tables for mapped allocations (this rank's
/// devices, rank 0's devices, scheduled extents, and scheduled PEER mappings)
/// and for declared VA reservations across both directories.
fn build_audit_intervals(context: &LowerContext<'_>) -> (VaIntervals, VaIntervals) {
    let mut scheduled: HashMap<&str, u64> = HashMap::new();
    let mut mapped_ranges =
        Vec::with_capacity(context.directory.devices.len() + context.rank_zero.devices.len() + 32);
    for step in &context.schedule.steps {
        match step {
            ScheduleStep::Allocate { allocation } => {
                scheduled
                    .entry(allocation.name.as_str())
                    .or_insert(allocation.bytes);
            }
            ScheduleStep::MapPeer { allocation } => {
                scheduled
                    .entry(allocation.name.as_str())
                    .or_insert(allocation.bytes);
                if allocation.bytes != 0 {
                    mapped_ranges.push((
                        allocation.va,
                        allocation.va.saturating_add(allocation.bytes - 1),
                    ));
                }
            }
            ScheduleStep::Reserve { .. }
            | ScheduleStep::View { .. }
            | ScheduleStep::ViewPayload { .. } => {}
        }
    }
    for device in context
        .directory
        .devices
        .iter()
        .chain(context.rank_zero.devices.iter())
    {
        if device.va == 0 {
            continue;
        }
        let scheduled_bytes = scheduled.get(device.name.as_str()).copied().unwrap_or(0);
        let extent = device_extent(device).max(scheduled_bytes);
        if extent != 0 {
            mapped_ranges.push((device.va, device.va.saturating_add(extent - 1)));
        }
    }
    let mut res_ranges = Vec::with_capacity(
        context.directory.reservations.len() + context.rank_zero.reservations.len(),
    );
    for reservation in context
        .directory
        .reservations
        .iter()
        .chain(context.rank_zero.reservations.iter())
    {
        if reservation.size != 0 {
            let end = reservation.base.saturating_add(reservation.size);
            if end > reservation.base {
                res_ranges.push((reservation.base, end - 1));
            }
        }
    }
    (
        VaIntervals::from_inclusive(mapped_ranges),
        VaIntervals::from_inclusive(res_ranges),
    )
}

fn audit_u64_arg(
    value: u64,
    node_index: usize,
    arg_index: usize,
    mapped_intervals: &VaIntervals,
    reservation_intervals: &VaIntervals,
    audit: &mut OwnArgumentAudit,
) {
    audit.eight_byte_arguments += 1;
    if mapped_intervals.contains(value) {
        audit.mapped += 1;
    } else if reservation_intervals.contains(value) {
        audit.unmapped.push(OwnUnmappedArgument {
            node: node_index,
            arg: arg_index,
            value,
        });
    } else {
        audit.outside_reservations += 1;
    }
}

fn audit_parsed_node(
    node: &crate::Node,
    node_index: usize,
    mapped_intervals: &VaIntervals,
    reservation_intervals: &VaIntervals,
    audit: &mut OwnArgumentAudit,
) {
    for (arg_index, arg) in node.args.iter().enumerate() {
        if arg.len() != 8 {
            continue;
        }
        let value = u64::from_le_bytes(arg.as_slice().try_into().expect("8 bytes"));
        audit_u64_arg(
            value,
            node_index,
            arg_index,
            mapped_intervals,
            reservation_intervals,
            audit,
        );
    }
}

fn scan_dims_wire(bytes: &[u8]) -> crate::Result<()> {
    let mut i = 0usize;
    let mut k = 0usize;
    while i < bytes.len() && k < 3 {
        let _ = crate::pb::read_varint(bytes, &mut i)?;
        k += 1;
    }
    Ok(())
}

fn scan_node_arg_u64(buf: &[u8]) -> crate::Result<Option<u64>> {
    if buf.len() >= 2 && buf[0] == 0x0a {
        let b1 = buf[1];
        if b1 < 0x80 && 2 + usize::from(b1) == buf.len() {
            return Ok((b1 == 8).then(|| u64::from_le_bytes(buf[2..10].try_into().unwrap())));
        }
    }
    let mut f1: Option<crate::pb::Val<'_>> = None;
    for field in crate::pb::iter_fields(buf) {
        let field = field?;
        if f1.is_none() && field.num == 1 {
            f1 = Some(field.value);
        }
    }
    Ok(match f1 {
        Some(crate::pb::Val::Bytes(b)) if b.len() == 8 => {
            Some(u64::from_le_bytes(b.try_into().unwrap()))
        }
        Some(crate::pb::Val::Varint(v)) => Some(v),
        _ => None,
    })
}

/// Zero-allocation streaming scan of a canonical non-selected `NodeMsg`.
/// Returns `Ok(false)` (leaving `audit` and `first_catalog_err` untouched) if
/// the node's catalog is marked `true` in `selected_catalog` or if field 5
/// precedes field 1, so the caller delegates that single record to
/// `Graph::parse`.
#[allow(clippy::too_many_arguments)]
fn scan_unselected_rank_node(
    buf: &[u8],
    graph: &RankGraph,
    node_index: usize,
    directory: &Directory,
    selected_catalog: &[bool],
    mapped_intervals: &VaIntervals,
    reservation_intervals: &VaIntervals,
    first_catalog_err: &mut Option<RankGraphError>,
    audit: &mut OwnArgumentAudit,
) -> crate::Result<bool> {
    let mut seen_catalog = false;
    let mut catalog = 0u64;
    let mut seen_grid = false;
    let mut grid: &[u8] = &[];
    let mut seen_block = false;
    let mut block: &[u8] = &[];
    let mut arg_index = 0usize;
    for field in crate::pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if !seen_catalog => {
                seen_catalog = true;
                catalog = field.as_u64().unwrap_or(0);
                if usize::try_from(catalog)
                    .ok()
                    .and_then(|idx| selected_catalog.get(idx).copied())
                    .unwrap_or(false)
                {
                    return Ok(false);
                }
            }
            2 if !seen_grid => {
                seen_grid = true;
                if let Some(b) = field.as_bytes() {
                    grid = b;
                }
            }
            3 if !seen_block => {
                seen_block = true;
                if let Some(b) = field.as_bytes() {
                    block = b;
                }
            }
            5 => {
                if let crate::pb::Val::Bytes(b) = field.value {
                    if !seen_catalog {
                        return Ok(false);
                    }
                    if let Some(value) = scan_node_arg_u64(b)? {
                        audit_u64_arg(
                            value,
                            node_index,
                            arg_index,
                            mapped_intervals,
                            reservation_intervals,
                            audit,
                        );
                    }
                    arg_index += 1;
                }
            }
            6 => {
                if let crate::pb::Val::Bytes(b) = field.value {
                    for sf in crate::pb::iter_fields(b) {
                        let _ = sf?;
                    }
                }
            }
            _ => {}
        }
    }
    if !seen_catalog && selected_catalog.first().copied().unwrap_or(false) {
        return Ok(false);
    }
    if !grid.is_empty() {
        scan_dims_wire(grid)?;
    }
    if !block.is_empty() {
        scan_dims_wire(block)?;
    }
    if first_catalog_err.is_none() {
        if let Err(err) = validate_node_catalog(graph, node_index, catalog, directory) {
            *first_catalog_err = Some(err);
        }
    }
    Ok(true)
}

/// Count the eight-byte arguments of `graph` that look like addresses, and
/// report those no mapped allocation covers.
///
/// This is the read-only safety net the #375 approval asked for: one
/// whole-argument pass, no by-value scanning, no rewrite. An argument is
/// address-like when it lies inside this rank's or rank 0's declared VA
/// reservation; it is mapped when it lies inside this rank's allocations, rank
/// 0's allocations, or one of the schedule's PEER mappings. Everything else is
/// a packed scalar.
fn audit_own_arguments(
    graph: &Graph,
    mapped_intervals: &VaIntervals,
    reservation_intervals: &VaIntervals,
) -> OwnArgumentAudit {
    let mut audit = OwnArgumentAudit::default();
    let mut node_index = 0usize;
    for record in &graph.records {
        let Record::Node(node) = record else {
            continue;
        };
        audit_parsed_node(
            node,
            node_index,
            mapped_intervals,
            reservation_intervals,
            &mut audit,
        );
        node_index += 1;
    }
    audit
}

/// Refuse a payload-backed tensor that claims an address.
///
/// `TensorStorage::Payload` names a slice of the authenticated synthetic image,
/// not an allocation. Treating its optional `va` as an allocation pointer would
/// lower rank-0 addresses into a region no device mapping owns.
pub fn validate_rank_tensors(
    rank: RankId,
    tensors: &[RankTensorView],
) -> Result<(), RankGraphError> {
    for tensor in tensors {
        if matches!(tensor.storage, TensorStorage::Payload { .. }) {
            if let Some(va) = tensor.va {
                return Err(RankGraphError::PayloadTensorAddress {
                    rank,
                    tensor: tensor.name.clone(),
                    va: va.base,
                });
            }
        }
    }
    Ok(())
}

/// Validate the rank's graph set, ABI5 bindings and speculative ladder.
///
/// `bindings` is the ABI5 `RankBody.graphs` catalog when the carrier has one.
/// `speculation` is the rank's signed speculative declaration. Both are
/// optional so the same check applies to format-4/6 graphs:
///
/// * duplicate graph names are refused;
/// * every signed binding must name a directory graph, and every directory
///   graph must have a signed binding (when `bindings` is present);
/// * every speculative graph name parses with [`SpecGraph::from_name`], which
///   is also where ABI6 packed names (`speculative2x3p5`) are accepted;
/// * every speculative graph is declared by the rank's speculative binding,
///   and its width is either the fixed width or one of the declared ladder
///   widths.
pub fn validate_graph_set(
    rank: RankId,
    graphs: &[RankGraph],
    bindings: Option<&[RankGraphBinding]>,
    speculation: Option<&RankSpeculationBinding>,
) -> Result<(), RankGraphError> {
    let mut by_name: HashMap<&str, &RankGraph> = HashMap::with_capacity(graphs.len());
    for graph in graphs {
        if graph.rank != rank {
            return Err(RankGraphError::RankMismatch {
                rank,
                graph: graph.name.clone(),
                graph_rank: graph.rank,
                context_rank: rank,
            });
        }
        if graph.name.is_empty() {
            return Err(RankGraphError::GraphSetMismatch {
                rank,
                graph: graph.name.clone(),
                detail: "an empty graph name never selects a signed graph".into(),
            });
        }
        if by_name.insert(graph.name.as_str(), graph).is_some() {
            return Err(RankGraphError::DuplicateGraph {
                rank,
                graph: graph.name.clone(),
                name: graph.name.clone(),
            });
        }
        validate_speculative_graph(graph)?;
    }

    if let Some(bindings) = bindings {
        let mut bound: HashSet<&str> = HashSet::with_capacity(bindings.len());
        for binding in bindings {
            if !bound.insert(binding.name.as_str()) {
                return Err(RankGraphError::DuplicateGraph {
                    rank,
                    graph: binding.name.clone(),
                    name: binding.name.clone(),
                });
            }
            if !by_name.contains_key(binding.name.as_str()) {
                return Err(RankGraphError::GraphSetMismatch {
                    rank,
                    graph: binding.name.clone(),
                    detail: format!(
                        "the signed binding names {:?}, which is not in rank {rank}'s directory graph table",
                        binding.name
                    ),
                });
            }
        }
        for graph in graphs {
            if !bound.contains(graph.name.as_str()) {
                return Err(RankGraphError::GraphSetMismatch {
                    rank,
                    graph: graph.name.clone(),
                    detail: format!(
                        "the signed directory graph {:?} has no RankBody.graphs binding",
                        graph.name
                    ),
                });
            }
        }
    }

    let spec_graphs: Vec<&RankGraph> = graphs
        .iter()
        .filter(|graph| is_speculative(graph))
        .collect();
    if let Some(speculation) = speculation {
        let mut declared_spec: HashSet<&str> = HashSet::with_capacity(speculation.graphs.len());
        for name in &speculation.graphs {
            let Some(&graph) = by_name.get(name.as_str()) else {
                return Err(RankGraphError::GraphSetMismatch {
                    rank,
                    graph: name.clone(),
                    detail: format!(
                        "the speculative binding declares {name:?}, which is not a rank graph"
                    ),
                });
            };
            if !is_speculative(graph) {
                return Err(RankGraphError::GraphSetMismatch {
                    rank,
                    graph: name.clone(),
                    detail: format!(
                        "the speculative binding declares {name:?}, which is not a speculative graph"
                    ),
                });
            }
            declared_spec.insert(name.as_str());
        }
        for graph in &spec_graphs {
            if !declared_spec.contains(graph.name.as_str()) {
                return Err(RankGraphError::GraphSetMismatch {
                    rank,
                    graph: graph.name.clone(),
                    detail: format!(
                        "speculative graph {:?} is not declared by the rank's speculative binding",
                        graph.name
                    ),
                });
            }
            let logical = crate::strip_logical_decode_graph_prefix(&graph.name);
            let (_, spec) = SpecGraph::from_any_name(logical).ok_or_else(|| {
                RankGraphError::SpeculativeName {
                    rank,
                    graph: graph.name.clone(),
                    name: graph.name.clone(),
                }
            })?;
            if let Some(fixed) = speculation.fixed_width {
                if spec.width as u64 != fixed {
                    return Err(RankGraphError::GraphSetMismatch {
                        rank,
                        graph: graph.name.clone(),
                        detail: format!(
                            "ladder mismatch: fixed width is {fixed}, graph {:?} verifies {} tokens",
                            graph.name, spec.width
                        ),
                    });
                }
            } else if !speculation.widths.is_empty()
                && !speculation.widths.contains(&(spec.width as u64))
            {
                return Err(RankGraphError::GraphSetMismatch {
                    rank,
                    graph: graph.name.clone(),
                    detail: format!(
                        "ladder mismatch: graph {:?} verifies {} tokens, not one of {:?}",
                        graph.name, spec.width, speculation.widths
                    ),
                });
            }
        }
    }

    Ok(())
}

fn validate_speculative_graph(graph: &RankGraph) -> Result<(), RankGraphError> {
    if !is_speculative(graph) {
        return Ok(());
    }
    let logical = crate::strip_logical_decode_graph_prefix(&graph.name);
    if SpecGraph::from_any_name(logical).is_none() {
        return Err(RankGraphError::SpeculativeName {
            rank: graph.rank,
            graph: graph.name.clone(),
            name: graph.name.clone(),
        });
    }
    Ok(())
}

fn is_speculative(graph: &RankGraph) -> bool {
    let logical = crate::strip_logical_decode_graph_prefix(&graph.name);
    crate::mtp::is_any_speculative_name(logical)
        || graph
            .binding
            .as_ref()
            .is_some_and(|binding| binding.kind == "speculative")
}

fn validate_record_counts(graph: &RankGraph, parsed: &Graph) -> Result<(), RankGraphError> {
    let (nodes, edges, binds, metas) = parsed.counts();
    validate_record_counts_raw(graph, nodes + binds + metas, edges)
}

fn validate_record_counts_raw(
    graph: &RankGraph,
    non_edge: usize,
    edges: usize,
) -> Result<(), RankGraphError> {
    if graph.row.non_edge_records != non_edge as u64 || graph.row.edge_records != edges as u64 {
        return Err(RankGraphError::RecordCount {
            rank: graph.rank,
            graph: graph.name.clone(),
            expected_non_edge: graph.row.non_edge_records,
            expected_edges: graph.row.edge_records,
            actual_non_edge: non_edge,
            actual_edges: edges,
        });
    }
    if let Some(binding) = &graph.binding {
        if binding.node_count != non_edge as u64 || binding.edge_count != edges as u64 {
            return Err(RankGraphError::BindingCount {
                rank: graph.rank,
                graph: graph.name.clone(),
                expected_non_edge: binding.node_count,
                expected_edges: binding.edge_count,
                actual_non_edge: non_edge,
                actual_edges: edges,
            });
        }
    }
    Ok(())
}

fn validate_node_catalog(
    graph: &RankGraph,
    node: usize,
    catalog: u64,
    directory: &Directory,
) -> Result<(), RankGraphError> {
    let index = usize::try_from(catalog).map_err(|_| RankGraphError::CatalogIndex {
        rank: graph.rank,
        graph: graph.name.clone(),
        node,
        index: catalog,
        entries: directory.catalog.len(),
    })?;
    let Some(entry) = directory.catalog.get(index) else {
        return Err(RankGraphError::CatalogIndex {
            rank: graph.rank,
            graph: graph.name.clone(),
            node,
            index: catalog,
            entries: directory.catalog.len(),
        });
    };
    if entry.function.is_empty() {
        return Err(RankGraphError::CatalogEntry {
            rank: graph.rank,
            graph: graph.name.clone(),
            node,
            index,
        });
    }
    Ok(())
}

fn validate_catalog(
    graph: &RankGraph,
    parsed: &Graph,
    directory: &Directory,
) -> Result<(), RankGraphError> {
    for (node, record) in parsed.nodes().enumerate() {
        validate_node_catalog(graph, node, record.catalog, directory)?;
    }
    Ok(())
}

fn build_device_extents(directory: &Directory) -> HashMap<&str, u64> {
    let mut map = HashMap::with_capacity(directory.devices.len());
    for device in &directory.devices {
        // Preserve `Directory::device(name)` first-match semantics.
        map.entry(device.name.as_str())
            .or_insert_with(|| device_extent(device));
    }
    map
}

fn validate_binds_and_memsets(
    graph: &RankGraph,
    parsed: &Graph,
    directory: &Directory,
) -> Result<(), RankGraphError> {
    let mut extents: Option<HashMap<&str, u64>> = None;
    for (record_index, record) in parsed.records.iter().enumerate() {
        match record {
            Record::Bind(_) | Record::Memset(_) => {
                let map = extents.get_or_insert_with(|| build_device_extents(directory));
                validate_bind_or_memset_record(graph, map, record_index, record)?;
            }
            Record::Node(_) | Record::Edge(_) | Record::EventWait(_) | Record::Meta(_) => {}
        }
    }
    Ok(())
}

fn validate_binds_and_memsets_with_extents(
    graph: &RankGraph,
    parsed: &Graph,
    extents: &HashMap<&str, u64>,
) -> Result<(), RankGraphError> {
    for (record_index, record) in parsed.records.iter().enumerate() {
        validate_bind_or_memset_record(graph, extents, record_index, record)?;
    }
    Ok(())
}

fn validate_bind_fields(
    graph: &RankGraph,
    map: &HashMap<&str, u64>,
    record_index: usize,
    bind: &Bind,
) -> Result<(), RankGraphError> {
    validate_bind_side(
        graph,
        map,
        record_index,
        "source",
        &bind.src,
        bind.src_offset,
        bind.size,
    )?;
    validate_bind_side(
        graph,
        map,
        record_index,
        "destination",
        &bind.dst,
        bind.dst_offset,
        bind.size,
    )
}

fn validate_memset_fields(
    graph: &RankGraph,
    map: &HashMap<&str, u64>,
    record_index: usize,
    memset: &Memset,
) -> Result<(), RankGraphError> {
    let extent = map.get(memset.dst.as_str()).copied().ok_or_else(|| {
        RankGraphError::MemsetUnknownAllocation {
            rank: graph.rank,
            graph: graph.name.clone(),
            record: record_index,
            name: memset.dst.clone(),
        }
    })?;
    // The official extent: `(height-1)*pitch + width*element_size`
    // (`helios/src/runtime_package/format.rs:581-603`). A record
    // whose dimensions describe no write cannot be lowered.
    let bytes = memset.bytes();
    if bytes == 0 {
        return Err(RankGraphError::MemsetInvalidDimensions {
            rank: graph.rank,
            graph: graph.name.clone(),
            record: record_index,
            name: memset.dst.clone(),
        });
    }
    let end =
        memset
            .dst_offset
            .checked_add(bytes)
            .ok_or_else(|| RankGraphError::MemsetOutOfRange {
                rank: graph.rank,
                graph: graph.name.clone(),
                record: record_index,
                name: memset.dst.clone(),
                offset: memset.dst_offset,
                bytes,
                extent,
            })?;
    if end > extent {
        return Err(RankGraphError::MemsetOutOfRange {
            rank: graph.rank,
            graph: graph.name.clone(),
            record: record_index,
            name: memset.dst.clone(),
            offset: memset.dst_offset,
            bytes,
            extent,
        });
    }
    Ok(())
}

fn validate_bind_or_memset_record(
    graph: &RankGraph,
    map: &HashMap<&str, u64>,
    record_index: usize,
    record: &Record,
) -> Result<(), RankGraphError> {
    match record {
        Record::Bind(bind) => validate_bind_fields(graph, map, record_index, bind)?,
        Record::Memset(memset) => validate_memset_fields(graph, map, record_index, memset)?,
        // An event wait names an external event, not an allocation, so
        // there is no bind or memset destination to validate.
        Record::Node(_) | Record::Edge(_) | Record::EventWait(_) | Record::Meta(_) => {}
    }
    Ok(())
}

fn validate_bind_side(
    graph: &RankGraph,
    extents: &HashMap<&str, u64>,
    record: usize,
    side: &'static str,
    name: &str,
    offset: u64,
    bytes: u64,
) -> Result<(), RankGraphError> {
    let extent =
        extents
            .get(name)
            .copied()
            .ok_or_else(|| RankGraphError::BindUnknownAllocation {
                rank: graph.rank,
                graph: graph.name.clone(),
                record,
                side,
                name: name.to_string(),
            })?;
    let end = offset
        .checked_add(bytes)
        .ok_or_else(|| RankGraphError::BindOutOfRange {
            rank: graph.rank,
            graph: graph.name.clone(),
            record,
            side,
            name: name.to_string(),
            offset,
            bytes,
            extent,
        })?;
    if end > extent {
        return Err(RankGraphError::BindOutOfRange {
            rank: graph.rank,
            graph: graph.name.clone(),
            record,
            side,
            name: name.to_string(),
            offset,
            bytes,
            extent,
        });
    }
    Ok(())
}

fn device_extent(device: &Device) -> u64 {
    device.size.max(device.size2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Bind, Memset, Node, Record};
    use crate::manifest::{
        CatalogRow, CudaContext, FileRow, Footer, Memory, ModuleResource, Reservation,
        SchedulerLayout,
    };
    use crate::payload2::{RankGraphBinding, RankSpeculationBinding};
    use crate::rank::plan::{DeviceRange, VaRange};
    use crate::rank::schedule::ScheduleStep;

    fn device(name: &str, va: u64, bytes: u64, memory: Memory) -> Device {
        Device {
            name: name.into(),
            size: bytes,
            size2: 0,
            storage: String::new(),
            extents: Vec::new(),
            va,
            memory,
            relocations: 0,
        }
    }

    fn catalog() -> Vec<CatalogRow> {
        vec![CatalogRow {
            module: "ember".into(),
            function: "test_kernel".into(),
            kinds: vec![8, 8],
            attrs: Vec::new(),
        }]
    }

    fn directory(devices: Vec<Device>) -> Directory {
        Directory {
            magic: Vec::new(),
            reservations: Vec::<Reservation>::new(),
            scheduler: None::<SchedulerLayout>,
            context: CudaContext::default(),
            devices,
            modules: Vec::<ModuleResource>::new(),
            catalog: catalog(),
            graphs: Vec::new(),
            files: Vec::<FileRow>::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        }
    }

    fn node(args: Vec<Vec<u8>>) -> Record {
        Record::Node(Node {
            catalog: 0,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared: 0,
            args,
            slots: Vec::new(),
        })
    }

    fn u64_arg(value: u64) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    /// The 60-byte `cublasSplitKParams<float>` block exactly as the DSV41
    /// decode graphs carry it: fifteen little-endian u32 fields. `+0x20` is 1
    /// and `+0x24` is `rows * 384`, the per-split element stride the kernel
    /// consumes. The two are adjacent scalars, not a pointer.
    fn splitk_params(rows: u32, splits: u32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(60);
        for word in [
            1.0f32.to_bits(),
            0,
            384,
            rows,
            384,
            384,
            384,
            384,
            1,
            rows * 384,
            splits,
            0,
            0,
            0,
            1,
        ] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes
    }

    fn build_graph(records: Vec<Record>) -> Graph {
        Graph { records }
    }

    fn row(name: &str, graph: &Graph) -> GraphRow {
        let (nodes, edges, binds, meta) = graph.counts();
        GraphRow {
            name: name.into(),
            kind: 0,
            flags: None,
            file: "graph.bin".into(),
            non_edge_records: (nodes + binds + meta) as u64,
            edge_records: edges as u64,
            kernel_ids: Vec::new(),
        }
    }

    fn rank_graph(name: &str, graph: &Graph) -> RankGraph {
        RankGraph {
            rank: 1,
            name: name.into(),
            row: row(name, graph),
            binding: None,
            bytes: graph.encode(),
        }
    }

    fn empty_schedule(rank: RankId) -> RankSchedule {
        RankSchedule {
            rank,
            steps: Vec::new(),
        }
    }

    #[test]
    fn a_runtime_sized_plane_pointer_is_mapped_through_the_schedule_extent() {
        // Payload-2 KV planes are declared at size 0; the schedule carries the
        // mapped extent. Without that overlay every cache argument looks
        // unmapped to the audit.
        let target = directory(vec![device(
            "layer2.latent_page",
            0x9_0000_0000,
            0,
            Memory::Device,
        )]);
        let rank0 = directory(vec![device(
            "layer2.latent_page",
            0x8_0000_0000,
            0,
            Memory::Device,
        )]);
        let schedule = RankSchedule {
            rank: 1,
            steps: vec![ScheduleStep::Allocate {
                allocation: DeviceRange {
                    name: "layer2.latent_page".into(),
                    va: 0x9_0000_0000,
                    bytes: 0x1000,
                    memory: 0,
                },
            }],
        };
        // A rank-local cache pointer is mapped in this rank's allocation...
        let local = build_graph(vec![node(vec![u64_arg(0x9_0000_0100)])]);
        let local = rank_graph("prefill256", &local);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = local.lower(&context).expect("own validation");
        assert_eq!(lowered.own_audit.mapped, 1);
        assert_eq!(
            lowered.own_audit.unmapped_count(),
            0,
            "{}",
            lowered.own_audit.receipt()
        );
        // ...and rank 0's captured cache pointer is mapped in rank 0's copy of
        // the same runtime-sized plane, and passed through untouched.
        let captured = build_graph(vec![node(vec![u64_arg(0x8_0000_0100)])]);
        let captured = rank_graph("prefill256", &captured);
        let lowered = captured.lower(&context).expect("own validation");
        assert_eq!(lowered.own_audit.mapped, 1);
        assert_eq!(
            lowered.own_audit.unmapped_count(),
            0,
            "{}",
            lowered.own_audit.receipt()
        );
        let Record::Node(node) = &lowered.graph.records[0] else {
            panic!("node");
        };
        assert_eq!(node.args[0], u64_arg(0x8_0000_0100), "no rebase");
    }

    #[test]
    fn a_bind_outside_its_allocation_is_refused() {
        let target = directory(vec![device(
            "device-0",
            0x8_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let rank0 = directory(Vec::new());
        let schedule = empty_schedule(1);
        let graph = build_graph(vec![
            node(vec![u64_arg(0x1234)]),
            Record::Bind(Bind {
                src: "device-0".into(),
                src_offset: 0,
                dst: "device-0".into(),
                dst_offset: 0x1000,
                size: 8,
            }),
        ]);
        let graph = rank_graph("decode1", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let error = graph.lower(&context).expect_err("bind out of range");
        assert!(
            matches!(
                error,
                RankGraphError::BindOutOfRange {
                    side: "destination",
                    offset: 0x1000,
                    extent: 0x1000,
                    ..
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn a_memset_outside_its_allocation_is_refused() {
        let target = directory(vec![device("device-0", 0x1_0000, 0x10, Memory::Device)]);
        let rank0 = directory(Vec::new());
        let schedule = empty_schedule(1);
        let mut dst = Vec::new();
        crate::pb::put_str(&mut dst, 1, "device-0");
        crate::pb::put_u64(&mut dst, 2, 0x8);
        let mut sub = Vec::new();
        crate::pb::put_msg(&mut sub, 1, &dst);
        crate::pb::put_u64(&mut sub, 2, 16); // pitch
        crate::pb::put_u64(&mut sub, 4, 4); // element_size
        crate::pb::put_u64(&mut sub, 5, 4); // width
        crate::pb::put_u64(&mut sub, 6, 4); // height
        let mut body = Vec::new();
        crate::pb::put_msg(&mut body, 2, &sub);
        let graph = build_graph(vec![
            node(vec![u64_arg(0x1234)]),
            Record::Memset(Memset {
                dst: "device-0".into(),
                dst_offset: 0x8,
                // One row of 16 B repeated four times: 64 B from +0x8, past
                // the 0x10 B allocation.
                pitch: 16,
                value: 1,
                element_size: 4,
                width: 4,
                height: 4,
                raw: body,
            }),
        ]);
        let graph = rank_graph("decode1", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let error = graph.lower(&context).expect_err("memset out of range");
        assert!(
            matches!(
                error,
                RankGraphError::MemsetOutOfRange {
                    offset: 0x8,
                    bytes: 0x40,
                    extent: 0x10,
                    ..
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn a_packed_scalar_in_a_node_argument_is_left_byte_for_byte() {
        // The real decoder graphs carry `(8 << 32) | 4` and
        // `0x3c80_0000_0000_0002` in eight-byte arguments. Neither lies inside
        // any declared reservation, so neither is an address.
        let target = directory(vec![device(
            "device-0",
            0x0090_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let rank0 = directory(vec![device(
            "device-0",
            0x0080_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let schedule = empty_schedule(1);
        for value in [0x8_0000_0004, 0x3c80_0000_0000_0002, 0x7ffd_cca0_1798] {
            let graph = build_graph(vec![node(vec![u64_arg(value)])]);
            let graph = rank_graph("decode1", &graph);
            let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
            let lowered = graph.lower(&context).expect("own validation");
            assert_eq!(lowered.own_audit.eight_byte_arguments, 1);
            assert_eq!(lowered.own_audit.mapped, 0, "{value:#x}");
            assert_eq!(lowered.own_audit.outside_reservations, 1, "{value:#x}");
            let Record::Node(node) = &lowered.graph.records[0] else {
                panic!("node");
            };
            assert_eq!(node.args[0], u64_arg(value), "{value:#x}");
        }
    }

    /// Rank 1's splitKreduce block is the bytes the package signed for rank 1.
    /// No word is scanned, so the scalar pair cannot become rank 1's host-0
    /// high half (the legacy damage the retired lowerer caused: 0xc00 became
    /// 0xd00). The block is deliberately not rank 0's: the loader must return
    /// the rank's own copy.
    #[test]
    fn own_keeps_the_rank_signed_splitkreduce_block_byte_for_byte() {
        let target = directory(vec![device(
            "host-0",
            0xd0000000000,
            0x1_0000,
            Memory::MappedHost,
        )]);
        let rank0 = directory(vec![device(
            "host-0",
            0xc0000000000,
            0x1_0000,
            Memory::MappedHost,
        )]);
        let schedule = empty_schedule(1);
        // Rank 1's signed copy differs from rank 0's at +0x38.
        let mut block = splitk_params(8, 16);
        block[0x38..0x3c].copy_from_slice(&7u32.to_le_bytes());
        let graph = build_graph(vec![node(vec![block.clone()])]);
        let graph = rank_graph("decode8", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = graph.lower(&context).expect("own validation");
        let Record::Node(node) = &lowered.graph.records[0] else {
            panic!("node");
        };
        assert_eq!(node.args[0], block, "rank 1's own signed block");
        assert_eq!(
            u32::from_le_bytes(node.args[0][36..40].try_into().unwrap()),
            0xc00,
            "the +0x24 split stride is the signed 3072, not 3328"
        );
    }

    /// A collective's peer pointer is the owner's recorded VA. In the
    /// one-process world the owner maps that allocation there, so the argument
    /// is left byte-for-byte. Rebasing it would be wrong: `peer-N` is a
    /// rank-local name (docs/DumpScanner: rank 0's `peer-15` and rank 1's
    /// `peer-15` name different owners).
    #[test]
    fn own_leaves_a_collective_peer_pointer_at_the_owners_va() {
        // Rank 1's directory carries the PEER view at its owner's VA.
        let target = directory(vec![device(
            "peer-15",
            0x0812_9ea4_1000,
            0x1000,
            Memory::Peer,
        )]);
        let rank0 = directory(vec![device(
            "device-328",
            0x0812_9ea4_1000,
            0x1000,
            Memory::Device,
        )]);
        let schedule = RankSchedule {
            rank: 1,
            steps: vec![ScheduleStep::MapPeer {
                allocation: DeviceRange {
                    name: "peer-15".into(),
                    va: 0x0812_9ea4_1000,
                    bytes: 0x1000,
                    memory: 2,
                },
            }],
        };
        let pointer = 0x0812_9ea4_1000u64;
        let graph = build_graph(vec![node(vec![u64_arg(pointer)])]);
        let graph = rank_graph("decode1", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = graph.lower(&context).expect("own validation");
        let Record::Node(node) = &lowered.graph.records[0] else {
            panic!("node");
        };
        assert_eq!(
            u64::from_le_bytes(node.args[0].as_slice().try_into().unwrap()),
            pointer,
            "the collective reads rank 0's mapped allocation at rank 0's VA"
        );
    }

    /// Nothing in a by-value block is ever modified, even when the word lies in
    /// rank 0 and the retired lowerer would have rebased it. The whole block is
    /// compared byte-for-byte.
    #[test]
    fn own_modifies_nothing_in_a_by_value_block() {
        let target = directory(vec![device(
            "device-0",
            0x9_0000_0000,
            0x2000,
            Memory::Device,
        )]);
        let rank0 = directory(vec![device(
            "device-0",
            0x8_0000_0000,
            0x2000,
            Memory::Device,
        )]);
        let schedule = empty_schedule(1);
        let mut descriptor = vec![0u8; 32];
        // +0x00: a rank-0 pointer, +0x08: another; +0x10: a packed scalar pair
        // that also resolves; +0x18: untouched zero.
        descriptor[0..8].copy_from_slice(&u64_arg(0x8_0000_0020));
        descriptor[8..16].copy_from_slice(&u64_arg(0x8_0000_0100));
        descriptor[16..24].copy_from_slice(&u64_arg(0x8_0000_0001));
        let graph = build_graph(vec![node(vec![u64_arg(0x1234), descriptor.clone()])]);
        let graph = rank_graph("prefill256", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = graph.lower(&context).expect("own validation");
        let Record::Node(node) = &lowered.graph.records[0] else {
            panic!("node");
        };
        assert_eq!(node.args[1], descriptor, "by-value block is byte-identical");
        assert_eq!(
            lowered.graph.records,
            graph.parse().unwrap().records,
            "no argument record changes under own"
        );
    }

    #[test]
    fn own_leaves_a_rank_zero_eight_byte_argument_alone() {
        let target = directory(vec![device(
            "device-0",
            0x9_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let rank0 = directory(vec![device(
            "device-0",
            0x8_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let schedule = empty_schedule(1);
        let graph = build_graph(vec![node(vec![u64_arg(0x8_0000_0004)])]);
        let graph = rank_graph("decode1", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = graph.lower(&context).expect("own validation");
        let Record::Node(node) = &lowered.graph.records[0] else {
            panic!("node");
        };
        assert_eq!(
            u64::from_le_bytes(node.args[0].as_slice().try_into().unwrap()),
            0x8_0000_0004,
            "the official runtime maps rank 0's allocation there; no rebase"
        );
    }

    /// The `own` audit counts whole eight-byte arguments: mapped allocations
    /// (this rank, rank 0, a scheduled PEER mapping), scalars outside every
    /// reservation, and address-like words inside a reservation that no mapped
    /// allocation covers. The last class is a typed warning, not a rewrite: the
    /// bytes stay exactly as signed.
    #[test]
    fn own_audit_counts_mapped_scalars_and_unmapped_eight_byte_arguments() {
        let mut target = directory(vec![device(
            "device-0",
            0x9_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        target.reservations = vec![Reservation {
            base: 0x9_0000_0000,
            size: 0x1_0000,
        }];
        let rank0 = directory(vec![device(
            "device-0",
            0x8_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let schedule = empty_schedule(1);
        let graph = build_graph(vec![node(vec![
            u64_arg(0x9_0000_0020), // mapped in rank 1's own allocation
            u64_arg(0x8_0000_0020), // mapped in rank 0's allocation
            u64_arg(0x1234),        // outside every reservation: scalar
            u64_arg(0x9_0000_2000), // inside the reservation, no allocation
        ])]);
        let graph = rank_graph("decode1", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = graph.lower(&context).expect("own validation");
        let audit = &lowered.own_audit;
        assert_eq!(audit.eight_byte_arguments, 4);
        assert_eq!(audit.mapped, 2);
        assert_eq!(audit.outside_reservations, 1);
        assert_eq!(
            audit.unmapped,
            vec![OwnUnmappedArgument {
                node: 0,
                arg: 3,
                value: 0x9_0000_2000,
            }]
        );
        assert_eq!(audit.unmapped_count(), 1);
        assert!(
            audit.receipt().contains("node 0 arg 3 0x900002000"),
            "{}",
            audit.receipt()
        );
        // The warning is read-only: every argument is still the signed word.
        let Record::Node(node) = &lowered.graph.records[0] else {
            panic!("node");
        };
        assert_eq!(
            node.args[3],
            u64_arg(0x9_0000_2000),
            "own passes an unmapped address-like word verbatim"
        );
    }

    #[test]
    fn own_audit_sees_a_scheduled_peer_mapping_as_mapped() {
        let mut target = directory(vec![device(
            "peer-15",
            0x0812_9ea4_1000,
            0x1000,
            Memory::Peer,
        )]);
        target.reservations = vec![Reservation {
            base: 0x0812_9ea4_0000,
            size: 0x1_0000,
        }];
        let rank0 = directory(Vec::new());
        let schedule = RankSchedule {
            rank: 1,
            steps: vec![ScheduleStep::MapPeer {
                allocation: DeviceRange {
                    name: "peer-15".into(),
                    va: 0x0812_9ea4_1000,
                    bytes: 0x1000,
                    memory: 2,
                },
            }],
        };
        let graph = build_graph(vec![node(vec![u64_arg(0x0812_9ea4_1040)])]);
        let graph = rank_graph("decode1", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = graph.lower(&context).expect("own validation");
        let audit = &lowered.own_audit;
        assert_eq!(audit.mapped, 1);
        assert_eq!(audit.unmapped_count(), 0, "{}", audit.receipt());
    }

    #[test]
    fn own_audit_never_scans_a_by_value_block() {
        let mut target = directory(vec![device(
            "device-0",
            0x9_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        target.reservations = vec![Reservation {
            base: 0x9_0000_0000,
            size: 0x1_0000,
        }];
        let rank0 = directory(Vec::new());
        let schedule = empty_schedule(1);
        let mut descriptor = vec![0u8; 16];
        descriptor[0..8].copy_from_slice(&u64_arg(0x9_0000_2000));
        let graph = build_graph(vec![node(vec![descriptor])]);
        let graph = rank_graph("decode8", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = graph.lower(&context).expect("own validation");
        let audit = &lowered.own_audit;
        assert_eq!(audit.eight_byte_arguments, 0);
        assert_eq!(audit.unmapped_count(), 0);
    }

    /// The audit is not a relaxation: the structural validations still run
    /// before it.
    #[test]
    fn own_still_refuses_a_signed_record_count_mismatch() {
        let target = directory(Vec::new());
        let rank0 = directory(Vec::new());
        let schedule = empty_schedule(1);
        let graph = build_graph(vec![node(vec![u64_arg(0x1234)])]);
        let mut graph = rank_graph("decode1", &graph);
        graph.row.non_edge_records = 99;
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let error = graph.lower(&context).expect_err("census still checked");
        assert!(
            matches!(error, RankGraphError::RecordCount { .. }),
            "{error}"
        );
    }

    #[test]
    fn an_ambiguous_meta_record_is_reclassified_when_the_signed_census_says_edge() {
        // DSV41's init graph starts with a 0 -> 1 edge whose default `from`
        // is omitted; the same bytes are an opaque meta record in the gb202
        // vision graph. The signed row decides.
        let mut body = Vec::new();
        crate::pb::put_u64(&mut body, 2, 1);
        crate::pb::put_bytes(&mut body, 3, &[0u8; 8]);
        let graph = build_graph(vec![
            node(vec![u64_arg(0x1234)]),
            Record::Meta(body.clone()),
        ]);
        let mut rg = rank_graph("init1", &graph);
        rg.row.non_edge_records = 1;
        rg.row.edge_records = 1;
        let target = directory(Vec::new());
        let rank0 = directory(Vec::new());
        let schedule = empty_schedule(1);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let lowered = rg.lower(&context).expect("ambiguous edge reconciles");
        assert!(
            matches!(
                &lowered.graph.records[1],
                Record::Edge(Edge { from: 0, to: 1, .. })
            ),
            "{:?}",
            lowered.graph.records
        );
        assert_eq!(lowered.graph.counts(), (1, 1, 0, 0));

        // The same bytes under a signed census that says meta stay meta.
        let mut rg = rank_graph("vision16384", &graph);
        rg.row.non_edge_records = 2;
        rg.row.edge_records = 0;
        let lowered = rg.lower(&context).expect("meta stays meta");
        assert_eq!(lowered.graph.counts(), (1, 0, 0, 1));
    }

    #[test]
    fn signed_record_counts_must_match_the_decoded_blob() {
        let target = directory(Vec::new());
        let rank0 = directory(Vec::new());
        let schedule = empty_schedule(1);
        let graph = build_graph(vec![node(vec![u64_arg(0x1234)])]);
        let mut graph = rank_graph("decode1", &graph);
        graph.row.non_edge_records = 2;
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let error = graph.lower(&context).expect_err("record count mismatch");
        assert!(
            matches!(
                error,
                RankGraphError::RecordCount {
                    expected_non_edge: 2,
                    actual_non_edge: 1,
                    ..
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn a_signed_binding_count_must_match_the_decoded_blob() {
        let target = directory(Vec::new());
        let rank0 = directory(Vec::new());
        let schedule = empty_schedule(1);
        let graph = build_graph(vec![node(vec![u64_arg(0x1234)])]);
        let mut graph = rank_graph("decode1", &graph);
        graph.binding = Some(RankGraphBinding {
            name: "decode1".into(),
            resource_id: 1,
            node_count: 2,
            edge_count: 0,
            kind: "decode".into(),
            sampling_mode: String::new(),
            batch_capacity: 1,
            token_capacity: 1,
            packed_token_capacity: 1,
            draft_tokens: None,
            verify_tokens: None,
            speculation_enabled: None,
            draft_source: 0,
        });
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let error = graph
            .lower(&context)
            .expect_err("binding node count mismatch");
        assert!(
            matches!(
                error,
                RankGraphError::BindingCount {
                    expected_non_edge: 2,
                    actual_non_edge: 1,
                    ..
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn a_catalog_index_outside_the_rank_table_is_refused() {
        let mut target = directory(Vec::new());
        target.catalog.clear();
        let rank0 = directory(Vec::new());
        let schedule = empty_schedule(1);
        let graph = build_graph(vec![node(vec![u64_arg(0x1234)])]);
        let graph = rank_graph("decode1", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let error = graph.lower(&context).expect_err("catalog index");
        assert!(
            matches!(
                error,
                RankGraphError::CatalogIndex {
                    index: 0,
                    entries: 0,
                    ..
                }
            ),
            "{error}"
        );
    }

    #[test]
    fn packed_abi6_speculative_names_are_validated_with_from_name() {
        let graph = RankGraph {
            rank: 1,
            name: "speculative2x3p5".into(),
            row: GraphRow {
                name: "speculative2x3p5".into(),
                kind: 0,
                flags: None,
                file: String::new(),
                non_edge_records: 0,
                edge_records: 0,
                kernel_ids: Vec::new(),
            },
            binding: None,
            bytes: Vec::new(),
        };
        let speculation = RankSpeculationBinding {
            widths: vec![3],
            fixed_width: None,
            token_capacity: 8,
            proposal_source: String::new(),
            graphs: vec!["speculative2x3p5".into()],
        };
        validate_graph_set(1, std::slice::from_ref(&graph), None, Some(&speculation))
            .expect("packed ABI6 name parses");

        let mut bad = graph.clone();
        bad.name = "speculative2x".into();
        bad.row.name = bad.name.clone();
        let error = validate_graph_set(1, &[bad], None, None).expect_err("bad packed name");
        assert!(
            matches!(error, RankGraphError::SpeculativeName { .. }),
            "{error}"
        );
    }

    #[test]
    fn narrow_dual_mode_speculative_names_validate_with_strip_prefix() {
        let make = |name: &str, batch: u64, width: u64, packed: u64, drafts: u64| RankGraph {
            rank: 1,
            name: name.into(),
            row: GraphRow {
                name: name.into(),
                kind: 0,
                flags: None,
                file: String::new(),
                non_edge_records: 0,
                edge_records: 0,
                kernel_ids: Vec::new(),
            },
            binding: Some(RankGraphBinding {
                name: name.into(),
                resource_id: 1,
                node_count: 0,
                edge_count: 0,
                kind: "speculative".into(),
                sampling_mode: "general".into(),
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                draft_tokens: Some(drafts),
                verify_tokens: Some(width),
                speculation_enabled: Some(true),
                draft_source: 1,
            }),
            bytes: Vec::new(),
        };
        let graphs = vec![
            make("narrow-speculative1x1", 1, 1, 1, 0),
            make("narrow-packed-speculative1x8-drafts7-tokens8", 1, 8, 8, 7),
            make("narrow-packed-proposal1x8-drafts7", 1, 8, 1, 7),
            make("narrow-packed-verify1x8-drafts7-tokens8", 1, 8, 8, 7),
        ];
        let speculation = RankSpeculationBinding {
            widths: vec![1, 8],
            fixed_width: None,
            token_capacity: 8,
            proposal_source: String::new(),
            graphs: graphs.iter().map(|g| g.name.clone()).collect(),
        };
        validate_graph_set(1, &graphs, None, Some(&speculation))
            .expect("narrow speculative graphs validate across complete and split spellings");

        let bad = make("narrow-speculative1x999", 1, 999, 999, 998);
        let err = validate_graph_set(1, &[bad], None, None)
            .expect_err("malformed narrow speculative name must still be refused");
        assert!(
            matches!(err, RankGraphError::SpeculativeName { .. }),
            "{err}"
        );
    }

    #[test]
    fn cp_sharded_kv_decode_speculative_names_validate_with_strip_prefix() {
        let make = |name: &str, batch: u64, width: u64, packed: u64, drafts: u64| RankGraph {
            rank: 0,
            name: name.into(),
            row: GraphRow {
                name: name.into(),
                kind: 0,
                flags: None,
                file: String::new(),
                non_edge_records: 0,
                edge_records: 0,
                kernel_ids: Vec::new(),
            },
            binding: Some(RankGraphBinding {
                name: name.into(),
                resource_id: 1,
                node_count: 0,
                edge_count: 0,
                kind: "speculative".into(),
                sampling_mode: "general".into(),
                batch_capacity: batch,
                token_capacity: width,
                packed_token_capacity: packed,
                draft_tokens: Some(drafts),
                verify_tokens: Some(width),
                speculation_enabled: Some(true),
                draft_source: 1,
            }),
            bytes: Vec::new(),
        };
        let graphs = vec![
            make("cp4_speculative1x1", 1, 1, 1, 0),
            make("cp4_packed-proposal1x6-drafts5", 1, 6, 1, 5),
            make("cp4_packed-verify1x16-drafts5-tokens6", 1, 16, 6, 5),
            make("cp4_packed-verify1x16-drafts5-tokens16", 1, 16, 16, 5),
        ];
        let speculation = RankSpeculationBinding {
            widths: vec![1, 6, 16],
            fixed_width: None,
            token_capacity: 16,
            proposal_source: String::new(),
            graphs: graphs.iter().map(|g| g.name.clone()).collect(),
        };
        validate_graph_set(0, &graphs, None, Some(&speculation))
            .expect("cp4 sharded-KV speculative graphs must validate without SpeculativeName");

        let bad = make("cp4_speculative1x999", 1, 999, 999, 998);
        let err = validate_graph_set(0, &[bad], None, None)
            .expect_err("malformed cp4 speculative name must still be refused");
        assert!(
            matches!(err, RankGraphError::SpeculativeName { .. }),
            "{err}"
        );
    }

    #[test]
    fn a_graph_set_or_ladder_mismatch_is_refused() {
        let graph = RankGraph {
            rank: 1,
            name: "speculative1x4".into(),
            row: GraphRow {
                name: "speculative1x4".into(),
                kind: 0,
                flags: None,
                file: String::new(),
                non_edge_records: 0,
                edge_records: 0,
                kernel_ids: Vec::new(),
            },
            binding: None,
            bytes: Vec::new(),
        };
        let speculation = RankSpeculationBinding {
            widths: vec![2],
            fixed_width: None,
            token_capacity: 8,
            proposal_source: String::new(),
            graphs: vec!["speculative1x4".into()],
        };
        let error = validate_graph_set(1, std::slice::from_ref(&graph), None, Some(&speculation))
            .expect_err("ladder mismatch");
        assert!(
            matches!(error, RankGraphError::GraphSetMismatch { .. }),
            "{error}"
        );
        assert!(error.to_string().contains("ladder"), "{error}");

        let binding = RankGraphBinding {
            name: "speculative1x4".into(),
            resource_id: 1,
            node_count: 0,
            edge_count: 0,
            kind: "speculative".into(),
            sampling_mode: String::new(),
            batch_capacity: 1,
            token_capacity: 4,
            packed_token_capacity: 4,
            draft_tokens: Some(3),
            verify_tokens: Some(4),
            speculation_enabled: Some(true),
            draft_source: 1,
        };
        let decode = RankGraph {
            rank: 1,
            name: "decode1".into(),
            row: GraphRow {
                name: "decode1".into(),
                kind: 0,
                flags: None,
                file: String::new(),
                non_edge_records: 0,
                edge_records: 0,
                kernel_ids: Vec::new(),
            },
            binding: None,
            bytes: Vec::new(),
        };
        let error = validate_graph_set(1, &[decode], Some(&[binding]), None)
            .expect_err("binding graph missing");
        assert!(
            matches!(error, RankGraphError::GraphSetMismatch { .. }),
            "{error}"
        );
    }

    #[test]
    fn a_payload_backed_view_is_never_an_allocation_pointer() {
        let mut target = directory(Vec::new());
        target.reservations.push(Reservation {
            base: 0x8_0000_0000,
            size: 0x2000_0000,
        });
        let mut rank0 = directory(Vec::new());
        rank0.reservations.push(Reservation {
            base: 0x8_0000_0000,
            size: 0x2000_0000,
        });
        let schedule = empty_schedule(1);
        let tensors = vec![RankTensorView {
            name: "engram.weights".into(),
            group: "engram.layer-1".into(),
            dtype: "u8".into(),
            bytes: 16,
            storage: TensorStorage::Payload {
                payload_id: vec![1, 2, 3],
                offset: 0,
            },
            va: Some(VaRange::new(0x8_1000_0000, 16)),
        }];
        let graph = build_graph(vec![node(vec![u64_arg(0x8_1000_0008)])]);
        let graph = rank_graph("decode1", &graph);
        let context = LowerContext::new(1, &target, &rank0, &schedule, &tensors);
        let error = graph
            .lower(&context)
            .expect_err("payload view is not an allocation");
        assert!(
            matches!(
                error,
                RankGraphError::PayloadTensorAddress {
                    ref tensor,
                    va: 0x8_1000_0000,
                    ..
                } if tensor == "engram.weights"
            ),
            "{error}"
        );

        // With no forged address the same payload view still contributes no
        // allocation: the audit reports the word as unmapped rather than
        // silently counting a payload slice as a mapped pointer.
        let tensors = vec![RankTensorView {
            name: "engram.weights".into(),
            group: "engram.layer-1".into(),
            dtype: "u8".into(),
            bytes: 16,
            storage: TensorStorage::Payload {
                payload_id: vec![1, 2, 3],
                offset: 0,
            },
            va: None,
        }];
        let context = LowerContext::new(1, &target, &rank0, &schedule, &tensors);
        let lowered = graph.lower(&context).expect("own validation");
        assert_eq!(lowered.own_audit.mapped, 0);
        assert_eq!(
            lowered.own_audit.unmapped_count(),
            1,
            "{}",
            lowered.own_audit.receipt()
        );
    }

    #[test]
    fn va_intervals_handles_adjacent_merge_nested_and_u64_max() {
        let empty = VaIntervals::from_inclusive(Vec::new());
        assert!(!empty.contains(0));
        assert!(!empty.contains(u64::MAX));

        let intervals = VaIntervals::from_inclusive(vec![
            (10, 20),
            (12, 15), // nested inside [10, 20]
            (21, 30), // adjacent -> merges into [10, 30]
            (100, 200),
            (u64::MAX - 5, u64::MAX), // high boundary without overflow
        ]);
        assert!(!intervals.contains(9));
        assert!(intervals.contains(10));
        assert!(intervals.contains(20));
        assert!(intervals.contains(21));
        assert!(intervals.contains(30));
        assert!(!intervals.contains(31));
        assert!(!intervals.contains(99));
        assert!(intervals.contains(100));
        assert!(intervals.contains(200));
        assert!(!intervals.contains(201));
        assert!(!intervals.contains(u64::MAX - 6));
        assert!(intervals.contains(u64::MAX - 5));
        assert!(intervals.contains(u64::MAX));
    }

    #[test]
    fn lower_plan_batch_matches_lower_graph_and_isolates_errors() {
        let mut target = directory(vec![device(
            "weights",
            0x8_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        target.reservations.push(Reservation {
            base: 0x8_0000_0000,
            size: 0x2000_0000,
        });
        let rank0 = directory(vec![device(
            "weights",
            0x7_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let schedule = empty_schedule(1);
        let g1 = build_graph(vec![node(vec![
            u64_arg(0x8_0000_0010), // mapped
            u64_arg(0x8_0001_0000), // unmapped inside reservation
            u64_arg(42),            // scalar outside reservation
        ])]);
        let g2 = build_graph(vec![node(vec![u64_arg(0x7_0000_0020)])]);
        let rg1 = rank_graph("decode1", &g1);
        let rg2 = rank_graph("decode2", &g2);
        let mut bad_rank = rank_graph("decode3", &g1);
        bad_rank.rank = 2;
        let mut bad_bytes = rank_graph("decode4", &g1);
        bad_bytes.bytes = vec![0xff, 0xff, 0xff, 0xff];

        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let expected1 = rg1.lower(&context).expect("serial lower g1");
        let expected2 = rg2.lower(&context).expect("serial lower g2");

        let plan = LowerPlan::new(&context).expect("plan");
        let batch = plan.lower_batch(&[rg1, bad_rank, rg2, bad_bytes]);
        assert_eq!(batch.len(), 4);
        let got1 = batch[0].as_ref().expect("batch g1");
        assert_eq!(got1.graph.records, expected1.graph.records);
        assert_eq!(got1.own_audit, expected1.own_audit);
        assert!(matches!(batch[1], Err(RankGraphError::RankMismatch { .. })));
        let got2 = batch[2].as_ref().expect("batch g2");
        assert_eq!(got2.graph.records, expected2.graph.records);
        assert_eq!(got2.own_audit, expected2.own_audit);
        assert!(matches!(batch[3], Err(RankGraphError::GraphParse { .. })));
    }

    #[test]
    fn extract_selected_nodes_matches_lower_batch_on_real_fixture_and_error_precedence() {
        let fixture_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(fixture_path).expect("read graph-28-decode1.bin");
        let parsed = Graph::parse(&blob).expect("parse fixture");
        let (n_nodes, n_edges, n_binds, n_metas) = parsed.counts();
        let max_cat = parsed
            .nodes()
            .map(|n| n.catalog as usize)
            .max()
            .unwrap_or(0);

        let mut devs = vec![device(
            "weights",
            0x8_0000_0000,
            0x1000_0000,
            Memory::Device,
        )];
        let mut seen_devs: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        seen_devs.insert("weights".into());
        let mut next_va = 0x9_0000_0000u64;
        for rec in &parsed.records {
            let names: [&str; 2] = match rec {
                Record::Bind(b) => [b.src.as_str(), b.dst.as_str()],
                Record::Memset(m) => [m.dst.as_str(), ""],
                _ => continue,
            };
            for name in names {
                if !name.is_empty() && seen_devs.insert(name.to_string()) {
                    devs.push(device(name, next_va, 1u64 << 32, Memory::Device));
                    next_va += 1u64 << 33;
                }
            }
        }
        let mut target = directory(devs);
        target.reservations.push(Reservation {
            base: 0x8_0000_0000,
            size: 0x4000_0000,
        });
        target.catalog = (0..=max_cat)
            .map(|i| CatalogRow {
                module: "m0".into(),
                function: format!("kernel_{i}"),
                kinds: Vec::new(),
                attrs: Vec::new(),
            })
            .collect();
        let rank0 = directory(vec![device(
            "weights",
            0x7_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let schedule = empty_schedule(1);
        let rg = RankGraph {
            rank: 1,
            name: "decode1".into(),
            row: GraphRow {
                name: "decode1".into(),
                kind: 0,
                flags: None,
                file: "decode1.bin".into(),
                non_edge_records: (n_nodes + n_binds + n_metas) as u64,
                edge_records: n_edges as u64,
                kernel_ids: Vec::new(),
            },
            binding: None,
            bytes: blob.clone(),
        };

        let mut selected = vec![false; target.catalog.len()];
        let first_cat = parsed.nodes().next().unwrap().catalog as usize;
        let last_cat = parsed.nodes().last().unwrap().catalog as usize;
        selected[first_cat] = true;
        selected[last_cat] = true;

        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let plan = LowerPlan::new(&context).expect("plan");

        let lowered = plan.lower(&rg).expect("lower fixture");
        let extracted = plan
            .extract_selected_nodes_batch(&[rg.clone(), rg.clone()], &selected, 2)
            .into_iter()
            .map(|r| r.expect("extract fixture"))
            .collect::<Vec<_>>();
        let expected_selected: Vec<(usize, crate::Node)> = lowered
            .graph
            .nodes()
            .enumerate()
            .filter(|(_, n)| selected.get(n.catalog as usize).copied().unwrap_or(false))
            .map(|(i, n)| (i, n.clone()))
            .collect();
        for got in &extracted {
            assert_eq!(got.own_audit, lowered.own_audit);
            assert_eq!(got.selected_nodes, expected_selected);
        }

        // Catalog out-of-range error must match `lower` exactly.
        let mut short_dir = target.clone();
        short_dir.catalog.truncate(1);
        let short_ctx = LowerContext::new(1, &short_dir, &rank0, &schedule, &[]);
        let short_plan = LowerPlan::new(&short_ctx).expect("short plan");
        let lower_err = short_plan.lower(&rg).unwrap_err();
        let extract_err = short_plan.extract_selected_nodes(&rg, &[true]).unwrap_err();
        assert_eq!(extract_err, lower_err);

        // Record-count error must match `lower` exactly (and take precedence over catalog error).
        let mut bad_count = rg.clone();
        bad_count.row.edge_records += 1;
        assert_eq!(
            short_plan
                .extract_selected_nodes(&bad_count, &[true])
                .unwrap_err(),
            short_plan.lower(&bad_count).unwrap_err()
        );
    }

    #[test]
    fn lower_compact_matches_lower_bit_for_bit_across_clean_ambiguous_and_error_precedence() {
        // 1. Real signed fixture parity.
        let fixture_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(fixture_path).expect("read graph-28-decode1.bin");
        let parsed = Graph::parse(&blob).expect("parse fixture");
        let (n_nodes, n_edges, n_binds, n_metas) = parsed.counts();
        let max_cat = parsed
            .nodes()
            .map(|n| n.catalog as usize)
            .max()
            .unwrap_or(0);

        let mut devs = vec![device(
            "weights",
            0x8_0000_0000,
            0x1000_0000,
            Memory::Device,
        )];
        let mut seen_devs: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        seen_devs.insert("weights".into());
        let mut next_va = 0x9_0000_0000u64;
        for rec in &parsed.records {
            let names: [&str; 2] = match rec {
                Record::Bind(b) => [b.src.as_str(), b.dst.as_str()],
                Record::Memset(m) => [m.dst.as_str(), ""],
                _ => continue,
            };
            for name in names {
                if !name.is_empty() && seen_devs.insert(name.to_string()) {
                    devs.push(device(name, next_va, 1u64 << 32, Memory::Device));
                    next_va += 1u64 << 33;
                }
            }
        }
        let mut target = directory(devs);
        target.reservations.push(Reservation {
            base: 0x8_0000_0000,
            size: 0x4000_0000,
        });
        target.catalog = (0..=max_cat)
            .map(|i| CatalogRow {
                module: "m0".into(),
                function: format!("kernel_{i}"),
                kinds: Vec::new(),
                attrs: Vec::new(),
            })
            .collect();
        let rank0 = directory(vec![device(
            "weights",
            0x7_0000_0000,
            0x1000,
            Memory::Device,
        )]);
        let schedule = empty_schedule(1);
        let rg = RankGraph {
            rank: 1,
            name: "decode1".into(),
            row: GraphRow {
                name: "decode1".into(),
                kind: 0,
                flags: None,
                file: "decode1.bin".into(),
                non_edge_records: (n_nodes + n_binds + n_metas) as u64,
                edge_records: n_edges as u64,
                kernel_ids: Vec::new(),
            },
            binding: None,
            bytes: blob,
        };
        let context = LowerContext::new(1, &target, &rank0, &schedule, &[]);
        let plan = LowerPlan::new(&context).expect("plan");

        let full = plan.lower(&rg).expect("lower fixture");
        let compact = plan.lower_compact(&rg).expect("lower_compact fixture");
        assert_eq!(compact.rank, full.rank);
        assert_eq!(compact.name, full.name);
        assert_eq!(compact.record_counts, full.record_counts);
        assert_eq!(compact.own_audit, full.own_audit);
        assert_eq!(compact.graph.to_graph().records, full.graph.records);
        assert_eq!(compact.graph.into_graph().records, full.graph.records);

        // 2. Ambiguous Meta -> Edge reconciliation (single and multi-candidate,
        //    including an ambiguous Meta preceding a canonical Edge).
        let mut ambig_edge_a = Vec::new();
        crate::pb::put_u64(&mut ambig_edge_a, 2, 1);
        crate::pb::put_bytes(&mut ambig_edge_a, 3, &[0x11; 8]);
        let mut ambig_edge_b = Vec::new();
        crate::pb::put_u64(&mut ambig_edge_b, 1, 2);
        crate::pb::put_u64(&mut ambig_edge_b, 2, 3);

        let ambig_graph = build_graph(vec![
            node(vec![
                u64_arg(0x8_0000_0010), // mapped
                u64_arg(0x8_2000_0010), // unmapped in reservation
                u64_arg(42),            // outside reservation
                vec![1, 2, 3, 4],       // 4-byte scalar
            ]),
            Record::Meta(ambig_edge_a),
            Record::Edge(crate::Edge {
                from: 1,
                to: 2,
                tag: [0x22; 8],
            }),
            Record::Meta(ambig_edge_b),
        ]);
        // Single-candidate reconciliation: 1 of 2 Metas -> Edge.
        let mut rg_single = rank_graph("init1", &ambig_graph);
        rg_single.row.non_edge_records = 2; // 1 node + 1 remaining meta
        rg_single.row.edge_records = 2; // 1 canonical edge + 1 reclassified meta
        let full_single = plan.lower(&rg_single).expect("lower single ambig");
        let compact_single = plan
            .lower_compact(&rg_single)
            .expect("lower_compact single ambig");
        assert_eq!(compact_single.record_counts, full_single.record_counts);
        assert_eq!(compact_single.own_audit, full_single.own_audit);
        let expected_single_edges: Vec<crate::Edge> = full_single
            .graph
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Edge(e) => Some(e.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            compact_single.graph.edges(),
            expected_single_edges.as_slice()
        );
        assert_eq!(
            compact_single.graph.into_graph().records,
            full_single.graph.records
        );

        // Multi-candidate reconciliation: both Metas -> Edge.
        let mut rg_multi = rank_graph("init1", &ambig_graph);
        rg_multi.row.non_edge_records = 1; // 1 node
        rg_multi.row.edge_records = 3; // 1 canonical edge + 2 reclassified metas
        let full_multi = plan.lower(&rg_multi).expect("lower multi ambig");
        let compact_multi = plan
            .lower_compact(&rg_multi)
            .expect("lower_compact multi ambig");
        assert_eq!(compact_multi.record_counts, full_multi.record_counts);
        assert_eq!(compact_multi.own_audit, full_multi.own_audit);
        let expected_multi_edges: Vec<crate::Edge> = full_multi
            .graph
            .records
            .iter()
            .filter_map(|r| match r {
                Record::Edge(e) => Some(e.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(compact_multi.graph.edges(), expected_multi_edges.as_slice());
        assert_eq!(
            compact_multi.graph.into_graph().records,
            full_multi.graph.records
        );

        // 3. Error precedence matrix: every layer matches `plan.lower` error-for-error.
        let mut bad_memset_inner = Vec::new();
        let mut dst_ep = Vec::new();
        crate::pb::put_bytes(&mut dst_ep, 1, b"missing_memset_dev");
        crate::pb::put_bytes(&mut bad_memset_inner, 1, &dst_ep);
        crate::pb::put_u64(&mut bad_memset_inner, 4, 4);
        crate::pb::put_u64(&mut bad_memset_inner, 5, 4);
        crate::pb::put_u64(&mut bad_memset_inner, 6, 1);
        let mut bad_memset_raw = Vec::new();
        crate::pb::put_bytes(&mut bad_memset_raw, 2, &bad_memset_inner);

        let multi_fault_graph = build_graph(vec![
            Record::Node(Node {
                catalog: 99_999, // catalog out of range
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared: 0,
                args: Vec::new(),
                slots: Vec::new(),
            }),
            Record::Bind(crate::Bind {
                src: "missing_bind_dev".into(),
                src_offset: 0,
                dst: "weights".into(),
                dst_offset: 0,
                size: 16,
            }),
            Record::Memset(crate::Memset {
                dst: "missing_memset_dev".into(),
                dst_offset: 0,
                pitch: 0,
                value: 0,
                element_size: 4,
                width: 4,
                height: 1,
                raw: bad_memset_raw,
            }),
        ]);
        // (a) RankMismatch beats corrupt bytes.
        let mut err_rank = rank_graph("speculative-bad", &multi_fault_graph);
        err_rank.rank = 3;
        err_rank.bytes = vec![0xFF, 0xFF, 0xFF, 0xFF];
        assert_eq!(
            plan.lower_compact(&err_rank).unwrap_err(),
            plan.lower(&err_rank).unwrap_err()
        );

        // (b) GraphParse beats count/catalog/bind/speculative.
        let mut err_parse = rank_graph("speculative-bad", &multi_fault_graph);
        err_parse.bytes = vec![0xFF, 0xFF, 0xFF, 0xFF];
        err_parse.row.edge_records = 77;
        assert_eq!(
            plan.lower_compact(&err_parse).unwrap_err(),
            plan.lower(&err_parse).unwrap_err()
        );

        // (c) RecordCount beats catalog/bind/speculative.
        let mut err_count = rank_graph("speculative-bad", &multi_fault_graph);
        err_count.row.edge_records = 5;
        assert_eq!(
            plan.lower_compact(&err_count).unwrap_err(),
            plan.lower(&err_count).unwrap_err()
        );

        // (d) BindingCount beats catalog/bind/speculative.
        let mut err_binding = rank_graph("speculative-bad", &multi_fault_graph);
        err_binding.binding = Some(RankGraphBinding {
            name: "speculative-bad".into(),
            resource_id: 1,
            node_count: 99,
            edge_count: 0,
            kind: "speculative".into(),
            sampling_mode: String::new(),
            batch_capacity: 1,
            token_capacity: 1,
            packed_token_capacity: 1,
            draft_tokens: None,
            verify_tokens: None,
            speculation_enabled: None,
            draft_source: 0,
        });
        assert_eq!(
            plan.lower_compact(&err_binding).unwrap_err(),
            plan.lower(&err_binding).unwrap_err()
        );

        // (e) CatalogIndex beats bind/memset/speculative.
        let err_cat = rank_graph("speculative-bad", &multi_fault_graph);
        assert_eq!(
            plan.lower_compact(&err_cat).unwrap_err(),
            plan.lower(&err_cat).unwrap_err()
        );

        // (f) Bind error beats memset and speculative.
        let bind_then_memset = build_graph(vec![
            node(vec![u64_arg(0x8_0000_0000)]),
            Record::Bind(crate::Bind {
                src: "missing_bind_dev".into(),
                src_offset: 0,
                dst: "weights".into(),
                dst_offset: 0,
                size: 16,
            }),
            Record::Memset(crate::Memset {
                dst: "missing_memset_dev".into(),
                dst_offset: 0,
                pitch: 0,
                value: 0,
                element_size: 4,
                width: 4,
                height: 1,
                raw: vec![0x12, 0x00],
            }),
        ]);
        let err_bind = rank_graph("speculative-bad", &bind_then_memset);
        assert_eq!(
            plan.lower_compact(&err_bind).unwrap_err(),
            plan.lower(&err_bind).unwrap_err()
        );

        // (g) SpeculativeName when records/catalog/binds are all valid.
        let clean = build_graph(vec![node(vec![u64_arg(0x8_0000_0000)])]);
        let err_spec = rank_graph("speculative-bad", &clean);
        assert_eq!(
            plan.lower_compact(&err_spec).unwrap_err(),
            plan.lower(&err_spec).unwrap_err()
        );
    }
}
