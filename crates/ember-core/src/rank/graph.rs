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
//!     and.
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

use std::collections::BTreeSet;

use thiserror::Error;

use crate::graph::{Edge, Graph, Record};
use crate::manifest::{Device, Directory, GraphRow};
use crate::mtp::SpecGraph;
use crate::payload2::{RankGraphBinding, RankSpeculationBinding};
use crate::rank::plan::{DeviceRange, RankTensorView, TensorStorage};
use crate::rank::schedule::{RankSchedule, ScheduleStep};
use crate::rank::RankId;

/// Whether a word lies inside one of a rank's declared VA reservations.
///
/// This is what separates an address-like word from a packed scalar: the DSV41
/// graphs carry `(8 << 32) | 4` and `(20 << 32) | 3` in node arguments, both of
/// which look like pointers but are far below every reservation the package
/// declares (the lowest starts at 8.8 TB).
fn in_reservation(directory: &Directory, value: u64) -> bool {
    directory.reservations.iter().any(|reservation| {
        reservation.size != 0
            && value >= reservation.base
            && value < reservation.base.saturating_add(reservation.size)
    })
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
        Graph::parse(&self.bytes).map_err(|error| RankGraphError::GraphParse {
            rank: self.rank,
            graph: self.name.clone(),
            detail: error.to_string(),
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

/// A directory clone whose zero-sized (runtime-sized) devices carry the extent
/// the schedule maps. `size2` is the record's second length word, so the
/// existing `device_extent` (max of the two) sees the mapped extent.
fn with_scheduled_extents(dir: &Directory, extents: &[(String, u64)]) -> Directory {
    let mut dir = dir.clone();
    for device in &mut dir.devices {
        if let Some((_, bytes)) = extents.iter().find(|(name, _)| name == &device.name) {
            device.size2 = device.size2.max(*bytes);
        }
    }
    dir
}

/// A record whose byte pattern is an edge with a default (`0`) endpoint, which
/// protobuf omits. The same bytes occur as an opaque meta record in other
/// packages, so the *signed* record census decides which reading is right.
fn ambiguous_edge(body: &[u8]) -> Option<Edge> {
    let fields = crate::pb::fields(body).ok()?;
    let mut nums: Vec<u32> = fields.iter().map(|field| field.num).collect();
    nums.sort_unstable();
    nums.dedup();
    let msg = crate::pb::Msg::new(body);
    let tag = |msg: &crate::pb::Msg<'_>| -> Option<[u8; 8]> {
        let bytes = msg.bytes(3).ok()??;
        let mut tag = [0u8; 8];
        for (index, byte) in bytes.iter().take(8).enumerate() {
            tag[index] = *byte;
        }
        Some(tag)
    };
    match nums.as_slice() {
        [2, 3]
            if fields
                .iter()
                .find(|f| f.num == 2)
                .is_some_and(|f| f.wire == 0) =>
        {
            Some(Edge {
                from: 0,
                to: msg.u64_or(2, 0).ok()?,
                tag: tag(&msg)?,
            })
        }
        [1, 2] if fields.iter().all(|f| f.wire == 0) => Some(Edge {
            from: msg.u64_or(1, 0).ok()?,
            to: msg.u64_or(2, 0).ok()?,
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
    let candidates: Vec<usize> = graph
        .records
        .iter()
        .enumerate()
        .filter(|(_, record)| match record {
            Record::Meta(body) => ambiguous_edge(body).is_some(),
            _ => false,
        })
        .map(|(index, _)| index)
        .collect();
    if candidates.is_empty() {
        return false;
    }
    let original = graph.records.clone();
    // One ambiguous record is the common case; try a single conversion first.
    for &index in &candidates {
        let body = match &original[index] {
            Record::Meta(body) => body.clone(),
            _ => continue,
        };
        graph.records[index] = Record::Edge(ambiguous_edge(&body).expect("candidate"));
        if record_census_matches(graph, non_edge, edge) {
            return true;
        }
        graph.records[index] = Record::Meta(body);
    }
    // Then all of them (a graph may carry several default-endpoint edges).
    for &index in &candidates {
        if let Record::Meta(body) = &original[index] {
            graph.records[index] = Record::Edge(ambiguous_edge(body).expect("candidate"));
        }
    }
    if record_census_matches(graph, non_edge, edge) {
        return true;
    }
    *graph = Graph { records: original };
    false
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
    // declared at size 0; their extent lives in the rank schedule. Patch the
    // directory clones used for this audit so every range test reads the same
    // extent the schedule maps. Without it a cache-plane argument looks
    // unmapped.
    let scheduled = scheduled_extents(context.schedule);
    let target_dir = with_scheduled_extents(context.directory, &scheduled);
    let rank_zero_dir = with_scheduled_extents(context.rank_zero, &scheduled);
    let context = LowerContext {
        rank: context.rank,
        directory: &target_dir,
        rank_zero: &rank_zero_dir,
        schedule: context.schedule,
        tensors: context.tensors,
    };
    let peer_steps = collect_peer_steps(context.schedule);

    // The rank's own signed argument bytes are the ones the official runtime
    // hands the driver once every allocation is mapped at its recorded VA. No
    // word is scanned, resolved or rewritten here, so a by-value block cannot
    // be mistaken for a pointer table. A recorded rank-0 pointer is left naming
    // rank 0's mapped allocation, exactly as the reference runtime leaves it.
    // The validations above are structural (record census, catalog, binds,
    // memsets, speculative ladder), so a malformed graph is still refused. The
    // audit reads whole eight-byte arguments only: it counts address-like words
    // that no mapped allocation covers and never changes a byte.
    let audit = audit_own_arguments(&parsed, &context, &peer_steps);
    Ok(LoweredGraph {
        rank: graph.rank,
        name: graph.name.clone(),
        record_counts: parsed.counts(),
        graph: parsed,
        own_audit: audit,
    })
}

/// The extents the schedule maps, as `(name, bytes)` for every allocation and
/// peer mapping.
fn scheduled_extents(schedule: &RankSchedule) -> Vec<(String, u64)> {
    schedule
        .steps
        .iter()
        .filter_map(|step| match step {
            ScheduleStep::Allocate { allocation } | ScheduleStep::MapPeer { allocation } => {
                Some((allocation.name.clone(), allocation.bytes))
            }
            ScheduleStep::Reserve { .. }
            | ScheduleStep::View { .. }
            | ScheduleStep::ViewPayload { .. } => None,
        })
        .collect()
}

/// Whether `value` lies inside one of `directory`'s declared allocations.
fn in_allocation(directory: &Directory, value: u64) -> bool {
    directory.devices.iter().any(|device| {
        device.va != 0 && value >= device.va && value - device.va < device_extent(device)
    })
}

/// Count the eight-byte arguments of `graph` that look like addresses, and
/// report those no mapped allocation covers.
///
/// This is the read-only safety net the approval asked for: one
/// whole-argument pass, no by-value scanning, no rewrite. An argument is
/// address-like when it lies inside this rank's or rank 0's declared VA
/// reservation; it is mapped when it lies inside this rank's allocations, rank
/// 0's allocations, or one of the schedule's PEER mappings. Everything else is
/// a packed scalar.
fn audit_own_arguments(
    graph: &Graph,
    context: &LowerContext<'_>,
    peer_steps: &[&DeviceRange],
) -> OwnArgumentAudit {
    let mut audit = OwnArgumentAudit::default();
    let mut node_index = 0usize;
    for record in &graph.records {
        let Record::Node(node) = record else {
            continue;
        };
        for (arg_index, arg) in node.args.iter().enumerate() {
            if arg.len() != 8 {
                continue;
            }
            audit.eight_byte_arguments += 1;
            let value = u64::from_le_bytes(arg.as_slice().try_into().expect("8 bytes"));
            let mapped = in_allocation(context.directory, value)
                || in_allocation(context.rank_zero, value)
                || peer_steps.iter().any(|step| {
                    let base = step.va;
                    value >= base && value - base < step.bytes
                });
            if mapped {
                audit.mapped += 1;
            } else if in_reservation(context.directory, value)
                || in_reservation(context.rank_zero, value)
            {
                audit.unmapped.push(OwnUnmappedArgument {
                    node: node_index,
                    arg: arg_index,
                    value,
                });
            } else {
                audit.outside_reservations += 1;
            }
        }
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
    let mut names = BTreeSet::new();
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
        if !names.insert(graph.name.as_str()) {
            return Err(RankGraphError::DuplicateGraph {
                rank,
                graph: graph.name.clone(),
                name: graph.name.clone(),
            });
        }
        validate_speculative_graph(graph)?;
    }

    if let Some(bindings) = bindings {
        let mut bound = BTreeSet::new();
        for binding in bindings {
            if !bound.insert(binding.name.as_str()) {
                return Err(RankGraphError::DuplicateGraph {
                    rank,
                    graph: binding.name.clone(),
                    name: binding.name.clone(),
                });
            }
            if !names.contains(binding.name.as_str()) {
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
        for name in &speculation.graphs {
            let Some(graph) = graphs.iter().find(|graph| &graph.name == name) else {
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
        }
        for graph in &spec_graphs {
            if !speculation.graphs.iter().any(|name| name == &graph.name) {
                return Err(RankGraphError::GraphSetMismatch {
                    rank,
                    graph: graph.name.clone(),
                    detail: format!(
                        "speculative graph {:?} is not declared by the rank's speculative binding",
                        graph.name
                    ),
                });
            }
            let spec = SpecGraph::from_name(&graph.name).ok_or_else(|| {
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
    if SpecGraph::from_name(&graph.name).is_none() {
        return Err(RankGraphError::SpeculativeName {
            rank: graph.rank,
            graph: graph.name.clone(),
            name: graph.name.clone(),
        });
    }
    Ok(())
}

fn is_speculative(graph: &RankGraph) -> bool {
    graph.name.starts_with("speculative")
        || graph
            .binding
            .as_ref()
            .is_some_and(|binding| binding.kind == "speculative")
}

fn validate_record_counts(graph: &RankGraph, parsed: &Graph) -> Result<(), RankGraphError> {
    let (nodes, edges, binds, metas) = parsed.counts();
    let non_edge = nodes + binds + metas;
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

fn validate_catalog(
    graph: &RankGraph,
    parsed: &Graph,
    directory: &Directory,
) -> Result<(), RankGraphError> {
    for (node, record) in parsed.nodes().enumerate() {
        let index = usize::try_from(record.catalog).map_err(|_| RankGraphError::CatalogIndex {
            rank: graph.rank,
            graph: graph.name.clone(),
            node,
            index: record.catalog,
            entries: directory.catalog.len(),
        })?;
        let Some(entry) = directory.catalog.get(index) else {
            return Err(RankGraphError::CatalogIndex {
                rank: graph.rank,
                graph: graph.name.clone(),
                node,
                index: record.catalog,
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
    }
    Ok(())
}

fn validate_binds_and_memsets(
    graph: &RankGraph,
    parsed: &Graph,
    directory: &Directory,
) -> Result<(), RankGraphError> {
    for (record_index, record) in parsed.records.iter().enumerate() {
        match record {
            Record::Bind(bind) => {
                validate_bind_side(
                    graph,
                    directory,
                    record_index,
                    "source",
                    &bind.src,
                    bind.src_offset,
                    bind.size,
                )?;
                validate_bind_side(
                    graph,
                    directory,
                    record_index,
                    "destination",
                    &bind.dst,
                    bind.dst_offset,
                    bind.size,
                )?;
            }
            Record::Memset(memset) => {
                let device = directory.device(&memset.dst).ok_or_else(|| {
                    RankGraphError::MemsetUnknownAllocation {
                        rank: graph.rank,
                        graph: graph.name.clone(),
                        record: record_index,
                        name: memset.dst.clone(),
                    }
                })?;
                let extent = device_extent(device);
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
                let end = memset.dst_offset.checked_add(bytes).ok_or_else(|| {
                    RankGraphError::MemsetOutOfRange {
                        rank: graph.rank,
                        graph: graph.name.clone(),
                        record: record_index,
                        name: memset.dst.clone(),
                        offset: memset.dst_offset,
                        bytes,
                        extent,
                    }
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
            }
            // An event wait names an external event, not an allocation, so
            // there is no bind or memset destination to validate.
            Record::Node(_) | Record::Edge(_) | Record::EventWait(_) | Record::Meta(_) => {}
        }
    }
    Ok(())
}

fn validate_bind_side(
    graph: &RankGraph,
    directory: &Directory,
    record: usize,
    side: &'static str,
    name: &str,
    offset: u64,
    bytes: u64,
) -> Result<(), RankGraphError> {
    let device = directory
        .device(name)
        .ok_or_else(|| RankGraphError::BindUnknownAllocation {
            rank: graph.rank,
            graph: graph.name.clone(),
            record,
            side,
            name: name.to_string(),
        })?;
    let extent = device_extent(device);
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

fn collect_peer_steps(schedule: &RankSchedule) -> Vec<&DeviceRange> {
    schedule
        .steps
        .iter()
        .filter_map(|step| match step {
            ScheduleStep::MapPeer { allocation } => Some(allocation),
            _ => None,
        })
        .collect()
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
    /// rank-local name: rank 0's `peer-15` and rank 1's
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
}
