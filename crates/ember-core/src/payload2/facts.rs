//! Format facts: payload format 2 (the signed execution package).
//!
//! Every item below is a fact of the format, read from the upstream file named
//! beside it at the named commit. The logic that consumes these facts lives in
//! [`super::validate`]; this module states what the format itself declares.
//!
//! Sources and licence (one line per fact group):
//! * Engram head-partition geometry, graph instantiate flags, prepared-weight
//!   catalogs, served graph kinds and the publisher envelope —
//!   `runtime_package/format.rs`, `package/schema.rs` and
//!   `execution/manifest.rs` at NVIDIA/hyperflare-inference `18b16e17`,
//!   Apache License 2.0 (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
//!   and Flare contributors); read 2026-11-27.

use super::*;

/// An ABI 6 completion record row starts with this many i64 header words.
pub(super) const COMPLETION_HEADER_WORDS: u64 = 16;

/// The ABI-4 completion record: 16 header words plus the eight verified-token
/// slots of the dense program.
pub(super) const COMPLETION_ABI4_WORDS: u64 = 24;

/// The legacy header-only completion row the dense reader also accepts.
pub(super) const COMPLETION_LEGACY_WORDS: u64 = 8;

impl Payload2 {
    /// Every rank of one head partition must declare the same staged hash
    /// width. A package whose rank 0 hashes six columns while its sibling
    /// hashes twenty-four is internally inconsistent even though each rank's
    /// own buffers are shaped coherently; the compact device program has no
    /// cross-rank width agreement of its own.
    pub(super) fn validate_engram_staged_widths(&self) -> Result<()> {
        let Some(first) = self.rank_views.first() else {
            return Ok(());
        };
        let Some(first_engram) = first.engram.as_ref() else {
            return Ok(());
        };
        for table in &first_engram.tables {
            let width = table.staged_heads();
            for view in self.rank_views.iter().skip(1) {
                let Some(engram) = view.engram.as_ref() else {
                    return Err(Error::Manifest(format!(
                        "rank {} stages an Engram catalog but rank {} stages none",
                        first.rank, view.rank
                    )));
                };
                if engram.tables.len() != first_engram.tables.len() {
                    return Err(Error::Manifest(format!(
                        "rank {} stages {} Engram table(s) but rank {} stages {}",
                        first.rank,
                        first_engram.tables.len(),
                        view.rank,
                        engram.tables.len()
                    )));
                }
                let Some(other) = engram
                    .tables
                    .iter()
                    .find(|candidate| candidate.layer == table.layer)
                else {
                    return Err(Error::Manifest(format!(
                        "rank {} Engram catalog does not stage table {} that rank {} stages",
                        view.rank, table.layer, first.rank
                    )));
                };
                if other.staged_heads() != width {
                    return Err(Error::Manifest(format!(
                        "Engram table {} stages {width} hash column(s) on rank {} but {} on \
                         rank {}; every rank of a head partition must agree",
                        table.layer,
                        first.rank,
                        other.staged_heads(),
                        view.rank
                    )));
                }
            }
        }
        Ok(())
    }

    pub(super) fn validate_publisher(&self) -> Result<()> {
        let envelope = Msg::new(&self.raw);
        let package =
            Msg::new(envelope.bytes(4)?.ok_or_else(|| {
                Error::Manifest("payload envelope carries no package body".into())
            })?);
        let publisher = package
            .msg(5)?
            .ok_or_else(|| Error::Manifest("package has no publisher metadata".into()))?;
        let namespace = publisher.str_or(1, "")?;
        let source = publisher.str_or(2, "")?;
        let development = publisher.u64_or(3, 0)? != 0;
        if namespace.is_empty()
            || namespace.len() > 96
            || !namespace.as_bytes()[0].is_ascii_alphanumeric()
            || !namespace
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return Err(Error::Manifest("invalid publisher namespace".into()));
        }
        if development {
            if namespace != "local-development" || source != "local-development" {
                return Err(Error::Manifest(
                    "invalid development publisher identity".into(),
                ));
            }
        } else {
            let prefix = format!("https://huggingface.co/{namespace}/");
            let Some(repository) = source.strip_prefix(&prefix) else {
                return Err(Error::Manifest(
                    "payload publisher official source is not under its namespace".into(),
                ));
            };
            if repository.is_empty()
                || repository.len() > 96
                || !repository.as_bytes()[0].is_ascii_alphanumeric()
                || !repository
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            {
                return Err(Error::Manifest(
                    "invalid publisher official source repository".into(),
                ));
            }
        }
        if namespace != self.namespace
            || source != self.official_source
            || development != self.development
        {
            return Err(Error::Crypto(
                "parsed publisher metadata differs from the signed package body".into(),
            ));
        }
        Ok(())
    }
}

/// Prove a head-partitioned table's hash geometry against its signed
/// partitions: every head's `[offset, offset + prime)` lies inside exactly one
/// partition, with `prime >= 2` and an `i64` end, and every partition owns at
/// least one head. The partitions were already proven contiguous from row 0
/// to `table.rows`, so `first_row + rows` cannot overflow.
///
/// Only the token-mapped catalog path stages the layout. The GPU-mailbox
/// reader (`PleTable`) indexes span-local rows with no head remap or dead-row
/// fill, so a head-partitioned table without a token map is refused.
pub(super) fn validate_head_partitions(
    table: &Payload2EngramTable,
    shards: &[EngramShardWire],
    token_mapped: bool,
) -> Result<()> {
    if !token_mapped {
        return Err(Error::Unsupported {
            feature: "engram-head-partitions",
            detail: format!(
                "Engram table {} is head-partitioned, which this build stages only for a \
                 token-mapped catalog; the GPU-mailbox reader indexes span-local rows",
                table.layer
            ),
        });
    }
    let mut owned = vec![0usize; shards.len()];
    for (column, (&prime, &offset)) in table.primes.iter().zip(&table.offsets).enumerate() {
        let owner = shards
            .iter()
            .position(|shard| offset >= shard.first_row && offset - shard.first_row < shard.rows);
        let inside = owner.is_some_and(|owner| {
            let shard = &shards[owner];
            prime >= 2
                && offset.checked_add(prime).is_some_and(|end| {
                    end <= shard.first_row + shard.rows && end <= i64::MAX as u64
                })
        });
        match owner {
            Some(owner) if inside => owned[owner] += 1,
            _ => {
                return Err(Error::Manifest(format!(
                    "Engram table {} head {column} spans rows [{offset}, {}), which is not \
                     inside one of its {} row partitions",
                    table.layer,
                    offset.saturating_add(prime),
                    shards.len()
                )));
            }
        }
    }
    if let Some(rank) = owned.iter().position(|&heads| heads == 0) {
        return Err(Error::Manifest(format!(
            "Engram table {} partition {rank} owns no hash head",
            table.layer
        )));
    }
    Ok(())
}

/// `GraphIndex.flags` validation: the official package validator accepts only
/// bits `0x1` (AUTO_FREE_ON_LAUNCH) and `0x8`
/// (`helios/src/runtime_package/format.rs:490-497`) and passes the word
/// verbatim to `cuGraphInstantiateWithFlags` (`mod.rs:1011-1014`).
pub(super) fn validate_graph_flags(name: &str, flags: u64) -> Result<()> {
    if flags & !9 != 0 {
        return Err(Error::Manifest(format!(
            "graph {name} declares instantiate flags {flags:#x}; the official format admits only \
             bits 0x1 and 0x8"
        )));
    }
    Ok(())
}

/// Occupied bytes of one prepared-weight view, using the same shape/stride rule
/// as the format-4/6 rank plan. A zero axis is not a tensor; a shape/stride
/// length mismatch or arithmetic overflow is refused.
pub(super) fn prepared_view_bytes(
    name: &str,
    shape: &[u64],
    stride: &[u64],
    element_bytes: u64,
) -> Result<u64> {
    if element_bytes == 0 || shape.is_empty() || shape.contains(&0) {
        return Err(Error::Manifest(format!(
            "prepared weight {name:?} has no representable extent (shape {shape:?}, \
             element_bytes {element_bytes})"
        )));
    }
    if !stride.is_empty() && stride.len() != shape.len() {
        return Err(Error::Manifest(format!(
            "prepared weight {name:?} has {} shape axes but {} strides",
            shape.len(),
            stride.len()
        )));
    }
    let overflow = || Error::Manifest(format!("prepared weight {name:?} extent overflows u64"));
    let elements = if stride.is_empty() {
        shape
            .iter()
            .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
            .ok_or_else(overflow)?
    } else {
        shape
            .iter()
            .zip(stride)
            .try_fold(1u64, |acc, (dim, step)| {
                let span = dim.saturating_sub(1).checked_mul(*step)?;
                acc.checked_add(span)
            })
            .ok_or_else(overflow)?
    };
    elements.checked_mul(element_bytes).ok_or_else(overflow)
}

pub(super) fn validate_prepared_catalog(rank: &Rank, extents: &BTreeMap<&str, u64>) -> Result<()> {
    let Some(catalog) = rank.prepared_weights.as_ref() else {
        return Ok(());
    };
    if catalog.version != 1 {
        return Err(Error::Manifest(format!(
            "rank {} prepared-weight catalog version {} is unsupported; expected 1",
            rank.rank, catalog.version
        )));
    }
    let mut names = BTreeSet::new();
    for (index, view) in catalog.views.iter().enumerate() {
        if view.name.is_empty() || !names.insert(view.name.as_str()) {
            return Err(Error::Manifest(format!(
                "rank {} prepared weight {index} has an empty or duplicate name",
                rank.rank
            )));
        }
        // `group`, `dtype` and `layout_type` are producer metadata strings;
        // upstream packages leave them empty when the catalog carries only
        // storage provenance. The binding is still complete because name,
        // element width, shape/stride extent, allocation index and byte range
        // are all signed and checked below.
        let _ = (&view.group, &view.dtype, &view.layout_type);
        if view.element_bytes == 0
            || view.element_bytes > 16
            || !u64::from(view.element_bytes).is_power_of_two()
        {
            return Err(Error::Manifest(format!(
                "rank {} prepared weight {:?} element_bytes {} is not a packed scalar width",
                rank.rank, view.name, view.element_bytes
            )));
        }
        let expected = prepared_view_bytes(
            &view.name,
            &view.shape,
            &view.stride,
            u64::from(view.element_bytes),
        )?;
        if view.nbytes != expected {
            return Err(Error::Manifest(format!(
                "rank {} prepared weight {:?} declares {} B but its shape/stride extent is {expected} B",
                rank.rank, view.name, view.nbytes
            )));
        }
        let allocation = rank.allocations.get(view.allocation).ok_or_else(|| {
            Error::Manifest(format!(
                "rank {} prepared weight {:?} names allocation index {} but the rank declares {}",
                rank.rank,
                view.name,
                view.allocation,
                rank.allocations.len()
            ))
        })?;
        let extent = *extents.get(allocation.name.as_str()).ok_or_else(|| {
            Error::Manifest(format!(
                "rank {} prepared weight {:?} names allocation {:?} with no extent",
                rank.rank, view.name, allocation.name
            ))
        })?;
        let end = view.offset.checked_add(view.nbytes).ok_or_else(|| {
            Error::Manifest(format!(
                "rank {} prepared weight {:?} offset overflows u64",
                rank.rank, view.name
            ))
        })?;
        if view.nbytes == 0 || end > extent {
            return Err(Error::Manifest(format!(
                "rank {} prepared weight {:?} range {}+{} B exceeds allocation {:?} ({extent} B)",
                rank.rank, view.name, view.offset, view.nbytes, allocation.name
            )));
        }
        for source in &view.sources {
            if source.ranges.is_empty() && source.pieces.is_empty() {
                return Err(Error::Manifest(format!(
                    "rank {} prepared weight {:?} has a source with neither ranges nor pieces",
                    rank.rank, view.name
                )));
            }
            for piece in &source.pieces {
                if (!piece.extents.is_empty()
                    && (piece.extents.len() != piece.source_strides.len()
                        || piece.extents.len() != piece.destination_strides.len()))
                    || piece.contiguous_bytes == 0
                {
                    return Err(Error::Manifest(format!(
                        "rank {} prepared weight {:?} source piece has inconsistent extents/strides",
                        rank.rank, view.name
                    )));
                }
                let cells = piece
                    .extents
                    .iter()
                    .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "rank {} prepared weight {:?} source piece extent overflows u64",
                            rank.rank, view.name
                        ))
                    })?;
                let piece_bytes = cells.checked_mul(piece.contiguous_bytes).ok_or_else(|| {
                    Error::Manifest(format!(
                        "rank {} prepared weight {:?} source piece bytes overflow u64",
                        rank.rank, view.name
                    ))
                })?;
                let destination_end = piece
                    .destination_offset
                    .checked_add(piece_bytes)
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "rank {} prepared weight {:?} source piece overflows u64",
                            rank.rank, view.name
                        ))
                    })?;
                let source_end = piece
                    .source_offset
                    .checked_add(piece_bytes)
                    .ok_or_else(|| {
                        Error::Manifest(format!(
                            "rank {} prepared weight {:?} source offset overflows u64",
                            rank.rank, view.name
                        ))
                    })?;
                if destination_end > view.nbytes {
                    return Err(Error::Manifest(format!(
                        "rank {} prepared weight {:?} source piece ends at {destination_end} B \
                         outside the {} B view",
                        rank.rank, view.name, view.nbytes
                    )));
                }
                if source_end < piece.source_offset {
                    return Err(Error::Manifest(format!(
                        "rank {} prepared weight {:?} source piece underflows u64",
                        rank.rank, view.name
                    )));
                }
            }
            let _ = source.concatenation_axis;
            let _ = &source.tensor;
        }
    }
    let mut unavailable = BTreeSet::new();
    for name in &catalog.unavailable {
        if name.is_empty() || !unavailable.insert(name.as_str()) {
            return Err(Error::Manifest(format!(
                "rank {} prepared-weight unavailable list repeats an empty or duplicate name",
                rank.rank
            )));
        }
    }
    Ok(())
}

/// The scheduler graph kinds (`ExecutionGraph.kind`) this build executes.
pub(super) const SERVED_GRAPH_KINDS: [&str; 11] = [
    "init",
    "restore",
    "snapshot",
    "prefill",
    "terminal_prefill",
    "scored_prefill",
    "decode",
    "speculative",
    "mixed",
    "resume",
    "vision",
];

/// Whether `name` claims a graph family this build selects and stages.
///
/// The families are the maintenance and ladder graphs (`init`, `restore`,
/// `snapshot`, `prefill`, `terminal_prefill`, `scored_prefill`, `decode`,
/// `resume`, `vision`, `audio`) and both speculative spellings. A graph outside
/// every family is not a required graph: a later export may add one, and this
/// build must load the package and leave that graph unused rather than refuse
/// the load. A graph inside a family is required, so its operation, name and
/// descriptor must still agree exactly.
#[must_use]
pub fn is_served_graph_name(name: &str) -> bool {
    const FAMILIES: [&str; 14] = [
        "init",
        "restore",
        "snapshot",
        "prefill",
        "terminal_prefill",
        "scored_prefill",
        "decode",
        "resume",
        "vision",
        "audio",
        "speculative",
        "packed-speculative",
        "packed-proposal",
        "packed-verify",
    ];
    FAMILIES.iter().any(|family| name.starts_with(family))
}

/// The execution and semantic catalogs must use operation names this build
/// knows, except for a graph outside every served name family: a later export
/// may add one, and it is listed as present/not used instead of failing the
/// load (see [`unserved_graphs`]). Required graphs keep every check: a
/// served-family name with an unknown `ExecutionGraph.kind`, a sampling mode
/// other than `general`, a speculative descriptor that disagrees with its
/// name, or a reserved `GraphOperation` is still a refusal.
pub(super) fn validate_execution_shape(
    directory: &Directory,
    contract: &SemanticContract,
    input_frame_bytes: u64,
) -> Result<()> {
    if input_frame_bytes == 0 || !input_frame_bytes.is_multiple_of(8) {
        return Err(Error::Manifest(format!(
            "input frame is {input_frame_bytes} B; it must be a positive multiple of eight"
        )));
    }
    let scheduler = directory
        .scheduler
        .as_ref()
        .ok_or_else(|| Error::Manifest("execution manifest carries no scheduler layout".into()))?;
    let mut graph_names = BTreeSet::new();
    for graph in &scheduler.graphs {
        if graph.name.is_empty() || !graph_names.insert(graph.name.as_str()) {
            return Err(Error::Manifest(
                "execution graph names must be nonempty and unique".into(),
            ));
        }
        // Outside every served name family this graph may use a later ABI.
        // The boot lists it as present/not used; no ladder selects it.
        if !is_served_graph_name(&graph.name) {
            continue;
        }
        if !SERVED_GRAPH_KINDS.contains(&graph.kind.as_str()) {
            return Err(Error::Manifest(format!(
                "execution graph {} declares unsupported kind {:?}",
                graph.name, graph.kind
            )));
        }
        if graph.sampling_mode != "general" {
            return Err(Error::Manifest(format!(
                "execution graph {} declares unsupported sampling mode {:?}",
                graph.name, graph.sampling_mode
            )));
        }
        // ABI 5/ABI 6 with contract 3 describes the complete speculative
        // operation in the execution row itself: the name is only a locator,
        // the descriptor is the signed geometry. Require them to agree so a
        // graph cannot be selected by a name the package did not prepare.
        if matches!(scheduler.abi_version, 5 | 6)
            && contract.version == 3
            && graph.kind == "speculative"
        {
            validate_speculative_agreement(graph, contract)?;
        }
    }
    let mut contract_names = BTreeSet::new();
    for graph in &contract.graphs {
        if graph.name.is_empty() || !contract_names.insert(graph.name.as_str()) {
            return Err(Error::Manifest(
                "prepared contract graph names must be nonempty and unique".into(),
            ));
        }
        if !is_served_graph_name(&graph.name) {
            continue;
        }
        if !matches!(graph.kind, 1..=9 | 12 | 14) {
            return Err(Error::Unsupported {
                feature: "graph-operation",
                detail: format!(
                    "graph {} declares GraphOperation {}; payload format 2 supports 1-9, 12 \
                     and 14 (10, 11 and 13 are reserved, 0 is unspecified)",
                    graph.name, graph.kind
                ),
            });
        }
        // Upstream defines `TERMINAL_PREFILL` from prepared contract 3
        // (`39dbfb93` is one); an ABI-4 contract-2 package predates it, so a
        // 14 there is refused rather than staged as an ordinary prefill.
        if graph.kind == crate::contract::TERMINAL_PREFILL && contract.version < 3 {
            return Err(Error::Unsupported {
                feature: "graph-operation",
                detail: format!(
                    "graph {} declares TERMINAL_PREFILL (14) in prepared model contract {}; \
                     it requires contract 3 or later",
                    graph.name, contract.version
                ),
            });
        }
        // Field 10 is upstream's contract-4 declaration of the minimum rows a
        // terminal chunk rebuilds. This runtime refuses contract 4 and serves
        // contract-3 terminal exports with the recipe minimum
        // (`sliding_window + 1`), so a declared value would be ignored. Refuse
        // it instead.
        if graph.terminal_prefill_min_tokens != 0 {
            return Err(Error::Unsupported {
                feature: "terminal-prefill-min-tokens",
                detail: format!(
                    "graph {} declares terminal_prefill_min_tokens {} (GraphContract field 10, \
                     upstream prepared contract 4); this runtime serves contract-3 terminal \
                     exports only, with the recipe minimum of 129 rows",
                    graph.name, graph.terminal_prefill_min_tokens
                ),
            });
        }
        if contract.version == 3 && graph.kind == 8 && graph.draft_cursor.is_none() {
            return Err(Error::Manifest(format!(
                "speculative graph {} declares no draft completion cursor; an ABI 5/6 \
                 contract-3 complete operation must name the continuation state its commit reads",
                graph.name
            )));
        }
    }
    Ok(())
}
