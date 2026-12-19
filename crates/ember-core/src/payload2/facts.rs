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
//! * payload-2 contract facts (served families, execution shape) —
//!   `docs/01-format.md` and `docs/133` in this repository.
//!
//! Kernel-exact (c) arithmetic, proved against the package on recorded tensors:
//! * head partitions, flags and execution shape —
//!   `manifest_wire_golden.json`-pinned `gb202_context_matches_the_pinned_package`,
//!   `abi5_contract3_without_tuning_preflights`, and the `abi5-*`/`tp2-mutants`
//!   corpus (`fixtures/independence-corpus.sha256`).
//! * completion row widths (16 header words, a 24-word ABI-4 record, an 8-word
//!   legacy row): the geometry follows from these widths, the signed
//!   `completion_token_capacity` and `concurrency.next_power_of_two()`, so
//!   `super::validate::validate_completion_geometry` derives it instead of
//!   matching a kernel. a60e3d87 declares capacity 8 and concurrency 32, which
//!   gives `[2, 32, 24]` and `[2, 32, 7]`;
//!   `the_official_package_completion_geometry_is_derived_from_its_declaration`
//!   pins that, and `a_completion_table_wider_than_eight_tokens_is_accepted`
//!   plus `abi6_shallow_capacity_sizes_the_optional_completion_frames` prove the
//!   general rule.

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

    pub(super) fn validate_publisher_body(&self, package_body: &[u8]) -> Result<()> {
        let package = Msg::new(package_body);
        let publisher = package
            .msg(5)?
            .ok_or_else(|| Error::Manifest("package has no publisher metadata".into()))?;
        let mut f_ns: Option<crate::pb::Field<'_>> = None;
        let mut f_src: Option<crate::pb::Field<'_>> = None;
        let mut f_dev: Option<crate::pb::Field<'_>> = None;
        for field in crate::pb::iter_fields(publisher.0) {
            let field = field?;
            match field.num {
                1 if f_ns.is_none() => f_ns = Some(field),
                2 if f_src.is_none() => f_src = Some(field),
                3 if f_dev.is_none() => f_dev = Some(field),
                _ => {}
            }
        }
        let namespace = f_ns
            .and_then(|f| f.as_bytes())
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let source = f_src
            .and_then(|f| f.as_bytes())
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default();
        let development = f_dev.and_then(|f| f.as_u64()).unwrap_or(0) != 0;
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

pub(super) fn validate_prepared_catalog(rank: &Rank, alloc_extents: &[u64]) -> Result<()> {
    let Some(catalog) = rank.prepared_weights.as_ref() else {
        return Ok(());
    };
    if catalog.version != 1 {
        return Err(Error::Manifest(format!(
            "rank {} prepared-weight catalog version {} is unsupported; expected 1",
            rank.rank, catalog.version
        )));
    }
    let mut names: FastSet<&str> = fast_set_with_capacity(catalog.views.len());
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
        let extent = *alloc_extents.get(view.allocation).ok_or_else(|| {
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
    let mut unavailable: FastSet<&str> = fast_set_with_capacity(catalog.unavailable.len());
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

/// Prefix used by dual-mode DP-EP packages for embedded low-load
/// TP-Attention + EP-MoE execution graphs.
pub const NARROW_GRAPH_PREFIX: &str = "narrow-";

/// Strip a context-parallel sharded-KV decode graph prefix (`cp4_` or `cp2_`)
/// when `name` names a served CP sharded-KV decode or speculative graph
/// (`cp{2,4}_decode*`, `cp{2,4}_speculative*`, `cp{2,4}_packed-speculative*`,
/// `cp{2,4}_packed-proposal*`, `cp{2,4}_packed-verify*`).
///
/// Strictly rejects CP prefill graphs (`cp4_prefill*`), nested prefixes
/// (`cp4_cp4_*`, `cp4_narrow-*`), and unprefixed/narrow graphs.
#[must_use]
pub fn strip_cp_decode_graph_prefix(name: &str) -> Option<(usize, &str)> {
    let (group, tail) = if let Some(rest) = name.strip_prefix("cp4_") {
        (4usize, rest)
    } else if let Some(rest) = name.strip_prefix("cp2_") {
        (2usize, rest)
    } else {
        return None;
    };
    const CP_DECODE_FAMILIES: [&str; 5] = [
        "decode",
        "speculative",
        "packed-speculative",
        "packed-proposal",
        "packed-verify",
    ];
    CP_DECODE_FAMILIES
        .iter()
        .any(|family| tail.starts_with(family))
        .then_some((group, tail))
}

/// True when `name` names a served CP sharded-KV decode or speculative graph.
#[must_use]
pub fn is_cp_decode_graph_name(name: &str) -> bool {
    strip_cp_decode_graph_prefix(name).is_some()
}

/// Whether `name` claims a graph family this build selects and stages.
///
/// The families are the maintenance and ladder graphs (`init`, `restore`,
/// `snapshot`, `prefill`, `terminal_prefill`, their packed variants including
/// compact `packed-prefill-b{B}-w{W}-p{P}` and
/// `packed-terminal-prefill-b{B}-w{W}-p{P}`, wide-only `coexec_prefill{T}`
/// DP-EP co-execution prefill graphs, `cp{2,4}_prefill{T}` CP prefill graphs,
/// `cp{2,4}_{decode,speculative,packed-speculative,packed-proposal,packed-verify}*` CP sharded-KV
/// decode graphs, `scored_prefill`, `decode`, `resume`, `vision`, `audio`) and
/// the speculative families. Dual-catalog `narrow-*` spellings follow the same
/// path as their unprefixed logical names, except wide-only `coexec_prefill*`
/// and `cp{2,4}_*`. A graph outside every family is not required: a later
/// export may add one, and this build must leave it unused rather than refuse
/// the load. A graph inside a family is required, so its operation, name and
/// descriptor must still agree exactly.
#[must_use]
pub fn is_served_graph_name(name: &str) -> bool {
    if name.starts_with("coexec_prefill")
        || name.starts_with("cp4_prefill")
        || name.starts_with("cp2_prefill")
        || is_cp_decode_graph_name(name)
    {
        return true;
    }
    const FAMILIES: [&str; 18] = [
        "init",
        "restore",
        "snapshot",
        "prefill",
        "terminal_prefill",
        "packed_prefill",
        "terminal_packed_prefill",
        "packed-prefill",
        "packed-terminal-prefill",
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
    let logical = name.strip_prefix(NARROW_GRAPH_PREFIX).unwrap_or(name);
    FAMILIES.iter().any(|family| logical.starts_with(family))
}

fn parse_coexec_prefill_capacity(rest: &str) -> Option<u64> {
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let cap = rest.parse::<u64>().ok()?;
    (cap > 0).then_some(cap)
}

fn parse_cp_prefill_capacity(rest: &str, cp_group: u64) -> Option<u64> {
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let cap = rest.parse::<u64>().ok()?;
    let align = 2 * cp_group;
    (cap > 0 && cap.is_multiple_of(align)).then_some(cap)
}

fn parse_compact_packed_prefill(logical: &str, prefix: &str) -> Option<(u64, u64, u64)> {
    let rest = logical.strip_prefix(prefix)?;
    let rest = rest.strip_suffix("-no-mtp").unwrap_or(rest);
    let mut parts = rest.split('-');
    let batch = parts.next()?.strip_prefix('b')?.parse::<u64>().ok()?;
    let width = parts.next()?.strip_prefix('w')?.parse::<u64>().ok()?;
    let packed = parts.next()?.strip_prefix('p')?.parse::<u64>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((batch, width, packed))
}

/// Validate the explicit token extent before it is used by either scheduler
/// preflight or the independent rank-local Engram geometry check. Speculative
/// descriptors have their own name/geometry agreement in scheduler preflight.
pub(super) fn validate_packed_capacity(
    name: &str,
    kind: &str,
    batch: u64,
    tokens: u64,
    packed: u64,
) -> Result<()> {
    if let Some(rest) = name.strip_prefix("coexec_prefill") {
        let Some(name_tokens) = parse_coexec_prefill_capacity(rest) else {
            return Err(Error::Manifest(format!(
                "execution graph {name} must follow coexec_prefill{{T}}[-no-mtp]"
            )));
        };
        if kind != "prefill" {
            return Err(Error::Manifest(format!(
                "execution graph {name} must declare kind \"prefill\", got {kind:?}"
            )));
        }
        if batch != 1 || tokens != name_tokens || packed != 0 {
            return Err(Error::Manifest(format!(
                "execution graph {name} descriptor (batch_capacity {batch}, token_capacity {tokens}, \
                 packed_token_capacity {packed}) disagrees with coexec_prefill geometry \
                 (batch_capacity 1, token_capacity {name_tokens}, packed_token_capacity 0)"
            )));
        }
        return Ok(());
    }
    if let Some((cp_group, prefix, rest)) = name
        .strip_prefix("cp4_prefill")
        .map(|r| (4u64, "cp4_prefill", r))
        .or_else(|| {
            name.strip_prefix("cp2_prefill")
                .map(|r| (2u64, "cp2_prefill", r))
        })
    {
        let Some(name_tokens) = parse_cp_prefill_capacity(rest, cp_group) else {
            return Err(Error::Manifest(format!(
                "execution graph {name} must follow {prefix}{{T}}[-no-mtp] with T > 0 divisible by {}",
                2 * cp_group
            )));
        };
        if kind != "prefill" {
            return Err(Error::Manifest(format!(
                "execution graph {name} must declare kind \"prefill\", got {kind:?}"
            )));
        }
        if batch != 1 || tokens != name_tokens || packed != 0 {
            return Err(Error::Manifest(format!(
                "execution graph {name} descriptor (batch_capacity {batch}, token_capacity {tokens}, \
                 packed_token_capacity {packed}) disagrees with {prefix} geometry \
                 (batch_capacity 1, token_capacity {name_tokens}, packed_token_capacity 0)"
            )));
        }
        return Ok(());
    }
    if let Some((_, cp_tail)) = strip_cp_decode_graph_prefix(name) {
        if cp_tail.starts_with("decode") {
            if kind != "decode" {
                return Err(Error::Manifest(format!(
                    "execution graph {name} must declare kind \"decode\", got {kind:?}"
                )));
            }
            if packed != 0 {
                return Err(Error::Manifest(format!(
                    "execution graph {name} of kind decode must not declare nonzero packed_token_capacity {packed}"
                )));
            }
            return Ok(());
        }
        if kind != "speculative" {
            return Err(Error::Manifest(format!(
                "execution graph {name} must declare kind \"speculative\", got {kind:?}"
            )));
        }
        return Ok(());
    }
    let logical = name.strip_prefix(NARROW_GRAPH_PREFIX).unwrap_or(name);
    let compact_family = if logical.starts_with("packed-terminal-prefill") {
        Some(("packed-terminal-prefill-", "terminal_prefill"))
    } else if logical.starts_with("packed-prefill") {
        Some(("packed-prefill-", "prefill"))
    } else {
        None
    };
    if let Some((prefix, expected_kind)) = compact_family {
        let Some((name_batch, name_width, name_packed)) =
            parse_compact_packed_prefill(logical, prefix)
        else {
            return Err(Error::Manifest(format!(
                "execution graph {name} must follow {prefix}b{{B}}-w{{W}}-p{{P}}[-no-mtp]"
            )));
        };
        if kind != expected_kind {
            return Err(Error::Manifest(format!(
                "execution graph {name} must declare kind \"{expected_kind}\", got {kind:?}"
            )));
        }
        if batch != name_batch || tokens != name_width || packed != name_packed {
            return Err(Error::Manifest(format!(
                "execution graph {name} descriptor (batch_capacity {batch}, token_capacity {tokens}, \
                 packed_token_capacity {packed}) disagrees with name geometry \
                 (b{name_batch}-w{name_width}-p{name_packed})"
            )));
        }
        if batch <= 1 || tokens == 0 || packed < tokens || packed > batch.saturating_mul(tokens) {
            return Err(Error::Manifest(format!(
                "execution graph {name} declares invalid compact packed_token_capacity {packed}: \
                 requires batch_capacity > 1, token_capacity > 0, and token_capacity <= \
                 packed_token_capacity <= batch_capacity * token_capacity \
                 (batch_capacity {batch}, token_capacity {tokens})"
            )));
        }
        return Ok(());
    }
    if packed == 0 || kind == "speculative" {
        return Ok(());
    }
    if matches!(kind, "prefill" | "terminal_prefill") {
        if batch > 1 && packed == tokens {
            return Ok(());
        }
        return Err(Error::Manifest(format!(
            "execution graph {name} declares packed_token_capacity {packed}: {kind} requires \
             batch_capacity > 1 and packed_token_capacity == token_capacity \
             (batch_capacity {batch}, token_capacity {tokens})"
        )));
    }
    Err(Error::Manifest(format!(
        "execution graph {name} of kind {kind} must not declare nonzero packed_token_capacity {packed}"
    )))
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
    let mut graph_names: FastSet<&str> = fast_set_with_capacity(scheduler.graphs.len());
    let mut contract_by_name: Option<FastMap<&str, &SemanticGraph>> = None;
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
        validate_packed_capacity(
            &graph.name,
            &graph.kind,
            graph.batch_capacity,
            graph.token_capacity,
            graph.packed_token_capacity,
        )?;
        // ABI 5/ABI 6 with contract 3 describes the complete speculative
        // operation in the execution row itself: the name is only a locator,
        // the descriptor is the signed geometry. Require them to agree so a
        // graph cannot be selected by a name the package did not prepare.
        if matches!(scheduler.abi_version, 5 | 6)
            && contract.version == 3
            && graph.kind == "speculative"
        {
            let map = contract_by_name.get_or_insert_with(|| {
                let mut m = fast_map_with_capacity(contract.graphs.len());
                for candidate in &contract.graphs {
                    m.entry(candidate.name.as_str()).or_insert(candidate);
                }
                m
            });
            let semantic_graph = map.get(graph.name.as_str()).copied();
            validate_speculative_agreement_with(graph, semantic_graph)?;
        }
    }
    let mut contract_names: FastSet<&str> = fast_set_with_capacity(contract.graphs.len());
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
