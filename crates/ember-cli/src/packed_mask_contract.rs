//! Rank-local split verification interface. A named allocation is not evidence
//! that a captured program publishes proposals or uses the staged target rows.
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use anyhow::{ensure, Context, Result};
use ember_core::manifest::{Memory, SchedulerBuffer};
use ember_core::mtp::{SplitPhase, SplitSpecGraph};
use ember_core::{CatalogRow, Graph, Tokenizer};

use crate::contract_stage::{is_sampling_prefill, kind, PackageContracts};
use crate::session::buffer_va;
use crate::Session;

const IDS: &str = "packed_grammar_drafts";
const MASK: &str = "packed_grammar_mask";
const SA_DRAFTS: &str = "sa_extension_drafts";
const SA_LENGTHS: &str = "sa_extension_lengths";
/// Number of graphs fetched and scanned per bounded batch so peak host
/// memory stays modest while parallelizing decompression and protobuf scanning
/// across cores.
const PACKED_MASK_GRAPH_BATCH: usize = 16;

const NO_ROLE: u8 = u8::MAX;
const TARGET_KERNELS: [&str; 13] = [
    "_publish_packed_grammar_drafts",
    "_score_tiles",
    "_finish_distribution",
    "_selected_records",
    "_correction_tiles",
    "_complete_block",
    "_scores",
    "_admission_copy",
    "_admission_finish",
    "_target_scores_kernel",
    "_target_scores_finish",
    "_target_scores_compact_kernel",
    "_target_scores_compact_finish",
];

const ROLE_PUBLISH_DRAFTS: usize = 0;
const ROLE_SCORE_TILES: usize = 1;
const ROLE_FINISH_DIST: usize = 2;
const ROLE_SELECTED_RECORDS: usize = 3;
const ROLE_CORRECTION_TILES: usize = 4;
const ROLE_COMPLETE_BLOCK: usize = 5;
const ROLE_SCORES: usize = 6;
const ROLE_ADMISSION_COPY: usize = 7;
const ROLE_ADMISSION_FINISH: usize = 8;
const ROLE_TARGET_SCORES: usize = 9;
const ROLE_TARGET_FINISH: usize = 10;
const ROLE_TARGET_SCORES_COMPACT: usize = 11;
const ROLE_TARGET_FINISH_COMPACT: usize = 12;

/// Upper bound on captured dense or compact full-vocab score/finish chunks per
/// graph so a malformed graph cannot cause unbounded allocation during
/// attestation.
const MAX_DENSE_CHUNKS: usize = 4096;

const fn role_allows_multiple(role: u8) -> bool {
    matches!(
        role as usize,
        ROLE_TARGET_SCORES
            | ROLE_TARGET_FINISH
            | ROLE_TARGET_SCORES_COMPACT
            | ROLE_TARGET_FINISH_COMPACT
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RoleLaunch {
    grid_x: u64,
    args: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum RoleMatch {
    #[default]
    Missing,
    One(RoleLaunch),
    Many(Vec<RoleLaunch>),
    Ambiguous,
    TooMany,
}

impl RoleMatch {
    fn is_missing(&self) -> bool {
        matches!(self, Self::Missing)
    }

    fn should_capture(&self, allow_multiple: bool) -> bool {
        if allow_multiple {
            match self {
                Self::Missing | Self::One(_) => true,
                Self::Many(launches) => launches.len() < MAX_DENSE_CHUNKS,
                Self::Ambiguous | Self::TooMany => false,
            }
        } else {
            matches!(self, Self::Missing)
        }
    }

    fn record_launch(&mut self, launch: RoleLaunch, allow_multiple: bool) {
        if !allow_multiple {
            match self {
                Self::Missing => *self = Self::One(launch),
                Self::One(_) | Self::Many(_) | Self::Ambiguous | Self::TooMany => {
                    *self = Self::Ambiguous;
                }
            }
            return;
        }
        match std::mem::take(self) {
            Self::Missing => *self = Self::One(launch),
            Self::One(first) => *self = Self::Many(vec![first, launch]),
            Self::Many(mut launches) => {
                if launches.len() < MAX_DENSE_CHUNKS {
                    launches.push(launch);
                    *self = Self::Many(launches);
                } else {
                    *self = Self::TooMany;
                }
            }
            Self::Ambiguous => *self = Self::Ambiguous,
            Self::TooMany => *self = Self::TooMany,
        }
    }

    fn record_overflow(&mut self, allow_multiple: bool) {
        *self = if allow_multiple {
            Self::TooMany
        } else {
            Self::Ambiguous
        };
    }

    fn as_unique_launch(&self, graph_name: &str, kernel_name: &str) -> Result<&RoleLaunch> {
        match self {
            Self::Missing => anyhow::bail!("{graph_name}: missing {kernel_name}"),
            Self::One(launch) => Ok(launch),
            Self::Many(_) | Self::Ambiguous | Self::TooMany => {
                // Multi-launch roles (the only roles that can yield `TooMany`)
                // are read through `as_launches`; treat any duplicate here as ambiguous.
                anyhow::bail!("{graph_name}: ambiguous {kernel_name}")
            }
        }
    }

    fn as_unique(&self, graph_name: &str, kernel_name: &str) -> Result<&[Vec<u8>]> {
        Ok(self
            .as_unique_launch(graph_name, kernel_name)?
            .args
            .as_slice())
    }

    fn as_launches(&self, graph_name: &str, kernel_name: &str) -> Result<&[RoleLaunch]> {
        match self {
            Self::Missing => anyhow::bail!("{graph_name}: missing {kernel_name}"),
            Self::One(launch) => Ok(std::slice::from_ref(launch)),
            Self::Many(launches) => Ok(launches.as_slice()),
            Self::Ambiguous => anyhow::bail!("{graph_name}: ambiguous {kernel_name}"),
            Self::TooMany => anyhow::bail!(
                "{graph_name}: too many {kernel_name} launches (exceeds cap of {MAX_DENSE_CHUNKS})"
            ),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ExtractedRoles {
    slots: [RoleMatch; TARGET_KERNELS.len()],
}

impl ExtractedRoles {
    fn should_capture(&self, role: u8) -> bool {
        self.slots[role as usize].should_capture(role_allows_multiple(role))
    }

    fn record_node(
        &mut self,
        catalog: u64,
        grid_x: u64,
        cat_to_role: &[u8],
        args: impl FnOnce() -> Vec<Vec<u8>>,
    ) {
        let Some(&role) = usize::try_from(catalog)
            .ok()
            .and_then(|i| cat_to_role.get(i))
        else {
            return;
        };
        if role != NO_ROLE {
            let allow_multiple = role_allows_multiple(role);
            let slot = &mut self.slots[role as usize];
            if slot.should_capture(allow_multiple) {
                slot.record_launch(
                    RoleLaunch {
                        grid_x,
                        args: args(),
                    },
                    allow_multiple,
                );
            } else {
                slot.record_overflow(allow_multiple);
            }
        }
    }

    fn args(&self, graph_name: &str, role: usize) -> Result<&[Vec<u8>]> {
        self.slots[role].as_unique(graph_name, TARGET_KERNELS[role])
    }

    fn launches(&self, graph_name: &str, role: usize) -> Result<&[RoleLaunch]> {
        self.slots[role].as_launches(graph_name, TARGET_KERNELS[role])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Layout {
    pub drafts_va: u64,
    pub mask_va: u64,
    pub batch: usize,
    pub depth: usize,
    pub width: usize,
    pub words: usize,
}

/// Non-fatal attestation result for wide DP-EP width-1 (`speculative{B}x1`)
/// overlap on DSML-masked sessions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WidthOneAttestation {
    pub attested: bool,
    pub reason: Option<String>,
}

/// Full non-fatal capability summary produced alongside an attested [`Layout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackedMaskAttestation {
    pub width_one: WidthOneAttestation,
    /// True when every active proposal graph (wide, plus narrow and CP-decode
    /// when dual-mode is active) binds `sampling_grammar_mask` as a contract
    /// input so per-slot admission/prefill masks are reset to `AllOnes` before
    /// speculative draft proposal runs.
    pub proposals_bind_slot_mask: bool,
}

fn check_plane(buf: &SchedulerBuffer, shape: &[u64]) -> Result<()> {
    ensure!(
        buf.dtype == "int32" && buf.shape == shape && buf.layout.len() == shape.len(),
        "{}: expected int32 {shape:?}",
        buf.name
    );
    let mut n = 1u64;
    for (&len, &stride) in shape.iter().zip(&buf.layout).rev() {
        ensure!(len > 0 && stride == n, "{}: non-contiguous plane", buf.name);
        n = n.checked_mul(len).context("grammar plane size overflow")?;
    }
    ensure!(
        n.checked_mul(4) == Some(buf.capacity),
        "{}: wrong byte extent",
        buf.name
    );
    Ok(())
}

/// Validate `row_slot_ids` consistently with `session::graph::decode_dtype_ok`:
/// accept 4-byte `int32` or `uint32` contiguous 1-D storage and tolerate padded
/// buffer capacities (`capacity >= slots_capacity * 4`).
///
/// Note: `detect()` pre-destructures a rank-1 `[slots_capacity]` shape before
/// calling this helper, so the `buf.shape == [slots_capacity]` check acts as a
/// defensive standalone contract invariant (exercised directly by unit tests)
/// while `detect()` relies on this helper for dtype, `layout == [1]`,
/// `slots_capacity > 0`, and `capacity >= slots_capacity * 4`.
fn check_slot_ids_plane(buf: &SchedulerBuffer, slots_capacity: u64) -> Result<()> {
    ensure!(
        matches!(buf.dtype.as_str(), "int32" | "uint32")
            && buf.shape == [slots_capacity]
            && buf.layout == [1],
        "{}: expected contiguous int32/uint32 [{slots_capacity}]",
        buf.name
    );
    ensure!(slots_capacity > 0, "{}: empty slot plane", buf.name);
    let min_bytes = slots_capacity
        .checked_mul(4)
        .context("slot plane size overflow")?;
    ensure!(
        buf.capacity >= min_bytes,
        "{}: byte extent {} smaller than required {min_bytes}",
        buf.name,
        buf.capacity
    );
    Ok(())
}

fn pointer_from_args(args: &[Vec<u8>], index: usize) -> Result<u64> {
    args.get(index)
        .and_then(|bytes| bytes.as_slice().try_into().ok().map(u64::from_le_bytes))
        .filter(|&va| va != 0)
        .with_context(|| format!("missing pointer at kernel argument {index}"))
}

/// Read an 8-byte little-endian `u64` pointer argument that may be `0` (`NULL`).
/// Used only for `Candidates` (`drafts`) on width-1 (`speculative{B}x1`) graphs,
/// where PyTorch allocates a zero-element `[B, 0]` CUDA tensor whose `data_ptr()`
/// is `0` and `MAX_PREFIX == 0` never dereferences it.
fn nullable_pointer_from_args(args: &[Vec<u8>], index: usize) -> Result<u64> {
    args.get(index)
        .and_then(|bytes| bytes.as_slice().try_into().ok().map(u64::from_le_bytes))
        .with_context(|| format!("missing u64 argument at kernel argument {index}"))
}

/// Read a non-negative little-endian integer scalar argument (`i32` or `i64` in
/// captured Triton launch records) as `u64`.
fn scalar_u64_from_args(args: &[Vec<u8>], index: usize) -> Result<u64> {
    let bytes = args
        .get(index)
        .with_context(|| format!("missing scalar argument at kernel argument {index}"))?;
    match bytes.as_slice() {
        [b0, b1, b2, b3] => {
            let v = i32::from_le_bytes([*b0, *b1, *b2, *b3]);
            u64::try_from(v)
                .with_context(|| format!("negative i32 scalar {v} at kernel argument {index}"))
        }
        [b0, b1, b2, b3, b4, b5, b6, b7] => {
            let v = i64::from_le_bytes([*b0, *b1, *b2, *b3, *b4, *b5, *b6, *b7]);
            u64::try_from(v)
                .with_context(|| format!("negative i64 scalar {v} at kernel argument {index}"))
        }
        other => anyhow::bail!(
            "unexpected scalar argument byte width {} at kernel argument {index}",
            other.len()
        ),
    }
}

fn build_catalog_role_map(catalog: &[CatalogRow]) -> Vec<u8> {
    catalog
        .iter()
        .map(|row| {
            TARGET_KERNELS
                .iter()
                .position(|&name| row.function == name)
                .map_or(NO_ROLE, |idx| idx as u8)
        })
        .collect()
}

fn parse_dims_x(bytes: &[u8]) -> ember_core::Result<u64> {
    let mut i = 0usize;
    let mut k = 0usize;
    let mut x = 0u64;
    while i < bytes.len() && k < 3 {
        let v = ember_core::pb::read_varint(bytes, &mut i)?;
        if k == 0 {
            x = v;
        }
        k += 1;
    }
    Ok(x)
}

fn parse_node_arg_wire(buf: &[u8], capture: bool) -> ember_core::Result<Option<Vec<u8>>> {
    if buf.len() >= 2 && buf[0] == 0x0a {
        let b1 = buf[1];
        if b1 < 0x80 && 2 + usize::from(b1) == buf.len() {
            return Ok(capture.then(|| buf[2..].to_vec()));
        }
    }
    let mut f1: Option<ember_core::pb::Val<'_>> = None;
    for field in ember_core::pb::iter_fields(buf) {
        let field = field?;
        if f1.is_none() && field.num == 1 {
            f1 = Some(field.value);
        }
    }
    if !capture {
        return Ok(None);
    }
    Ok(Some(match f1 {
        Some(ember_core::pb::Val::Bytes(b)) => b.to_vec(),
        Some(ember_core::pb::Val::Varint(v)) => v.to_le_bytes().to_vec(),
        _ => Vec::new(),
    }))
}

/// Zero-allocation streaming scan of a canonical `NodeMsg` payload matching
/// `ember_core::Graph::parse`'s `parse_node`, allocating argument bytes only
/// for packed-mask contract kernels launched in the graph.
///
/// Returns `Ok(false)` when field 5 precedes field 1 so the caller delegates
/// that single record to `Graph::parse`.
fn scan_node_msg_roles(
    buf: &[u8],
    cat_to_role: &[u8],
    roles: &mut ExtractedRoles,
) -> ember_core::Result<bool> {
    let mut seen_catalog = false;
    let mut role = NO_ROLE;
    let mut seen_grid = false;
    let mut grid: &[u8] = &[];
    let mut seen_block = false;
    let mut block: &[u8] = &[];
    let mut capture_args = false;
    let mut args: Vec<Vec<u8>> = Vec::new();
    for field in ember_core::pb::iter_fields(buf) {
        let field = field?;
        match field.num {
            1 if !seen_catalog => {
                seen_catalog = true;
                let catalog = field.as_u64().unwrap_or(0);
                role = usize::try_from(catalog)
                    .ok()
                    .and_then(|idx| cat_to_role.get(idx).copied())
                    .unwrap_or(NO_ROLE);
                capture_args = role != NO_ROLE && roles.should_capture(role);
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
                if let ember_core::pb::Val::Bytes(b) = field.value {
                    if !seen_catalog {
                        return Ok(false);
                    }
                    if let Some(arg) = parse_node_arg_wire(b, capture_args)? {
                        if args.is_empty() {
                            args.reserve(16);
                        }
                        args.push(arg);
                    }
                }
            }
            6 => {
                if let ember_core::pb::Val::Bytes(b) = field.value {
                    for sf in ember_core::pb::iter_fields(b) {
                        let _ = sf?;
                    }
                }
            }
            _ => {}
        }
    }
    let grid_x = if !grid.is_empty() {
        parse_dims_x(grid)?
    } else {
        0
    };
    if !block.is_empty() {
        let _ = parse_dims_x(block)?;
    }
    if !seen_catalog {
        // Proto3 default catalog index is 0 when field 1 is omitted (and no
        // field 5 was seen, so the node has zero arguments).
        role = cat_to_role.first().copied().unwrap_or(NO_ROLE);
        capture_args = role != NO_ROLE && roles.should_capture(role);
    }
    if role != NO_ROLE {
        let allow_multiple = role_allows_multiple(role);
        let slot = &mut roles.slots[role as usize];
        if capture_args {
            slot.record_launch(RoleLaunch { grid_x, args }, allow_multiple);
        } else {
            slot.record_overflow(allow_multiple);
        }
    }
    Ok(true)
}

fn extract_launch_roles(graph: &Graph, cat_to_role: &[u8]) -> ExtractedRoles {
    let mut roles = ExtractedRoles::default();
    for node in graph.nodes() {
        roles.record_node(node.catalog, node.grid[0], cat_to_role, || {
            node.args.clone()
        });
    }
    roles
}

/// Extract packed-mask kernel roles from pre-filtered selected nodes returned by
/// [`ember_core::rank::LowerPlan::extract_selected_nodes_batch`], moving each
/// matched node's argument bytes without cloning.
fn extract_selected_roles(
    selected_nodes: Vec<(usize, ember_core::Node)>,
    cat_to_role: &[u8],
) -> ExtractedRoles {
    let mut roles = ExtractedRoles::default();
    for (_, node) in selected_nodes {
        roles.record_node(node.catalog, node.grid[0], cat_to_role, || node.args);
    }
    roles
}

/// Per-rank worker budget for parallel DP-EP rank-private role extraction.
///
/// Single-rank boots scale up to 16 workers; multi-rank same-process boots
/// divide host CPUs across `world_degree` concurrent rank threads (clamped to
/// `1..=8` per rank) so four ranks saturate the host without 4x16=64-thread
/// oversubscription.
fn dp_ep_role_extract_workers(graphs_len: usize, world_degree: usize) -> usize {
    if graphs_len <= 1 {
        return 1;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let degree = world_degree.max(1);
    let per_rank = if degree > 1 {
        (cpus / degree).clamp(1, 8)
    } else {
        cpus.clamp(1, 16)
    };
    per_rank.min(graphs_len)
}

/// Stream-validate a batch of rank-private graphs through a shared
/// [`ember_core::rank::LowerPlan`] and extract only packed-mask target kernel
/// roles, skipping AST allocation and lowering for non-role nodes and edges.
fn extract_rank_private_roles_with_plan(
    plan: &ember_core::rank::LowerPlan<'_>,
    graphs: &[ember_core::rank::RankGraph],
    selected_catalog: &[bool],
    cat_to_role: &[u8],
    max_workers: usize,
) -> Vec<Result<Arc<ExtractedRoles>>> {
    plan.extract_selected_nodes_batch(graphs, selected_catalog, max_workers)
        .into_iter()
        .map(|res| {
            res.map(|selected| {
                Arc::new(extract_selected_roles(selected.selected_nodes, cat_to_role))
            })
            .map_err(Into::into)
        })
        .collect()
}

/// Streaming zero-allocation equivalent of `Graph::parse(blob)` followed by
/// per-kernel extraction for the packed-mask contract kernels. Validates
/// exact `[u32_le len][body]` framing and protobuf record structure, skipping
/// AST allocation on canonical edges and non-target kernel nodes while falling
/// back to `Graph::parse` on any rare non-canonical or non-node record slice.
fn extract_roles_from_blob(blob: &[u8], cat_to_role: &[u8]) -> ember_core::Result<ExtractedRoles> {
    let mut roles = ExtractedRoles::default();
    let mut off = 0usize;
    while off + 4 <= blob.len() {
        let n = u32::from_le_bytes(blob[off..off + 4].try_into().unwrap()) as usize;
        if n == 0 || off + 4 + n > blob.len() {
            return Err(ember_core::Error::Graph(format!(
                "bad record length {n} at byte {off} (remaining {})",
                blob.len() - off
            )));
        }
        let end = off + 4 + n;
        let body = &blob[off + 4..end];
        let mut handled = false;
        // Fast path 1: canonical Edge `{ 1: from, 2: to, 3: 8-byte tag }`.
        if body.first() == Some(&0x08) {
            let mut p = 1usize;
            if ember_core::pb::read_varint(body, &mut p).is_ok() && body.get(p) == Some(&0x10) {
                p += 1;
                if ember_core::pb::read_varint(body, &mut p).is_ok()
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
            if let Ok(node_len) = ember_core::pb::read_varint(body, &mut p) {
                if usize::try_from(node_len)
                    .ok()
                    .is_some_and(|len| p + len == body.len())
                    && scan_node_msg_roles(&body[p..], cat_to_role, &mut roles)?
                {
                    handled = true;
                }
            }
        }
        if !handled {
            let rec_graph = Graph::parse(&blob[off..end])?;
            for record in rec_graph.records {
                if let ember_core::Record::Node(node) = record {
                    roles.record_node(node.catalog, node.grid[0], cat_to_role, || node.args);
                }
            }
        }
        off = end;
    }
    if off != blob.len() {
        return Err(ember_core::Error::Graph(format!(
            "{} trailing bytes after last record",
            blob.len() - off
        )));
    }
    Ok(roles)
}

/// Scan a batch of graph blobs in parallel with [`extract_roles_from_blob`],
/// preserving exact input order and per-graph error isolation.
fn extract_roles_batch_parallel(
    blobs: &[Result<Vec<u8>>],
    cat_to_role: &[u8],
) -> Vec<Result<ExtractedRoles>> {
    if blobs.is_empty() {
        return Vec::new();
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(blobs.len())
        .min(16);
    let scan_one = |item: &Result<Vec<u8>>| -> Result<ExtractedRoles> {
        match item {
            Ok(blob) => extract_roles_from_blob(blob, cat_to_role).map_err(Into::into),
            Err(e) => Err(anyhow::anyhow!("{e:#}")),
        }
    };
    if workers <= 1 {
        return blobs.iter().map(scan_one).collect();
    }
    let chunk = blobs.len().div_ceil(workers);
    let chunk_count = blobs.len().div_ceil(chunk);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(chunk_count);
        let mut buckets: Vec<Option<Vec<Result<ExtractedRoles>>>> =
            (0..chunk_count).map(|_| None).collect();
        for (worker_idx, slice) in blobs.chunks(chunk).enumerate() {
            let slice_len = slice.len();
            let run_chunk = move || slice.iter().map(scan_one).collect::<Vec<_>>();
            match std::thread::Builder::new().spawn_scoped(scope, run_chunk) {
                Ok(handle) => handles.push((worker_idx, slice_len, handle)),
                Err(_) => buckets[worker_idx] = Some(run_chunk()),
            }
        }
        for (worker_idx, slice_len, handle) in handles {
            let chunk_res = handle.join().unwrap_or_else(|_| {
                (0..slice_len)
                    .map(|_| Err(anyhow::anyhow!("packed-mask scan worker panicked")))
                    .collect()
            });
            buckets[worker_idx] = Some(chunk_res);
        }
        buckets.into_iter().flatten().flatten().collect()
    })
}

/// Stream rank-0 packed-mask role extraction directly through `Payload2` when
/// available, running `extract_roles_from_blob` on each persistent zstd worker
/// thread without 16-graph chunk barriers or intermediate blob buffering.
/// Falls back to `graph_blobs_batch` + `extract_roles_batch_parallel` for
/// non-Payload-2 packages or any individual graph returning `Ok(None)`.
fn extract_rank_zero_roles_streaming(
    session: &mut Session,
    meta: &ember_core::Metadata<'_>,
    namespace: &str,
    names: &[&str],
    cat_to_role: &[u8],
) -> Result<Vec<Result<ExtractedRoles>>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(p2) = meta.as_payload2() {
        let workers = dp_ep_role_extract_workers(names.len(), 1);
        let max_inflight = (workers * 2).max(8);
        let cancel = AtomicBool::new(false);
        let mut out: Vec<Option<Result<ExtractedRoles>>> = (0..names.len()).map(|_| None).collect();
        let mut fallback_indices: Vec<usize> = Vec::new();
        let mut fallback_names: Vec<&str> = Vec::new();
        let stream_res = p2.stream_graphs_direct(
            None,
            names,
            workers,
            max_inflight,
            &cancel,
            |raw| match raw {
                ember_core::payload2::DirectGraphRaw::RankZero(bytes) => {
                    extract_roles_from_blob(&bytes, cat_to_role).map_err(|e| e.to_string())
                }
                ember_core::payload2::DirectGraphRaw::Rank(_) => {
                    Err("rank-0 packed-mask stream received rank-private bytes".to_string())
                }
            },
            |idx, item, _wait| {
                match item {
                    Ok(Some(roles)) => out[idx] = Some(Ok(roles)),
                    Ok(None) => {
                        fallback_indices.push(idx);
                        fallback_names.push(names[idx]);
                    }
                    Err(msg) => out[idx] = Some(Err(anyhow::anyhow!("{msg}"))),
                }
                true
            },
        );
        if let Err(err) = stream_res {
            return Err(err.into());
        }
        if !fallback_names.is_empty() {
            let raw: Vec<Result<Vec<u8>>> = session
                .pkg
                .graph_blobs_batch(meta, &session.pk, namespace, &fallback_names)?
                .into_iter()
                .map(|r| r.map_err(Into::into))
                .collect();
            let extracted = extract_roles_batch_parallel(&raw, cat_to_role);
            for (slot_idx, res) in fallback_indices.into_iter().zip(extracted) {
                out[slot_idx] = Some(res);
            }
        }
        return Ok(out
            .into_iter()
            .map(|slot| slot.expect("every streamed packed-mask slot populated"))
            .collect());
    }
    let raw: Vec<Result<Vec<u8>>> = session
        .pkg
        .graph_blobs_batch(meta, &session.pk, namespace, names)?
        .into_iter()
        .map(|r| r.map_err(Into::into))
        .collect();
    Ok(extract_roles_batch_parallel(&raw, cat_to_role))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct WorldCacheKey {
    world_token: usize,
    scope_digest: [u8; 32],
    graph_name: String,
}

enum CacheSlot {
    InFlight(Arc<(Mutex<bool>, Condvar)>),
    Ready(Arc<ExtractedRoles>),
}

#[derive(Default)]
struct WorldCacheState {
    active_world: Option<usize>,
    entries: HashMap<WorldCacheKey, CacheSlot>,
}

/// Process-local single-flight cache sharing extracted rank-0 packed-mask
/// kernel arguments across sibling ranks of one same-process multi-rank boot.
///
/// Entries are scoped to `(active world pointer, manifest/publisher/namespace/
/// role-catalog digest, graph name)` and flushed whenever a new world boots,
/// keeping retained memory bounded to a single boot's tiny role table.
#[derive(Default)]
struct PackedMaskWorldCache {
    state: Mutex<WorldCacheState>,
}

enum ClaimOutcome {
    Hit(Arc<ExtractedRoles>),
    Wait(Arc<(Mutex<bool>, Condvar)>),
    Compute(Arc<(Mutex<bool>, Condvar)>),
}

struct InFlightGuard<'a> {
    cache: &'a PackedMaskWorldCache,
    pending: Vec<(WorldCacheKey, Arc<(Mutex<bool>, Condvar)>)>,
}

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut guard = self
            .cache
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (key, waiter) in self.pending.drain(..) {
            if matches!(guard.entries.get(&key), Some(CacheSlot::InFlight(w)) if Arc::ptr_eq(w, &waiter))
            {
                guard.entries.remove(&key);
            }
            let (done, cv) = &*waiter;
            *done
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
            cv.notify_all();
        }
    }
}

impl PackedMaskWorldCache {
    fn global() -> &'static Self {
        static CACHE: OnceLock<PackedMaskWorldCache> = OnceLock::new();
        CACHE.get_or_init(PackedMaskWorldCache::default)
    }

    fn claim(&self, key: &WorldCacheKey) -> ClaimOutcome {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.active_world != Some(key.world_token) {
            // Only flush entries belonging to dead/previous worlds if no
            // waiters are still in flight for the old world.
            if !guard
                .entries
                .values()
                .any(|slot| matches!(slot, CacheSlot::InFlight(_)))
            {
                guard.entries.clear();
            }
            guard.active_world = Some(key.world_token);
        }
        if let Some(slot) = guard.entries.get(key) {
            return match slot {
                CacheSlot::Ready(roles) => ClaimOutcome::Hit(Arc::clone(roles)),
                CacheSlot::InFlight(waiter) => ClaimOutcome::Wait(Arc::clone(waiter)),
            };
        }
        let waiter = Arc::new((Mutex::new(false), Condvar::new()));
        guard
            .entries
            .insert(key.clone(), CacheSlot::InFlight(Arc::clone(&waiter)));
        ClaimOutcome::Compute(waiter)
    }

    fn finish_ok(
        &self,
        key: &WorldCacheKey,
        waiter: &Arc<(Mutex<bool>, Condvar)>,
        roles: Arc<ExtractedRoles>,
    ) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.entries.insert(key.clone(), CacheSlot::Ready(roles));
        drop(guard);
        let (done, cv) = &**waiter;
        *done
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        cv.notify_all();
    }

    fn wait_for(waiter: &Arc<(Mutex<bool>, Condvar)>) {
        let (done, cv) = &**waiter;
        let mut finished = done
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !*finished {
            finished = cv
                .wait(finished)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Resolve a batch of `graph_names` via single-flight deduplication:
    /// claims all uncached keys first so one rank fetches + scans the whole
    /// batch while sibling ranks wait and reuse the extracted roles without
    /// duplicating blob decompression or scanning.
    fn get_or_extract_batch<F>(
        &self,
        world_token: usize,
        scope_digest: [u8; 32],
        graph_names: &[&str],
        mut fetch_and_extract: F,
    ) -> Result<Vec<Result<Arc<ExtractedRoles>>>>
    where
        F: FnMut(&[&str]) -> Result<Vec<Result<ExtractedRoles>>>,
    {
        let mut results: Vec<Option<Result<Arc<ExtractedRoles>>>> =
            (0..graph_names.len()).map(|_| None).collect();
        loop {
            let mut to_compute_idx: Vec<usize> = Vec::new();
            let mut to_compute_names: Vec<&str> = Vec::new();
            let mut pending_guard = InFlightGuard {
                cache: self,
                pending: Vec::new(),
            };
            let mut waiters: Vec<Arc<(Mutex<bool>, Condvar)>> = Vec::new();
            for (slot_idx, &gname) in graph_names.iter().enumerate() {
                if results[slot_idx].is_some() {
                    continue;
                }
                let key = WorldCacheKey {
                    world_token,
                    scope_digest,
                    graph_name: gname.to_string(),
                };
                match self.claim(&key) {
                    ClaimOutcome::Hit(roles) => results[slot_idx] = Some(Ok(roles)),
                    ClaimOutcome::Wait(w) => waiters.push(w),
                    ClaimOutcome::Compute(w) => {
                        to_compute_idx.push(slot_idx);
                        to_compute_names.push(gname);
                        pending_guard.pending.push((key, w));
                    }
                }
            }
            if !to_compute_names.is_empty() {
                let extracted = fetch_and_extract(&to_compute_names)?;
                ensure!(
                    extracted.len() == to_compute_idx.len(),
                    "packed-mask batch extractor returned {} entries for {} requested graphs",
                    extracted.len(),
                    to_compute_idx.len()
                );
                let claimed = std::mem::take(&mut pending_guard.pending);
                let mut failed_pending: Vec<(WorldCacheKey, Arc<(Mutex<bool>, Condvar)>)> =
                    Vec::new();
                for ((slot_idx, (key, waiter)), res) in
                    to_compute_idx.into_iter().zip(claimed).zip(extracted)
                {
                    match res {
                        Ok(roles) => {
                            let shared = Arc::new(roles);
                            self.finish_ok(&key, &waiter, Arc::clone(&shared));
                            results[slot_idx] = Some(Ok(shared));
                        }
                        Err(e) => {
                            failed_pending.push((key, waiter));
                            results[slot_idx] = Some(Err(e));
                        }
                    }
                }
                // Release any failed keys so waiting ranks observe the error
                // and run their own check rather than hanging.
                pending_guard.pending = failed_pending;
                drop(pending_guard);
            }
            if waiters.is_empty() {
                break;
            }
            for w in &waiters {
                Self::wait_for(w);
            }
        }
        Ok(results
            .into_iter()
            .map(|r| r.expect("every batch slot resolved"))
            .collect())
    }
}

fn scope_digest(man_raw: &[u8], pk: &[u8; 32], namespace: &str, cat_to_role: &[u8]) -> [u8; 32] {
    let man_hash = ember_core::crypto::sha256(man_raw);
    let mut preimage = Vec::with_capacity(32 + 32 + 8 + namespace.len() + 9 * 9);
    preimage.extend_from_slice(&man_hash);
    preimage.extend_from_slice(pk);
    preimage.extend_from_slice(&(namespace.len() as u64).to_le_bytes());
    preimage.extend_from_slice(namespace.as_bytes());
    for (idx, &role) in cat_to_role.iter().enumerate() {
        if role != NO_ROLE {
            preimage.extend_from_slice(&(idx as u64).to_le_bytes());
            preimage.push(role);
        }
    }
    ember_core::crypto::sha256(&preimage)
}

fn common(previous: &mut Option<u64>, value: u64, field: &str) -> Result<()> {
    ensure!(
        *previous.get_or_insert(value) == value,
        "inconsistent {field} between captured programs"
    );
    Ok(())
}

/// The legacy ABI declares neither buffer. Once either is declared, both must
/// exist exactly once unless `packed_grammar_drafts` is declared solely for an
/// unmasked SA-extension package alongside `sa_extension_drafts` and
/// `sa_extension_lengths` (`Ok(None)` — no packed grammar mask plane).
fn planes(buffers: &[SchedulerBuffer]) -> Result<Option<(&SchedulerBuffer, &SchedulerBuffer)>> {
    let mut ids = buffers.iter().filter(|b| b.name == IDS);
    let mut masks = buffers.iter().filter(|b| b.name == MASK);
    let sa_drafts_count = buffers.iter().filter(|b| b.name == SA_DRAFTS).count();
    let sa_lengths_count = buffers.iter().filter(|b| b.name == SA_LENGTHS).count();
    match (ids.next(), masks.next()) {
        (None, None) => Ok(None),
        (Some(drafts), Some(mask)) if ids.next().is_none() && masks.next().is_none() => {
            Ok(Some((drafts, mask)))
        }
        (Some(_), None)
            if ids.next().is_none() && sa_drafts_count == 1 && sa_lengths_count == 1 =>
        {
            Ok(None)
        }
        _ => anyhow::bail!("packed target-mask ABI requires exactly one {IDS} and one {MASK}"),
    }
}

/// Optional validated SA tail extension depth declared by `sa_extension_drafts`
/// (`int32[batch, sa_ext_d]`) and `sa_extension_lengths` (`int32[batch]`).
fn sa_extension_depth_from_buffers(buffers: &[SchedulerBuffer], batch: u64) -> Result<u64> {
    let mut sa_drafts = buffers.iter().filter(|b| b.name == SA_DRAFTS);
    let mut sa_lengths = buffers.iter().filter(|b| b.name == SA_LENGTHS);
    match (sa_drafts.next(), sa_lengths.next()) {
        (None, None) => Ok(0),
        (Some(drafts), Some(lengths))
            if sa_drafts.next().is_none() && sa_lengths.next().is_none() =>
        {
            let &[sa_batch, sa_ext_d] = drafts.shape.as_slice() else {
                anyhow::bail!("{SA_DRAFTS}: expected [batch,ext_depth]");
            };
            ensure!(
                sa_batch == batch && sa_ext_d > 0,
                "{SA_DRAFTS}: incompatible shape {:?} for batch {batch}",
                drafts.shape
            );
            check_plane(drafts, &[batch, sa_ext_d])?;
            check_plane(lengths, &[batch])?;
            Ok(sa_ext_d)
        }
        _ => anyhow::bail!(
            "SA tail extension ABI requires exactly one {SA_DRAFTS} and one {SA_LENGTHS}"
        ),
    }
}

#[derive(Clone, Copy)]
enum VocabRegime {
    Vp,
    Full { generations: u64, live_rows: u64 },
}

fn proposal_ids(roles: &ExtractedRoles, name: &str, readback: u64) -> Result<u64> {
    let publish = roles.args(name, ROLE_PUBLISH_DRAFTS)?;
    ensure!(
        pointer_from_args(publish, 2)? == readback,
        "{name}: proposal readback is not bound"
    );
    pointer_from_args(publish, 1)
}

/// The full-vocabulary verifier reads int64 drafts, not the mapped int32
/// mailbox. Agreement among all three pointer arguments alone can't prove that.
fn check_full_draft_storage(
    allocations: &[ember_core::plan::Allocation],
    ids: u64,
    batch: u64,
    depth: u64,
    mask: u64,
    mask_bytes: u64,
) -> Result<()> {
    let end = batch
        .checked_mul(depth)
        .and_then(|n| n.checked_mul(8))
        .and_then(|bytes| ids.checked_add(bytes))
        .context("device proposal IDs overflow")?;
    let mask_end = mask
        .checked_add(mask_bytes)
        .context("target mask overflow")?;
    ensure!(
        ids.is_multiple_of(8)
            && (end <= mask || mask_end <= ids)
            && allocations.iter().any(|a| a.memory == Memory::Device
                && !a.is_mapped_host()
                && a.va != 0
                && a.va <= ids
                && a.va.checked_add(a.size).is_some_and(|hi| end <= hi)),
        "device proposal IDs must occupy a rank-local int64 range separate from the target mask"
    );
    Ok(())
}

#[derive(Clone, Copy)]
struct DenseVerifyGeometry {
    batch: u64,
    depth: u64,
    width: u64,
    packed: u64,
    words: u64,
    vocab: u64,
}

fn verify_dense_full_launches(
    scores: &[RoleLaunch],
    finishes: &[RoleLaunch],
    name: &str,
    slots: u64,
    base: u64,
    mask: u64,
    generations: u64,
    live_rows: u64,
    geom: DenseVerifyGeometry,
) -> Result<(u64, u64)> {
    ensure!(
        scores.len() == finishes.len(),
        "{name}: mismatched dense target score ({}) and finish ({}) launch counts",
        scores.len(),
        finishes.len()
    );
    let full_grid = geom
        .batch
        .checked_mul(geom.width)
        .filter(|&g| g > 0)
        .context("invalid dense verifier launch grid")?;
    ensure!(
        geom.packed >= geom.batch && geom.packed <= full_grid,
        "{name}: invalid dense verifier packed token capacity {} for {}x{}",
        geom.packed,
        geom.batch,
        geom.width
    );
    if scores.len() == 1 {
        let score = &scores[0];
        let finish = &finishes[0];
        let ids = pointer_from_args(&score.args, 2)?;
        let enable = pointer_from_args(&score.args, 6)?;
        ensure!(
            pointer_from_args(&score.args, 3)? == slots
                && pointer_from_args(&score.args, 5)? == base
                && pointer_from_args(&score.args, 9)? == mask,
            "{name}: full-vocabulary target mask is not bound"
        );
        // The finish kernel uses these compact-row inputs to reject stale
        // generations and non-submitted rows, including on a zero-live rank.
        ensure!(
            pointer_from_args(&finish.args, 3)? == generations
                && pointer_from_args(&finish.args, 4)? == live_rows,
            "{name}: full-vocabulary target finish ignores submitted rows"
        );
        // Both `_target_scores_kernel[(batch * eff_width, blocks)]` and
        // `_target_scores_finish[(batch * eff_width,)]` launch with
        // `grid_x == batch * eff_width` (`speculation.py::_prepare_scores`).
        //
        // In `deepseek41/bootstrap.py::_prepare_speculation_catalog`:
        // - For `batch > 1`, masked split verifiers pin `eff_width = width`
        //   so `SplitProposalStorage.drafts[:batch, :eff_d].contiguous()`
        //   stays zero-copy at the published device address; dense launches
        //   therefore always cover `batch * width` (`full_grid`), while
        //   non-saturated `packed < batch * width` graphs use the compact
        //   kernels when local compact logits are enabled.
        // - For `batch == 1`, a 1-row `st.drafts[:1, :eff_d]` slice is already
        //   contiguous and `packed_grammar_mask[:1]` lays out row 0 positions
        //   `0..width` at column stride `words`, so non-DFly2 recipes narrow
        //   `eff_width = min(drafts, packed - 1) + 1 = packed` (e.g.
        //   `packed-verify1x6-drafts5-tokens5` launches `grid_x == 5` over
        //   positions `0..5`), while saturated `packed == width` or DFly2
        //   launches `grid_x == width`. Every position `0..packed` the graph
        //   can verify is scored and masked against `packed_grammar_mask[0, col]`.
        let grid_ok = if geom.batch == 1 {
            score.grid_x == finish.grid_x
                && (score.grid_x == geom.packed || score.grid_x == full_grid)
        } else {
            score.grid_x == full_grid && finish.grid_x == full_grid
        };
        ensure!(
            grid_ok,
            "{name}: full-vocabulary target launch grid ({}, {}) disagrees with expected {} ({}x{}, tokens {})",
            score.grid_x,
            finish.grid_x,
            if geom.batch == 1 && geom.packed < full_grid {
                format!("{} or {full_grid}", geom.packed)
            } else {
                full_grid.to_string()
            },
            geom.batch,
            geom.width,
            geom.packed
        );
        ensure!(
            pointer_from_args(&finish.args, 0)? == pointer_from_args(&score.args, 8)?
                && pointer_from_args(&finish.args, 1)? == ids
                && pointer_from_args(&finish.args, 2)? == slots
                && pointer_from_args(&finish.args, 8)? == pointer_from_args(&score.args, 4)?
                && pointer_from_args(&finish.args, 9)? == enable,
            "{name}: full-vocabulary target scores and finish disagree"
        );
        return Ok((ids, enable));
    }

    // Chunked dense-head verification (hyperflare-recipes ad028ae9):
    // `PreparedParallelDraftRound` loops `b0 in range(0, batch, chunk_batch)`
    // and launches one `(_target_scores_kernel, _target_scores_finish)` pair
    // per chunk. Score kernels slice `Candidates`, `Slots` and `PackedGrammar`
    // at `b0` while keeping slot-indexed `Params`, `GrammarMask` (`base`) and
    // `GrammarEnabled` un-offset; finish kernels slice `Candidates` and
    // `TokenLimits` at `b0` while keeping full `Slots`, `Generations` and
    // `LiveRows` un-offset for global duplicate-slot and generation checks.
    // `BlockMax` (`finish[0]`) is an ephemeral capture-internal scratch tensor
    // (`speculation.py::_prepare_scores`), and `TokenLimits` (`finish[11]`) may
    // bind `query_lengths`, `slots` (`token_limits=None`), or a graph-internal
    // prefix-limit tensor (`parallel_draft.py`), so we verify cross-kernel
    // `BlockMax` agreement and monotonic 4-byte row slicing of `TokenLimits`
    // rather than pinning either to a single fixed scheduler buffer name.
    ensure!(
        geom.batch > 1 && geom.depth > 0 && geom.width > 1 && geom.words > 0,
        "{name}: chunked dense full-vocabulary verifier requires batched split geometry"
    );
    let mask_row_bytes = geom
        .width
        .checked_mul(geom.words)
        .and_then(|n| n.checked_mul(4))
        .context("packed grammar mask row stride overflow")?;
    let cand_row_bytes = geom
        .depth
        .checked_mul(8)
        .context("device proposal row stride overflow")?;

    let mut ordered_scores: Vec<(u64, &RoleLaunch)> = Vec::with_capacity(scores.len());
    for score in scores {
        let score_slots = pointer_from_args(&score.args, 3)?;
        let slot_delta = score_slots
            .checked_sub(slots)
            .filter(|d| d % 4 == 0)
            .with_context(|| {
                format!("{name}: chunked full-vocabulary target scores bind invalid slot slice")
            })?;
        ordered_scores.push((slot_delta / 4, score));
    }
    ordered_scores.sort_unstable_by_key(|&(row_offset, _)| row_offset);

    let mut ordered_finishes: Vec<(u64, &RoleLaunch)> = Vec::with_capacity(finishes.len());
    for finish in finishes {
        ordered_finishes.push((pointer_from_args(&finish.args, 1)?, finish));
    }
    ordered_finishes.sort_unstable_by_key(|&(finish_ids, _)| finish_ids);

    let (first_row, first_score) = ordered_scores[0];
    ensure!(
        first_row == 0,
        "{name}: chunked full-vocabulary verifier does not start at row 0"
    );
    let ids = pointer_from_args(&first_score.args, 2)?;
    let params = pointer_from_args(&first_score.args, 4)?;
    let enable = pointer_from_args(&first_score.args, 6)?;
    let limits_base = pointer_from_args(&ordered_finishes[0].1.args, 11)?;

    let mut expected_row = 0u64;
    for ((row_offset, score), (finish_ids, finish)) in
        ordered_scores.into_iter().zip(ordered_finishes)
    {
        ensure!(
            row_offset == expected_row,
            "{name}: chunked full-vocabulary verifier has non-contiguous or duplicate row offset {row_offset} (expected {expected_row})"
        );
        ensure!(
            score.grid_x > 0 && score.grid_x == finish.grid_x && score.grid_x % geom.width == 0,
            "{name}: chunked full-vocabulary verifier launch grid disagrees with verification width"
        );
        let chunk_rows = score.grid_x / geom.width;
        let expected_ids = row_offset
            .checked_mul(cand_row_bytes)
            .and_then(|off| ids.checked_add(off))
            .context("chunked proposal IDs pointer overflow")?;
        let expected_mask = row_offset
            .checked_mul(mask_row_bytes)
            .and_then(|off| mask.checked_add(off))
            .context("chunked packed grammar mask pointer overflow")?;
        let expected_limits = row_offset
            .checked_mul(4)
            .and_then(|off| limits_base.checked_add(off))
            .context("chunked token limits pointer overflow")?;

        ensure!(
            pointer_from_args(&score.args, 2)? == expected_ids
                && pointer_from_args(&score.args, 4)? == params
                && pointer_from_args(&score.args, 5)? == base
                && pointer_from_args(&score.args, 6)? == enable
                && pointer_from_args(&score.args, 9)? == expected_mask,
            "{name}: full-vocabulary target mask is not bound at chunk row {row_offset}"
        );
        ensure!(
            pointer_from_args(&finish.args, 3)? == generations
                && pointer_from_args(&finish.args, 4)? == live_rows,
            "{name}: full-vocabulary target finish ignores submitted rows"
        );
        ensure!(
            pointer_from_args(&finish.args, 0)? == pointer_from_args(&score.args, 8)?
                && finish_ids == expected_ids
                && pointer_from_args(&finish.args, 2)? == slots
                && pointer_from_args(&finish.args, 8)? == params
                && pointer_from_args(&finish.args, 9)? == enable
                && pointer_from_args(&finish.args, 11)? == expected_limits,
            "{name}: full-vocabulary target scores and finish disagree at chunk row {row_offset}"
        );

        expected_row = expected_row
            .checked_add(chunk_rows)
            .context("chunked batch coverage overflow")?;
    }
    ensure!(
        expected_row == geom.batch,
        "{name}: chunked full-vocabulary verifier covers {expected_row} rows, expected {}",
        geom.batch
    );
    Ok((ids, enable))
}

fn verify_compact_full_launches(
    scores: &[RoleLaunch],
    finishes: &[RoleLaunch],
    name: &str,
    slots: u64,
    base: u64,
    mask: u64,
    generations: u64,
    live_rows: u64,
    geom: DenseVerifyGeometry,
) -> Result<(u64, u64)> {
    ensure!(
        scores.len() == finishes.len(),
        "{name}: mismatched compact target score ({}) and finish ({}) launch counts",
        scores.len(),
        finishes.len()
    );
    let full_grid = geom
        .batch
        .checked_mul(geom.width)
        .filter(|&g| g > 0)
        .context("invalid compact verifier launch grid")?;
    ensure!(
        geom.packed >= geom.batch && geom.packed <= full_grid,
        "{name}: invalid compact verifier packed token capacity {} for {}x{}",
        geom.packed,
        geom.batch,
        geom.width
    );
    if scores.len() == 1 {
        let score_launch = &scores[0];
        let finish_launch = &finishes[0];
        let score = score_launch.args.as_slice();
        let finish = finish_launch.args.as_slice();
        // Both `_target_scores_compact_kernel[(compact_rows, blocks)]`
        // and `_target_scores_compact_finish[(compact_rows,)]` launch
        // with `grid_x == packed_token_capacity`
        // (`speculation.py::_prepare_scores_compact`).
        ensure!(
            score_launch.grid_x == geom.packed && finish_launch.grid_x == geom.packed,
            "{name}: compact full-vocabulary target launch grid ({}, {}) disagrees with expected {} ({}x{}, tokens {})",
            score_launch.grid_x,
            finish_launch.grid_x,
            geom.packed,
            geom.batch,
            geom.width,
            geom.packed
        );
        let ids = pointer_from_args(score, 2)?;
        let enable = pointer_from_args(score, 6)?;
        ensure!(
            pointer_from_args(score, 3)? == slots
                && pointer_from_args(score, 5)? == base
                && pointer_from_args(score, 9)? == mask,
            "{name}: full-vocabulary target mask is not bound"
        );
        // The finish kernel uses these compact-row inputs to reject stale
        // generations and non-submitted rows, including on a zero-live rank.
        ensure!(
            pointer_from_args(finish, 3)? == generations
                && pointer_from_args(finish, 4)? == live_rows,
            "{name}: full-vocabulary target finish ignores submitted rows"
        );
        ensure!(
            pointer_from_args(finish, 0)? == pointer_from_args(score, 8)?
                && pointer_from_args(finish, 1)? == ids
                && pointer_from_args(finish, 2)? == slots
                && pointer_from_args(finish, 8)? == pointer_from_args(score, 4)?
                && pointer_from_args(finish, 9)? == enable,
            "{name}: full-vocabulary target scores and finish disagree"
        );
        // `_target_scores_compact_kernel`: 10=TokenRequests, 11=QueryStartLoc, 12=TokenLimits.
        // `_target_scores_compact_finish`: 11=TokenLimits, 12=TokenRequests, 13=QueryStartLoc.
        ensure!(
            pointer_from_args(finish, 11)? == pointer_from_args(score, 12)?
                && pointer_from_args(finish, 12)? == pointer_from_args(score, 10)?
                && pointer_from_args(finish, 13)? == pointer_from_args(score, 11)?,
            "{name}: compact full-vocabulary target scores and finish metadata disagree"
        );
        return Ok((ids, enable));
    }

    // Chunked compact-head verification:
    // When `compact_rows > filter_batch` (64), `PreparedSpeculativeDistributions::_run_compact`
    // loops `r0 in range(0, compact_rows, fb)` and launches `ceil(compact_rows / fb)`
    // `(_target_scores_compact_kernel, _target_scores_compact_finish)` pairs with
    // `grid_x == cb` (`r1 - r0`). Every score kernel binds the full un-offset
    // `Logits`, `Histogram`, `Candidates`, `Slots`, `Params`, `GrammarMask`,
    // `GrammarEnabled`, `PackedGrammar`, `TokenRequests`, `QueryStartLoc`, and
    // `TokenLimits` planes, applying packed/slot grammar masking inside each
    // chunk before writing `Scores` (`arg 7`) and `BlockMax` (`arg 8`).
    //
    // Two `Scores` (`arg 7`) layouts exist across recipe generations:
    //   1. Moving slice (`reuses_scores=True`, hyperflare-recipes 54baf2d1):
    //      each chunk slices `probabilities[r0:r1]` at `probs_base + r0 * vocab * 4`.
    //   2. Reusable L2-hot strip (`reuses_scores=False`, hyperflare-recipes 4add19a6):
    //      every chunk reuses the same `fb`-row workspace `scratch["scores"][:cb]`
    //      (`arg 7 == probs_base` on every chunk) while `filter_fn` writes the
    //      filtered chunk to `probabilities[r0:r1]`, and the kernel advances
    //      `row_offset` explicitly via `do_not_specialize=("row_offset",)` at arg 19
    //      (or arg 18 when `geom.depth == 1` lets Triton specialize `candidate_stride == 1`).
    //
    // Every finish kernel binds the same un-offset pointers and advances `row_offset`
    // (arg 19 when `candidate_stride` is present at arg 18, or arg 18 if Triton
    // specialized away `candidate_stride == 1`) with `do_not_specialize=("row_offset",)`.
    ensure!(
        geom.vocab > 0 && geom.depth > 0 && geom.width > 1,
        "{name}: chunked compact full-vocabulary verifier requires valid split geometry"
    );
    let score_row_bytes = geom
        .vocab
        .checked_mul(4)
        .context("compact probability row stride overflow")?;

    let mut score_ptrs: Vec<u64> = Vec::with_capacity(scores.len());
    for score in scores {
        score_ptrs.push(pointer_from_args(&score.args, 7)?);
    }
    let first_scores_ptr = score_ptrs[0];
    let reuses_score_strip = score_ptrs.iter().all(|&ptr| ptr == first_scores_ptr);

    let mut ordered_scores: Vec<(u64, &RoleLaunch)> = Vec::with_capacity(scores.len());
    let mut score_candidate_stride: Option<u64> = None;
    if reuses_score_strip {
        let first_score_len = scores[0].args.len();
        ensure!(
            first_score_len >= 19 && scores.iter().all(|s| s.args.len() == first_score_len),
            "{name}: chunked compact full-vocabulary target scores have missing or inconsistent kernel arguments"
        );
        let hist_stride0 = scalar_u64_from_args(&scores[0].args, 13)?;
        ensure!(
            hist_stride0 >= geom.vocab
                && scores
                    .iter()
                    .all(|s| scalar_u64_from_args(&s.args, 13).is_ok_and(|v| v == hist_stride0)),
            "{name}: chunked compact full-vocabulary target scores hist_stride is invalid or inconsistent"
        );
        let mut score_arg18_vals: Vec<u64> = Vec::with_capacity(scores.len());
        for score in scores {
            score_arg18_vals.push(scalar_u64_from_args(&score.args, 18)?);
        }
        let score_row_offset_idx = if geom.depth == 1 && score_arg18_vals.contains(&0) {
            let packed_col_stride0 = scalar_u64_from_args(&scores[0].args, 17)?;
            ensure!(
                packed_col_stride0 >= geom.words
                    && scores.iter().all(|s| {
                        scalar_u64_from_args(&s.args, 17).is_ok_and(|v| v == packed_col_stride0)
                    }),
                "{name}: chunked compact full-vocabulary target scores packed_col_stride is invalid or inconsistent"
            );
            18usize
        } else {
            ensure!(
                first_score_len >= 20,
                "{name}: chunked compact full-vocabulary target scores missing row_offset argument"
            );
            let stride0 = scalar_u64_from_args(&scores[0].args, 16)?;
            ensure!(
                stride0 >= geom.depth
                    && scores
                        .iter()
                        .all(|s| scalar_u64_from_args(&s.args, 16).is_ok_and(|v| v == stride0)),
                "{name}: chunked compact full-vocabulary target scores candidate_stride is invalid or inconsistent"
            );
            let packed_col_stride0 = score_arg18_vals[0];
            ensure!(
                packed_col_stride0 >= geom.words
                    && score_arg18_vals.iter().all(|&v| v == packed_col_stride0),
                "{name}: chunked compact full-vocabulary target scores packed_col_stride is invalid or inconsistent"
            );
            score_candidate_stride = Some(stride0);
            19usize
        };
        for score in scores {
            ordered_scores.push((
                scalar_u64_from_args(&score.args, score_row_offset_idx)?,
                score,
            ));
        }
        ordered_scores.sort_unstable_by_key(|&(row_offset, _)| row_offset);
    } else {
        let mut by_ptr: Vec<(u64, &RoleLaunch)> =
            score_ptrs.into_iter().zip(scores.iter()).collect();
        by_ptr.sort_unstable_by_key(|&(scores_ptr, _)| scores_ptr);
        let probs_base = by_ptr[0].0;
        for (scores_ptr, score) in by_ptr {
            let delta = scores_ptr
                .checked_sub(probs_base)
                .filter(|d| d % score_row_bytes == 0)
                .with_context(|| {
                    format!(
                        "{name}: chunked compact full-vocabulary target scores bind invalid probability slice"
                    )
                })?;
            ordered_scores.push((delta / score_row_bytes, score));
        }
    }

    let first_score = ordered_scores[0].1;
    let logits = pointer_from_args(&first_score.args, 0)?;
    let histogram = pointer_from_args(&first_score.args, 1)?;
    let ids = pointer_from_args(&first_score.args, 2)?;
    let params = pointer_from_args(&first_score.args, 4)?;
    let enable = pointer_from_args(&first_score.args, 6)?;
    let token_requests = pointer_from_args(&first_score.args, 10)?;
    let query_start_loc = pointer_from_args(&first_score.args, 11)?;
    let token_limits = pointer_from_args(&first_score.args, 12)?;

    let mut expected_row = 0u64;
    let mut chunks: Vec<(u64, u64, u64)> = Vec::with_capacity(ordered_scores.len());
    for (row_offset, score) in ordered_scores {
        ensure!(
            row_offset == expected_row,
            "{name}: chunked compact full-vocabulary verifier has non-contiguous or duplicate score row offset {row_offset} (expected {expected_row})"
        );
        ensure!(
            score.grid_x > 0,
            "{name}: chunked compact full-vocabulary target scores have empty launch grid at row {row_offset}"
        );
        ensure!(
            pointer_from_args(&score.args, 0)? == logits
                && pointer_from_args(&score.args, 1)? == histogram
                && pointer_from_args(&score.args, 2)? == ids
                && pointer_from_args(&score.args, 3)? == slots
                && pointer_from_args(&score.args, 4)? == params
                && pointer_from_args(&score.args, 5)? == base
                && pointer_from_args(&score.args, 6)? == enable
                && pointer_from_args(&score.args, 9)? == mask,
            "{name}: full-vocabulary target mask is not bound at compact chunk row {row_offset}"
        );
        ensure!(
            pointer_from_args(&score.args, 10)? == token_requests
                && pointer_from_args(&score.args, 11)? == query_start_loc
                && pointer_from_args(&score.args, 12)? == token_limits,
            "{name}: compact full-vocabulary target scores metadata disagrees at chunk row {row_offset}"
        );
        let bmax = pointer_from_args(&score.args, 8)?;
        chunks.push((row_offset, score.grid_x, bmax));
        expected_row = expected_row
            .checked_add(score.grid_x)
            .context("chunked compact token coverage overflow")?;
    }
    ensure!(
        expected_row == geom.packed,
        "{name}: chunked compact full-vocabulary verifier covers {expected_row} tokens, expected {}",
        geom.packed
    );

    let first_finish_len = finishes[0].args.len();
    ensure!(
        first_finish_len >= 19 && finishes.iter().all(|f| f.args.len() == first_finish_len),
        "{name}: chunked compact full-vocabulary target finish has missing or inconsistent kernel arguments"
    );
    let mut arg18_vals: Vec<u64> = Vec::with_capacity(finishes.len());
    for finish in finishes {
        arg18_vals.push(scalar_u64_from_args(&finish.args, 18)?);
    }
    let row_offset_idx = if geom.depth == 1 && arg18_vals.contains(&0) {
        ensure!(
            score_candidate_stride.is_none(),
            "{name}: chunked compact full-vocabulary target scores and finish disagree on candidate_stride elision"
        );
        18usize
    } else {
        ensure!(
            first_finish_len >= 20,
            "{name}: chunked compact full-vocabulary target finish missing row_offset argument"
        );
        let stride0 = arg18_vals[0];
        ensure!(
            stride0 >= geom.depth && arg18_vals.iter().all(|&s| s == stride0),
            "{name}: chunked compact full-vocabulary target finish candidate_stride is invalid or inconsistent"
        );
        if let Some(score_stride) = score_candidate_stride {
            ensure!(
                score_stride == stride0,
                "{name}: chunked compact full-vocabulary target scores candidate_stride ({score_stride}) disagrees with finish ({stride0})"
            );
        }
        19usize
    };

    let mut ordered_finishes: Vec<(u64, &RoleLaunch)> = Vec::with_capacity(finishes.len());
    for finish in finishes {
        ordered_finishes.push((scalar_u64_from_args(&finish.args, row_offset_idx)?, finish));
    }
    ordered_finishes.sort_unstable_by_key(|&(row_offset, _)| row_offset);

    let first_finish = ordered_finishes[0].1;
    let gen_state = pointer_from_args(&first_finish.args, 5)?;
    let status_state = pointer_from_args(&first_finish.args, 6)?;
    let top_k_state = pointer_from_args(&first_finish.args, 7)?;
    let gcount_state = pointer_from_args(&first_finish.args, 10)?;
    let maximum_out = pointer_from_args(&first_finish.args, 14)?;
    let compact_valid_out = pointer_from_args(&first_finish.args, 15)?;
    let packed_top_k_out = pointer_from_args(&first_finish.args, 16)?;
    let packed_top_p_out = pointer_from_args(&first_finish.args, 17)?;

    for ((row_offset, grid_x, bmax), (finish_row_offset, finish)) in
        chunks.into_iter().zip(ordered_finishes)
    {
        ensure!(
            finish_row_offset == row_offset,
            "{name}: chunked compact full-vocabulary target finish row_offset {finish_row_offset} disagrees with expected {row_offset}"
        );
        ensure!(
            finish.grid_x == grid_x,
            "{name}: chunked compact full-vocabulary launch grid ({grid_x}, {}) disagrees at chunk row {row_offset}",
            finish.grid_x
        );
        ensure!(
            pointer_from_args(&finish.args, 3)? == generations
                && pointer_from_args(&finish.args, 4)? == live_rows,
            "{name}: full-vocabulary target finish ignores submitted rows"
        );
        ensure!(
            pointer_from_args(&finish.args, 0)? == bmax
                && pointer_from_args(&finish.args, 1)? == ids
                && pointer_from_args(&finish.args, 2)? == slots
                && pointer_from_args(&finish.args, 5)? == gen_state
                && pointer_from_args(&finish.args, 6)? == status_state
                && pointer_from_args(&finish.args, 7)? == top_k_state
                && pointer_from_args(&finish.args, 8)? == params
                && pointer_from_args(&finish.args, 9)? == enable
                && pointer_from_args(&finish.args, 10)? == gcount_state
                && pointer_from_args(&finish.args, 14)? == maximum_out
                && pointer_from_args(&finish.args, 15)? == compact_valid_out
                && pointer_from_args(&finish.args, 16)? == packed_top_k_out
                && pointer_from_args(&finish.args, 17)? == packed_top_p_out,
            "{name}: full-vocabulary target scores and finish disagree at compact chunk row {row_offset}"
        );
        ensure!(
            pointer_from_args(&finish.args, 11)? == token_limits
                && pointer_from_args(&finish.args, 12)? == token_requests
                && pointer_from_args(&finish.args, 13)? == query_start_loc,
            "{name}: compact full-vocabulary target scores and finish metadata disagree at chunk row {row_offset}"
        );
    }

    Ok((ids, enable))
}

/// Attest one split verifier against its signed parallelism regime. Return the
/// device candidate IDs and slot-enable plane to check across captured graphs.
fn verify_bindings(
    roles: &ExtractedRoles,
    name: &str,
    regime: VocabRegime,
    slots: u64,
    base: u64,
    mask: u64,
    geom: DenseVerifyGeometry,
) -> Result<(u64, u64)> {
    let op = |role| roles.args(name, role);
    let excluded: &[usize] = match regime {
        VocabRegime::Vp => &[
            ROLE_TARGET_SCORES,
            ROLE_TARGET_FINISH,
            ROLE_TARGET_SCORES_COMPACT,
            ROLE_TARGET_FINISH_COMPACT,
        ],
        VocabRegime::Full { .. } => &[
            ROLE_SCORE_TILES,
            ROLE_SELECTED_RECORDS,
            ROLE_CORRECTION_TILES,
            ROLE_COMPLETE_BLOCK,
        ],
    };
    for &role in excluded {
        ensure!(
            roles.slots[role].is_missing(),
            "{name}: {} is incompatible with the verifier regime",
            TARGET_KERNELS[role]
        );
    }
    match regime {
        VocabRegime::Vp => {
            let score = op(ROLE_SCORE_TILES)?;
            let p = pointer_from_args(score, 2)?;
            let ids = pointer_from_args(score, 4)?;
            ensure!(
                pointer_from_args(score, 6)? == slots
                    && pointer_from_args(score, 13)? == base
                    && pointer_from_args(score, 15)? == mask,
                "{name}: target mask is not bound"
            );
            let selected = op(ROLE_SELECTED_RECORDS)?;
            let corr = op(ROLE_CORRECTION_TILES)?;
            let complete = op(ROLE_COMPLETE_BLOCK)?;
            ensure!(
                pointer_from_args(op(ROLE_FINISH_DIST)?, 1)? == p
                    && pointer_from_args(selected, 1)? == p
                    && pointer_from_args(corr, 1)? == p
                    && pointer_from_args(selected, 2)? == pointer_from_args(corr, 2)?
                    && pointer_from_args(selected, 3)? == ids
                    && pointer_from_args(complete, 2)? == ids
                    && pointer_from_args(corr, 3)? == pointer_from_args(complete, 0)?,
                "{name}: target, residual and acceptance disagree"
            );
            Ok((ids, pointer_from_args(score, 14)?))
        }
        VocabRegime::Full {
            generations,
            live_rows,
        } => {
            // Non-saturated local full-vocab split verifiers (`tokens < batch * width`,
            // hyperflare-recipes #146) launch the single-pair compact score/finish
            // kernels instead of the dense `[batch, width]` (single or batch-chunked)
            // pair. Accept either dense or compact, never a mix.
            let has_dense = !roles.slots[ROLE_TARGET_SCORES].is_missing()
                || !roles.slots[ROLE_TARGET_FINISH].is_missing();
            let has_compact = !roles.slots[ROLE_TARGET_SCORES_COMPACT].is_missing()
                || !roles.slots[ROLE_TARGET_FINISH_COMPACT].is_missing();
            ensure!(
                !(has_dense && has_compact),
                "{name}: full-vocabulary verifier mixes dense and compact target score kernels"
            );
            if has_compact {
                let scores = roles.launches(name, ROLE_TARGET_SCORES_COMPACT)?;
                let finishes = roles.launches(name, ROLE_TARGET_FINISH_COMPACT)?;
                return verify_compact_full_launches(
                    scores,
                    finishes,
                    name,
                    slots,
                    base,
                    mask,
                    generations,
                    live_rows,
                    geom,
                );
            }
            let scores = roles.launches(name, ROLE_TARGET_SCORES)?;
            let finishes = roles.launches(name, ROLE_TARGET_FINISH)?;
            verify_dense_full_launches(
                scores,
                finishes,
                name,
                slots,
                base,
                mask,
                generations,
                live_rows,
                geom,
            )
        }
    }
}

/// Attest a full-vocabulary width-1 speculative graph (`speculative{B}x1`,
/// `HAS_PACKED_GRAMMAR == False`): verifies that `_target_scores_kernel` and
/// `_target_scores_finish` (single or batch-chunked) read
/// `sampling_grammar_mask` (`base`) gated by the shared `state.grammar_enabled`
/// device vector and reject stale generations and non-submitted rows. Returns
/// the bound `state.grammar_enabled` pointer.
fn verify_width_one_full_bindings(
    roles: &ExtractedRoles,
    name: &str,
    slots: u64,
    base: u64,
    generations: u64,
    live_rows: u64,
    graph_batch: u64,
) -> Result<u64> {
    for &role in &[
        ROLE_SCORE_TILES,
        ROLE_SELECTED_RECORDS,
        ROLE_CORRECTION_TILES,
        ROLE_COMPLETE_BLOCK,
        ROLE_TARGET_SCORES_COMPACT,
        ROLE_TARGET_FINISH_COMPACT,
    ] {
        ensure!(
            roles.slots[role].is_missing(),
            "{name}: {} is incompatible with full-vocabulary width-1 verifier",
            TARGET_KERNELS[role]
        );
    }
    let scores = roles.launches(name, ROLE_TARGET_SCORES)?;
    let finishes = roles.launches(name, ROLE_TARGET_FINISH)?;
    ensure!(
        scores.len() == finishes.len(),
        "{name}: mismatched width-1 target score ({}) and finish ({}) launch counts",
        scores.len(),
        finishes.len()
    );
    if scores.len() == 1 {
        let score = &scores[0];
        let finish = &finishes[0];
        // On width-1 (`speculative{B}x1`) graphs, `PreparedParallelDraftRound`
        // passes `drafts = torch.zeros((B, 0), int64)` as `Candidates`, whose CUDA
        // `data_ptr()` is `0x0` (`MAX_PREFIX == 0` never dereferences it). Require
        // both kernels to carry an explicit 8-byte argument and agree on its value,
        // while keeping every active pointer strictly non-zero.
        let ids = nullable_pointer_from_args(&score.args, 2)?;
        let enable = pointer_from_args(&score.args, 6)?;
        ensure!(
            pointer_from_args(&score.args, 3)? == slots
                && pointer_from_args(&score.args, 5)? == base,
            "{name}: width-1 target scores ignore slot grammar mask"
        );
        ensure!(
            pointer_from_args(&finish.args, 3)? == generations
                && pointer_from_args(&finish.args, 4)? == live_rows,
            "{name}: width-1 target finish ignores submitted rows"
        );
        // For width-1 (`width == 1`), both `_target_scores_kernel` and
        // `_target_scores_finish` launch with `grid_x == graph_batch`
        // (`speculation.py::_prepare_scores`).
        ensure!(
            graph_batch > 0 && score.grid_x == graph_batch && finish.grid_x == graph_batch,
            "{name}: width-1 target launch grid ({}, {}) disagrees with batch {graph_batch}",
            score.grid_x,
            finish.grid_x
        );
        ensure!(
            pointer_from_args(&finish.args, 0)? == pointer_from_args(&score.args, 8)?
                && nullable_pointer_from_args(&finish.args, 1)? == ids
                && pointer_from_args(&finish.args, 2)? == slots
                && pointer_from_args(&finish.args, 8)? == pointer_from_args(&score.args, 4)?
                && pointer_from_args(&finish.args, 9)? == enable,
            "{name}: width-1 target scores and finish disagree"
        );
        return Ok(enable);
    }

    // `_dense_head_chunk_batch(batch, width=1)` chunks wide width-1 graphs
    // (`batch > 256`, e.g. `speculative512x1`/`1024x1` with `cb=256`) using the
    // same `row_offset` slicing on `Slots` and `TokenLimits` (`+4 B/row`) and
    // `grid_x == chunk_rows` (`parallel_draft.py`, `speculation.py`).
    ensure!(
        graph_batch > 1,
        "{name}: chunked width-1 verifier requires batch > 1"
    );
    let mut ordered_scores: Vec<(u64, &RoleLaunch)> = Vec::with_capacity(scores.len());
    for score in scores {
        let score_slots = pointer_from_args(&score.args, 3)?;
        let slot_delta = score_slots
            .checked_sub(slots)
            .filter(|d| d % 4 == 0)
            .with_context(|| {
                format!("{name}: chunked width-1 target scores bind invalid slot slice")
            })?;
        ordered_scores.push((slot_delta / 4, score));
    }
    ordered_scores.sort_unstable_by_key(|&(row_offset, _)| row_offset);

    let mut ordered_finishes: Vec<(u64, &RoleLaunch)> = Vec::with_capacity(finishes.len());
    for finish in finishes {
        ordered_finishes.push((pointer_from_args(&finish.args, 11)?, finish));
    }
    ordered_finishes.sort_unstable_by_key(|&(finish_limits, _)| finish_limits);

    let (first_row, first_score) = ordered_scores[0];
    ensure!(
        first_row == 0,
        "{name}: chunked width-1 verifier does not start at row 0"
    );
    let params = pointer_from_args(&first_score.args, 4)?;
    let enable = pointer_from_args(&first_score.args, 6)?;
    let limits_base = ordered_finishes[0].0;

    let mut expected_row = 0u64;
    for ((row_offset, score), (finish_limits, finish)) in
        ordered_scores.into_iter().zip(ordered_finishes)
    {
        ensure!(
            row_offset == expected_row,
            "{name}: chunked width-1 verifier has non-contiguous or duplicate row offset {row_offset} (expected {expected_row})"
        );
        ensure!(
            score.grid_x > 0 && score.grid_x == finish.grid_x,
            "{name}: chunked width-1 verifier launch grid mismatch"
        );
        let expected_limits = row_offset
            .checked_mul(4)
            .and_then(|off| limits_base.checked_add(off))
            .context("chunked width-1 token limits pointer overflow")?;
        let ids = nullable_pointer_from_args(&score.args, 2)?;
        ensure!(
            pointer_from_args(&score.args, 4)? == params
                && pointer_from_args(&score.args, 5)? == base
                && pointer_from_args(&score.args, 6)? == enable,
            "{name}: width-1 target scores ignore slot grammar mask at chunk row {row_offset}"
        );
        ensure!(
            pointer_from_args(&finish.args, 3)? == generations
                && pointer_from_args(&finish.args, 4)? == live_rows,
            "{name}: width-1 target finish ignores submitted rows"
        );
        ensure!(
            pointer_from_args(&finish.args, 0)? == pointer_from_args(&score.args, 8)?
                && nullable_pointer_from_args(&finish.args, 1)? == ids
                && pointer_from_args(&finish.args, 2)? == slots
                && pointer_from_args(&finish.args, 8)? == params
                && pointer_from_args(&finish.args, 9)? == enable
                && finish_limits == expected_limits,
            "{name}: width-1 target scores and finish disagree at chunk row {row_offset}"
        );
        expected_row = expected_row
            .checked_add(score.grid_x)
            .context("chunked width-1 batch coverage overflow")?;
    }
    ensure!(
        expected_row == graph_batch,
        "{name}: chunked width-1 verifier covers {expected_row} rows, expected {graph_batch}"
    );
    Ok(enable)
}

enum TargetKind {
    Split(SplitSpecGraph),
    WidthOne { batch: usize },
    Prefill,
    Admission,
}

struct InspectTarget<'a> {
    name: &'a str,
    narrow: bool,
    cp_decode: bool,
    binds_slot_mask: bool,
    kind: TargetKind,
}

fn classify_packed_mask_targets<'a>(
    graphs: &'a [ember_core::GraphContract],
    exec_graphs: &[ember_core::ExecutionGraphRow],
    layout: Layout,
    mask_capacity: u64,
    depth: u64,
    dual_mode: bool,
    include_width_one: bool,
) -> Result<Vec<InspectTarget<'a>>> {
    let mut targets: Vec<InspectTarget<'a>> = Vec::new();
    for gc in graphs {
        let cp_tail = ember_core::strip_cp_decode_graph_prefix(&gc.name).map(|(_, tail)| tail);
        let narrow_tail = ember_core::strip_narrow_graph_prefix(&gc.name).or(cp_tail);
        if narrow_tail.is_some() {
            if !dual_mode {
                continue;
            }
        } else if !ember_core::is_served_graph_name(&gc.name) {
            continue;
        }
        let is_cp_decode = cp_tail.is_some();
        let is_narrow = narrow_tail.is_some();
        let logical_name = narrow_tail.unwrap_or(gc.name.as_str());
        let split = SplitSpecGraph::from_name(logical_name);
        let prefill = if is_cp_decode {
            false
        } else if is_narrow {
            crate::contract_stage::is_narrow_ladder_prefill(graphs, gc) || gc.kind == kind::RESUME
        } else {
            is_sampling_prefill(graphs, gc) || gc.kind == kind::RESUME
        };
        let exec = exec_graphs
            .iter()
            .find(|g| g.name == gc.name)
            .with_context(|| format!("missing rank execution graph {}", gc.name))?;
        let mut mask_inputs = exec.input_bindings.iter().filter(|i| i.buffer == MASK);
        let verify = split.is_some_and(|s| s.phase == SplitPhase::Verify);
        ensure!(
            mask_inputs.next().map(|i| i.nbytes) == verify.then_some(mask_capacity)
                && mask_inputs.next().is_none()
                && !exec.input_bindings.iter().any(|i| i.buffer == IDS),
            "{}: invalid grammar input bindings",
            gc.name
        );
        let binds_slot_mask = exec
            .input_bindings
            .iter()
            .any(|i| i.buffer == "sampling_grammar_mask");
        if let Some(s) = split {
            let b = s.graph.batch;
            let width_ok = match s.phase {
                SplitPhase::Proposal => s.graph.width == layout.depth + 1,
                // Supports both Wide+Narrow SA packages (`narrow` verify width ==
                // `layout.width`) and Wide-only SA packages (where `narrow` verify
                // remains `layout.depth + 1` while wide verify has `layout.width`).
                SplitPhase::Verify => {
                    s.graph.width == layout.width
                        || (is_narrow && s.graph.width == layout.depth + 1)
                }
            };
            ensure!(
                gc.kind == kind::SPECULATIVE
                    && b <= layout.batch
                    && s.graph.drafts == layout.depth
                    && width_ok
                    && exec.batch_capacity == b as u64
                    && exec.draft_tokens == Some(depth)
                    && exec.packed_token_capacity == s.graph.packed as u64,
                "{}: incompatible split signature",
                gc.name
            );
            targets.push(InspectTarget {
                name: gc.name.as_str(),
                narrow: is_narrow,
                cp_decode: is_cp_decode,
                binds_slot_mask,
                kind: TargetKind::Split(s),
            });
        } else if let Some(sg) = (include_width_one && !is_narrow && gc.kind == kind::SPECULATIVE)
            .then(|| ember_core::mtp::SpecGraph::from_name(logical_name))
            .flatten()
            .filter(|sg| sg.width == 1 && sg.drafts == 0)
        {
            ensure!(
                exec.batch_capacity == sg.batch as u64,
                "{}: incompatible width-1 batch_capacity {} (expected {})",
                gc.name,
                exec.batch_capacity,
                sg.batch
            );
            targets.push(InspectTarget {
                name: gc.name.as_str(),
                narrow: false,
                cp_decode: false,
                binds_slot_mask,
                kind: TargetKind::WidthOne { batch: sg.batch },
            });
        } else if prefill {
            targets.push(InspectTarget {
                name: gc.name.as_str(),
                narrow: is_narrow,
                cp_decode: is_cp_decode,
                binds_slot_mask,
                kind: TargetKind::Prefill,
            });
        } else if !is_narrow && matches!(gc.kind, kind::INIT | kind::RESTORE) {
            targets.push(InspectTarget {
                name: gc.name.as_str(),
                narrow: false,
                cp_decode: false,
                binds_slot_mask,
                kind: TargetKind::Admission,
            });
        }
    }
    Ok(targets)
}

struct AttestationAccum {
    slot_enable: Option<u64>,
    wide_device_drafts: Option<u64>,
    sa_verify_drafts: Vec<(u64, u64, u64)>,
    wide_proposals: BTreeSet<usize>,
    wide_verifiers: BTreeSet<usize>,
    wide_proposals_bind_slot_mask: bool,
    wide_proposal_missing_slot_mask: Option<String>,
    width_one_total: usize,
    width_one_attested: usize,
    width_one_slot_enable: Option<u64>,
    width_one_slot_enable_conflict: bool,
    width_one_first_failure: Option<String>,
    narrow_device_drafts: Option<u64>,
    narrow_proposals: BTreeSet<usize>,
    narrow_verifiers: BTreeSet<usize>,
    narrow_proposals_bind_slot_mask: bool,
    cp_decode_device_drafts: Option<u64>,
    cp_decode_proposals: BTreeSet<usize>,
    cp_decode_verifiers: BTreeSet<usize>,
    cp_decode_proposals_bind_slot_mask: bool,
}

impl Default for AttestationAccum {
    fn default() -> Self {
        Self {
            slot_enable: None,
            wide_device_drafts: None,
            sa_verify_drafts: Vec::new(),
            wide_proposals: BTreeSet::new(),
            wide_verifiers: BTreeSet::new(),
            wide_proposals_bind_slot_mask: true,
            wide_proposal_missing_slot_mask: None,
            width_one_total: 0,
            width_one_attested: 0,
            width_one_slot_enable: None,
            width_one_slot_enable_conflict: false,
            width_one_first_failure: None,
            narrow_device_drafts: None,
            narrow_proposals: BTreeSet::new(),
            narrow_verifiers: BTreeSet::new(),
            narrow_proposals_bind_slot_mask: true,
            cp_decode_device_drafts: None,
            cp_decode_proposals: BTreeSet::new(),
            cp_decode_verifiers: BTreeSet::new(),
            cp_decode_proposals_bind_slot_mask: true,
        }
    }
}

impl AttestationAccum {
    fn all_proposals_bind_slot_mask(&self, dual_mode: bool) -> bool {
        !self.wide_proposals.is_empty()
            && self.wide_proposals_bind_slot_mask
            && (!dual_mode
                || (self.narrow_proposals_bind_slot_mask
                    && (self.cp_decode_proposals.is_empty()
                        || self.cp_decode_proposals_bind_slot_mask)))
    }
    fn width_one_outcome(&self, rank_private: bool) -> WidthOneAttestation {
        let fail = |reason: String| WidthOneAttestation {
            attested: false,
            reason: Some(reason),
        };
        if !rank_private {
            return fail("non-dp-ep".to_string());
        }
        if !self.wide_proposals_bind_slot_mask {
            let prop = self
                .wide_proposal_missing_slot_mask
                .as_deref()
                .unwrap_or("packed-proposal");
            return fail(format!(
                "{prop}: missing sampling_grammar_mask input binding"
            ));
        }
        if self.width_one_total == 0 {
            return fail("no wide speculative*x1 graphs".to_string());
        }
        if let Some(reason) = &self.width_one_first_failure {
            return fail(reason.clone());
        }
        if self.width_one_slot_enable_conflict {
            return fail("width-1 graphs disagree on state.grammar_enabled".to_string());
        }
        if self.width_one_attested != self.width_one_total {
            return fail(format!(
                "attested {}/{} width-1 graphs",
                self.width_one_attested, self.width_one_total
            ));
        }
        if self.width_one_slot_enable.is_none() || self.width_one_slot_enable != self.slot_enable {
            return fail(
                "width-1 state.grammar_enabled disagrees with admission/verify".to_string(),
            );
        }
        WidthOneAttestation {
            attested: true,
            reason: None,
        }
    }

    #[cfg(test)]
    fn width_one_attested(&self, rank_private: bool) -> bool {
        self.width_one_outcome(rank_private).attested
    }
}

fn attest_target(
    accum: &mut AttestationAccum,
    target: &InspectTarget<'_>,
    roles: &ExtractedRoles,
    wide_regime: VocabRegime,
    layout: Layout,
    vocabulary: u64,
    slots: u64,
    admission_slots: u64,
    base: u64,
    admission: u64,
    admission_enabled: u64,
) -> Result<()> {
    let op = |role: usize| roles.args(target.name, role);
    match target.kind {
        TargetKind::Split(s) => {
            let b = s.graph.batch;
            // Dual-mode packages execute wide DP-EP graphs with full-vocabulary
            // sampling (`wide_regime`) and embedded `narrow-*` TP-Attention graphs
            // with vocab-parallel sampling (`VocabRegime::Vp`).
            let regime = if target.narrow {
                VocabRegime::Vp
            } else {
                wide_regime
            };
            let sa_extended = s.graph.width > layout.depth + 1;
            let p = match s.phase {
                SplitPhase::Proposal => {
                    let ids = proposal_ids(roles, target.name, layout.drafts_va)?;
                    if target.cp_decode {
                        accum.cp_decode_proposals.insert(b);
                        if !target.binds_slot_mask {
                            accum.cp_decode_proposals_bind_slot_mask = false;
                        }
                    } else if target.narrow {
                        accum.narrow_proposals.insert(b);
                        if !target.binds_slot_mask {
                            accum.narrow_proposals_bind_slot_mask = false;
                        }
                    } else {
                        accum.wide_proposals.insert(b);
                        if !target.binds_slot_mask {
                            accum.wide_proposals_bind_slot_mask = false;
                            accum
                                .wide_proposal_missing_slot_mask
                                .get_or_insert_with(|| target.name.to_string());
                        }
                    }
                    Some(ids)
                }
                SplitPhase::Verify => {
                    let verify_draft_depth = s.graph.width.saturating_sub(1);
                    let geom = DenseVerifyGeometry {
                        batch: b as u64,
                        depth: verify_draft_depth as u64,
                        width: s.graph.width as u64,
                        packed: s.graph.packed as u64,
                        words: layout.words as u64,
                        vocab: vocabulary,
                    };
                    let (ids, enable) = verify_bindings(
                        roles,
                        target.name,
                        regime,
                        slots,
                        base,
                        layout.mask_va,
                        geom,
                    )?;
                    common(&mut accum.slot_enable, enable, "slot grammar enable")?;
                    if target.cp_decode {
                        accum.cp_decode_verifiers.insert(b);
                    } else if target.narrow {
                        accum.narrow_verifiers.insert(b);
                    } else {
                        accum.wide_verifiers.insert(b);
                    }
                    if sa_extended {
                        // PreparedSplitVerifyRound concatenates `(st.drafts, safe_sa)`
                        // into a per-graph `[B, verify_width - 1]` device tensor, so its
                        // pointer differs from `packed-proposal`'s `st.drafts` buffer.
                        // Attest storage bounds symmetrically for both Wide and Narrow SA verifiers.
                        accum
                            .sa_verify_drafts
                            .push((ids, b as u64, verify_draft_depth as u64));
                        None
                    } else {
                        Some(ids)
                    }
                }
            };
            if let Some(p) = p {
                if target.cp_decode {
                    common(
                        &mut accum.cp_decode_device_drafts,
                        p,
                        "CP sharded-KV device proposal IDs",
                    )?;
                } else if target.narrow {
                    common(
                        &mut accum.narrow_device_drafts,
                        p,
                        "narrow device proposal IDs",
                    )?;
                } else {
                    common(&mut accum.wide_device_drafts, p, "device proposal IDs")?;
                }
            }
        }
        TargetKind::WidthOne { batch } => {
            accum.width_one_total += 1;
            if let VocabRegime::Full {
                generations,
                live_rows,
            } = wide_regime
            {
                if !target.binds_slot_mask {
                    accum.width_one_first_failure.get_or_insert_with(|| {
                        format!(
                            "{}: missing sampling_grammar_mask input binding",
                            target.name
                        )
                    });
                } else {
                    match verify_width_one_full_bindings(
                        roles,
                        target.name,
                        slots,
                        base,
                        generations,
                        live_rows,
                        batch as u64,
                    ) {
                        Ok(enable) => {
                            if *accum.width_one_slot_enable.get_or_insert(enable) == enable {
                                accum.width_one_attested += 1;
                            } else {
                                accum.width_one_slot_enable_conflict = true;
                            }
                        }
                        Err(err) => {
                            accum.width_one_first_failure.get_or_insert_with(|| {
                                let msg = format!("{err:#}");
                                if msg.starts_with(target.name) {
                                    msg
                                } else {
                                    format!("{}: {msg}", target.name)
                                }
                            });
                        }
                    }
                }
            } else {
                accum
                    .width_one_first_failure
                    .get_or_insert_with(|| format!("{}: non-full vocab regime", target.name));
            }
        }
        TargetKind::Prefill => {
            let score = op(ROLE_SCORES)?;
            ensure!(
                pointer_from_args(score, 2)? == slots && pointer_from_args(score, 9)? == base,
                "{}: first sample ignores slot mask",
                target.name
            );
            common(
                &mut accum.slot_enable,
                pointer_from_args(score, 10)?,
                "slot grammar enable",
            )?;
        }
        TargetKind::Admission => {
            let copy = op(ROLE_ADMISSION_COPY)?;
            let finish = op(ROLE_ADMISSION_FINISH)?;
            ensure!(
                pointer_from_args(copy, 1)? == admission_slots
                    && pointer_from_args(copy, 4)? == admission
                    && pointer_from_args(copy, 6)? == base
                    && pointer_from_args(finish, 1)? == admission_slots
                    && pointer_from_args(finish, 9)? == admission_enabled,
                "{}: admission ignores grammar",
                target.name
            );
            common(
                &mut accum.slot_enable,
                pointer_from_args(finish, 19)?,
                "slot grammar enable",
            )?;
        }
    }
    Ok(())
}

/// Detect the packed target-mask ABI and attest every captured graph against
/// its signed parallelism regime. Also returns whether every wide
/// `speculative{B}x1` graph in a DP-EP (`VocabRegime::Full`) package is
/// attested to enforce the per-slot `sampling_grammar_mask` gated by the
/// shared `state.grammar_enabled` vector and every wide `packed-proposal`
/// graph re-stages `sampling_grammar_mask`.
pub(crate) fn detect(
    session: &mut Session,
    contracts: &PackageContracts,
    namespace: &str,
    tok: &Tokenizer,
) -> Result<Option<(Layout, PackedMaskAttestation)>> {
    let Some(sched) = session.dir.scheduler.as_ref() else {
        return Ok(None);
    };
    let Some((drafts, mask)) = planes(&sched.buffers)? else {
        return Ok(None);
    };
    let buf = |name: &str| -> Result<&SchedulerBuffer> {
        let mut matches = sched.buffers.iter().filter(|b| b.name == name);
        let b = matches.next().with_context(|| format!("missing {name}"))?;
        ensure!(matches.next().is_none(), "duplicate {name}");
        Ok(b)
    };
    let va = |name: &str| {
        buffer_va(session, name).with_context(|| format!("{name}: missing backing allocation"))
    };
    let &[batch, depth] = drafts.shape.as_slice() else {
        anyhow::bail!("{IDS}: expected [batch,depth]")
    };
    let sa_ext_d = sa_extension_depth_from_buffers(&sched.buffers, batch)?;
    let width = depth
        .checked_add(1)
        .and_then(|w| w.checked_add(sa_ext_d))
        .context("invalid grammar width")?;
    let words = contracts.model.vocabulary.div_ceil(32);
    let &[slots_capacity] = buf("row_slot_ids")?.shape.as_slice() else {
        anyhow::bail!("expected rank-local row_slot_ids vector")
    };
    ensure!(
        batch <= slots_capacity
            && sched.concurrency <= slots_capacity
            && width <= ember_core::mtp::MAX_RECORD_TOKENS as u64
            && tok.id_bound() as u64 <= contracts.model.vocabulary,
        "invalid packed grammar extent"
    );
    check_plane(drafts, &[batch, depth])?;
    check_plane(mask, &[batch, width, words])?;
    let layout = Layout {
        drafts_va: va(IDS)?,
        mask_va: va(MASK)?,
        batch: batch as usize,
        depth: depth as usize,
        width: width as usize,
        words: words as usize,
    };
    ensure!(
        session
            .staging
            .covers_packed_drafts(layout.drafts_va, drafts.capacity),
        "{IDS} must be mapped host output"
    );
    ensure!(
        session.plan.allocations.iter().any(|a| !a.is_mapped_host()
            && a.va != 0
            && layout.mask_va >= a.va
            && layout
                .mask_va
                .checked_add(mask.capacity)
                .is_some_and(|end| a.va.checked_add(a.size).is_some_and(|hi| end <= hi))),
        "{MASK} must be a device allocation"
    );
    let slots = va("row_slot_ids")?;
    let admission_slots = va("admission_slots")?;
    let base = va("sampling_grammar_mask")?;
    let admission = va("admission_grammar_mask")?;
    let admission_enabled = va("admission_grammar_enabled")?;
    for name in ["admission_grammar_mask", "sampling_grammar_mask"] {
        check_plane(buf(name)?, &[slots_capacity, words])?;
    }
    check_slot_ids_plane(buf("row_slot_ids")?, slots_capacity)?;
    check_plane(buf("admission_grammar_enabled")?, &[slots_capacity])?;

    let man_raw = Arc::clone(&session.man_raw);
    let meta = session.pkg.metadata_of(&man_raw)?;
    let parallelism = meta.parallelism()?;
    let rank_private = parallelism.is_dp_ep();
    let dual_mode = parallelism.supports_narrow_mode();

    let targets = classify_packed_mask_targets(
        &contracts.model.graphs,
        &sched.graphs,
        layout,
        mask.capacity,
        depth,
        dual_mode,
        rank_private,
    )?;

    let mut accum = AttestationAccum::default();
    let cat_to_role = build_catalog_role_map(&session.dir.catalog);
    let regime = if rank_private {
        ensure!(
            session.rank_ctx.is_some(),
            "DP-EP verifier requires a rank-local launch context"
        );
        VocabRegime::Full {
            generations: va("row_generations")?,
            live_rows: va("live_rows")?,
        }
    } else {
        VocabRegime::Vp
    };
    let can_share_world =
        matches!(regime, VocabRegime::Vp) && meta.as_payload2().is_none_or(|p2| !p2.is_poisoned());
    let world_scope = if can_share_world {
        crate::rank_group::installed_ref().map(|world| {
            (
                world as *const _ as usize,
                scope_digest(&man_raw, &session.pk, namespace, &cat_to_role),
            )
        })
    } else {
        None
    };

    let world_degree = crate::rank_group::installed_ref().map_or(1, |w| w.degree().max(1));
    let mask_bytes = mask.capacity;
    let rank_ctx = if rank_private {
        Some(
            session
                .rank_ctx
                .take()
                .expect("checked session.rank_ctx.is_some() above"),
        )
    } else {
        None
    };
    let scan_res: Result<()> = (|| {
        let selected_catalog: Vec<bool> = if rank_private {
            cat_to_role.iter().map(|&role| role != NO_ROLE).collect()
        } else {
            Vec::new()
        };
        let lower_ctx = rank_ctx.as_ref().map(|ctx| {
            ember_core::rank::LowerContext::new(
                ctx.rank,
                &ctx.directory,
                &ctx.rank_zero,
                &ctx.schedule,
                &ctx.tensors,
            )
        });
        let lower_plan = lower_ctx
            .as_ref()
            .map(ember_core::rank::LowerPlan::new)
            .transpose()?;

        let mut validate_target =
            |target: &InspectTarget<'_>, roles: &ExtractedRoles| -> Result<()> {
                attest_target(
                    &mut accum,
                    target,
                    roles,
                    regime,
                    layout,
                    contracts.model.vocabulary,
                    slots,
                    admission_slots,
                    base,
                    admission,
                    admission_enabled,
                )
            };

        if let (Some(ctx), Some(plan)) = (rank_ctx.as_ref(), lower_plan.as_ref()) {
            // Stream rank-private Payload-2 graphs directly through one
            // persistent worker pool (zero 16-graph chunk barriers or
            // intermediate `Vec<RankGraph>` buffering) while attesting any
            // overlay targets in exact `targets` order.
            let streamed =
                if let (Some(p2), Ok(rank_u32)) = (meta.as_payload2(), u32::try_from(ctx.rank)) {
                    session
                        .pkg
                        .prepare_rank_read(&meta, &session.pk, ctx.rank)
                        .is_ok()
                        .then_some((p2, rank_u32))
                } else {
                    None
                };
            if let Some((p2, rank_u32)) = streamed {
                let mut pkg_target_indices: Vec<usize> = Vec::new();
                let mut pkg_names: Vec<&str> = Vec::new();
                for (idx, target) in targets.iter().enumerate() {
                    if session
                        .overlay
                        .as_ref()
                        .and_then(|o| o.graph(target.name))
                        .is_none()
                    {
                        pkg_target_indices.push(idx);
                        pkg_names.push(target.name);
                    }
                }
                let mut next_target = 0usize;
                let mut first_err: Option<anyhow::Error> = None;
                if !pkg_names.is_empty() {
                    let workers = dp_ep_role_extract_workers(pkg_names.len(), world_degree);
                    let max_inflight = (workers * 2).max(8);
                    let cancel = AtomicBool::new(false);
                    let stream_res = p2.stream_graphs_direct(
                        Some(rank_u32),
                        &pkg_names,
                        workers,
                        max_inflight,
                        &cancel,
                        |raw| match raw {
                            ember_core::payload2::DirectGraphRaw::Rank(rg) => plan
                                .extract_selected_nodes(&rg, &selected_catalog)
                                .map(|selected| {
                                    extract_selected_roles(selected.selected_nodes, &cat_to_role)
                                })
                                .map_err(|e| e.to_string()),
                            ember_core::payload2::DirectGraphRaw::RankZero(_) => {
                                Err("rank-private packed-mask stream received rank-0 raw bytes"
                                    .to_string())
                            }
                        },
                        |pkg_pos, item, _wait| {
                            let target_idx = pkg_target_indices[pkg_pos];
                            while next_target < target_idx {
                                let overlay_target = &targets[next_target];
                                let graph = session
                                    .overlay
                                    .as_ref()
                                    .and_then(|o| o.graph(overlay_target.name))
                                    .expect("non-package slot must come from overlay");
                                let roles = extract_launch_roles(graph, &cat_to_role);
                                if let Err(err) = validate_target(overlay_target, &roles) {
                                    first_err = Some(err);
                                    cancel.store(true, Ordering::Release);
                                    return false;
                                }
                                next_target += 1;
                            }
                            let target = &targets[target_idx];
                            next_target = target_idx + 1;
                            let roles = match item {
                                Ok(Some(roles)) => roles,
                                Ok(None) => {
                                    let fb = session
                                        .pkg
                                        .graphs_for_rank_batch(
                                            &meta,
                                            &session.pk,
                                            namespace,
                                            ctx.rank,
                                            &[target.name],
                                        )
                                        .map_err(anyhow::Error::from)
                                        .and_then(|mut batch| {
                                            let rg = batch
                                                .pop()
                                                .context("empty rank-private fallback batch")??;
                                            let selected = plan
                                                .extract_selected_nodes(&rg, &selected_catalog)?;
                                            Ok(extract_selected_roles(
                                                selected.selected_nodes,
                                                &cat_to_role,
                                            ))
                                        });
                                    match fb {
                                        Ok(roles) => roles,
                                        Err(err) => {
                                            first_err = Some(err);
                                            cancel.store(true, Ordering::Release);
                                            return false;
                                        }
                                    }
                                }
                                Err(msg) => {
                                    first_err = Some(anyhow::anyhow!("{msg}"));
                                    cancel.store(true, Ordering::Release);
                                    return false;
                                }
                            };
                            if let Err(err) = validate_target(target, &roles) {
                                first_err = Some(err);
                                cancel.store(true, Ordering::Release);
                                return false;
                            }
                            true
                        },
                    );
                    if let Some(err) = first_err {
                        return Err(err);
                    }
                    stream_res?;
                }
                while next_target < targets.len() {
                    let overlay_target = &targets[next_target];
                    let graph = session
                        .overlay
                        .as_ref()
                        .and_then(|o| o.graph(overlay_target.name))
                        .expect("trailing non-package slot must come from overlay");
                    let roles = extract_launch_roles(graph, &cat_to_role);
                    validate_target(overlay_target, &roles)?;
                    next_target += 1;
                }
            } else {
                for chunk in targets.chunks(PACKED_MASK_GRAPH_BATCH) {
                    let names: Vec<&str> = chunk.iter().map(|t| t.name).collect();
                    let mut out: Vec<Option<Result<Arc<ExtractedRoles>>>> =
                        (0..names.len()).map(|_| None).collect();
                    let mut pkg_indices: Vec<usize> = Vec::new();
                    let mut pkg_names: Vec<&str> = Vec::new();
                    for (idx, &name) in names.iter().enumerate() {
                        if let Some(graph) = session.overlay.as_ref().and_then(|o| o.graph(name)) {
                            out[idx] =
                                Some(Ok(Arc::new(extract_launch_roles(graph, &cat_to_role))));
                        } else {
                            pkg_indices.push(idx);
                            pkg_names.push(name);
                        }
                    }
                    if !pkg_names.is_empty() {
                        let raw = session.pkg.graphs_for_rank_batch(
                            &meta,
                            &session.pk,
                            namespace,
                            ctx.rank,
                            &pkg_names,
                        )?;
                        let mut ok_indices: Vec<usize> = Vec::with_capacity(raw.len());
                        let mut ok_graphs: Vec<ember_core::rank::RankGraph> =
                            Vec::with_capacity(raw.len());
                        for (slot_idx, item) in pkg_indices.into_iter().zip(raw) {
                            match item {
                                Ok(rg) => {
                                    ok_indices.push(slot_idx);
                                    ok_graphs.push(rg);
                                }
                                Err(err) => out[slot_idx] = Some(Err(err.into())),
                            }
                        }
                        let workers = dp_ep_role_extract_workers(ok_graphs.len(), world_degree);
                        let extracted = extract_rank_private_roles_with_plan(
                            plan,
                            &ok_graphs,
                            &selected_catalog,
                            &cat_to_role,
                            workers,
                        );
                        for (slot_idx, res) in ok_indices.into_iter().zip(extracted) {
                            out[slot_idx] = Some(res);
                        }
                    }
                    for (target, roles_res) in chunk
                        .iter()
                        .zip(out.into_iter().map(|s| s.expect("every slot populated")))
                    {
                        let roles = roles_res?;
                        validate_target(target, &roles)?;
                    }
                }
            }
        } else if let Some((world_token, digest)) = world_scope {
            let all_names: Vec<&str> = targets.iter().map(|t| t.name).collect();
            let batch_roles = PackedMaskWorldCache::global().get_or_extract_batch(
                world_token,
                digest,
                &all_names,
                |missing_names| {
                    extract_rank_zero_roles_streaming(
                        session,
                        &meta,
                        namespace,
                        missing_names,
                        &cat_to_role,
                    )
                },
            )?;
            for (target, roles_res) in targets.iter().zip(batch_roles) {
                let roles = roles_res?;
                validate_target(target, &roles)?;
            }
        } else {
            let all_names: Vec<&str> = targets.iter().map(|t| t.name).collect();
            let batch_roles = extract_rank_zero_roles_streaming(
                session,
                &meta,
                namespace,
                &all_names,
                &cat_to_role,
            )?;
            for (target, roles_res) in targets.iter().zip(batch_roles) {
                let roles = roles_res?;
                validate_target(target, &roles)?;
            }
        }
        Ok(())
    })();
    if let Some(ctx) = rank_ctx {
        session.rank_ctx = Some(ctx);
    }
    scan_res?;
    let largest_batch = accum
        .wide_proposals
        .last()
        .context("missing matching grammar proposal/verify family")?;
    ensure!(
        accum.wide_proposals == accum.wide_verifiers,
        "missing matching grammar proposal/verify family"
    );
    if rank_private {
        check_full_draft_storage(
            &session.plan.allocations,
            accum
                .wide_device_drafts
                .context("missing device proposal IDs")?,
            *largest_batch as u64,
            depth,
            layout.mask_va,
            mask_bytes,
        )?;
        for &(verify_ids, verify_batch, verify_draft_depth) in &accum.sa_verify_drafts {
            check_full_draft_storage(
                &session.plan.allocations,
                verify_ids,
                verify_batch,
                verify_draft_depth,
                layout.mask_va,
                mask_bytes,
            )?;
        }
    }
    if dual_mode {
        ensure!(
            !accum.narrow_proposals.is_empty() && accum.narrow_proposals == accum.narrow_verifiers,
            "missing matching narrow grammar proposal/verify family"
        );
        if !accum.cp_decode_proposals.is_empty() || !accum.cp_decode_verifiers.is_empty() {
            ensure!(
                accum.cp_decode_proposals == accum.cp_decode_verifiers,
                "missing matching CP sharded-KV grammar proposal/verify family"
            );
        }
    }
    let attestation = PackedMaskAttestation {
        width_one: accum.width_one_outcome(rank_private),
        proposals_bind_slot_mask: accum.all_proposals_bind_slot_mask(dual_mode),
    };
    Ok(Some((layout, attestation)))
}

#[cfg(test)]
#[path = "packed_mask_contract_cases.rs"]
mod cases;

#[cfg(test)]
mod tests {
    use super::*;
    use ember_core::manifest::Backing;
    use ember_core::pb::{put_bytes, put_msg, put_u64};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;

    fn frame_record(body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + body.len());
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    fn node_record(catalog: Option<u64>, args: &[&[u8]], args_before_catalog: bool) -> Vec<u8> {
        let mut node = Vec::new();
        let push_args = |dst: &mut Vec<u8>| {
            for arg in args {
                let mut a = Vec::new();
                put_bytes(&mut a, 1, arg);
                put_msg(dst, 5, &a);
            }
        };
        if args_before_catalog {
            push_args(&mut node);
        }
        if let Some(cat) = catalog {
            put_u64(&mut node, 1, cat);
        }
        if !args_before_catalog {
            push_args(&mut node);
        }
        let mut rec = Vec::new();
        put_msg(&mut rec, 1, &node);
        frame_record(&rec)
    }

    fn edge_record(from: u64, to: u64) -> Vec<u8> {
        let mut body = Vec::new();
        put_u64(&mut body, 1, from);
        put_u64(&mut body, 2, to);
        put_bytes(&mut body, 3, &[0u8; 8]);
        frame_record(&body)
    }

    fn reference_extract(blob: &[u8], catalog: &[CatalogRow]) -> Result<ExtractedRoles> {
        let graph = Graph::parse(blob)?;
        let cat_to_role = build_catalog_role_map(catalog);
        Ok(extract_launch_roles(&graph, &cat_to_role))
    }

    fn test_catalog() -> Vec<CatalogRow> {
        let mut rows: Vec<CatalogRow> = TARGET_KERNELS
            .iter()
            .map(|&name| CatalogRow {
                module: "m0".into(),
                function: name.into(),
                kinds: Vec::new(),
                attrs: Vec::new(),
            })
            .collect();
        rows.push(CatalogRow {
            module: "m1".into(),
            function: "other_kernel".into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        });
        rows
    }

    #[test]
    fn packed_mask_absence_is_legacy_but_a_partial_abi_is_not() {
        let buffer = |name: &str| SchedulerBuffer {
            name: name.into(),
            capacity: 4,
            dtype: "int32".into(),
            shape: vec![1],
            layout: vec![1],
            backing: Backing::Device {
                device: "device-001".into(),
                offset: 0,
            },
        };
        assert!(planes(&[buffer("sampling_grammar_mask")])
            .unwrap()
            .is_none());
        for names in [&[IDS][..], &[MASK], &[IDS, MASK, MASK]] {
            let buffers = names.iter().copied().map(buffer).collect::<Vec<_>>();
            assert!(planes(&buffers).is_err());
        }
        let both = [buffer(MASK), buffer(IDS)];
        let (drafts, mask) = planes(&both).unwrap().unwrap();
        assert_eq!((drafts.name.as_str(), mask.name.as_str()), (IDS, MASK));
    }

    #[test]
    fn packed_mask_rejects_slot_only_or_overlapping_rows() {
        let shape = [64, 8, 4040];
        let mut plane = SchedulerBuffer {
            name: MASK.into(),
            capacity: 8_273_920,
            dtype: "int32".into(),
            shape: shape.to_vec(),
            layout: vec![32320, 4040, 1],
            backing: Backing::Device {
                device: "device-001".into(),
                offset: 0,
            },
        };
        check_plane(&plane, &shape).unwrap();
        plane.layout[1] = 0;
        assert!(check_plane(&plane, &shape).is_err());
        plane.layout[1] = 4040;
        plane.capacity = 1_034_240;
        assert!(check_plane(&plane, &shape).is_err());
    }

    #[test]
    fn streaming_extractor_matches_graph_parse_on_synthetic_roles_edge_cases_and_real_fixture() {
        let catalog = test_catalog();
        let cat_to_role = build_catalog_role_map(&catalog);

        // 1. Canonical + non-canonical (args before catalog) + omitted catalog (0) + duplicate + edges.
        let p1 = 0x1000_0001u64.to_le_bytes();
        let p2 = 0x2000_0002u64.to_le_bytes();
        let mut blob = Vec::new();
        blob.extend_from_slice(&edge_record(0, 1));
        blob.extend_from_slice(&node_record(
            Some(TARGET_KERNELS.len() as u64), // non-target
            &[&p1, &p2],
            false,
        ));
        blob.extend_from_slice(&node_record(None, &[], false)); // omitted catalog => role 0 (0 args)
        blob.extend_from_slice(&node_record(Some(1), &[&p1, &p2], true)); // args before catalog => fallback
        blob.extend_from_slice(&node_record(Some(6), &[&p2, &p1], false)); // ROLE_SCORES
        blob.extend_from_slice(&node_record(Some(6), &[&p1, &p2], false)); // duplicate ROLE_SCORES
        blob.extend_from_slice(&node_record(Some(8), &[&p1, &p2, &p1], false)); // ROLE_ADMISSION_FINISH

        let got = extract_roles_from_blob(&blob, &cat_to_role).unwrap();
        let want = reference_extract(&blob, &catalog).unwrap();
        assert_eq!(got, want);
        assert!(matches!(got.slots[ROLE_PUBLISH_DRAFTS], RoleMatch::One(_)));
        assert_eq!(
            pointer_from_args(got.args("g", ROLE_SCORE_TILES).unwrap(), 1).unwrap(),
            0x2000_0002
        );
        assert!(got
            .args("g", ROLE_SCORES)
            .unwrap_err()
            .to_string()
            .contains("ambiguous _scores"));
        assert!(got
            .args("g", ROLE_ADMISSION_COPY)
            .unwrap_err()
            .to_string()
            .contains("missing _admission_copy"));

        // 2. Trailing bytes and bad record lengths are refused just like Graph::parse.
        let mut trailing = blob.clone();
        trailing.push(0xAA);
        assert!(extract_roles_from_blob(&trailing, &cat_to_role).is_err());
        let mut bad_len = vec![0u8; 4];
        assert!(extract_roles_from_blob(&bad_len, &cat_to_role).is_err());
        bad_len[0] = 0xFF;
        assert!(extract_roles_from_blob(&bad_len, &cat_to_role).is_err());

        // 3. Real 1.5 MiB publisher graph fixture parity (both single and parallel batch).
        let fixture_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let real_blob = std::fs::read(fixture_path).expect("read fixtures/graph-28-decode1.bin");
        let parsed = Graph::parse(&real_blob).expect("parse fixture");
        let max_cat = parsed
            .nodes()
            .map(|n| n.catalog as usize)
            .max()
            .unwrap_or(0);
        let mut real_catalog: Vec<CatalogRow> = (0..=max_cat)
            .map(|i| CatalogRow {
                module: "m".into(),
                function: format!("k_{i}"),
                kinds: Vec::new(),
                attrs: Vec::new(),
            })
            .collect();
        // Map two real catalog indices in the fixture to target roles to verify extraction.
        if let Some(first_node) = parsed.nodes().next() {
            real_catalog[first_node.catalog as usize].function = "_scores".into();
        }
        if let Some(last_node) = parsed.nodes().last() {
            if last_node.catalog != parsed.nodes().next().unwrap().catalog {
                real_catalog[last_node.catalog as usize].function = "_admission_finish".into();
            }
        }
        let real_map = build_catalog_role_map(&real_catalog);
        let fast = extract_roles_from_blob(&real_blob, &real_map).unwrap();
        let slow = reference_extract(&real_blob, &real_catalog).unwrap();
        assert_eq!(fast, slow);

        let batch: Vec<Result<Vec<u8>>> = (0..4).map(|_| Ok(real_blob.clone())).collect();
        let batch_out = extract_roles_batch_parallel(&batch, &real_map);
        assert_eq!(batch_out.len(), 4);
        for item in batch_out {
            assert_eq!(item.unwrap(), slow);
        }
    }

    #[test]
    fn world_cache_deduplicates_four_concurrent_ranks_and_recovers_from_errors() {
        let cache = PackedMaskWorldCache::default();
        let names: Vec<String> = (0..16).map(|i| format!("spec_verify_{i}")).collect();
        let digest = [0x5Au8; 32];
        let scans = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(4));

        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let cache = &cache;
                let names = &names;
                let scans = Arc::clone(&scans);
                let barrier = Arc::clone(&barrier);
                handles.push(s.spawn(move || {
                    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                    barrier.wait();
                    cache
                        .get_or_extract_batch(101, digest, &refs, |missing| {
                            scans.fetch_add(missing.len(), Ordering::Relaxed);
                            Ok(missing
                                .iter()
                                .map(|name| {
                                    let mut roles = ExtractedRoles::default();
                                    roles.slots[ROLE_SCORES].record_launch(
                                        RoleLaunch {
                                            grid_x: 1,
                                            args: vec![name.as_bytes().to_vec()],
                                        },
                                        false,
                                    );
                                    Ok(roles)
                                })
                                .collect())
                        })
                        .unwrap()
                }));
            }
            for h in handles {
                let got = h.join().unwrap();
                assert_eq!(got.len(), 16);
                for (i, r) in got.into_iter().enumerate() {
                    let roles = r.unwrap();
                    assert_eq!(
                        roles.args(&names[i], ROLE_SCORES).unwrap()[0],
                        names[i].as_bytes()
                    );
                }
            }
        });
        assert_eq!(
            scans.load(Ordering::Relaxed),
            16,
            "4 concurrent ranks must extract each graph once"
        );

        // Error path must clear in-flight waiters without deadlocking and allow retry.
        let err_res = cache
            .get_or_extract_batch(101, digest, &["bad_graph"], |_| {
                Ok(vec![Err(anyhow::anyhow!("injected decode failure"))])
            })
            .unwrap();
        assert!(err_res[0].is_err());
        let retry = cache
            .get_or_extract_batch(101, digest, &["bad_graph"], |_| {
                Ok(vec![Ok(ExtractedRoles::default())])
            })
            .unwrap();
        assert!(retry[0].is_ok());

        // Switching to a new world_token evicts stale entries from the prior world.
        let new_world_scans = AtomicUsize::new(0);
        let _ = cache
            .get_or_extract_batch(202, digest, &["spec_verify_0"], |missing| {
                new_world_scans.fetch_add(missing.len(), Ordering::Relaxed);
                Ok(vec![Ok(ExtractedRoles::default())])
            })
            .unwrap();
        assert_eq!(new_world_scans.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn dp_ep_selected_role_extractor_matches_lower_batch_scales_workers_and_isolates_errors() {
        use ember_core::manifest::{CudaContext, Device, Directory, Footer, GraphRow, Reservation};
        use ember_core::rank::schedule::RankSchedule;
        use ember_core::rank::{LowerContext, LowerPlan, RankGraph};

        // 1. Worker budget scales cleanly with world degree and avoids 4x16 oversubscription.
        assert_eq!(dp_ep_role_extract_workers(0, 4), 1);
        assert_eq!(dp_ep_role_extract_workers(1, 4), 1);
        let single = dp_ep_role_extract_workers(16, 1);
        let quad = dp_ep_role_extract_workers(16, 4);
        assert!((1..=16).contains(&single));
        assert!((1..=8).contains(&quad));
        assert!(quad <= single);

        // 2. Build a realistic rank-private fixture from `fixtures/graph-28-decode1.bin`.
        let fixture_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let real_blob = std::fs::read(fixture_path).expect("read fixtures/graph-28-decode1.bin");
        let parsed = Graph::parse(&real_blob).expect("parse fixture");
        let (n_nodes, n_edges, n_binds, n_metas) = parsed.counts();
        let max_cat = parsed
            .nodes()
            .map(|n| n.catalog as usize)
            .max()
            .unwrap_or(0);

        let mk_device = |name: &str, va: u64, bytes: u64| Device {
            name: name.into(),
            size: bytes,
            size2: 0,
            storage: String::new(),
            extents: Vec::new(),
            va,
            memory: Memory::Device,
            relocations: 0,
        };
        let mut devs = vec![mk_device("weights", 0x8_0000_0000, 0x1000_0000)];
        let mut seen_devs: BTreeSet<String> = BTreeSet::new();
        seen_devs.insert("weights".into());
        let mut next_va = 0x9_0000_0000u64;
        for rec in &parsed.records {
            let names: [&str; 2] = match rec {
                ember_core::Record::Bind(b) => [b.src.as_str(), b.dst.as_str()],
                ember_core::Record::Memset(m) => [m.dst.as_str(), ""],
                _ => continue,
            };
            for name in names {
                if !name.is_empty() && seen_devs.insert(name.to_string()) {
                    devs.push(mk_device(name, next_va, 1u64 << 32));
                    next_va += 1u64 << 33;
                }
            }
        }
        let mut catalog: Vec<CatalogRow> = (0..=max_cat)
            .map(|i| CatalogRow {
                module: "m0".into(),
                function: format!("k_{i}"),
                kinds: Vec::new(),
                attrs: Vec::new(),
            })
            .collect();
        let first_cat = parsed.nodes().next().unwrap().catalog as usize;
        let last_cat = parsed.nodes().last().unwrap().catalog as usize;
        catalog[first_cat].function = "_scores".into();
        if last_cat != first_cat {
            catalog[last_cat].function = "_admission_finish".into();
        }
        let target_dir = Directory {
            magic: Vec::new(),
            reservations: vec![Reservation {
                base: 0x8_0000_0000,
                size: 0x4000_0000,
            }],
            scheduler: None,
            context: CudaContext::default(),
            devices: devs,
            modules: Vec::new(),
            catalog: catalog.clone(),
            graphs: Vec::new(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0u8; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        };
        let rank0_dir = Directory {
            devices: vec![mk_device("weights", 0x7_0000_0000, 0x1000)],
            reservations: Vec::new(),
            ..target_dir.clone()
        };
        let schedule = RankSchedule {
            rank: 1,
            steps: Vec::new(),
        };
        let lower_ctx = LowerContext::new(1, &target_dir, &rank0_dir, &schedule, &[]);
        let plan = LowerPlan::new(&lower_ctx).expect("build LowerPlan");
        let cat_to_role = build_catalog_role_map(&catalog);
        let selected_catalog: Vec<bool> = cat_to_role.iter().map(|&r| r != NO_ROLE).collect();

        let mk_rg = |name: &str, rank: usize, bytes: Vec<u8>| RankGraph {
            rank,
            name: name.into(),
            row: GraphRow {
                name: name.into(),
                kind: 0,
                flags: None,
                file: format!("{name}.bin"),
                non_edge_records: (n_nodes + n_binds + n_metas) as u64,
                edge_records: n_edges as u64,
                kernel_ids: Vec::new(),
            },
            binding: None,
            bytes,
        };

        // 3. Exact parity across a 4-graph batch against legacy `lower_batch` + `extract_launch_roles`.
        let graphs: Vec<RankGraph> = (0..4)
            .map(|i| mk_rg(&format!("decode_{i}"), 1, real_blob.clone()))
            .collect();
        let legacy: Vec<ExtractedRoles> = plan
            .lower_batch(&graphs)
            .into_iter()
            .map(|res| extract_launch_roles(&res.unwrap().graph, &cat_to_role))
            .collect();
        let fast = extract_rank_private_roles_with_plan(
            &plan,
            &graphs,
            &selected_catalog,
            &cat_to_role,
            dp_ep_role_extract_workers(graphs.len(), 4),
        );
        assert_eq!(fast.len(), legacy.len());
        for (got, want) in fast.into_iter().zip(legacy.iter()) {
            assert_eq!(*got.unwrap(), *want);
        }

        // 4. Per-graph error isolation: rank mismatch & truncated record do not poison valid siblings.
        let mut truncated = real_blob.clone();
        truncated.push(0xAA);
        let mixed = vec![
            mk_rg("ok_0", 1, real_blob.clone()),
            mk_rg("wrong_rank", 2, real_blob.clone()),
            mk_rg("bad_bytes", 1, truncated),
            mk_rg("ok_1", 1, real_blob),
        ];
        let mixed_out =
            extract_rank_private_roles_with_plan(&plan, &mixed, &selected_catalog, &cat_to_role, 2);
        assert_eq!(*mixed_out[0].as_ref().unwrap().as_ref(), legacy[0]);
        assert!(mixed_out[1].is_err(), "rank mismatch must fail");
        assert!(mixed_out[2].is_err(), "trailing bytes must fail");
        assert_eq!(*mixed_out[3].as_ref().unwrap().as_ref(), legacy[0]);
    }

    #[test]
    fn payload2_streaming_role_extraction_matches_chunked_batch_and_isolates_missing_graph() {
        let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let pub_raw = std::fs::read(fixtures.join("publisher-abi5-fixture.json")).unwrap();
        let pub_val: serde_json::Value = serde_json::from_slice(&pub_raw).unwrap();
        let entry = pub_val.as_array().map(|a| &a[0]).unwrap_or(&pub_val);
        let mut pk = [0u8; 32];
        for (i, b) in entry["public_key"].as_array().unwrap().iter().enumerate() {
            pk[i] = u8::try_from(b.as_u64().unwrap()).unwrap();
        }
        let mut pkg =
            ember_core::Package::open(fixtures.join("abi5-ple-spec.safetensors")).unwrap();
        pkg.verify_serving(&pk).unwrap();
        let raw = pkg.manifest_raw.clone();
        let meta = pkg.metadata_of(&raw).unwrap();
        let p2 = meta.as_payload2().expect("payload-2 fixture");
        let dir = meta.directory().unwrap();
        let cat_to_role = build_catalog_role_map(&dir.catalog);
        let mut names: Vec<&str> = dir.graphs.iter().map(|g| g.name.as_str()).collect();
        assert!(!names.is_empty());

        // Legacy chunked batch baseline (bytes + exact error/result parity).
        let chunked_raw: Vec<Vec<u8>> = pkg
            .graph_blobs_batch(&meta, &pk, "graphs", &names)
            .unwrap()
            .into_iter()
            .map(|r| r.unwrap())
            .collect();
        let real_blob = std::fs::read(fixtures.join("graph-28-decode1.bin")).unwrap();
        let expected_roles = extract_roles_from_blob(&real_blob, &cat_to_role).unwrap();

        // Streaming direct Payload-2 extraction with an injected missing graph name
        // verifies byte-exact parity on all valid graphs, matching role extraction,
        // and per-slot error isolation without poisoning valid siblings.
        names.push("__missing_packed_mask_graph__");
        let workers = dp_ep_role_extract_workers(names.len(), 1);
        let cancel = AtomicBool::new(false);
        let mut streamed: Vec<Option<Result<(Vec<u8>, ExtractedRoles)>>> =
            (0..names.len()).map(|_| None).collect();
        p2.stream_graphs_direct(
            None,
            &names,
            workers,
            (workers * 2).max(8),
            &cancel,
            |raw| match raw {
                ember_core::payload2::DirectGraphRaw::RankZero(bytes) => {
                    let roles = extract_roles_from_blob(&real_blob, &cat_to_role)
                        .map_err(|e| e.to_string())?;
                    Ok((bytes, roles))
                }
                ember_core::payload2::DirectGraphRaw::Rank(_) => {
                    Err("unexpected rank-private graph".to_string())
                }
            },
            |idx, item, _wait| {
                streamed[idx] = Some(match item {
                    Ok(Some(pair)) => Ok(pair),
                    Ok(None) => Err(anyhow::anyhow!("unexpected fallback")),
                    Err(msg) => Err(anyhow::anyhow!("{msg}")),
                });
                true
            },
        )
        .unwrap();

        for (i, want_bytes) in chunked_raw.iter().enumerate() {
            let (got_bytes, got_roles) = streamed[i]
                .as_ref()
                .expect("slot populated")
                .as_ref()
                .expect("valid graph");
            assert_eq!(got_bytes, want_bytes);
            assert_eq!(got_roles, &expected_roles);
        }
        assert!(
            streamed
                .last()
                .unwrap()
                .as_ref()
                .expect("missing slot populated")
                .is_err(),
            "missing graph must fail in its own slot without poisoning valid siblings"
        );
    }

    #[test]
    fn sa_extension_planes_allow_unmasked_drafts_and_validate_ext_depth() {
        let mk_buf = |name: &str, shape: &[u64]| {
            let mut layout = vec![0u64; shape.len()];
            let mut stride = 1u64;
            for (len, dst) in shape.iter().zip(&mut layout).rev() {
                *dst = stride;
                stride *= *len;
            }
            SchedulerBuffer {
                name: name.into(),
                capacity: stride * 4,
                dtype: "int32".into(),
                shape: shape.to_vec(),
                layout,
                backing: Backing::Device {
                    device: "dev".into(),
                    offset: 0,
                },
            }
        };

        // Unmasked SA-extended package: `packed_grammar_drafts` + `sa_extension_*`,
        // no `packed_grammar_mask` -> `planes` returns `Ok(None)`.
        let unmasked_sa = [
            mk_buf(IDS, &[16, 5]),
            mk_buf(SA_DRAFTS, &[16, 10]),
            mk_buf(SA_LENGTHS, &[16]),
        ];
        assert!(planes(&unmasked_sa).unwrap().is_none());
        assert_eq!(
            sa_extension_depth_from_buffers(&unmasked_sa, 16).unwrap(),
            10
        );

        // `packed_grammar_drafts` alone without SA buffers still fails closed.
        assert!(planes(&unmasked_sa[..1]).is_err());

        // Partial SA buffer declaration fails closed.
        assert!(sa_extension_depth_from_buffers(&unmasked_sa[..2], 16).is_err());
        assert!(sa_extension_depth_from_buffers(&unmasked_sa, 32).is_err());

        // Masked SA-extended package returns both planes and validated ext_depth.
        let masked_sa = [
            mk_buf(IDS, &[16, 5]),
            mk_buf(MASK, &[16, 16, 4]),
            mk_buf(SA_DRAFTS, &[16, 10]),
            mk_buf(SA_LENGTHS, &[16]),
        ];
        assert!(planes(&masked_sa).unwrap().is_some());
        assert_eq!(sa_extension_depth_from_buffers(&masked_sa, 16).unwrap(), 10);
    }

    #[test]
    fn classify_packed_mask_targets_handles_cp4_sharded_kv_decode_graphs() {
        let mask_cap = 16u64 * 16 * 4 * 4;
        let layout = Layout {
            drafts_va: 0x1000,
            mask_va: 0x2000,
            batch: 16,
            depth: 5,
            width: 16,
            words: 4,
        };
        let mk_gc = |name: &str, k: u64| ember_core::GraphContract {
            name: name.into(),
            kind: k,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: Vec::new(),
        };
        let mk_exec =
            |name: &str, k: &str, packed_cap: u64, with_mask: bool| ember_core::ExecutionGraphRow {
                name: name.into(),
                kind: k.into(),
                sampling_mode: "general".into(),
                batch_capacity: 1,
                token_capacity: packed_cap.max(1),
                packed_token_capacity: packed_cap,
                prefill_capacity: 0,
                draft_tokens: Some(5),
                verify_tokens: Some(16),
                speculation_enabled: Some(true),
                draft_source: 1,
                confidence_width: 0,
                estimated_duration_ns: 0,
                input_bindings: if with_mask {
                    vec![ember_core::InputBindingRow {
                        buffer: MASK.into(),
                        host_offset: 0,
                        nbytes: mask_cap,
                    }]
                } else {
                    Vec::new()
                },
                tuned_bindings: Vec::new(),
            };
        let graphs = vec![
            mk_gc("narrow-packed-proposal1x6-drafts5", kind::SPECULATIVE),
            mk_gc("cp4_prefill2048", kind::PREFILL),
            mk_gc("cp4_terminal_prefill2048", kind::TERMINAL_PREFILL),
            mk_gc("cp4_decode1", kind::DECODE),
            mk_gc("cp4_speculative1x1", kind::SPECULATIVE),
            mk_gc("cp4_packed-proposal1x6-drafts5", kind::SPECULATIVE),
            mk_gc("cp4_packed-verify1x16-drafts5-tokens16", kind::SPECULATIVE),
        ];
        let execs = vec![
            mk_exec("narrow-packed-proposal1x6-drafts5", "speculative", 1, false),
            ember_core::ExecutionGraphRow {
                token_capacity: 2048,
                ..mk_exec("cp4_prefill2048", "prefill", 0, false)
            },
            ember_core::ExecutionGraphRow {
                token_capacity: 2048,
                ..mk_exec("cp4_terminal_prefill2048", "terminal_prefill", 0, false)
            },
            mk_exec("cp4_decode1", "decode", 0, false),
            mk_exec("cp4_speculative1x1", "speculative", 0, false),
            mk_exec("cp4_packed-proposal1x6-drafts5", "speculative", 1, false),
            mk_exec(
                "cp4_packed-verify1x16-drafts5-tokens16",
                "speculative",
                16,
                true,
            ),
        ];

        // A CP4 terminal is a wide sampler, unlike embedded Narrow/CP decode.
        let non_dual =
            classify_packed_mask_targets(&graphs, &execs, layout, mask_cap, 5, false, false)
                .expect("non-dual skip");
        let [terminal] = non_dual.as_slice() else {
            panic!("only the CP4 terminal needs wide mask attestation");
        };
        assert_eq!(terminal.name, "cp4_terminal_prefill2048");
        assert!(matches!(terminal.kind, TargetKind::Prefill));
        assert!(!terminal.narrow && !terminal.cp_decode);

        // Dual-mode packages classify `cp4_packed-proposal*` and `cp4_packed-verify*`
        // under `narrow = true, cp_decode = true` without refusing valid
        // `packed_grammar_mask` bindings, AND attest distinct `SplitProposalStorage.drafts`
        // VAs between `narrow-*` and `cp4_*` (matching `recipes#245` separate storages).
        let targets =
            classify_packed_mask_targets(&graphs, &execs, layout, mask_cap, 5, true, false)
                .expect("dual-mode cp4 classification");
        assert_eq!(targets.len(), 4);
        assert!(targets
            .iter()
            .any(|t| t.name == terminal.name && !t.narrow && !t.cp_decode));
        let narrow_prop = targets
            .iter()
            .find(|t| t.name == "narrow-packed-proposal1x6-drafts5")
            .expect("narrow proposal");
        assert!(narrow_prop.narrow && !narrow_prop.cp_decode);
        let cp_prop = targets
            .iter()
            .find(|t| t.name == "cp4_packed-proposal1x6-drafts5")
            .expect("cp4 proposal");
        assert!(cp_prop.narrow && cp_prop.cp_decode);
        let cp_ver = targets
            .iter()
            .find(|t| t.name == "cp4_packed-verify1x16-drafts5-tokens16")
            .expect("cp4 verify");
        assert!(cp_ver.narrow && cp_ver.cp_decode);

        // Distinct `SplitProposalStorage.drafts` device VAs across `narrow-*` vs `cp4_*`
        // MUST both attest cleanly without colliding on `narrow_device_drafts`.
        let narrow_va = 0x5500_0000u64;
        let cp4_va = 0x6600_0000u64;
        let mk_prop_roles = |device_va: u64| {
            let mut roles = ExtractedRoles::default();
            roles.slots[ROLE_PUBLISH_DRAFTS] = RoleMatch::One(RoleLaunch {
                grid_x: 1,
                args: vec![
                    0u64.to_le_bytes().to_vec(),
                    device_va.to_le_bytes().to_vec(),
                    layout.drafts_va.to_le_bytes().to_vec(),
                ],
            });
            roles
        };
        let mut accum = AttestationAccum::default();
        attest_target(
            &mut accum,
            narrow_prop,
            &mk_prop_roles(narrow_va),
            VocabRegime::Vp,
            layout,
            (layout.words as u64) * 32,
            0x2000,
            0x2100,
            0x3000,
            0x3100,
            0x4100,
        )
        .expect("narrow proposal attests");
        attest_target(
            &mut accum,
            cp_prop,
            &mk_prop_roles(cp4_va),
            VocabRegime::Vp,
            layout,
            (layout.words as u64) * 32,
            0x2000,
            0x2100,
            0x3000,
            0x3100,
            0x4100,
        )
        .expect("cp4 proposal with distinct SplitProposalStorage.drafts VA attests cleanly");
        assert_eq!(accum.narrow_device_drafts, Some(narrow_va));
        assert_eq!(accum.cp_decode_device_drafts, Some(cp4_va));
        assert_eq!(accum.narrow_proposals, BTreeSet::from([1]));
        assert_eq!(accum.cp_decode_proposals, BTreeSet::from([1]));

        // Conflicting VAs *within* `cp4_*` still fail closed.
        assert!(attest_target(
            &mut accum,
            cp_prop,
            &mk_prop_roles(cp4_va + 0x1000),
            VocabRegime::Vp,
            layout,
            (layout.words as u64) * 32,
            0x2000,
            0x2100,
            0x3000,
            0x3100,
            0x4100,
        )
        .is_err());
    }
}
