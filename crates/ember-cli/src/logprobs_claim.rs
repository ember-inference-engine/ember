//! Pre-admission proof that a package really carries the generation-logprob
//! producer its scheduler table declares.
//!
//! `ember_core::logprobs::LogprobGeometry` validates the two signed buffer
//! shapes and extents. That proves a *table* exists; it does not prove a graph
//! ever writes it. Flarepack's producer (docs `GENERATION-LOGPROBS.md`) emits a
//! `generation_logprob_kernel` after `sample_kernel`/`completion_model_kernel`
//! and binds the host gate into every prefill/decode/resume graph. Ember
//! mirrors the structural half of flarepack's `logprob.writer` check here,
//! before the listener exists: decrypt each sampling graph from the verified
//! package, require exactly one `sample_kernel`, `completion_model_kernel` and
//! `generation_logprob_kernel` in that order, and require the writer's output
//! and flag addresses plus its `rows/vocab/slots/fields/top_k` scalars to agree
//! with the sampler and the signed geometry. The executor launches every node
//! in the decrypted record stream, so a missing or duplicate producer node is a
//! typed refusal rather than an unvalidated node that still runs.
//!
//! This is a structural proof, not a numerical one: it establishes that the
//! package routes its own logits row through the producer into the declared
//! table. A missing/garbled writer is refused as `logprobs_writer_unproven`
//! rather than decoded later into a plausible-looking stale row.
//!
//! The official runtime's packages carry a second producer, the
//! full-vocabulary `_statistics`/`_normalization`/`_candidates`/`_finish`
//! chain; [`ignition`] proves it to the same standard.

mod ignition;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::Session;
use ember_core::logprobs::LogprobGeometry;
use sha2::{Digest as _, Sha256};

/// A typed package-surface refusal. The code is the public OpenAI `code`; the
/// detail is the exact structural reason logged at boot and returned to a
/// client that asks for logprobs on this package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SurfaceError {
    pub code: &'static str,
    pub detail: String,
}

impl SurfaceError {
    fn malformed(detail: impl Into<String>) -> Self {
        Self {
            code: "logprobs_surface_malformed",
            detail: detail.into(),
        }
    }

    fn unproven(detail: impl Into<String>) -> Self {
        Self {
            code: "logprobs_writer_unproven",
            detail: detail.into(),
        }
    }

    /// A package with no dense decode graphs serves every request on its
    /// speculative graphs, whose logprob writer this boot has not proven; the
    /// proven writer rides the dense launches the package does not have.
    pub(crate) fn speculative_only() -> Self {
        Self::unproven(
            "this package has no dense decode graphs; its speculative graphs' logprob writer \
             is not proven, so generation logprobs are not served",
        )
    }
}

/// Resolve a scheduler buffer's device address through the signed plan.
///
/// The directory's `RequestFrame::address` accepts only an explicit
/// `Backing::Device`. A protobuf omits a zero scalar, so the real producer's
/// `frame_index` buffer at `device-5+0` decodes as
/// `Backing::Other { name: "device-5" }`; `LoadPlan::build` resolves that to
/// the named allocation at offset 0. The executor reads the live frame through
/// that same plan resolution (`session::record_frame`), so the writer proof
/// must not ask the raw directory and refuse a buffer the launch can address.
///
/// Missing buffers, a non-device selector, an absent offset or an allocation
/// the signed plan does not declare stay typed, fail-closed refusals.
fn proof_buffer_va(plan: &ember_core::LoadPlan, name: &str) -> Result<u64, SurfaceError> {
    let Some(binding) = plan.buffers.iter().find(|b| b.name == name) else {
        return Err(SurfaceError::malformed(format!(
            "{name} is not declared by the signed plan"
        )));
    };
    let Some((device, offset)) = crate::session::plan_buffer_address(plan, name) else {
        let detail = if binding.device.is_none() {
            format!("{name} has no device backing in the signed plan")
        } else {
            format!("{name} has no offset in the signed plan")
        };
        return Err(SurfaceError::malformed(detail));
    };
    let Some(allocation) = plan.allocations.iter().find(|a| a.name == device) else {
        return Err(SurfaceError::malformed(format!(
            "{name} names allocation {device}, which the signed plan does not declare"
        )));
    };
    allocation.va.checked_add(offset).ok_or_else(|| {
        SurfaceError::malformed(format!(
            "{name} device address {:#x}+{} overflows u64",
            allocation.va, offset
        ))
    })
}

/// Whether the producer writes a generation (and so a logprob row) from this
/// graph: `GraphOperation` 5/6, and the complete prefills — 14
/// (`TERMINAL_PREFILL`) and every 4 that is not a terminal export's
/// encoder-only twin (`contract_stage::is_ladder_prefill`). The class comes
/// from the signed model contract, never from graph names.
fn is_sampling_graph(
    graphs: &[ember_core::GraphContract],
    graph: &ember_core::GraphContract,
) -> bool {
    match graph.kind {
        5 | 6 => true,
        4 | ember_core::contract::TERMINAL_PREFILL => {
            crate::contract_stage::is_ladder_prefill(graphs, graph)
        }
        _ => false,
    }
}

#[cfg(test)]
fn u32_arg(arg: &[u8]) -> Option<u32> {
    (arg.len() == 4).then(|| u32::from_le_bytes(arg.try_into().unwrap()))
}

#[cfg(test)]
fn u64_arg(arg: &[u8]) -> Option<u64> {
    (arg.len() == 8).then(|| u64::from_le_bytes(arg.try_into().unwrap()))
}

/// The supported producer ABI, from the signed node argument widths.
///
/// `sample_kernel` is ten 8-byte addresses followed by `rows`, `vocab` and the
/// temperature; `generation_logprob_kernel` is the same ten addresses followed
/// by `rows, vocab, slots_capacity, fields, top_k`. The widths are the catalog's
/// `kinds`, so a graph whose node arguments do not match its signed signature
/// is refused rather than read at the wrong offset.
const SAMPLER_ARG_WIDTHS: [usize; 13] = [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4];
const WRITER_ARG_WIDTHS: [usize; 15] = [8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4];

fn checked_args<'a>(
    node: &'a ember_core::Node,
    catalog: &ember_core::manifest::CatalogRow,
    expected: &[usize],
    what: &str,
) -> Result<Vec<&'a [u8]>, SurfaceError> {
    if node.args.len() != expected.len() {
        return Err(SurfaceError::unproven(format!(
            "{what} has {} args, expected {}",
            node.args.len(),
            expected.len()
        )));
    }
    if catalog.kinds.len() != expected.len()
        || catalog
            .kinds
            .iter()
            .zip(expected)
            .any(|(kind, width)| *kind as usize != *width)
    {
        return Err(SurfaceError::unproven(format!(
            "{what} signed argument signature {:?} is not the supported {:?} ABI",
            catalog.kinds, expected
        )));
    }
    for (index, (arg, width)) in node.args.iter().zip(expected).enumerate() {
        if arg.len() != *width {
            return Err(SurfaceError::unproven(format!(
                "{what} arg {index} is {} B, the signed signature declares {width} B",
                arg.len()
            )));
        }
    }
    Ok(node.args.iter().map(Vec::as_slice).collect())
}

fn checked_u64(args: &[&[u8]], index: usize, what: &str) -> Result<u64, SurfaceError> {
    let arg = args
        .get(index)
        .copied()
        .ok_or_else(|| SurfaceError::unproven(format!("{what} has no argument {index}")))?;
    arg.try_into()
        .map(u64::from_le_bytes)
        .map_err(|_| SurfaceError::unproven(format!("{what} arg {index} is not an 8-byte value")))
}

fn checked_u32(args: &[&[u8]], index: usize, what: &str) -> Result<u32, SurfaceError> {
    let arg = args
        .get(index)
        .copied()
        .ok_or_else(|| SurfaceError::unproven(format!("{what} has no argument {index}")))?;
    arg.try_into()
        .map(u32::from_le_bytes)
        .map_err(|_| SurfaceError::unproven(format!("{what} arg {index} is not a 4-byte value")))
}

/// Which signed producer writes the table, from the package's own catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProducerAbi {
    /// Flarepack's `sample_kernel`/`completion_model_kernel`/
    /// `generation_logprob_kernel` triple.
    Flarepack,
    /// The official runtime's full-vocabulary chain ([`ignition`]).
    Ignition,
}

impl ProducerAbi {
    fn of(catalog: &[ember_core::manifest::CatalogRow]) -> Self {
        let flarepack = catalog
            .iter()
            .any(|row| row.function == "generation_logprob_kernel");
        if !flarepack && ignition::declared(catalog) {
            Self::Ignition
        } else {
            Self::Flarepack
        }
    }
}

/// Features a producer does not cover. Flarepack refuses them at pack time;
/// Ember must refuse the logprob surface independently rather than trusting
/// that the package came from a producer that did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ProducerSurface {
    pub format6: bool,
    pub grammar: bool,
    pub audio: bool,
    pub vision: bool,
    pub mtp: bool,
    pub speculative: bool,
    pub tensor_parallel_degree: usize,
}

impl ProducerSurface {
    pub(crate) fn from_package(
        metadata: &ember_core::Metadata<'_>,
        model: &ember_core::ModelContract,
    ) -> Result<Self, SurfaceError> {
        // Fail closed on an unreadable signed facts section. Treating it as
        // "no grammar claim" would let a malformed package past the producer
        // surface check.
        let facts = metadata.facts().map_err(|error| {
            SurfaceError::malformed(format!(
                "cannot read signed facts for the producer surface: {error}"
            ))
        })?;
        Ok(Self {
            format6: metadata.as_format6().is_some(),
            grammar: facts.grammar.is_some(),
            audio: model.audio.is_some() || model.graphs.iter().any(|graph| graph.kind == 13),
            vision: model.graphs.iter().any(|graph| graph.kind == 7)
                || model.vision.max_images > 0
                || !model.vision.patch_capacities.is_empty(),
            mtp: model
                .graphs
                .iter()
                .any(|graph| matches!(graph.kind, 8 | 10 | 11)),
            speculative: model
                .graphs
                .iter()
                .any(|graph| graph.kind == 8 || ember_core::mtp::is_speculative_name(&graph.name)),
            // The envelope's own rank count is authoritative and infallible;
            // never turn a rank-parse failure into "degree 0" (single rank).
            tensor_parallel_degree: metadata.ranks(),
        })
    }

    /// The features the proven producer does not cover.
    ///
    /// Flarepack's writer exists only on a single-rank text-only package. The
    /// official chain is in every dense sampling graph of every rank, so the
    /// remaining surfaces need no refusal of their own: vision graphs never
    /// sample (the prompt's sampling launch is a proven prefill/terminal
    /// graph), speculative and MTP graphs never serve a logprob lane (it is
    /// routed to the dense arm at admission and in the batch planner), and
    /// each tensor-parallel rank proves its own launch graphs, whose full
    /// vocabulary scan reads the gathered logits row.
    pub(crate) fn refusal(&self, abi: ProducerAbi) -> Option<SurfaceError> {
        let mut unsupported = Vec::new();
        if self.format6 {
            unsupported.push("format 6".to_string());
        }
        if self.grammar {
            unsupported.push("a grammar claim".to_string());
        }
        if self.audio {
            unsupported.push("an audio surface".to_string());
        }
        if abi == ProducerAbi::Flarepack {
            if self.vision {
                unsupported.push("a vision surface".to_string());
            }
            if self.mtp {
                unsupported.push("MTP graphs".to_string());
            }
            if self.speculative {
                unsupported.push("speculative graphs".to_string());
            }
            if self.tensor_parallel_degree > 1 {
                unsupported.push(format!(
                    "a tensor-parallel package ({} ranks)",
                    self.tensor_parallel_degree
                ));
            }
        }
        if unsupported.is_empty() {
            return None;
        }
        let supported = match abi {
            ProducerAbi::Flarepack => {
                "a single-rank format-4 text-only package without grammar, audio, vision, MTP \
                 or speculative graphs"
            }
            ProducerAbi::Ignition => "a package without format 6, grammar or audio",
        };
        Some(SurfaceError::unproven(format!(
            "the generation-logprob producer does not emit {}; Ember refuses the logprob \
             surface before admission. The supported surface is {supported}",
            unsupported.join(", ")
        )))
    }
}

/// The six declared VAs the generation writer must name.
#[derive(Debug, Clone, Copy)]
struct WriterVas {
    out: u64,
    flag: u64,
    records: u64,
    frame: u64,
    slots: u64,
    generations: u64,
}

/// The one sampling node the proof expects to pair with the writer.
struct SamplingNode<'a> {
    index: usize,
    node: &'a ember_core::Node,
    catalog: &'a ember_core::manifest::CatalogRow,
}

/// Validate one decrypted sampling graph against the supported producer ABI.
/// This is the production graph-walk used by [`prove`]; keeping it separate
/// lets the full ordering/argument/value check run on synthetic nodes without a
/// session or device.
///
/// **Uniqueness rule.** The executor builds a CUDA graph from every
/// `Record::Node` in the record stream, so every node of these three signed
/// functions runs. The producer contract is exactly one `sample_kernel`, one
/// `completion_model_kernel` and one `generation_logprob_kernel` per sampling
/// graph. A graph with zero or more than one node of any of the three is
/// refused as `logprobs_writer_unproven`: Ember cannot pair an extra node with
/// the writer, and silently validating only one of several executed nodes is
/// the review-2069/2070 fail-open. Uniqueness also rules out an earlier
/// malformed duplicate hiding behind a later valid node.
fn validate_writer_graph(
    graph_name: &str,
    nodes: &[&ember_core::Node],
    catalogs: &[ember_core::manifest::CatalogRow],
    geometry: &LogprobGeometry,
    vocabulary: u32,
    vas: &WriterVas,
) -> Result<(), SurfaceError> {
    let indexed: Vec<(usize, &ember_core::Node)> = nodes.iter().copied().enumerate().collect();
    validate_writer_indexed(graph_name, &indexed, catalogs, geometry, vocabulary, vas)
}

/// Validate a pre-filtered `(node_index, node)` slice against the Flarepack
/// writer ABI. Callers must already have verified that every omitted node in
/// the graph names an in-range catalog row and is not one of the three
/// producer kernels.
fn validate_writer_indexed(
    graph_name: &str,
    indexed_nodes: &[(usize, &ember_core::Node)],
    catalogs: &[ember_core::manifest::CatalogRow],
    geometry: &LogprobGeometry,
    vocabulary: u32,
    vas: &WriterVas,
) -> Result<(), SurfaceError> {
    let mut sample: Option<SamplingNode<'_>> = None;
    let mut completion: Option<usize> = None;
    let mut writer: Option<SamplingNode<'_>> = None;
    for &(index, node) in indexed_nodes {
        let catalog = catalogs.get(node.catalog as usize).ok_or_else(|| {
            SurfaceError::unproven(format!(
                "{} names catalog {} outside the signed catalog",
                graph_name, node.catalog
            ))
        })?;
        // Exactly one node of each producer function. The match arm returns
        // the name of the function whose slot must stay empty; a second node
        // is a typed refusal even when it is byte-identical to the first, so
        // no executed node can escape validation.
        let function = catalog.function.as_str();
        let duplicate = match function {
            "sample_kernel" => sample
                .replace(SamplingNode {
                    index,
                    node,
                    catalog,
                })
                .map(|first| first.index),
            "completion_model_kernel" => completion.replace(index),
            "generation_logprob_kernel" => writer
                .replace(SamplingNode {
                    index,
                    node,
                    catalog,
                })
                .map(|first| first.index),
            _ => continue,
        };
        if let Some(first) = duplicate {
            return Err(SurfaceError::unproven(format!(
                "{graph_name} has more than one {function} node (records {first} and {index}); \
                 the executor runs every node and the producer contract carries exactly one, \
                 so the writer graph is not proven"
            )));
        }
    }
    let (Some(sample), Some(completion), Some(writer)) = (sample, completion, writer) else {
        return Err(SurfaceError::unproven(format!(
            "{} has no sample/completion/generation_logprob triple",
            graph_name
        )));
    };
    let (sample_index, completion_index, writer_index) = (sample.index, completion, writer.index);
    if writer_index <= sample_index || writer_index <= completion_index {
        return Err(SurfaceError::unproven(format!(
            "{} writes generation logprobs before its sampler",
            graph_name
        )));
    }
    let sampler = sample.node;
    let node = writer.node;
    let sampler_catalog = sample.catalog;
    let writer_catalog = writer.catalog;
    let sample_what = format!("{} sample_kernel", graph_name);
    let writer_what = format!("{} generation_logprob_kernel", graph_name);
    let sample_args = checked_args(sampler, sampler_catalog, &SAMPLER_ARG_WIDTHS, &sample_what)?;
    let writer_args = checked_args(node, writer_catalog, &WRITER_ARG_WIDTHS, &writer_what)?;

    let sample_logits = checked_u64(&sample_args, 0, &sample_what)?;
    let sample_lengths = checked_u64(&sample_args, 2, &sample_what)?;
    let sample_live = checked_u64(&sample_args, 3, &sample_what)?;
    let sample_enabled = checked_u64(&sample_args, 5, &sample_what)?;
    let sample_rows = checked_u32(&sample_args, 10, &sample_what)?;
    let sample_vocab = checked_u32(&sample_args, 11, &sample_what)?;
    let writer_logits = checked_u64(&writer_args, 0, &writer_what)?;
    let writer_records = checked_u64(&writer_args, 1, &writer_what)?;
    let writer_frame = checked_u64(&writer_args, 2, &writer_what)?;
    let writer_requested = checked_u64(&writer_args, 3, &writer_what)?;
    let writer_slots = checked_u64(&writer_args, 4, &writer_what)?;
    let writer_generations = checked_u64(&writer_args, 5, &writer_what)?;
    let writer_lengths = checked_u64(&writer_args, 6, &writer_what)?;
    let writer_live = checked_u64(&writer_args, 7, &writer_what)?;
    let writer_enabled = checked_u64(&writer_args, 8, &writer_what)?;
    let writer_out = checked_u64(&writer_args, 9, &writer_what)?;
    let writer_rows = checked_u32(&writer_args, 10, &writer_what)?;
    let writer_vocab = checked_u32(&writer_args, 11, &writer_what)?;
    let writer_slots_capacity = checked_u32(&writer_args, 12, &writer_what)?;
    let writer_fields = checked_u32(&writer_args, 13, &writer_what)?;
    let writer_top_k = checked_u32(&writer_args, 14, &writer_what)?;

    if node.grid != sampler.grid {
        return Err(SurfaceError::unproven(format!(
            "{} writer grid {:?} differs from sampler {:?}",
            graph_name, node.grid, sampler.grid
        )));
    }
    if node.grid[0] == 0 || node.grid[1] != 1 || node.grid[2] != 1 {
        return Err(SurfaceError::unproven(format!(
            "{} writer grid {:?} is not [rows, 1, 1] with rows > 0",
            graph_name, node.grid
        )));
    }
    if sample_rows as u64 != sampler.grid[0] {
        return Err(SurfaceError::unproven(format!(
            "{} sampler declares {sample_rows} rows, its grid launches {}",
            graph_name, sampler.grid[0]
        )));
    }
    if sample_vocab != vocabulary {
        return Err(SurfaceError::unproven(format!(
            "{} sampler scans vocab = {sample_vocab}, the model declares {vocabulary}",
            graph_name
        )));
    }
    if writer_logits != sample_logits {
        return Err(SurfaceError::unproven(format!(
            "{} writer reads a different logits row than its sampler",
            graph_name
        )));
    }
    if writer_lengths != sample_lengths
        || writer_live != sample_live
        || writer_enabled != sample_enabled
    {
        return Err(SurfaceError::unproven(format!(
            "{} writer lengths/live/enabled addresses differ from its sampler",
            graph_name
        )));
    }
    for (arg, expected, name) in [
        (writer_records, vas.records, "completion_records"),
        (writer_frame, vas.frame, "frame_index"),
        (writer_requested, vas.flag, "logprob_requested"),
        (writer_slots, vas.slots, "row_slot_ids"),
        (writer_generations, vas.generations, "row_generations"),
        (writer_out, vas.out, "completion_logprobs"),
    ] {
        if arg != expected {
            return Err(SurfaceError::unproven(format!(
                "{} writer {name} VA {arg:#x} is not the declared {expected:#x}",
                graph_name
            )));
        }
    }
    if writer_rows != sample_rows || writer_rows as u64 != node.grid[0] {
        return Err(SurfaceError::unproven(format!(
            "{} writer rows {writer_rows} disagree with sampler rows {sample_rows} \
             and grid {}",
            graph_name, node.grid[0]
        )));
    }
    if writer_vocab != sample_vocab {
        return Err(SurfaceError::unproven(format!(
            "{} writer vocab {writer_vocab} differs from sampler vocab {sample_vocab}",
            graph_name
        )));
    }
    if writer_slots_capacity as usize != geometry.lanes
        || writer_fields as usize != geometry.fields
        || writer_top_k as usize != geometry.top_k
    {
        return Err(SurfaceError::unproven(format!(
            "{} writer scalars lanes {writer_slots_capacity} fields {writer_fields} \
             top_k {writer_top_k} do not match geometry {} {} {}",
            graph_name, geometry.lanes, geometry.fields, geometry.top_k
        )));
    }
    Ok(())
}

fn producer_catalog_mask(
    catalog: &[ember_core::manifest::CatalogRow],
    abi: ProducerAbi,
) -> Vec<bool> {
    catalog
        .iter()
        .map(|row| match abi {
            ProducerAbi::Flarepack => matches!(
                row.function.as_str(),
                "sample_kernel" | "completion_model_kernel" | "generation_logprob_kernel"
            ),
            ProducerAbi::Ignition => matches!(
                row.function.as_str(),
                "_statistics" | "_normalization" | "_candidates" | "_finish"
            ),
        })
        .collect()
}

fn scan_dims_wire(bytes: &[u8]) -> ember_core::Result<()> {
    let mut i = 0usize;
    let mut k = 0usize;
    while i < bytes.len() && k < 3 {
        let _ = ember_core::pb::read_varint(bytes, &mut i)?;
        k += 1;
    }
    Ok(())
}

fn scan_unselected_blob_node(
    buf: &[u8],
    catalog_len: usize,
    selected_catalog: &[bool],
    first_oob_catalog: &mut Option<u64>,
) -> ember_core::Result<bool> {
    let mut seen_catalog = false;
    let mut catalog = 0u64;
    let mut seen_grid = false;
    let mut grid: &[u8] = &[];
    let mut seen_block = false;
    let mut block: &[u8] = &[];
    for field in ember_core::pb::iter_fields(buf) {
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
                if let ember_core::pb::Val::Bytes(b) = field.value {
                    if !seen_catalog {
                        return Ok(false);
                    }
                    if b.len() >= 2 && b[0] == 0x0a {
                        let b1 = b[1];
                        if b1 < 0x80 && 2 + usize::from(b1) == b.len() {
                            continue;
                        }
                    }
                    for af in ember_core::pb::iter_fields(b) {
                        let _ = af?;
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
    if !seen_catalog && selected_catalog.first().copied().unwrap_or(false) {
        return Ok(false);
    }
    if !grid.is_empty() {
        scan_dims_wire(grid)?;
    }
    if !block.is_empty() {
        scan_dims_wire(block)?;
    }
    if first_oob_catalog.is_none()
        && usize::try_from(catalog)
            .ok()
            .is_none_or(|idx| idx >= catalog_len)
    {
        *first_oob_catalog = Some(catalog);
    }
    Ok(true)
}

enum BlobExtractOutcome {
    Selected(Vec<(usize, ember_core::Node)>),
    OutOfRangeCatalog(u64),
}

/// Zero-allocation streaming equivalent of `Graph::parse(blob)` + producer-node
/// filtering for single-rank `logprobs_claim::prove`. Validates exact framing,
/// wire structure, and every node's catalog range while delegating only the
/// 3..=4 producer nodes (or rare non-canonical records) to single-record
/// `Graph::parse`.
fn extract_selected_nodes_from_blob(
    blob: &[u8],
    catalog_len: usize,
    selected_catalog: &[bool],
) -> ember_core::Result<BlobExtractOutcome> {
    let mut node_index = 0usize;
    let mut first_oob_catalog: Option<u64> = None;
    let mut selected: Vec<(usize, ember_core::Node)> = Vec::new();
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
        if !handled && body.first() == Some(&0x0a) {
            let mut p = 1usize;
            if let Ok(node_len) = ember_core::pb::read_varint(body, &mut p) {
                if usize::try_from(node_len)
                    .ok()
                    .is_some_and(|len| p + len == body.len())
                    && scan_unselected_blob_node(
                        &body[p..],
                        catalog_len,
                        selected_catalog,
                        &mut first_oob_catalog,
                    )?
                {
                    node_index += 1;
                    handled = true;
                }
            }
        }
        if !handled {
            let rec_graph = ember_core::Graph::parse(&blob[off..end])?;
            for rec in rec_graph.records {
                if let ember_core::Record::Node(node) = rec {
                    if first_oob_catalog.is_none()
                        && usize::try_from(node.catalog)
                            .ok()
                            .is_none_or(|idx| idx >= catalog_len)
                    {
                        first_oob_catalog = Some(node.catalog);
                    }
                    if usize::try_from(node.catalog)
                        .ok()
                        .and_then(|idx| selected_catalog.get(idx).copied())
                        .unwrap_or(false)
                    {
                        selected.push((node_index, node));
                    }
                    node_index += 1;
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
    if let Some(oob) = first_oob_catalog {
        return Ok(BlobExtractOutcome::OutOfRangeCatalog(oob));
    }
    Ok(BlobExtractOutcome::Selected(selected))
}

fn extract_selected_nodes_from_blobs_parallel(
    blobs: &[ember_core::Result<Vec<u8>>],
    catalog_len: usize,
    selected_catalog: &[bool],
    max_workers: usize,
) -> Vec<Result<BlobExtractOutcome, String>> {
    if blobs.is_empty() {
        return Vec::new();
    }
    let workers = max_workers.max(1).min(blobs.len());
    let scan_one = |item: &ember_core::Result<Vec<u8>>| -> Result<BlobExtractOutcome, String> {
        match item {
            Ok(blob) => extract_selected_nodes_from_blob(blob, catalog_len, selected_catalog)
                .map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        }
    };
    if workers <= 1 {
        return blobs.iter().map(scan_one).collect();
    }
    let chunk = blobs.len().div_ceil(workers);
    let chunk_count = blobs.len().div_ceil(chunk);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(chunk_count);
        let mut buckets: Vec<Option<Vec<Result<BlobExtractOutcome, String>>>> =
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
                    .map(|_| Err("logprobs scan worker panicked".to_string()))
                    .collect()
            });
            buckets[worker_idx] = Some(chunk_res);
        }
        buckets.into_iter().flatten().flatten().collect()
    })
}

fn logprobs_scan_workers(graphs_len: usize, world_degree: usize) -> usize {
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

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct LogprobsCacheKey {
    world_token: usize,
    scope_digest: [u8; 32],
    graph_name: String,
}

enum LogprobsCacheSlot {
    InFlight(Arc<(Mutex<bool>, Condvar)>),
    Ready(Arc<BlobExtractOutcome>),
}

#[derive(Default)]
struct LogprobsCacheState {
    active_world: Option<usize>,
    entries: HashMap<LogprobsCacheKey, LogprobsCacheSlot>,
}

/// Process-local single-flight cache sharing extracted rank-0 logprob producer
/// nodes across sibling ranks of one same-process multi-rank boot. Each rank
/// still validates the extracted nodes against its own device VAs.
#[derive(Default)]
struct LogprobsWorldCache {
    state: Mutex<LogprobsCacheState>,
}

enum LogprobsClaim {
    Hit(Arc<BlobExtractOutcome>),
    Wait(Arc<(Mutex<bool>, Condvar)>),
    Compute(Arc<(Mutex<bool>, Condvar)>),
}

struct LogprobsInFlightGuard<'a> {
    cache: &'a LogprobsWorldCache,
    pending: Vec<(LogprobsCacheKey, Arc<(Mutex<bool>, Condvar)>)>,
}

impl Drop for LogprobsInFlightGuard<'_> {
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
            if matches!(
                guard.entries.get(&key),
                Some(LogprobsCacheSlot::InFlight(w)) if Arc::ptr_eq(w, &waiter)
            ) {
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

impl LogprobsWorldCache {
    fn global() -> &'static Self {
        static CACHE: OnceLock<LogprobsWorldCache> = OnceLock::new();
        CACHE.get_or_init(LogprobsWorldCache::default)
    }

    fn claim(&self, key: &LogprobsCacheKey) -> LogprobsClaim {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.active_world != Some(key.world_token) {
            if !guard
                .entries
                .values()
                .any(|slot| matches!(slot, LogprobsCacheSlot::InFlight(_)))
            {
                guard.entries.clear();
            }
            guard.active_world = Some(key.world_token);
        }
        if let Some(slot) = guard.entries.get(key) {
            return match slot {
                LogprobsCacheSlot::Ready(outcome) => LogprobsClaim::Hit(Arc::clone(outcome)),
                LogprobsCacheSlot::InFlight(waiter) => LogprobsClaim::Wait(Arc::clone(waiter)),
            };
        }
        let waiter = Arc::new((Mutex::new(false), Condvar::new()));
        guard.entries.insert(
            key.clone(),
            LogprobsCacheSlot::InFlight(Arc::clone(&waiter)),
        );
        LogprobsClaim::Compute(waiter)
    }

    fn finish_ok(
        &self,
        key: &LogprobsCacheKey,
        waiter: &Arc<(Mutex<bool>, Condvar)>,
        outcome: Arc<BlobExtractOutcome>,
    ) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard
            .entries
            .insert(key.clone(), LogprobsCacheSlot::Ready(outcome));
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

    fn get_or_extract_batch<F>(
        &self,
        world_token: usize,
        scope_digest: [u8; 32],
        graph_names: &[&str],
        mut fetch_and_extract: F,
    ) -> Result<Vec<Result<Arc<BlobExtractOutcome>, String>>, String>
    where
        F: FnMut(&[&str]) -> Result<Vec<Result<BlobExtractOutcome, String>>, String>,
    {
        let mut results: Vec<Option<Result<Arc<BlobExtractOutcome>, String>>> =
            (0..graph_names.len()).map(|_| None).collect();
        loop {
            let mut to_compute_idx: Vec<usize> = Vec::new();
            let mut to_compute_names: Vec<&str> = Vec::new();
            let mut pending_guard = LogprobsInFlightGuard {
                cache: self,
                pending: Vec::new(),
            };
            let mut waiters: Vec<Arc<(Mutex<bool>, Condvar)>> = Vec::new();
            for (slot_idx, &gname) in graph_names.iter().enumerate() {
                if results[slot_idx].is_some() {
                    continue;
                }
                let key = LogprobsCacheKey {
                    world_token,
                    scope_digest,
                    graph_name: gname.to_string(),
                };
                match self.claim(&key) {
                    LogprobsClaim::Hit(outcome) => results[slot_idx] = Some(Ok(outcome)),
                    LogprobsClaim::Wait(w) => waiters.push(w),
                    LogprobsClaim::Compute(w) => {
                        to_compute_idx.push(slot_idx);
                        to_compute_names.push(gname);
                        pending_guard.pending.push((key, w));
                    }
                }
            }
            if !to_compute_names.is_empty() {
                let extracted = fetch_and_extract(&to_compute_names)?;
                if extracted.len() != to_compute_idx.len() {
                    return Err(format!(
                        "logprobs batch extractor returned {} entries for {} requested graphs",
                        extracted.len(),
                        to_compute_idx.len()
                    ));
                }
                let claimed = std::mem::take(&mut pending_guard.pending);
                let mut failed_pending: Vec<(LogprobsCacheKey, Arc<(Mutex<bool>, Condvar)>)> =
                    Vec::new();
                for ((slot_idx, (key, waiter)), res) in
                    to_compute_idx.into_iter().zip(claimed).zip(extracted)
                {
                    match res {
                        Ok(outcome) => {
                            let shared = Arc::new(outcome);
                            self.finish_ok(&key, &waiter, Arc::clone(&shared));
                            results[slot_idx] = Some(Ok(shared));
                        }
                        Err(err) => {
                            failed_pending.push((key, waiter));
                            results[slot_idx] = Some(Err(err));
                        }
                    }
                }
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
            .map(|r| r.expect("every logprobs cache slot resolved"))
            .collect())
    }
}

fn logprobs_scope_digest(
    man_raw: &[u8],
    pk: &[u8; 32],
    namespace: &str,
    selected_catalog: &[bool],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"logprobs-claim-v1");
    h.update((man_raw.len() as u64).to_le_bytes());
    h.update(man_raw);
    h.update(pk);
    h.update((namespace.len() as u64).to_le_bytes());
    h.update(namespace.as_bytes());
    h.update((selected_catalog.len() as u64).to_le_bytes());
    for &selected in selected_catalog {
        h.update([u8::from(selected)]);
    }
    h.finalize().into()
}

fn extract_rank_zero_logprobs_streaming(
    s: &mut Session,
    metadata: &ember_core::Metadata<'_>,
    namespace: &str,
    names: &[&str],
    selected_catalog: &[bool],
) -> Result<Vec<Result<BlobExtractOutcome, String>>, String> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let catalog_len = s.dir.catalog.len();
    let workers = logprobs_scan_workers(names.len(), 1);
    if let Some(p2) = metadata.as_payload2() {
        let max_inflight = (workers * 2).max(8);
        let cancel = AtomicBool::new(false);
        let mut out: Vec<Option<Result<BlobExtractOutcome, String>>> =
            (0..names.len()).map(|_| None).collect();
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
                    extract_selected_nodes_from_blob(&bytes, catalog_len, selected_catalog)
                        .map_err(|e| e.to_string())
                }
                ember_core::payload2::DirectGraphRaw::Rank(_) => {
                    Err("rank-0 logprobs stream received rank-private bytes".to_string())
                }
            },
            |idx, item, _wait| {
                match item {
                    Ok(Some(outcome)) => out[idx] = Some(Ok(outcome)),
                    Ok(None) => {
                        fallback_indices.push(idx);
                        fallback_names.push(names[idx]);
                    }
                    Err(msg) => out[idx] = Some(Err(msg)),
                }
                true
            },
        );
        if let Err(err) = stream_res {
            return Err(err.to_string());
        }
        if !fallback_names.is_empty() {
            let raw = s
                .pkg
                .graph_blobs_batch(metadata, &s.pk, namespace, &fallback_names)
                .map_err(|e| e.to_string())?;
            let extracted = extract_selected_nodes_from_blobs_parallel(
                &raw,
                catalog_len,
                selected_catalog,
                workers,
            );
            for (slot_idx, res) in fallback_indices.into_iter().zip(extracted) {
                out[slot_idx] = Some(res);
            }
        }
        return Ok(out
            .into_iter()
            .map(|slot| slot.expect("every streamed logprobs slot populated"))
            .collect());
    }
    let raw = s
        .pkg
        .graph_blobs_batch(metadata, &s.pk, namespace, names)
        .map_err(|e| e.to_string())?;
    Ok(extract_selected_nodes_from_blobs_parallel(
        &raw,
        catalog_len,
        selected_catalog,
        workers,
    ))
}

fn validate_producer_indexed(
    graph_name: &str,
    indexed_nodes: &[(usize, &ember_core::Node)],
    catalogs: &[ember_core::manifest::CatalogRow],
    geometry: &LogprobGeometry,
    vocabulary: u32,
    ignition_vas: Option<&ignition::Vas>,
    writer_vas: &WriterVas,
) -> Result<(), SurfaceError> {
    match ignition_vas {
        None => validate_writer_indexed(
            graph_name,
            indexed_nodes,
            catalogs,
            geometry,
            vocabulary,
            writer_vas,
        ),
        Some(vas) => ignition::validate_indexed(
            graph_name,
            indexed_nodes,
            catalogs,
            geometry,
            vocabulary,
            vas,
        ),
    }
}

/// Prove the signed producer for `geometry` on `s`, whose package has already
/// passed the publisher/signature verification performed by `prepare_session`.
///
/// `Ok(())` means every prefill/decode/resume graph carries the producer the
/// signed catalog declares, proven against the declared table, the signed
/// catalog signatures and the signed vocabulary: flarepack's ordered
/// `sample_kernel`/`completion_model_kernel`/`generation_logprob_kernel`
/// ([`validate_writer_graph`]) or the official full-vocabulary chain
/// ([`ignition::validate_graph`]). A missing node, or a second node of any
/// producer function, is refused: the executor runs every decrypted node, so
/// no earlier duplicate may hide behind a later valid one. The graphs read are
/// the ones this session launches (a tensor-parallel rank's own signed graph),
/// so every rank proves its own table.
/// When the package carries signed execution rows they must also bind the
/// whole `logprob_requested` row; format-4 packages carry no execution rows, so
/// that binding leg is not visible here and the writer's flag argument is the
/// proof. The caller may then advertise the capability. Any failure is a
/// refusal, never a degraded capability.
pub(crate) fn prove(
    s: &mut Session,
    namespace: &str,
    geometry: &LogprobGeometry,
    model: &ember_core::ModelContract,
) -> Result<(), SurfaceError> {
    let vocabulary = u32::try_from(model.vocabulary).map_err(|_| {
        SurfaceError::malformed(format!(
            "signed vocabulary {} does not fit the producer's 32-bit vocabulary argument",
            model.vocabulary
        ))
    })?;
    let out_va = crate::session::buffer_va(s, "completion_logprobs")
        .ok_or_else(|| SurfaceError::malformed("completion_logprobs has no device address"))?;
    let flag_va = crate::session::buffer_va(s, "logprob_requested")
        .ok_or_else(|| SurfaceError::malformed("logprob_requested has no device address"))?;
    let records_va = crate::session::buffer_va(s, "completion_records")
        .ok_or_else(|| SurfaceError::malformed("completion_records has no device address"))?;
    let frame_va = proof_buffer_va(&s.plan, "frame_index")?;
    let slots_va = crate::session::buffer_va(s, "row_slot_ids")
        .ok_or_else(|| SurfaceError::malformed("row_slot_ids has no device address"))?;
    let generations_va = crate::session::buffer_va(s, "row_generations")
        .ok_or_else(|| SurfaceError::malformed("row_generations has no device address"))?;
    let abi = ProducerAbi::of(&s.dir.catalog);
    let man_raw = std::sync::Arc::clone(&s.man_raw);
    let metadata = s
        .pkg
        .metadata_of(&man_raw)
        .map_err(|error| SurfaceError::malformed(error.to_string()))?;
    // The producer's supported package shape is checked before any graph
    // is read: a surface the producer does not cover is refused even when
    // the buffers happen to be present. This refusal disables logprobs
    // only; ordinary requests still serve from the package.
    if let Some(error) = ProducerSurface::from_package(&metadata, model)?.refusal(abi) {
        return Err(error);
    }
    let ignition_vas = match abi {
        ProducerAbi::Flarepack => None,
        ProducerAbi::Ignition => {
            if !geometry.selection_ids {
                return Err(SurfaceError::unproven(
                    "the full-vocabulary producer reads logprob_token_ids and \
                     logprob_token_id_counts, which the signed plan does not declare",
                ));
            }
            Some(ignition::Vas {
                records: records_va,
                frame: frame_va,
                requested: flag_va,
                slots: slots_va,
                generations: generations_va,
                live: proof_buffer_va(&s.plan, "live_rows")?,
                out: out_va,
                token_ids: proof_buffer_va(&s.plan, "logprob_token_ids")?,
                token_counts: proof_buffer_va(&s.plan, "logprob_token_id_counts")?,
            })
        }
    };
    let flag_nbytes = (geometry.lanes as u64)
        .checked_mul(4)
        .ok_or_else(|| SurfaceError::malformed("logprob_requested extent overflows"))?;
    let scheduler = s
        .dir
        .scheduler
        .as_ref()
        .ok_or_else(|| SurfaceError::malformed("package has no signed scheduler table"))?;

    let sampling: Vec<&ember_core::GraphContract> = model
        .graphs
        .iter()
        .filter(|graph| is_sampling_graph(&model.graphs, graph))
        .collect();
    // Format-4 packages carry the graph contracts but not ABI-5 execution
    // rows, so the host-input binding is only visible on packages that do.
    // When rows exist they are mandatory; when they do not, the writer's own
    // flag argument (checked below) still proves the graph consumes the
    // declared buffer. The producer's signed verifier checks the binding at
    // pack time; here we never invent one.
    if !scheduler.graphs.is_empty() {
        for contract in &sampling {
            let row = scheduler
                .graphs
                .iter()
                .find(|row| row.name == contract.name)
                .ok_or_else(|| {
                    SurfaceError::unproven(format!(
                        "{} is a contract graph with no signed execution row",
                        contract.name
                    ))
                })?;
            if !row
                .input_bindings
                .iter()
                .any(|b| b.buffer == "logprob_requested" && b.nbytes == flag_nbytes)
            {
                return Err(SurfaceError::unproven(format!(
                    "{} does not bind the whole logprob_requested row",
                    contract.name
                )));
            }
        }
    }
    if sampling.is_empty() {
        return Err(SurfaceError::unproven(
            "package declares no prefill/decode/resume graph",
        ));
    }
    let writer_vas = WriterVas {
        out: out_va,
        flag: flag_va,
        records: records_va,
        frame: frame_va,
        slots: slots_va,
        generations: generations_va,
    };
    if s.overlay.is_some() {
        for chunk in sampling.chunks(crate::session::graph_batch::LOGPROBS_LOAD_BATCH) {
            let names: Vec<&str> = chunk.iter().map(|c| c.name.as_str()).collect();
            let loaded = crate::session::graph_batch::load_graphs_for_launch_batch_with_meta(
                s, &metadata, &names, namespace,
            );
            for (contract, graph_res) in chunk.iter().zip(loaded) {
                let loaded_graph = graph_res.map_err(|error| {
                    SurfaceError::unproven(format!(
                        "{} cannot be decrypted: {error}",
                        contract.name
                    ))
                })?;
                crate::session::graph_batch::record_session_audit(
                    s,
                    &contract.name,
                    loaded_graph.audit.as_ref(),
                );
                let nodes: Vec<&ember_core::Node> = loaded_graph.graph.nodes().collect();
                match &ignition_vas {
                    None => validate_writer_graph(
                        &contract.name,
                        &nodes,
                        &s.dir.catalog,
                        geometry,
                        vocabulary,
                        &writer_vas,
                    )?,
                    Some(vas) => ignition::validate_graph(
                        &contract.name,
                        &nodes,
                        &s.dir.catalog,
                        geometry,
                        vocabulary,
                        vas,
                    )?,
                }
            }
        }
        return Ok(());
    }

    let selected_catalog = producer_catalog_mask(&s.dir.catalog, abi);
    let world_degree = crate::rank_group::installed_ref().map_or(1, |w| w.degree().max(1));
    if let Some(mut context) = s.rank_ctx.take() {
        let result = (|| -> Result<(), SurfaceError> {
            let lower_ctx = ember_core::rank::LowerContext::new(
                context.rank,
                &context.directory,
                &context.rank_zero,
                &context.schedule,
                &context.tensors,
            );
            let plan = ember_core::rank::LowerPlan::new(&lower_ctx).map_err(|error| {
                SurfaceError::unproven(format!("{} cannot be decrypted: {error}", sampling[0].name))
            })?;
            let workers = logprobs_scan_workers(sampling.len(), world_degree);
            let streamed = if let (Some(p2), Ok(rank_u32)) =
                (metadata.as_payload2(), u32::try_from(context.rank))
            {
                s.pkg
                    .prepare_rank_read(&metadata, &s.pk, context.rank)
                    .is_ok()
                    .then_some((p2, rank_u32))
            } else {
                None
            };
            if let Some((p2, rank_u32)) = streamed {
                let all_names: Vec<&str> = sampling.iter().map(|c| c.name.as_str()).collect();
                let max_inflight = (workers * 2).max(8);
                let cancel = AtomicBool::new(false);
                let mut first_err: Option<SurfaceError> = None;
                let mut delivered = 0usize;
                let stream_res = p2.stream_graphs_direct(
                    Some(rank_u32),
                    &all_names,
                    workers,
                    max_inflight,
                    &cancel,
                    |raw| match raw {
                        ember_core::payload2::DirectGraphRaw::Rank(rg) => plan
                            .extract_selected_nodes(&rg, &selected_catalog)
                            .map_err(|e| e.to_string()),
                        ember_core::payload2::DirectGraphRaw::RankZero(_) => {
                            Err("rank-private logprobs stream received rank-0 bytes".to_string())
                        }
                    },
                    |idx, item, _wait| {
                        delivered = idx + 1;
                        let contract = sampling[idx];
                        let extracted_graph = match item {
                            Ok(Some(selected)) => selected,
                            Ok(None) => {
                                let fb = s
                                    .pkg
                                    .graphs_for_rank_batch(
                                        &metadata,
                                        &s.pk,
                                        namespace,
                                        context.rank,
                                        &[contract.name.as_str()],
                                    )
                                    .map_err(|e| e.to_string())
                                    .and_then(|mut batch| {
                                        let rg = batch
                                            .pop()
                                            .ok_or_else(|| "empty fallback batch".to_string())?
                                            .map_err(|e| e.to_string())?;
                                        plan.extract_selected_nodes(&rg, &selected_catalog)
                                            .map_err(|e| e.to_string())
                                    });
                                match fb {
                                    Ok(selected) => selected,
                                    Err(error) => {
                                        first_err = Some(SurfaceError::unproven(format!(
                                            "{} cannot be decrypted: {error}",
                                            contract.name
                                        )));
                                        cancel.store(true, Ordering::Release);
                                        return false;
                                    }
                                }
                            }
                            Err(error) => {
                                first_err = Some(SurfaceError::unproven(format!(
                                    "{} cannot be decrypted: {error}",
                                    contract.name
                                )));
                                cancel.store(true, Ordering::Release);
                                return false;
                            }
                        };
                        crate::session::graph_batch::emit_rank_audit(
                            &mut context.own_audits,
                            &contract.name,
                            Some(&extracted_graph.own_audit),
                        );
                        let indexed_refs: Vec<(usize, &ember_core::Node)> = extracted_graph
                            .selected_nodes
                            .iter()
                            .map(|(nidx, node)| (*nidx, node))
                            .collect();
                        if let Err(err) = validate_producer_indexed(
                            &contract.name,
                            &indexed_refs,
                            &s.dir.catalog,
                            geometry,
                            vocabulary,
                            ignition_vas.as_ref(),
                            &writer_vas,
                        ) {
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
                if let Err(error) = stream_res {
                    let name = sampling
                        .get(delivered)
                        .unwrap_or(&sampling[0])
                        .name
                        .as_str();
                    return Err(SurfaceError::unproven(format!(
                        "{name} cannot be decrypted: {error}"
                    )));
                }
                return Ok(());
            }
            for chunk in sampling.chunks(crate::session::graph_batch::LOGPROBS_LOAD_BATCH) {
                let names: Vec<&str> = chunk.iter().map(|c| c.name.as_str()).collect();
                let raw = s
                    .pkg
                    .graphs_for_rank_batch(&metadata, &s.pk, namespace, context.rank, &names)
                    .map_err(|error| {
                        SurfaceError::unproven(format!(
                            "{} cannot be decrypted: {error}",
                            chunk[0].name
                        ))
                    })?;
                let mut ok_indices: Vec<usize> = Vec::with_capacity(raw.len());
                let mut ok_graphs: Vec<ember_core::rank::RankGraph> = Vec::with_capacity(raw.len());
                let mut slot_out: Vec<Option<Result<ember_core::rank::SelectedRankGraph, String>>> =
                    (0..raw.len()).map(|_| None).collect();
                for (idx, item) in raw.into_iter().enumerate() {
                    match item {
                        Ok(rg) => {
                            ok_indices.push(idx);
                            ok_graphs.push(rg);
                        }
                        Err(e) => slot_out[idx] = Some(Err(e.to_string())),
                    }
                }
                let extracted =
                    plan.extract_selected_nodes_batch(&ok_graphs, &selected_catalog, workers);
                for (idx, res) in ok_indices.into_iter().zip(extracted) {
                    slot_out[idx] = Some(res.map_err(|e| e.to_string()));
                }
                for (contract, res_opt) in chunk.iter().zip(slot_out) {
                    let extracted_graph = res_opt
                        .expect("every rank batch slot populated")
                        .map_err(|error| {
                            SurfaceError::unproven(format!(
                                "{} cannot be decrypted: {error}",
                                contract.name
                            ))
                        })?;
                    crate::session::graph_batch::emit_rank_audit(
                        &mut context.own_audits,
                        &contract.name,
                        Some(&extracted_graph.own_audit),
                    );
                    let indexed_refs: Vec<(usize, &ember_core::Node)> = extracted_graph
                        .selected_nodes
                        .iter()
                        .map(|(idx, node)| (*idx, node))
                        .collect();
                    validate_producer_indexed(
                        &contract.name,
                        &indexed_refs,
                        &s.dir.catalog,
                        geometry,
                        vocabulary,
                        ignition_vas.as_ref(),
                        &writer_vas,
                    )?;
                }
            }
            Ok(())
        })();
        s.rank_ctx = Some(context);
        return result;
    }

    let all_names: Vec<&str> = sampling.iter().map(|c| c.name.as_str()).collect();
    let can_share_world = metadata.as_payload2().is_none_or(|p2| !p2.is_poisoned());
    let world_scope = if can_share_world {
        crate::rank_group::installed_ref().map(|world| {
            (
                world as *const _ as usize,
                logprobs_scope_digest(&man_raw, &s.pk, namespace, &selected_catalog),
            )
        })
    } else {
        None
    };

    let extracted_shared: Vec<Result<Arc<BlobExtractOutcome>, String>> =
        if let Some((world_token, digest)) = world_scope {
            LogprobsWorldCache::global()
                .get_or_extract_batch(world_token, digest, &all_names, |missing_names| {
                    extract_rank_zero_logprobs_streaming(
                        s,
                        &metadata,
                        namespace,
                        missing_names,
                        &selected_catalog,
                    )
                })
                .map_err(|error| {
                    SurfaceError::unproven(format!(
                        "{} cannot be decrypted: {error}",
                        sampling[0].name
                    ))
                })?
        } else {
            extract_rank_zero_logprobs_streaming(
                s,
                &metadata,
                namespace,
                &all_names,
                &selected_catalog,
            )
            .map_err(|error| {
                SurfaceError::unproven(format!("{} cannot be decrypted: {error}", sampling[0].name))
            })?
            .into_iter()
            .map(|r| r.map(Arc::new))
            .collect()
        };

    for (contract, res) in sampling.iter().zip(extracted_shared) {
        let outcome = res.map_err(|error| {
            SurfaceError::unproven(format!("{} cannot be decrypted: {error}", contract.name))
        })?;
        let selected_nodes = match outcome.as_ref() {
            BlobExtractOutcome::Selected(nodes) => nodes,
            BlobExtractOutcome::OutOfRangeCatalog(oob) => {
                return Err(SurfaceError::unproven(format!(
                    "{} names catalog {oob} outside the signed catalog",
                    contract.name
                )));
            }
        };
        let indexed_refs: Vec<(usize, &ember_core::Node)> = selected_nodes
            .iter()
            .map(|(idx, node)| (*idx, node))
            .collect();
        validate_producer_indexed(
            &contract.name,
            &indexed_refs,
            &s.dir.catalog,
            geometry,
            vocabulary,
            ignition_vas.as_ref(),
            &writer_vas,
        )?;
    }
    Ok(())
}

/// Classify the package's signed generation surface: absent, a malformed
/// declaration, or a ready geometry. The writer proof is applied by the boot
/// after this classification so the two refusals stay distinguishable.
pub(crate) fn classify(
    plan: &ember_core::LoadPlan,
) -> Result<Option<LogprobGeometry>, SurfaceError> {
    match plan.logprob_geometry() {
        Ok(geometry) => Ok(geometry),
        Err(error) => Err(SurfaceError::malformed(error.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_committed_sampling_kinds_are_checked() {
        let graphs: Vec<ember_core::GraphContract> = (0..=15)
            .map(|kind| ember_core::GraphContract {
                pending_token: None,
                name: match kind {
                    4 => "prefill4".to_string(),
                    14 => "terminal_prefill14".to_string(),
                    _ => format!("graph{kind}"),
                },
                kind,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                inputs: Vec::new(),
            })
            .collect();
        for graph in &graphs {
            let sampling = matches!(graph.kind, 4 | 5 | 6 | 14);
            assert_eq!(
                is_sampling_graph(&graphs, graph),
                sampling,
                "{}",
                graph.name
            );
        }
    }

    /// Review 5185: on the real `39dbfb93` contract the encoder-only
    /// `prefill<cap>` twins write no generation, so the writer proof must not
    /// demand one from them; the terminal twins and `prefill128` do.
    #[test]
    fn a_terminal_exports_encoder_only_twins_are_not_writer_graphs() {
        let model = crate::contract_stage::terminal_39dbfb93_contract();
        let mut got: Vec<&str> = model
            .graphs
            .iter()
            .filter(|graph| matches!(graph.kind, 4 | 14))
            .filter(|graph| is_sampling_graph(&model.graphs, graph))
            .map(|graph| graph.name.as_str())
            .collect();
        let mut expected = vec!["prefill128".to_string(), "prefill128-no-mtp".to_string()];
        for width in [256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192] {
            expected.push(format!("terminal_prefill{width}"));
            expected.push(format!("terminal_prefill{width}-no-mtp"));
        }
        got.sort_unstable();
        expected.sort();
        assert_eq!(got, expected);
        assert!(model
            .graphs
            .iter()
            .filter(|graph| graph.kind == 5 || graph.kind == 6)
            .all(|graph| is_sampling_graph(&model.graphs, graph)));
    }

    #[test]
    fn arg_decoding_is_width_strict() {
        assert_eq!(u32_arg(&42u32.to_le_bytes()), Some(42));
        assert_eq!(u32_arg(&[1, 2, 3]), None);
        assert_eq!(u64_arg(&7u64.to_le_bytes()), Some(7));
        assert_eq!(u64_arg(&[0; 4]), None);
    }

    #[test]
    fn refusals_carry_distinct_public_codes() {
        assert_eq!(
            SurfaceError::malformed("x").code,
            "logprobs_surface_malformed"
        );
        assert_eq!(SurfaceError::unproven("x").code, "logprobs_writer_unproven");
    }

    fn catalog(widths: &[usize]) -> ember_core::manifest::CatalogRow {
        catalog_for("f", widths)
    }

    fn catalog_for(function: &str, widths: &[usize]) -> ember_core::manifest::CatalogRow {
        ember_core::manifest::CatalogRow {
            module: "m".into(),
            function: function.into(),
            kinds: widths.iter().map(|width| *width as u32).collect(),
            attrs: Vec::new(),
        }
    }

    fn node(widths: &[usize]) -> ember_core::Node {
        node_for(0, widths, [1, 1, 1])
    }

    fn node_for(catalog: u64, widths: &[usize], grid: [u64; 3]) -> ember_core::Node {
        ember_core::Node {
            catalog,
            grid,
            block: [1, 1, 1],
            shared: 0,
            args: widths.iter().map(|width| vec![0u8; *width]).collect(),
            slots: Vec::new(),
        }
    }

    fn put_u64_arg(args: &mut [Vec<u8>], index: usize, value: u64) {
        args[index] = value.to_le_bytes().to_vec();
    }

    fn put_u32_arg(args: &mut [Vec<u8>], index: usize, value: u32) {
        args[index] = value.to_le_bytes().to_vec();
    }

    fn writer_geometry() -> LogprobGeometry {
        LogprobGeometry {
            frames: 2,
            lanes: 4,
            positions: 8,
            fields: 42,
            top_k: 20,
            selection_ids: false,
        }
    }

    /// The real producer's signed scheduler shape: `frame_index` is a 4-byte
    /// int32 at `device-5+0`, and the protobuf decoder sees its omitted zero
    /// offset as `Backing::Other { name: "device-5" }` because the scalar is
    /// absent on the wire. `LoadPlan::build` resolves it back to device-5+0.
    fn real_producer_directory() -> ember_core::manifest::Directory {
        use ember_core::manifest::{
            Backing, CudaContext, Device, Directory, Footer, Memory, Reservation, SchedulerBuffer,
            SchedulerLayout,
        };
        let va = 0x0813_0000_0000;
        Directory {
            magic: Vec::new(),
            reservations: vec![Reservation {
                base: va,
                size: 1 << 30,
            }],
            scheduler: Some(SchedulerLayout {
                abi_version: 5,
                concurrency: 8,
                state_pool_bytes: 0,
                buffers: vec![SchedulerBuffer {
                    name: "frame_index".to_string(),
                    capacity: 4,
                    dtype: "int32".to_string(),
                    shape: vec![1],
                    layout: vec![1],
                    backing: Backing::Other {
                        name: "device-5".to_string(),
                        extra: Vec::new(),
                    },
                }],
                graphs: Vec::new(),
                tuning_graphs: Vec::new(),
            }),
            context: CudaContext::default(),
            devices: vec![Device {
                name: "device-5".to_string(),
                size: 1 << 30,
                size2: 1 << 30,
                storage: String::new(),
                extents: Vec::new(),
                va,
                memory: Memory::Device,
                relocations: 0,
            }],
            modules: Vec::new(),
            catalog: Vec::new(),
            graphs: Vec::new(),
            files: Vec::new(),
            table3: Vec::new(),
            table4: Vec::new(),
            footer: Footer {
                total: 0,
                hash: [0; 32],
                external: 0,
            },
            reservations_sha: String::new(),
        }
    }

    fn real_producer_plan() -> ember_core::LoadPlan {
        ember_core::LoadPlan::build(&real_producer_directory()).expect("the plan builds")
    }

    #[test]
    fn a_real_producer_frame_index_offset_zero_backing_is_resolved_through_the_signed_plan() {
        let dir = real_producer_directory();
        // This is the GPU-review 2079 blocker: the raw directory path has no
        // entry for the offset-0 buffer even though the plan resolves it.
        assert_eq!(ember_core::RequestFrame::address(&dir, "frame_index"), None);
        let plan = ember_core::LoadPlan::build(&dir).expect("the plan builds");
        let frame = plan
            .buffers
            .iter()
            .find(|b| b.name == "frame_index")
            .expect("frame_index is declared");
        assert_eq!(frame.device.as_deref(), Some("device-5"));
        assert_eq!(frame.offset, Some(0));

        let frame_va = proof_buffer_va(&plan, "frame_index")
            .expect("the offset-0 Other backing resolves through the plan");
        assert_eq!(frame_va, 0x0813_0000_0000);
        // `record_frame` reads the live frame through this exact resolver.
        assert_eq!(
            crate::session::plan_buffer_address(&plan, "frame_index"),
            Some(("device-5", 0))
        );

        // And the writer proof accepts the producer's frame VA, not a
        // hardcoded device 0/frame 0 address.
        let (catalogs, mut nodes, mut vas) = writer_fixture();
        vas.frame = frame_va;
        put_u64_arg(&mut nodes[2].args, 2, frame_va);
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        validate_writer_graph("decode1", &refs, &catalogs, &writer_geometry(), 128, &vas)
            .expect("the writer's plan-resolved frame VA passes the proof");
    }

    #[test]
    fn missing_or_malformed_frame_index_backings_are_typed_refusals() {
        let mut plan = real_producer_plan();
        plan.buffers.retain(|b| b.name != "frame_index");
        let error = proof_buffer_va(&plan, "frame_index").unwrap_err();
        assert_eq!(error.code, "logprobs_surface_malformed");
        assert!(error.detail.contains("not declared"), "{}", error.detail);

        let mut plan = real_producer_plan();
        let frame = plan
            .buffers
            .iter_mut()
            .find(|b| b.name == "frame_index")
            .unwrap();
        frame.device = None;
        frame.offset = None;
        let error = proof_buffer_va(&plan, "frame_index").unwrap_err();
        assert_eq!(error.code, "logprobs_surface_malformed");
        assert!(
            error.detail.contains("no device backing"),
            "{}",
            error.detail
        );

        let mut plan = real_producer_plan();
        let frame = plan
            .buffers
            .iter_mut()
            .find(|b| b.name == "frame_index")
            .unwrap();
        frame.offset = None;
        let error = proof_buffer_va(&plan, "frame_index").unwrap_err();
        assert_eq!(error.code, "logprobs_surface_malformed");
        assert!(error.detail.contains("no offset"), "{}", error.detail);

        let mut plan = real_producer_plan();
        plan.allocations.clear();
        let error = proof_buffer_va(&plan, "frame_index").unwrap_err();
        assert_eq!(error.code, "logprobs_surface_malformed");
        assert!(
            error.detail.contains("does not declare"),
            "{}",
            error.detail
        );

        let mut plan = real_producer_plan();
        let frame = plan
            .buffers
            .iter_mut()
            .find(|b| b.name == "frame_index")
            .unwrap();
        frame.offset = Some(4);
        plan.allocations[0].va = u64::MAX;
        let error = proof_buffer_va(&plan, "frame_index").unwrap_err();
        assert_eq!(error.code, "logprobs_surface_malformed");
        assert!(error.detail.contains("overflows"), "{}", error.detail);
    }

    fn writer_fixture() -> (
        Vec<ember_core::manifest::CatalogRow>,
        Vec<ember_core::Node>,
        WriterVas,
    ) {
        let catalogs = vec![
            catalog_for("sample_kernel", &SAMPLER_ARG_WIDTHS),
            catalog_for("completion_model_kernel", &[]),
            catalog_for("generation_logprob_kernel", &WRITER_ARG_WIDTHS),
        ];
        let mut sample = node_for(0, &SAMPLER_ARG_WIDTHS, [4, 1, 1]);
        put_u64_arg(&mut sample.args, 0, 0x9000);
        put_u64_arg(&mut sample.args, 2, 0x9100);
        put_u64_arg(&mut sample.args, 3, 0x9200);
        put_u64_arg(&mut sample.args, 5, 0x9300);
        put_u32_arg(&mut sample.args, 10, 4);
        put_u32_arg(&mut sample.args, 11, 128);
        let completion = node_for(1, &[], [4, 1, 1]);
        let mut writer = node_for(2, &WRITER_ARG_WIDTHS, [4, 1, 1]);
        put_u64_arg(&mut writer.args, 0, 0x9000);
        put_u64_arg(&mut writer.args, 1, 0x1000);
        put_u64_arg(&mut writer.args, 2, 0x2000);
        put_u64_arg(&mut writer.args, 3, 0x3000);
        put_u64_arg(&mut writer.args, 4, 0x4000);
        put_u64_arg(&mut writer.args, 5, 0x5000);
        put_u64_arg(&mut writer.args, 6, 0x9100);
        put_u64_arg(&mut writer.args, 7, 0x9200);
        put_u64_arg(&mut writer.args, 8, 0x9300);
        put_u64_arg(&mut writer.args, 9, 0x6000);
        put_u32_arg(&mut writer.args, 10, 4);
        put_u32_arg(&mut writer.args, 11, 128);
        put_u32_arg(&mut writer.args, 12, 4);
        put_u32_arg(&mut writer.args, 13, 42);
        put_u32_arg(&mut writer.args, 14, 20);
        (
            catalogs,
            vec![sample, completion, writer],
            WriterVas {
                out: 0x6000,
                flag: 0x3000,
                records: 0x1000,
                frame: 0x2000,
                slots: 0x4000,
                generations: 0x5000,
            },
        )
    }

    #[test]
    fn a_zero_arg_sampler_is_a_typed_refusal_not_a_panic() {
        let error = checked_args(
            &node(&[]),
            &catalog(&[]),
            &SAMPLER_ARG_WIDTHS,
            "decode1 sample_kernel",
        )
        .unwrap_err();
        assert_eq!(error.code, "logprobs_writer_unproven");
        assert!(error.detail.contains("0 args"), "{}", error.detail);
    }

    #[test]
    fn a_short_logits_argument_is_refused_before_it_is_read() {
        // Exactly the blocker: a malformed 4-byte "address" must not be read
        // as a u64, and two malformed values must never compare equal.
        let mut malformed = node(&SAMPLER_ARG_WIDTHS);
        malformed.args[0] = vec![0u8; 4];
        let error = checked_args(
            &malformed,
            &catalog(&SAMPLER_ARG_WIDTHS),
            &SAMPLER_ARG_WIDTHS,
            "decode1 sample_kernel",
        )
        .unwrap_err();
        assert_eq!(error.code, "logprobs_writer_unproven");
        assert!(error.detail.contains("arg 0"), "{}", error.detail);

        let error = checked_u64(&[&[0u8; 4][..]], 0, "writer").unwrap_err();
        assert!(error.detail.contains("8-byte"), "{}", error.detail);
        assert_eq!(
            checked_u64(&[&7u64.to_le_bytes()[..]], 0, "writer").unwrap(),
            7
        );
        assert!(checked_u64(&[], 0, "writer").is_err());
    }

    #[test]
    fn a_catalog_signature_that_disagrees_with_the_abi_is_refused() {
        let error = checked_args(
            &node(&WRITER_ARG_WIDTHS),
            &catalog(&[8; 15]),
            &WRITER_ARG_WIDTHS,
            "decode1 generation_logprob_kernel",
        )
        .unwrap_err();
        assert_eq!(error.code, "logprobs_writer_unproven");
        assert!(error.detail.contains("signature"), "{}", error.detail);

        let exact = node(&WRITER_ARG_WIDTHS);
        let args = checked_args(
            &exact,
            &catalog(&WRITER_ARG_WIDTHS),
            &WRITER_ARG_WIDTHS,
            "decode1 generation_logprob_kernel",
        )
        .expect("the producer ABI is accepted");
        assert_eq!(args.len(), 15);
        assert_eq!(checked_u32(&args, 14, "writer").unwrap(), 0);
    }

    fn contract(name: &str, kind: u64) -> ember_core::GraphContract {
        ember_core::GraphContract {
            pending_token: None,
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            inputs: Vec::new(),
        }
    }

    fn empty_model(graphs: Vec<ember_core::GraphContract>) -> ember_core::ModelContract {
        ember_core::ModelContract {
            version: 0,
            vocabulary: 32,
            vision: Default::default(),
            cache: Default::default(),
            frontend: Default::default(),
            audio: None,
            graphs,
        }
    }

    #[test]
    fn from_package_derives_grammar_rank_and_graph_surfaces() {
        // A real V4 metadata view with a signed grammar claim (Facts.f12) and
        // two rank records. This exercises `from_package`, not just a literal
        // `ProducerSurface`.
        let mut grammar = Vec::new();
        ember_core::pb::put_u64(&mut grammar, 1, 1);
        ember_core::pb::put_u64(&mut grammar, 2, 1);
        ember_core::pb::put_u64(&mut grammar, 3, 7_760);
        ember_core::pb::put_u64(&mut grammar, 4, 1);
        let mut facts = Vec::new();
        ember_core::pb::put_msg(&mut facts, 12, &grammar);
        let empty: &[u8] = &[];
        let manifest = ember_core::manifest::Manifest {
            raw: &[],
            version: 4,
            hash_a: [0; 32],
            hash_b: [0; 32],
            sections: vec![
                ember_core::manifest::Section {
                    id: 1,
                    rank: None,
                    payload: &facts,
                    signature: None,
                },
                ember_core::manifest::Section {
                    id: 4,
                    rank: Some(0),
                    payload: empty,
                    signature: None,
                },
                ember_core::manifest::Section {
                    id: 4,
                    rank: Some(1),
                    payload: empty,
                    signature: None,
                },
            ],
        };
        let metadata = ember_core::Metadata::V4(manifest);
        let model = empty_model(vec![
            contract("vision256", 7),
            contract("audio64", 13),
            contract("speculative1x1", 8),
            contract("proposal1x1", 10),
        ]);
        let surface = ProducerSurface::from_package(&metadata, &model)
            .expect("the signed facts are readable");
        assert!(!surface.format6);
        assert!(surface.grammar);
        assert_eq!(surface.tensor_parallel_degree, 2);
        assert!(surface.vision);
        assert!(surface.audio);
        assert!(surface.mtp);
        assert!(surface.speculative);
        let detail = surface
            .refusal(ProducerAbi::Flarepack)
            .expect("all surfaces are refused")
            .detail;
        for needle in [
            "grammar claim",
            "vision surface",
            "audio surface",
            "MTP graphs",
            "speculative graphs",
            "tensor-parallel package (2 ranks)",
        ] {
            assert!(detail.contains(needle), "{needle}: {detail}");
        }

        // Vision capacity without a kind-7 graph is still a vision declaration.
        let mut capacity_only = empty_model(Vec::new());
        capacity_only.vision.max_images = 1;
        assert!(
            ProducerSurface::from_package(&metadata, &capacity_only)
                .expect("the signed facts are readable")
                .vision
        );

        // A parsed format-6 envelope is detected by the same extraction.
        let envelope = ember_core::format6::Format6 {
            raw: &[],
            package_id: [0; 32],
            signer: [0; 32],
            groups: vec![ember_core::format6::Group {
                kind: 1,
                body: &[],
                signature: [0; 64],
            }],
            rank_groups: Vec::new(),
            namespace: String::new(),
            official_source: String::new(),
            development: false,
            declared_ranks: 1,
            index_version: 4,
            index: &[],
            ranks: vec![ember_core::format6::RankProtection {
                rank: 0,
                bundle: &[],
                executables: Vec::new(),
                support: Vec::new(),
                data: ember_core::format6::StoredData {
                    nbytes: 0,
                    sha256: [0; 32],
                    offset: 0,
                    parts: Vec::new(),
                },
            }],
            payload_len: 0,
            resources: std::collections::BTreeMap::new(),
            data: Vec::new(),
        };
        let metadata = ember_core::Metadata::V6(envelope);
        let surface = ProducerSurface::from_package(&metadata, &empty_model(Vec::new()))
            .expect("the V6 facts are readable");
        assert!(surface.format6);
        assert_eq!(surface.tensor_parallel_degree, 1);
        assert!(surface
            .refusal(ProducerAbi::Ignition)
            .expect("format 6 is refused")
            .detail
            .contains("format 6"));
    }

    #[test]
    fn a_complete_writer_graph_passes_and_each_disagreement_is_typed() {
        let geometry = writer_geometry();

        let (catalogs, nodes, vas) = writer_fixture();
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        validate_writer_graph("decode1", &refs, &catalogs, &geometry, 128, &vas)
            .expect("the complete producer graph is accepted");

        // Zero-arg sampler: the exact review-2059 panic case.
        let (catalogs, mut nodes, vas) = writer_fixture();
        nodes[0] = node_for(0, &[], [4, 1, 1]);
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        let error =
            validate_writer_graph("decode1", &refs, &catalogs, &geometry, 128, &vas).unwrap_err();
        assert_eq!(error.code, "logprobs_writer_unproven");
        assert!(error.detail.contains("0 args"), "{}", error.detail);

        // Short logits pointer: checked before it can be read as a u64.
        let (catalogs, mut nodes, vas) = writer_fixture();
        nodes[0].args[0] = vec![0u8; 4];
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        let error =
            validate_writer_graph("decode1", &refs, &catalogs, &geometry, 128, &vas).unwrap_err();
        assert!(error.detail.contains("arg 0"), "{}", error.detail);

        // Writer output VA disagrees with the declared table.
        let (catalogs, mut nodes, vas) = writer_fixture();
        put_u64_arg(&mut nodes[2].args, 9, 0x9999);
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        let error =
            validate_writer_graph("decode1", &refs, &catalogs, &geometry, 128, &vas).unwrap_err();
        assert!(
            error.detail.contains("completion_logprobs"),
            "{}",
            error.detail
        );

        // Writer fields scalar disagrees with the signed geometry.
        let (catalogs, mut nodes, vas) = writer_fixture();
        put_u32_arg(&mut nodes[2].args, 13, 41);
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        let error =
            validate_writer_graph("decode1", &refs, &catalogs, &geometry, 128, &vas).unwrap_err();
        assert!(error.detail.contains("fields"), "{}", error.detail);

        // Writer before its sampler/completion is refused by order.
        let (catalogs, nodes, vas) = writer_fixture();
        let ordered: [&ember_core::Node; 3] = [&nodes[2], &nodes[0], &nodes[1]];
        let error = validate_writer_graph("decode1", &ordered, &catalogs, &geometry, 128, &vas)
            .unwrap_err();
        assert!(
            error.detail.contains("before its sampler"),
            "{}",
            error.detail
        );

        // Grid and vocabulary disagreements are refused too.
        let (catalogs, mut nodes, vas) = writer_fixture();
        nodes[2].grid = [3, 1, 1];
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        let error =
            validate_writer_graph("decode1", &refs, &catalogs, &geometry, 128, &vas).unwrap_err();
        assert!(error.detail.contains("grid"), "{}", error.detail);

        let (catalogs, nodes, vas) = writer_fixture();
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        let error =
            validate_writer_graph("decode1", &refs, &catalogs, &geometry, 127, &vas).unwrap_err();
        assert!(error.detail.contains("vocab"), "{}", error.detail);
    }

    fn run_writer_graph(
        catalogs: &[ember_core::manifest::CatalogRow],
        nodes: &[ember_core::Node],
        vas: &WriterVas,
    ) -> Result<(), SurfaceError> {
        let refs: Vec<&ember_core::Node> = nodes.iter().collect();
        validate_writer_graph("decode1", &refs, catalogs, &writer_geometry(), 128, vas)
    }

    fn assert_duplicate(
        catalogs: &[ember_core::manifest::CatalogRow],
        nodes: &[ember_core::Node],
        vas: &WriterVas,
        function: &str,
    ) {
        let error =
            run_writer_graph(catalogs, nodes, vas).expect_err("a duplicate must be refused");
        assert_eq!(error.code, "logprobs_writer_unproven");
        assert!(
            error.detail.contains(&format!("more than one {function}")),
            "{}",
            error.detail
        );
    }

    #[test]
    fn an_earlier_malformed_sampler_or_writer_cannot_hide_behind_a_valid_later_node() {
        // Reviews 2069/2070: the executor builds a CUDA graph from every
        // `Record::Node`, so an earlier node is not discarded when a valid one
        // of the same function appears later. The production helper used to
        // keep only the last sampler/writer index; these fail-before cases must
        // now be typed refusals, never `Ok(())`.

        // Zero-argument writer before the valid writer.
        let (catalogs, nodes, vas) = writer_fixture();
        let mut zero_arg_writer = nodes[2].clone();
        zero_arg_writer.args.clear();
        let case = vec![
            zero_arg_writer,
            nodes[0].clone(),
            nodes[1].clone(),
            nodes[2].clone(),
        ];
        assert_duplicate(&catalogs, &case, &vas, "generation_logprob_kernel");

        // Zero-argument sampler before the valid sampler.
        let (catalogs, nodes, vas) = writer_fixture();
        let mut zero_arg_sampler = nodes[0].clone();
        zero_arg_sampler.args.clear();
        let case = vec![
            zero_arg_sampler,
            nodes[0].clone(),
            nodes[1].clone(),
            nodes[2].clone(),
        ];
        assert_duplicate(&catalogs, &case, &vas, "sample_kernel");

        // Arity-valid earlier writer with the wrong completion_logprobs VA.
        let (catalogs, nodes, vas) = writer_fixture();
        let mut wrong_va_writer = nodes[2].clone();
        put_u64_arg(&mut wrong_va_writer.args, 9, 0xdead_beef);
        let case = vec![
            wrong_va_writer,
            nodes[0].clone(),
            nodes[1].clone(),
            nodes[2].clone(),
        ];
        assert_duplicate(&catalogs, &case, &vas, "generation_logprob_kernel");

        // Earlier out-of-order writer followed by a valid sampler/completion.
        let (catalogs, nodes, vas) = writer_fixture();
        let case = vec![nodes[2].clone(), nodes[0].clone(), nodes[1].clone()];
        let error = run_writer_graph(&catalogs, &case, &vas).unwrap_err();
        assert_eq!(error.code, "logprobs_writer_unproven");
        assert!(
            error.detail.contains("before its sampler"),
            "{}",
            error.detail
        );
    }

    #[test]
    fn duplicate_and_missing_producer_nodes_are_typed_refusals() {
        // Duplicate `completion_model_kernel` is refused by the same explicit
        // rule as duplicate samplers/writers: the executor runs both nodes and
        // the producer contract carries exactly one.
        let (catalogs, nodes, vas) = writer_fixture();
        let case = vec![
            nodes[0].clone(),
            nodes[1].clone(),
            nodes[1].clone(),
            nodes[2].clone(),
        ];
        assert_duplicate(&catalogs, &case, &vas, "completion_model_kernel");

        // Even two byte-identical valid writers are refused: uniqueness is the
        // rule, not "the last one wins".
        let (catalogs, nodes, vas) = writer_fixture();
        let case = vec![
            nodes[0].clone(),
            nodes[1].clone(),
            nodes[2].clone(),
            nodes[2].clone(),
        ];
        assert_duplicate(&catalogs, &case, &vas, "generation_logprob_kernel");

        // Zero and missing nodes still refuse with the named code.
        for missing in [
            vec![nodes[0].clone(), nodes[1].clone()],
            vec![nodes[1].clone(), nodes[2].clone()],
            vec![nodes[0].clone(), nodes[2].clone()],
        ] {
            let error = run_writer_graph(&catalogs, &missing, &vas).unwrap_err();
            assert_eq!(error.code, "logprobs_writer_unproven");
            assert!(error.detail.contains("triple"), "{}", error.detail);
        }

        // Valid control: one of each in producer order passes regardless of
        // how many unrelated nodes the graph also carries.
        let (catalogs, nodes, vas) = writer_fixture();
        let unrelated = node_for(0, &[], [1, 1, 1]);
        let mut control = vec![
            unrelated,
            nodes[0].clone(),
            nodes[1].clone(),
            nodes[2].clone(),
        ];
        // Give the unrelated node a catalog row that is not a producer
        // function; catalog 0 is `sample_kernel`, so append a fourth catalog
        // and point the extra node at it.
        let mut catalogs = catalogs;
        catalogs.push(catalog_for("glue.fill_u32", &[]));
        control[0].catalog = 3;
        run_writer_graph(&catalogs, &control, &vas).expect("the valid producer graph passes");
    }

    #[test]
    fn unsupported_producer_features_disable_the_logprob_surface() {
        for abi in [ProducerAbi::Flarepack, ProducerAbi::Ignition] {
            assert_eq!(ProducerSurface::default().refusal(abi), None);
        }
        let cases = [
            (
                ProducerSurface {
                    format6: true,
                    ..Default::default()
                },
                "format 6",
            ),
            (
                ProducerSurface {
                    grammar: true,
                    ..Default::default()
                },
                "grammar claim",
            ),
            (
                ProducerSurface {
                    audio: true,
                    ..Default::default()
                },
                "audio surface",
            ),
            (
                ProducerSurface {
                    vision: true,
                    ..Default::default()
                },
                "vision surface",
            ),
            (
                ProducerSurface {
                    mtp: true,
                    ..Default::default()
                },
                "MTP graphs",
            ),
            (
                ProducerSurface {
                    speculative: true,
                    ..Default::default()
                },
                "speculative graphs",
            ),
            (
                ProducerSurface {
                    tensor_parallel_degree: 2,
                    ..Default::default()
                },
                "tensor-parallel package (2 ranks)",
            ),
        ];
        // Every producer refuses the first three. The official chain sits in
        // every dense sampling graph of every rank, so vision, MTP,
        // speculative and tensor-parallel packages keep its surface.
        for (index, (surface, needle)) in cases.into_iter().enumerate() {
            let error = surface
                .refusal(ProducerAbi::Flarepack)
                .expect("unsupported surface");
            assert_eq!(error.code, "logprobs_writer_unproven");
            assert!(error.detail.contains(needle), "{}", error.detail);
            let ignition = surface.refusal(ProducerAbi::Ignition);
            assert_eq!(ignition.is_some(), index < 3, "{needle}: {ignition:?}");
        }
        let official = ProducerSurface {
            grammar: true,
            vision: true,
            mtp: true,
            speculative: true,
            tensor_parallel_degree: 4,
            ..Default::default()
        };
        let detail = official
            .refusal(ProducerAbi::Ignition)
            .expect("grammar is refused")
            .detail;
        assert!(detail.contains("grammar claim"), "{detail}");
        assert!(!detail.contains("tensor-parallel"), "{detail}");
    }

    #[test]
    fn the_catalog_names_its_producer() {
        let row = |function: &str| ember_core::manifest::CatalogRow {
            module: "m".into(),
            function: function.into(),
            kinds: Vec::new(),
            attrs: Vec::new(),
        };
        let official: Vec<_> = ["_statistics", "_normalization", "_candidates", "_finish"]
            .into_iter()
            .map(row)
            .collect();
        assert_eq!(ProducerAbi::of(&official), ProducerAbi::Ignition);
        let mut both = official.clone();
        both.push(row("generation_logprob_kernel"));
        assert_eq!(ProducerAbi::of(&both), ProducerAbi::Flarepack);
        // A package with neither falls to the flarepack proof, which refuses
        // the missing writer.
        assert_eq!(ProducerAbi::of(&official[1..]), ProducerAbi::Flarepack);
    }

    #[test]
    fn streaming_blob_extractor_matches_graph_parse_on_real_fixture_and_oob_catalog() {
        let fixture_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../fixtures/graph-28-decode1.bin"
        );
        let blob = std::fs::read(fixture_path).expect("read fixtures/graph-28-decode1.bin");
        let parsed = ember_core::Graph::parse(&blob).expect("parse fixture");
        let max_cat = parsed
            .nodes()
            .map(|n| n.catalog as usize)
            .max()
            .unwrap_or(0);
        let mut catalog: Vec<ember_core::manifest::CatalogRow> = (0..=max_cat)
            .map(|i| ember_core::manifest::CatalogRow {
                module: "m".into(),
                function: format!("k_{i}"),
                kinds: Vec::new(),
                attrs: Vec::new(),
            })
            .collect();
        let first_cat = parsed.nodes().next().unwrap().catalog as usize;
        let last_cat = parsed.nodes().last().unwrap().catalog as usize;
        catalog[first_cat].function = "_statistics".into();
        if last_cat != first_cat {
            catalog[last_cat].function = "_finish".into();
        }
        let mask = producer_catalog_mask(&catalog, ProducerAbi::Ignition);

        let expected: Vec<(usize, ember_core::Node)> = parsed
            .nodes()
            .enumerate()
            .filter(|(_, n)| mask.get(n.catalog as usize).copied().unwrap_or(false))
            .map(|(i, n)| (i, n.clone()))
            .collect();
        let batch = vec![Ok(blob.clone()), Ok(blob.clone())];
        let outcomes = extract_selected_nodes_from_blobs_parallel(&batch, catalog.len(), &mask, 2);
        for res in outcomes {
            match res.expect("valid blob") {
                BlobExtractOutcome::Selected(got) => assert_eq!(got, expected),
                BlobExtractOutcome::OutOfRangeCatalog(oob) => panic!("unexpected oob {oob}"),
            }
        }

        // Truncated catalog detects the first out-of-range catalog index cleanly.
        let oob_outcome = extract_selected_nodes_from_blob(&blob, 1, &[false]).unwrap();
        let want_oob = parsed
            .nodes()
            .find(|n| n.catalog >= 1)
            .expect("fixture has catalog >= 1")
            .catalog;
        match oob_outcome {
            BlobExtractOutcome::OutOfRangeCatalog(got) => assert_eq!(got, want_oob),
            BlobExtractOutcome::Selected(_) => panic!("expected OutOfRangeCatalog"),
        }
    }

    #[test]
    fn logprobs_world_cache_single_flights_four_ranks_and_caps_multi_rank_workers() {
        use std::sync::atomic::AtomicUsize;

        // Multi-rank worker budget stays bounded (`<= 8` per rank, `>= 1`) while
        // single-rank scales up to 16.
        assert_eq!(logprobs_scan_workers(0, 4), 1);
        assert_eq!(logprobs_scan_workers(1, 4), 1);
        assert!(logprobs_scan_workers(64, 4) <= 8);
        assert!(logprobs_scan_workers(64, 4) >= 1);
        assert!(logprobs_scan_workers(64, 1) <= 16);

        let cache = LogprobsWorldCache::default();
        let digest = logprobs_scope_digest(b"manifest", &[7u8; 32], "graphs", &[false, true]);
        let names = ["prefill512", "decode1", "packed-verify1x8-drafts7-tokens8"];
        let calls = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(4));

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let cache = &cache;
                let calls = Arc::clone(&calls);
                let barrier = Arc::clone(&barrier);
                scope.spawn(move || {
                    barrier.wait();
                    let out = cache
                        .get_or_extract_batch(1001, digest, &names, |missing| {
                            calls.fetch_add(missing.len(), Ordering::AcqRel);
                            std::thread::sleep(std::time::Duration::from_millis(5));
                            Ok(missing
                                .iter()
                                .map(|name| {
                                    let idx = names
                                        .iter()
                                        .position(|cand| cand == name)
                                        .expect("requested graph name");
                                    Ok(BlobExtractOutcome::OutOfRangeCatalog(idx as u64))
                                })
                                .collect())
                        })
                        .expect("batch");
                    assert_eq!(out.len(), names.len());
                    for (i, item) in out.into_iter().enumerate() {
                        match item.expect("entry").as_ref() {
                            BlobExtractOutcome::OutOfRangeCatalog(v) => assert_eq!(*v, i as u64),
                            BlobExtractOutcome::Selected(_) => panic!("unexpected variant"),
                        }
                    }
                });
            }
        });
        assert_eq!(
            calls.load(Ordering::Acquire),
            names.len(),
            "4 concurrent ranks must extract each graph exactly once"
        );

        // Switching to a new world flushes the old world's entries cleanly.
        let out2 = cache
            .get_or_extract_batch(2002, digest, &names[..1], |missing| {
                calls.fetch_add(missing.len(), Ordering::AcqRel);
                Ok(vec![Ok(BlobExtractOutcome::OutOfRangeCatalog(99))])
            })
            .expect("new world");
        assert_eq!(calls.load(Ordering::Acquire), names.len() + 1);
        match out2[0].as_ref().expect("entry").as_ref() {
            BlobExtractOutcome::OutOfRangeCatalog(v) => assert_eq!(*v, 99),
            BlobExtractOutcome::Selected(_) => panic!("unexpected variant"),
        }
    }
}
