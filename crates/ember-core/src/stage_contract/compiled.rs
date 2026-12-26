//! Pre-compiled graph staging tables and zero-allocation direct speculative
//! staging.
//!
//! [`CompiledGraphStage`] resolves a [`GraphContract`]'s buffer bindings,
//! allocation addresses, row geometries, page-table offsets, and executor
//! reserved scalars once against a [`LoadPlan`] and optional
//! [`crate::contract::CacheContract`]. Repeated speculative and decode rounds
//! then avoid per-round linear scans over `plan.buffers`, `plan.allocations`,
//! and `cache.page_tables`, redundant `dtype_width` / `shape[1..].product()`
//! recomputation, and (on the direct resident-packing path) per-write
//! `FrameWrite` / `String` / `Vec<u8>` heap allocations.

use std::collections::HashMap;
use std::sync::Arc;

use crate::contract::{CacheContract, ContractInput, GraphContract};
use crate::frame::FrameWrite;
use crate::plan::{dtype_width, Allocation, BufferBinding, LoadPlan};
use crate::stage::admission_top_k;

use super::compiled_prefill_direct::{DirectGrammarOverride, DirectPrefillPlan};
use super::compiled_single::{
    try_stage_compiled_batched_packed_or_feature_slot, try_stage_compiled_single_lane,
    CompiledStageOutcome,
};
use super::compiled_spec_direct::{ClosureSpecSink, DirectSpecExtras, DirectSpecOverrides};
use super::compiled_zero_live_direct::DirectZeroLivePlan;
use super::{
    encode_submission_scalar_bytes, encode_unconstrained_grammar_enabled_bytes, indexing,
    is_zero_live_batch, source_of, stage_with_layout, try_stage_batched_request_row_direct,
    Planned, SlotMask, StageCtx, ValueSource, SPECULATIVE_KIND,
};

/// Borrowed payload emitted by [`CompiledGraphStage::stage_direct_speculative_va_ordered`].
#[derive(Debug, Clone, Copy)]
pub enum StagedPayload<'a> {
    /// Contiguous bytes backed by the caller's reusable scratch buffer.
    Bytes(&'a [u8]),
    /// Repeated single-byte fill (`0xFF` or `0x00`), avoiding allocating or
    /// filling multi-hundred-KiB uniform masks before resident elision.
    Uniform { byte: u8, len: usize },
    /// Contiguous `i32` values whose staged wire encoding is little-endian
    /// `i32`s (`page_tables`, `draft_page_tables`), enabling zero-copy
    /// resident equality and pure-tail append checks.
    LeI32s(&'a [i32]),
    /// Contiguous `u32` values whose staged wire encoding is little-endian
    /// `u32`s (`token_ids` when `dtype == "int32"`).
    LeU32s(&'a [u32]),
    /// Contiguous `u32` values zero-extended to little-endian `i64`s
    /// (`token_ids` when `dtype == "int64"`), allowing direct in-place
    /// serialization into a pinned upload arena without a second copy.
    LeU32sAsI64(&'a [u32]),
}

impl StagedPayload<'_> {
    /// Byte length of this staged payload.
    #[must_use]
    #[inline]
    pub fn byte_len(&self) -> usize {
        match *self {
            Self::Bytes(bytes) => bytes.len(),
            Self::Uniform { len, .. } => len,
            Self::LeI32s(vals) => vals.len().saturating_mul(4),
            Self::LeU32s(vals) => vals.len().saturating_mul(4),
            Self::LeU32sAsI64(vals) => vals.len().saturating_mul(8),
        }
    }
}

/// One staged write yielded directly to a packing sink without allocating a
/// [`FrameWrite`], buffer name `String`, allocation name `String`, or data `Vec`.
#[derive(Debug, Clone, Copy)]
pub struct StagedWrite<'a> {
    pub buffer: &'a str,
    pub alloc: &'a str,
    pub alloc_va: u64,
    pub alloc_size: u64,
    pub offset: u64,
    pub addr: u64,
    pub payload: StagedPayload<'a>,
}

/// Summary of one direct compiled staging pass, matching the fields
/// [`Planned`] exposes for `Report` construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectStageSummary {
    pub total_bytes: usize,
    pub completion_frame: usize,
}

/// Result of [`CompiledGraphStage::stage_direct_speculative_va_ordered`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DirectStageOutcome {
    /// Every write was emitted strictly ascending in device VA, pairwise
    /// disjoint, and non-wrapping.
    Staged(DirectStageSummary),
    /// This graph or wave has an unresolved input, non-direct rule, capacity
    /// refusal, or potentially overlapping buffer ranges; fall back to
    /// [`CompiledGraphStage::plan_graph_skip_resident_masks`].
    Fallback,
}

/// Owned, inline, or symbolic uniform payload emitted by
/// [`CompiledGraphStage::plan_local_state`] for single-lane rank-local staging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalWritePayload {
    /// Heap-backed staged bytes (large non-uniform page tables, active prompt
    /// histograms, or constrained grammar masks).
    Bytes(Vec<u8>),
    /// Small concrete staged bytes (`<= 64` bytes: scalars, `sampling_parameters`,
    /// `request_state_rows`, `admission_eos_token_ids`, `submission_sequence`,
    /// `frame_index`) stored inline with zero heap allocation.
    Inline { bytes: [u8; 64], len: u8 },
    /// Repeated single-byte fill (`0x00` or `0xFF`), avoiding allocating and
    /// page-faulting multi-hundred-KiB uniform rows (such as DSV4.1's 517 KiB
    /// zero `admission_histogram` or 16 KiB `0xFF` `admission_grammar_mask`)
    /// before packing directly into a deduplicated pinned upload slab.
    Uniform { byte: u8, len: usize },
    /// Short concrete prefix (`<= 8` bytes, e.g., element 0 of a
    /// `SUBMISSION_ROW` scalar array) followed by a repeated single-byte fill
    /// (`0x00` or `0xFF`) up to `total_len`, eliminating per-launch heap
    /// allocation and plan-time `memset` across `state_*` and `admission_*`
    /// submission rows.
    PrefixUniform {
        head: [u8; 8],
        head_len: u8,
        pad_byte: u8,
        total_len: usize,
    },
}

impl LocalWritePayload {
    /// Maximum byte length stored inline in [`Self::Inline`].
    pub const MAX_INLINE_BYTES: usize = 64;

    /// Build an inline payload when `slice.len() <= Self::MAX_INLINE_BYTES`,
    /// falling back to [`Self::Bytes`] otherwise.
    #[must_use]
    #[inline]
    pub fn inline(slice: &[u8]) -> Self {
        if slice.len() <= Self::MAX_INLINE_BYTES {
            let mut bytes = [0u8; Self::MAX_INLINE_BYTES];
            bytes[..slice.len()].copy_from_slice(slice);
            Self::Inline {
                bytes,
                len: slice.len() as u8,
            }
        } else {
            Self::Bytes(slice.to_vec())
        }
    }

    /// Borrow contiguous staged bytes for concrete ([`Self::Bytes`] or
    /// [`Self::Inline`]) payloads, or `None` for symbolic fills.
    #[must_use]
    #[inline]
    pub fn as_concrete_slice(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(bytes) => Some(bytes.as_slice()),
            Self::Inline { bytes, len } => {
                let n = usize::from(*len).min(bytes.len());
                Some(&bytes[..n])
            }
            Self::Uniform { .. } | Self::PrefixUniform { .. } => None,
        }
    }

    /// Byte length of this staged payload.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Bytes(bytes) => bytes.len(),
            Self::Inline { bytes, len } => usize::from(*len).min(bytes.len()),
            Self::Uniform { len, .. } => *len,
            Self::PrefixUniform { total_len, .. } => *total_len,
        }
    }

    /// Whether this staged payload has zero bytes.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Materialize into an exact `Vec<u8>` matching [`FrameWrite::data`].
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Bytes(bytes) => bytes.clone(),
            Self::Inline { bytes, len } => {
                let n = usize::from(*len).min(bytes.len());
                bytes[..n].to_vec()
            }
            Self::Uniform { byte, len } => vec![*byte; *len],
            Self::PrefixUniform {
                head,
                head_len,
                pad_byte,
                total_len,
            } => {
                let mut out = vec![*pad_byte; *total_len];
                let n = usize::from(*head_len).min(head.len()).min(*total_len);
                out[..n].copy_from_slice(&head[..n]);
                out
            }
        }
    }

    /// Consume and materialize into an exact `Vec<u8>` matching
    /// [`FrameWrite::data`].
    #[must_use]
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        match self {
            Self::Bytes(bytes) => bytes,
            Self::Inline { bytes, len } => {
                let n = usize::from(len).min(bytes.len());
                bytes[..n].to_vec()
            }
            Self::Uniform { byte, len } => vec![byte; len],
            Self::PrefixUniform {
                head,
                head_len,
                pad_byte,
                total_len,
            } => {
                let mut out = vec![pad_byte; total_len];
                let n = usize::from(head_len).min(head.len()).min(total_len);
                out[..n].copy_from_slice(&head[..n]);
                out
            }
        }
    }
}

/// One pre-resolved staging write emitted by
/// [`CompiledGraphStage::plan_local_state`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalStageWrite {
    pub buffer: Arc<str>,
    pub offset: u64,
    pub alloc: Option<Arc<str>>,
    pub addr: u64,
    pub payload: LocalWritePayload,
}

impl LocalStageWrite {
    /// Byte length of this staged write.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.payload.len()
    }

    /// Whether this staged write has zero bytes.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.payload.is_empty()
    }

    /// Convert into an exact [`FrameWrite`] matching [`super::plan_graph`].
    #[must_use]
    pub fn to_frame_write(&self, launch: usize) -> FrameWrite {
        let data = self.payload.to_bytes();
        FrameWrite {
            launch,
            buffer: self.buffer.to_string(),
            offset: self.offset,
            alloc: self.alloc.as_deref().map(str::to_owned),
            len: data.len(),
            data: Some(data),
            addr: self.addr,
            synchronous: false,
            stream: None,
        }
    }
}

/// Result of [`CompiledGraphStage::plan_local_state`], mirroring [`Planned`]
/// while keeping large uniform fills symbolic ([`LocalWritePayload::Uniform`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LocalPlanned {
    pub writes: Vec<LocalStageWrite>,
    pub skipped: Vec<String>,
    pub grammar_skipped: bool,
    pub grammar_mask: bool,
    pub grammar_flag: bool,
    pub capacity_refused: Option<String>,
}

impl LocalPlanned {
    /// Total logical bytes represented across all writes.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.writes.iter().map(LocalStageWrite::len).sum()
    }

    /// The capacity refusal, if this launch overflowed a buffer.
    #[must_use]
    pub fn capacity_refused(&self) -> Option<&str> {
        self.capacity_refused.as_deref()
    }

    /// Materialize into an exact [`Planned`] matching [`super::plan_graph`].
    #[must_use]
    pub fn to_planned(&self, launch: usize) -> Planned {
        Planned {
            writes: self
                .writes
                .iter()
                .map(|w| w.to_frame_write(launch))
                .collect(),
            skipped: self.skipped.clone(),
            grammar_skipped: self.grammar_skipped,
            grammar_mask: self.grammar_mask,
            grammar_flag: self.grammar_flag,
            capacity_refused: self.capacity_refused.clone(),
        }
    }

    fn from_planned(planned: Planned) -> Self {
        Self {
            writes: planned
                .writes
                .into_iter()
                .map(|w| {
                    let payload = match w.data {
                        Some(bytes) => LocalWritePayload::Bytes(bytes),
                        None => LocalWritePayload::Uniform {
                            byte: 0,
                            len: w.len,
                        },
                    };
                    LocalStageWrite {
                        buffer: Arc::from(w.buffer),
                        offset: w.offset,
                        alloc: w.alloc.map(Arc::from),
                        addr: w.addr,
                        payload,
                    }
                })
                .collect(),
            skipped: planned.skipped,
            grammar_skipped: planned.grammar_skipped,
            grammar_mask: planned.grammar_mask,
            grammar_flag: planned.grammar_flag,
            capacity_refused: planned.capacity_refused,
        }
    }

    fn push_write_with_buffer(
        &mut self,
        input: &ContractInput,
        write: LocalStageWrite,
        buffer: Option<&BufferBinding>,
    ) {
        if input.indexing == indexing::PACKED_TOKEN
            && matches!(input.source, 7 | 9 | 10 | 11 | 12 | 13 | 39)
        {
            if let Some(buffer) = buffer {
                let base = buffer.offset.unwrap_or(0);
                let at = write.offset.saturating_sub(base);
                let end = at.saturating_add(write.len() as u64);
                if end > buffer.capacity {
                    self.capacity_refused.get_or_insert_with(|| {
                        format!(
                            "{} stages {} B at offset {} into a {}-B buffer; the write would run \
                             past it",
                            write.buffer,
                            write.len(),
                            at,
                            buffer.capacity
                        )
                    });
                    return;
                }
            }
        }
        self.writes.push(write);
    }
}

#[derive(Debug, Clone)]
pub(super) struct CompiledScalarTarget {
    pub(super) name: &'static str,
    pub(super) name_arc: Arc<str>,
    pub(super) device: String,
    pub(super) device_arc: Arc<str>,
    pub(super) offset: u64,
    pub(super) alloc_va: u64,
    pub(super) alloc_size: u64,
}

impl CompiledScalarTarget {
    #[inline]
    pub(super) fn base_va(&self) -> u64 {
        self.alloc_va.wrapping_add(self.offset)
    }
}

#[derive(Debug, Clone)]
pub(super) struct CompiledTarget {
    pub(super) buffer_idx: usize,
    pub(super) device: String,
    pub(super) device_arc: Arc<str>,
    pub(super) offset: u64,
    pub(super) alloc_va: u64,
    pub(super) alloc_size: u64,
    pub(super) base_va: u64,
    pub(super) capacity: u64,
    pub(super) width: u64,
    pub(super) elements: u64,
    pub(super) row: u64,
    pub(super) row_bytes: Option<u64>,
    pub(super) page_offset: usize,
    pub(super) mask_row_valid: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BatchedSubScalar {
    SpecPrefixLimit,
    RequestSlot,
    RequestGeneration,
    LiveStateRow,
    SampleEnabled,
    ConsumedTokens,
    QueryLength,
    PendingToken,
    SamplingSeed,
    SamplingTopK,
    PromptPendingDecode,
    ImageFeatureSlot,
    EosCount,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FastNonRequest {
    None,
    BatchedSubScalar(BatchedSubScalar),
    LiveRows,
    GrammarEnabledSub,
    GrammarEnabledScalar,
    ZeroLivePackedToken,
}

#[derive(Debug, Clone)]
pub(super) struct CompiledInput {
    pub(super) input_idx: usize,
    pub(super) name_arc: Arc<str>,
    pub(super) source: ValueSource,
    pub(super) is_spec_prefix_limit: bool,
    pub(super) is_audio_tensor: bool,
    pub(super) is_reserved_executor: bool,
    pub(super) is_grammar: bool,
    fast_non_request: FastNonRequest,
    pub(super) indexing: u64,
    pub(super) value_offset: i64,
    pub(super) padding: i64,
    pub(super) target: Option<CompiledTarget>,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum VaOrderEntry {
    Input(usize),
    SubmissionSequence,
    FrameIndex,
}

/// Pre-resolved staging table for one [`GraphContract`] against one
/// [`LoadPlan`] and optional [`CacheContract`].
#[derive(Debug, Clone)]
pub struct CompiledGraphStage {
    graph_kind: u64,
    pub(super) state_rows_per_request: u64,
    has_compiled_cache: bool,
    device_prefix: bool,
    consumes_pending: bool,
    completion_frames: i64,
    pub(super) inputs: Vec<CompiledInput>,
    prefill_row: Option<CompiledScalarTarget>,
    pub(super) submission_sequence: Option<CompiledScalarTarget>,
    pub(super) frame_index: Option<CompiledScalarTarget>,
    pub(super) va_order: Vec<VaOrderEntry>,
    pub(super) direct_spec_eligible: bool,
    pub(super) direct_static_valid: bool,
    pub(super) direct_max_slots: u64,
    pub(super) direct_max_submission_rows: usize,
    pub(super) direct_has_page_table: bool,
    pub(super) direct_page_table_needs_len_check: bool,
    direct_single_round_exact: bool,
    pub(super) direct_spec_extras: Option<Box<DirectSpecExtras>>,
    direct_prefill: Option<Box<DirectPrefillPlan>>,
    direct_zero_live: Option<Box<DirectZeroLivePlan>>,
    estimated_per_lane_writes: usize,
    estimated_fixed_writes: usize,
}

impl CompiledGraphStage {
    /// Compile all static buffer, allocation, geometry, and page-table
    /// resolutions for `contract` against `plan` and `cache`.
    #[must_use]
    pub fn compile(
        contract: &GraphContract,
        plan: &LoadPlan,
        cache: Option<&CacheContract>,
    ) -> Self {
        let mut buffer_map: HashMap<&str, (usize, &BufferBinding)> =
            HashMap::with_capacity(plan.buffers.len());
        for (idx, b) in plan.buffers.iter().enumerate() {
            buffer_map.entry(b.name.as_str()).or_insert((idx, b));
        }
        let mut alloc_map: HashMap<&str, (&Allocation, Arc<str>)> =
            HashMap::with_capacity(plan.allocations.len());
        for a in &plan.allocations {
            alloc_map
                .entry(a.name.as_str())
                .or_insert_with(|| (a, Arc::from(a.name.as_str())));
        }

        let resolve_scalar = |name: &'static str| -> Option<CompiledScalarTarget> {
            let &(_, buffer) = buffer_map.get(name)?;
            let device = buffer.device.as_ref()?;
            let offset = buffer.offset?;
            let &(allocation, ref device_arc) = alloc_map.get(device.as_str())?;
            Some(CompiledScalarTarget {
                name,
                name_arc: Arc::from(name),
                device: device.clone(),
                device_arc: Arc::clone(device_arc),
                offset,
                alloc_va: allocation.va,
                alloc_size: allocation.size,
            })
        };

        let completion_frames = buffer_map
            .get("completion_records")
            .and_then(|&(_, b)| crate::completion::RecordLayout::from_shape(&b.shape))
            .map_or(1, |layout| layout.frames())
            .max(1) as i64;

        let prefill_row = resolve_scalar("prefill_row");
        let submission_sequence = resolve_scalar("submission_sequence");
        let frame_index = resolve_scalar("frame_index");

        let mut device_prefix = false;
        let binds_pending = contract
            .inputs
            .iter()
            .any(|i| i.name == "request_pending_token");
        let consumes_pending = binds_pending
            || (matches!(contract.kind, 5 | 8 | 9)
                && contract.pending_token.as_deref() == Some("request_pending_token"));
        let is_prefill = crate::contract::is_prefill_operation(contract.kind);
        let mut inputs = Vec::with_capacity(contract.inputs.len());
        let mut estimated_per_lane_writes = 0usize;
        let mut estimated_fixed_writes =
            usize::from((is_prefill || contract.kind == 12) && prefill_row.is_some())
                + usize::from(submission_sequence.is_some())
                + usize::from(frame_index.is_some());
        let mut direct_spec_eligible = contract.kind == SPECULATIVE_KIND;
        let mut direct_single_round_exact = direct_spec_eligible;

        for (input_idx, input) in contract.inputs.iter().enumerate() {
            let source = source_of(input.source);
            let is_spec_prefix_limit = input.is_speculative_prefix_limit();
            if is_spec_prefix_limit {
                device_prefix = true;
            }
            let is_reserved_executor =
                input.name == "frame_index" || input.name == "submission_sequence";
            let is_grammar = matches!(
                source,
                ValueSource::GrammarMask | ValueSource::GrammarEnabled
            );

            let target = buffer_map
                .get(input.name.as_str())
                .and_then(|&(buffer_idx, buffer)| {
                    let device = buffer.device.as_ref()?;
                    let offset = buffer.offset?;
                    let &(allocation, ref device_arc) = alloc_map.get(device.as_str())?;
                    let width = dtype_width(&buffer.dtype);
                    let elements = if width > 0 {
                        buffer.capacity / width
                    } else {
                        0
                    };
                    let non_scalar_row = buffer
                        .shape
                        .get(1..)
                        .map_or(1, |s| s.iter().product::<u64>())
                        .max(1);
                    let row = if input.indexing == indexing::SCALAR {
                        elements.max(1)
                    } else {
                        non_scalar_row
                    };
                    let row_bytes = row.checked_mul(width);
                    let page_offset = if source == ValueSource::PageTable {
                        cache
                            .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input.name))
                            .map_or(0, |t| t.page_offset as usize)
                    } else {
                        0
                    };
                    let mask_row_valid = matches!(width, 1 | 4 | 8)
                        && non_scalar_row
                            .checked_mul(width)
                            .is_some_and(|n| n <= buffer.capacity);
                    Some(CompiledTarget {
                        buffer_idx,
                        device: device.clone(),
                        device_arc: Arc::clone(device_arc),
                        offset,
                        alloc_va: allocation.va,
                        alloc_size: allocation.size,
                        base_va: allocation.va.wrapping_add(offset),
                        capacity: buffer.capacity,
                        width,
                        elements,
                        row,
                        row_bytes,
                        page_offset,
                        mask_row_valid,
                    })
                });

            let fast_non_request = if is_reserved_executor {
                FastNonRequest::None
            } else if let Some(ref t) = target {
                classify_fast_non_request(input, source, is_spec_prefix_limit, is_prefill, t)
            } else {
                FastNonRequest::None
            };

            if !is_reserved_executor {
                if target.is_some() {
                    if input.indexing == indexing::REQUEST_ROW {
                        estimated_per_lane_writes += 1;
                    } else {
                        estimated_fixed_writes += 1;
                    }
                }
                if direct_spec_eligible {
                    direct_spec_eligible = target.as_ref().is_some_and(|t| {
                        is_direct_spec_input(
                            source,
                            is_spec_prefix_limit,
                            input.indexing,
                            input.value_offset,
                            input.padding,
                            t,
                        )
                    });
                }
                if direct_single_round_exact {
                    direct_single_round_exact = direct_spec_eligible
                        && target.as_ref().is_some_and(|t| {
                            (!matches!(
                                source,
                                ValueSource::CopyTokenCount
                                    | ValueSource::CopyGeneration
                                    | ValueSource::CopyGrammarCount
                            ) || input.padding == 0)
                                && !(source == ValueSource::LiveRows
                                    && input.indexing == indexing::SCALAR
                                    && t.row != 1)
                        });
                }
            }

            inputs.push(CompiledInput {
                input_idx,
                name_arc: Arc::from(input.name.as_str()),
                source,
                is_spec_prefix_limit,
                is_audio_tensor: input.is_audio_tensor(),
                is_reserved_executor,
                is_grammar,
                fast_non_request,
                indexing: input.indexing,
                value_offset: input.value_offset,
                padding: input.padding,
                target,
            });
        }

        // Pre-sort resolved speculative entries by ascending base VA once so
        // disjoint waves stream in ascending VA order with zero runtime sort.
        let mut va_items: Vec<(u64, usize, VaOrderEntry)> = Vec::with_capacity(inputs.len() + 2);
        let mut order = 0usize;
        for (idx, compiled) in inputs.iter().enumerate() {
            if compiled.is_reserved_executor {
                continue;
            }
            if let Some(ref target) = compiled.target {
                va_items.push((target.base_va, order, VaOrderEntry::Input(idx)));
                order += 1;
            }
        }
        if let Some(ref seq) = submission_sequence {
            va_items.push((seq.base_va(), order, VaOrderEntry::SubmissionSequence));
            order += 1;
        }
        if let Some(ref frame) = frame_index {
            va_items.push((frame.base_va(), order, VaOrderEntry::FrameIndex));
        }
        va_items.sort_unstable_by_key(|&(va, ord, _)| (va, ord));
        let va_order: Vec<VaOrderEntry> = va_items.into_iter().map(|(_, _, entry)| entry).collect();

        let (
            direct_static_valid,
            direct_max_slots,
            direct_max_submission_rows,
            direct_has_page_table,
            direct_page_table_needs_len_check,
        ) = if direct_spec_eligible {
            compute_direct_va_caps(
                &va_order,
                &inputs,
                submission_sequence.as_ref(),
                frame_index.as_ref(),
            )
        } else {
            (false, 0, 0, false, false)
        };

        let alloc_refs: HashMap<&str, &Allocation> = alloc_map
            .iter()
            .map(|(&name, &(alloc, _))| (name, alloc))
            .collect();

        let direct_spec_extras = if direct_spec_eligible && direct_static_valid {
            DirectSpecExtras::compile(
                &va_order,
                &inputs,
                &buffer_map,
                &alloc_refs,
                binds_pending,
                submission_sequence.as_ref(),
                frame_index.as_ref(),
            )
            .map(Box::new)
        } else {
            None
        };

        let direct_prefill = if is_prefill || contract.kind == crate::contract::RESUME_OPERATION {
            DirectPrefillPlan::compile(
                contract,
                &inputs,
                &buffer_map,
                &alloc_refs,
                consumes_pending,
                prefill_row.as_ref(),
                submission_sequence.as_ref(),
                frame_index.as_ref(),
            )
            .map(Box::new)
        } else {
            None
        };

        let direct_zero_live = DirectZeroLivePlan::compile(
            contract,
            &inputs,
            prefill_row.as_ref(),
            submission_sequence.as_ref(),
            frame_index.as_ref(),
        )
        .map(Box::new);

        Self {
            graph_kind: contract.kind,
            state_rows_per_request: contract.state_rows_per_request,
            has_compiled_cache: cache.is_some(),
            device_prefix,
            consumes_pending,
            completion_frames,
            inputs,
            prefill_row,
            submission_sequence,
            frame_index,
            va_order,
            direct_spec_eligible,
            direct_static_valid,
            direct_max_slots,
            direct_max_submission_rows,
            direct_has_page_table,
            direct_page_table_needs_len_check,
            direct_single_round_exact,
            direct_spec_extras,
            direct_prefill,
            direct_zero_live,
            estimated_per_lane_writes,
            estimated_fixed_writes,
        }
    }

    #[must_use]
    #[inline]
    pub fn graph_kind(&self) -> u64 {
        self.graph_kind
    }

    /// Whether [`Self::stage_direct_speculative_va_ordered`] with a single
    /// lane and `padded_submission_rows = true` produces byte-identical writes
    /// to single-request [`super::plan_graph`] (`lanes = &[]`).
    ///
    /// Two contract shapes differ between the single-request and batched paths:
    /// - `CopyTokenCount | CopyGeneration | CopyGrammarCount` with nonzero
    ///   padding writes `[0, fill, ...]` on the single-request path versus
    ///   `[fill, ...]` on the batched path;
    /// - `LiveRows` (`SCALAR`) with `capacity > width` fills every element on
    ///   the single-request path versus one scalar word on the batched path.
    #[must_use]
    #[inline]
    pub fn direct_single_round_exact(&self) -> bool {
        self.direct_single_round_exact
    }

    #[must_use]
    #[inline]
    pub fn device_prefix(&self) -> bool {
        self.device_prefix
    }

    #[must_use]
    #[inline]
    pub fn consumes_pending(&self) -> bool {
        self.consumes_pending
    }

    #[must_use]
    #[inline]
    pub fn completion_frame(&self, seq: i64) -> usize {
        seq.rem_euclid(self.completion_frames) as usize
    }

    /// Pre-indexed equivalent of [`super::plan_graph_skip_resident_masks`]:
    /// produces byte-identical [`Planned`] writes, skips, grammar flags, and
    /// capacity refusals without per-round buffer/allocation/page-table scans.
    #[must_use]
    pub fn plan_graph_skip_resident_masks(
        &self,
        contract: &GraphContract,
        plan: &LoadPlan,
        ctx: &StageCtx,
        launch: usize,
        skip_unconstrained_grammar_slots: SlotMask,
    ) -> Planned {
        let mut out = Planned::default();
        let zero_live = is_zero_live_batch(ctx);
        let batched = !ctx.lanes.is_empty() || zero_live;
        let lane_cap = if zero_live { 0 } else { ctx.lanes.len().max(1) };
        out.writes.reserve(
            self.estimated_fixed_writes
                .saturating_add(self.estimated_per_lane_writes.saturating_mul(lane_cap)),
        );

        let mut cached_layout: Option<crate::stage::TokenLayout> = None;
        let grammar_on = ctx.grammar.is_some_and(|(_, on)| on);
        let mut grammar_names: Vec<String> = Vec::new();
        let mut grammar_writes: Vec<Option<(FrameWrite, &BufferBinding)>> = Vec::new();
        let mut grammar_has_mask = false;
        let mut grammar_has_flag = false;

        if grammar_on {
            for compiled in &self.inputs {
                if !compiled.is_grammar {
                    continue;
                }
                let input = &contract.inputs[compiled.input_idx];
                grammar_names.push(input.name.clone());
                let resolved = compiled.target.as_ref().and_then(|t| {
                    let buffer = &plan.buffers[t.buffer_idx];
                    let (row_offset, data) =
                        stage_with_layout(input, buffer, contract, ctx, &mut cached_layout)?;
                    let at = t.offset + row_offset;
                    Some((
                        FrameWrite {
                            launch,
                            buffer: input.name.clone(),
                            offset: at,
                            alloc: Some(t.device.clone()),
                            len: data.len(),
                            data: Some(data),
                            addr: t.alloc_va + at,
                            synchronous: false,
                            stream: None,
                        },
                        buffer,
                    ))
                });
                match compiled.source {
                    ValueSource::GrammarMask if resolved.is_some() => grammar_has_mask = true,
                    ValueSource::GrammarEnabled if resolved.is_some() => grammar_has_flag = true,
                    _ => {}
                }
                grammar_writes.push(resolved);
            }
        }
        let grammar_broken = grammar_on && grammar_writes.iter().any(Option::is_none);
        if grammar_broken {
            out.skipped.extend(grammar_names);
            out.grammar_skipped = true;
        } else if grammar_on {
            out.grammar_mask = grammar_has_mask;
            out.grammar_flag = grammar_has_flag;
        }

        let mut staged_grammar = grammar_writes.into_iter();
        for compiled in &self.inputs {
            let input = &contract.inputs[compiled.input_idx];
            if grammar_on && compiled.is_grammar {
                let write = staged_grammar.next().flatten();
                if !grammar_broken {
                    if let Some((write, buffer)) = write {
                        out.push_write_with_buffer(input, write, Some(buffer));
                    }
                }
                continue;
            }
            if compiled.is_reserved_executor {
                continue;
            }
            let Some(ref target) = compiled.target else {
                out.skipped.push(input.name.clone());
                continue;
            };

            if batched && compiled.indexing == indexing::REQUEST_ROW {
                if ctx.lanes.is_empty() {
                    continue;
                }
                let skip_resident_mask = skip_unconstrained_grammar_slots.any()
                    && compiled.source == ValueSource::GrammarMask
                    && compiled.value_offset == 0
                    && ctx.grammar.is_none()
                    && !ctx.compact_request_rows
                    && target.mask_row_valid;
                let saved_len = out.writes.len();
                let mut failed = false;

                // Fast hoisted per-lane encoders avoid per-lane StageCtx clones,
                // dtype_width parsing, shape product recomputation, and
                // cache.page_tables linear scans.
                if compiled.value_offset == 0
                    && matches!(target.width, 1 | 4 | 8)
                    && self.try_stage_compiled_request_row(
                        compiled,
                        target,
                        input,
                        contract,
                        ctx,
                        launch,
                        skip_resident_mask,
                        skip_unconstrained_grammar_slots,
                        &mut out.writes,
                        &mut failed,
                    )
                {
                    if failed {
                        out.writes.truncate(saved_len);
                        out.skipped.push(input.name.clone());
                    }
                    continue;
                }

                let buffer = &plan.buffers[target.buffer_idx];
                let mut lane_ctx = ctx.clone();
                for lane in ctx.lanes {
                    if skip_resident_mask
                        && skip_unconstrained_grammar_slots.contains_i64(lane.slot)
                    {
                        continue;
                    }
                    lane_ctx.lanes = std::slice::from_ref(lane);
                    lane_ctx.slot = lane.slot;
                    lane_ctx.generation = lane.generation;
                    match stage_with_layout(input, buffer, contract, &lane_ctx, &mut cached_layout)
                    {
                        Some((row_offset, data)) => {
                            let at = target.offset + row_offset;
                            out.writes.push(FrameWrite {
                                launch,
                                buffer: input.name.clone(),
                                offset: at,
                                alloc: Some(target.device.clone()),
                                len: data.len(),
                                data: Some(data),
                                addr: target.alloc_va + at,
                                synchronous: false,
                                stream: None,
                            });
                        }
                        None => {
                            failed = true;
                            break;
                        }
                    }
                }
                if failed {
                    out.writes.truncate(saved_len);
                    out.skipped.push(input.name.clone());
                }
                continue;
            }

            if skip_unconstrained_grammar_slots.any()
                && compiled.indexing == indexing::REQUEST_ROW
                && compiled.source == ValueSource::GrammarMask
                && compiled.value_offset == 0
                && ctx.grammar.is_none()
                && !ctx.compact_request_rows
                && target.mask_row_valid
                && skip_unconstrained_grammar_slots.contains_i64(ctx.slot)
            {
                continue;
            }

            if !batched {
                match try_stage_compiled_single_lane(
                    compiled,
                    target,
                    &input.name,
                    self.graph_kind,
                    self.state_rows_per_request,
                    self.has_compiled_cache,
                    ctx,
                    false,
                ) {
                    CompiledStageOutcome::Write {
                        row_offset,
                        payload,
                        check_packed_capacity,
                    } => {
                        let data = payload.into_bytes();
                        let at = target.offset + row_offset;
                        let write = FrameWrite {
                            launch,
                            buffer: input.name.clone(),
                            offset: at,
                            alloc: Some(target.device.clone()),
                            len: data.len(),
                            data: Some(data),
                            addr: target.alloc_va + at,
                            synchronous: false,
                            stream: None,
                        };
                        if check_packed_capacity {
                            out.push_write_with_buffer(
                                input,
                                write,
                                Some(&plan.buffers[target.buffer_idx]),
                            );
                        } else {
                            out.writes.push(write);
                        }
                        continue;
                    }
                    CompiledStageOutcome::Skip => {
                        out.skipped.push(input.name.clone());
                        continue;
                    }
                    CompiledStageOutcome::Fallback => {}
                }
            } else {
                if try_stage_compiled_non_request_row(
                    compiled, target, input, ctx, launch, batched, zero_live, &mut out,
                ) {
                    continue;
                }
                match try_stage_compiled_batched_packed_or_feature_slot(
                    compiled,
                    target,
                    self.graph_kind,
                    ctx,
                ) {
                    CompiledStageOutcome::Write {
                        row_offset,
                        payload,
                        check_packed_capacity,
                    } => {
                        let data = payload.into_bytes();
                        let at = target.offset + row_offset;
                        let write = FrameWrite {
                            launch,
                            buffer: input.name.clone(),
                            offset: at,
                            alloc: Some(target.device.clone()),
                            len: data.len(),
                            data: Some(data),
                            addr: target.alloc_va + at,
                            synchronous: false,
                            stream: None,
                        };
                        if check_packed_capacity {
                            out.push_write_with_buffer(
                                input,
                                write,
                                Some(&plan.buffers[target.buffer_idx]),
                            );
                        } else {
                            out.writes.push(write);
                        }
                        continue;
                    }
                    CompiledStageOutcome::Skip => {
                        out.skipped.push(input.name.clone());
                        continue;
                    }
                    CompiledStageOutcome::Fallback => {}
                }
            }

            let buffer = &plan.buffers[target.buffer_idx];
            match stage_with_layout(input, buffer, contract, ctx, &mut cached_layout) {
                Some((row_offset, data)) => {
                    let at = target.offset + row_offset;
                    let write = FrameWrite {
                        launch,
                        buffer: input.name.clone(),
                        offset: at,
                        alloc: Some(target.device.clone()),
                        len: data.len(),
                        data: Some(data),
                        addr: target.alloc_va + at,
                        synchronous: false,
                        stream: None,
                    };
                    out.push_write_with_buffer(input, write, Some(buffer));
                }
                None => out.skipped.push(input.name.clone()),
            }
        }

        if crate::contract::is_prefill_operation(self.graph_kind) || self.graph_kind == 12 {
            if let Some(ref t) = self.prefill_row {
                let data = (1i32).to_le_bytes().to_vec();
                out.writes.push(FrameWrite {
                    launch,
                    buffer: t.name.to_string(),
                    offset: t.offset,
                    alloc: Some(t.device.clone()),
                    len: data.len(),
                    data: Some(data),
                    addr: t.alloc_va + t.offset,
                    synchronous: false,
                    stream: None,
                });
            }
        }
        if let Some(ref t) = self.submission_sequence {
            let data = ctx.seq.to_le_bytes().to_vec();
            out.writes.push(FrameWrite {
                launch,
                buffer: t.name.to_string(),
                offset: t.offset,
                alloc: Some(t.device.clone()),
                len: data.len(),
                data: Some(data),
                addr: t.alloc_va + t.offset,
                synchronous: false,
                stream: None,
            });
        }
        if let Some(ref t) = self.frame_index {
            let data = (self.completion_frame(ctx.seq) as i32)
                .to_le_bytes()
                .to_vec();
            out.writes.push(FrameWrite {
                launch,
                buffer: t.name.to_string(),
                offset: t.offset,
                alloc: Some(t.device.clone()),
                len: data.len(),
                data: Some(data),
                addr: t.alloc_va + t.offset,
                synchronous: false,
                stream: None,
            });
        }

        out
    }

    /// Pre-compiled, uniform-aware single-lane staging for rank-local state
    /// transfers (`init*`, `restore*`, `snapshot*`).
    ///
    /// Materializing [`LocalPlanned::to_planned`] is byte-identical to
    /// [`super::plan_graph`] on every input, skip, grammar flag, and capacity
    /// refusal, while keeping large constant fills (`PromptHistogram` with
    /// empty prompt, unconstrained `GrammarMask`, `Copy*`) symbolic as
    /// [`LocalWritePayload::Uniform`] so multi-lane bursts pack them directly
    /// into one pre-seeded pinned slab without allocating or page-faulting
    /// `517 KiB` per lane.
    #[must_use]
    pub fn plan_local_state(
        &self,
        contract: &GraphContract,
        plan: &LoadPlan,
        ctx: &StageCtx,
    ) -> LocalPlanned {
        if !ctx.lanes.is_empty() || is_zero_live_batch(ctx) {
            return LocalPlanned::from_planned(self.plan_graph_skip_resident_masks(
                contract,
                plan,
                ctx,
                0,
                SlotMask::EMPTY,
            ));
        }

        let mut out = LocalPlanned::default();
        out.writes.reserve(
            self.estimated_fixed_writes
                .saturating_add(self.estimated_per_lane_writes),
        );

        let mut cached_layout: Option<crate::stage::TokenLayout> = None;
        let grammar_on = ctx.grammar.is_some_and(|(_, on)| on);
        let mut grammar_names: Vec<String> = Vec::new();
        let mut grammar_writes: Vec<Option<(LocalStageWrite, &BufferBinding)>> = Vec::new();
        let mut grammar_has_mask = false;
        let mut grammar_has_flag = false;

        if grammar_on {
            for compiled in &self.inputs {
                if !compiled.is_grammar {
                    continue;
                }
                let input = &contract.inputs[compiled.input_idx];
                grammar_names.push(input.name.clone());
                let resolved = compiled.target.as_ref().and_then(|t| {
                    let buffer = &plan.buffers[t.buffer_idx];
                    let (row_offset, data) =
                        stage_with_layout(input, buffer, contract, ctx, &mut cached_layout)?;
                    let at = t.offset + row_offset;
                    Some((
                        LocalStageWrite {
                            buffer: Arc::clone(&compiled.name_arc),
                            offset: at,
                            alloc: Some(Arc::clone(&t.device_arc)),
                            addr: t.alloc_va + at,
                            payload: LocalWritePayload::Bytes(data),
                        },
                        buffer,
                    ))
                });
                match compiled.source {
                    ValueSource::GrammarMask if resolved.is_some() => grammar_has_mask = true,
                    ValueSource::GrammarEnabled if resolved.is_some() => grammar_has_flag = true,
                    _ => {}
                }
                grammar_writes.push(resolved);
            }
        }
        let grammar_broken = grammar_on && grammar_writes.iter().any(Option::is_none);
        if grammar_broken {
            out.skipped.extend(grammar_names);
            out.grammar_skipped = true;
        } else if grammar_on {
            out.grammar_mask = grammar_has_mask;
            out.grammar_flag = grammar_has_flag;
        }

        let mut staged_grammar = grammar_writes.into_iter();
        for compiled in &self.inputs {
            let input = &contract.inputs[compiled.input_idx];
            if grammar_on && compiled.is_grammar {
                let write = staged_grammar.next().flatten();
                if !grammar_broken {
                    if let Some((write, buffer)) = write {
                        out.push_write_with_buffer(input, write, Some(buffer));
                    }
                }
                continue;
            }
            if compiled.is_reserved_executor {
                continue;
            }
            let Some(ref target) = compiled.target else {
                out.skipped.push(input.name.clone());
                continue;
            };
            match try_stage_compiled_single_lane(
                compiled,
                target,
                &input.name,
                self.graph_kind,
                self.state_rows_per_request,
                self.has_compiled_cache,
                ctx,
                true,
            ) {
                CompiledStageOutcome::Write {
                    row_offset,
                    payload,
                    check_packed_capacity,
                } => {
                    let at = target.offset + row_offset;
                    let write = LocalStageWrite {
                        buffer: Arc::clone(&compiled.name_arc),
                        offset: at,
                        alloc: Some(Arc::clone(&target.device_arc)),
                        addr: target.alloc_va + at,
                        payload,
                    };
                    if check_packed_capacity {
                        out.push_write_with_buffer(
                            input,
                            write,
                            Some(&plan.buffers[target.buffer_idx]),
                        );
                    } else {
                        out.writes.push(write);
                    }
                    continue;
                }
                CompiledStageOutcome::Skip => {
                    out.skipped.push(input.name.clone());
                    continue;
                }
                CompiledStageOutcome::Fallback => {}
            }
            let buffer = &plan.buffers[target.buffer_idx];
            match stage_with_layout(input, buffer, contract, ctx, &mut cached_layout) {
                Some((row_offset, data)) => {
                    let at = target.offset + row_offset;
                    out.push_write_with_buffer(
                        input,
                        LocalStageWrite {
                            buffer: Arc::clone(&compiled.name_arc),
                            offset: at,
                            alloc: Some(Arc::clone(&target.device_arc)),
                            addr: target.alloc_va + at,
                            payload: LocalWritePayload::Bytes(data),
                        },
                        Some(buffer),
                    );
                }
                None => out.skipped.push(input.name.clone()),
            }
        }

        if crate::contract::is_prefill_operation(self.graph_kind) || self.graph_kind == 12 {
            if let Some(ref t) = self.prefill_row {
                out.writes.push(LocalStageWrite {
                    buffer: Arc::clone(&t.name_arc),
                    offset: t.offset,
                    alloc: Some(Arc::clone(&t.device_arc)),
                    addr: t.alloc_va + t.offset,
                    payload: LocalWritePayload::inline(&1i32.to_le_bytes()),
                });
            }
        }
        if let Some(ref t) = self.submission_sequence {
            out.writes.push(LocalStageWrite {
                buffer: Arc::clone(&t.name_arc),
                offset: t.offset,
                alloc: Some(Arc::clone(&t.device_arc)),
                addr: t.alloc_va + t.offset,
                payload: LocalWritePayload::inline(&ctx.seq.to_le_bytes()),
            });
        }
        if let Some(ref t) = self.frame_index {
            out.writes.push(LocalStageWrite {
                buffer: Arc::clone(&t.name_arc),
                offset: t.offset,
                alloc: Some(Arc::clone(&t.device_arc)),
                addr: t.alloc_va + t.offset,
                payload: LocalWritePayload::inline(
                    &(self.completion_frame(ctx.seq) as i32).to_le_bytes(),
                ),
            });
        }

        out
    }

    #[allow(clippy::too_many_arguments)]
    fn try_stage_compiled_request_row(
        &self,
        compiled: &CompiledInput,
        target: &CompiledTarget,
        input: &ContractInput,
        contract: &GraphContract,
        ctx: &StageCtx,
        launch: usize,
        skip_resident_mask: bool,
        skip_unconstrained_grammar_slots: SlotMask,
        out_writes: &mut Vec<FrameWrite>,
        failed: &mut bool,
    ) -> bool {
        let page_offset = if compiled.source != ValueSource::PageTable
            || self.has_compiled_cache
            || ctx.cache.is_none()
        {
            target.page_offset
        } else {
            ctx.cache
                .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input.name))
                .map_or(0, |t| t.page_offset as usize)
        };
        try_stage_batched_request_row_direct(
            compiled.source,
            compiled.padding,
            &input.name,
            &target.device,
            target.offset,
            target.alloc_va,
            target.capacity,
            target.width,
            target.row,
            target.row_bytes,
            page_offset,
            contract,
            ctx,
            launch,
            skip_resident_mask,
            skip_unconstrained_grammar_slots,
            out_writes,
            failed,
        )
    }

    /// Stream every write of a batched speculative launch directly to `sink`
    /// in strictly ascending, pairwise-disjoint, non-wrapping device-VA order,
    /// using only `scratch` for serialized bytes and zero per-write heap
    /// allocations (`FrameWrite`, `String`, `Vec<u8>`).
    ///
    /// Pre-validates all lane slots, capacities, and buffer-level disjointness
    /// before calling `sink` even once; returns [`DirectStageOutcome::Fallback`]
    /// for any unresolved input, capacity refusal, grammar-enabled launch, or
    /// potentially overlapping buffer layout so callers fall back to
    /// [`Self::plan_graph_skip_resident_masks`] with identical error reporting.
    pub fn stage_direct_speculative_va_ordered<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        scratch: &mut Vec<u8>,
        sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        self.stage_direct_speculative_va_ordered_with_overrides(
            contract,
            ctx,
            DirectSpecOverrides::default(),
            scratch,
            sink,
        )
    }

    /// Stream every write of a batched speculative launch—plus any optional
    /// per-slot `sampling_grammar_mask` and one-shot `request_pending_token`
    /// seed overrides—directly to `sink` in strictly ascending,
    /// pairwise-disjoint, non-wrapping device-VA order.
    pub fn stage_direct_speculative_va_ordered_with_overrides<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        overrides: DirectSpecOverrides<'_>,
        scratch: &mut Vec<u8>,
        sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        let mut closure_sink = ClosureSpecSink(sink);
        self.stage_direct_speculative_va_ordered_with_sink(
            contract,
            ctx,
            overrides,
            scratch,
            &mut closure_sink,
        )
    }

    /// Resolved device base VA of `request_pending_token` when this prefill
    /// graph emits per-lane sampler sentinel writes on direct staging.
    #[must_use]
    #[inline]
    pub fn pending_token_sentinel_va(&self) -> Option<u64> {
        self.direct_prefill
            .as_deref()
            .and_then(DirectPrefillPlan::pending_token_sentinel_va)
    }

    /// Stream every write of a batched packed prefill launch directly to `sink`
    /// in strictly ascending, pairwise-disjoint, non-wrapping device-VA order,
    /// avoiding intermediate `Frame` / `FrameWrite` / `String` / `Vec<u8>`
    /// allocations.
    pub fn stage_direct_packed_prefill_va_ordered<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
        scratch: &mut Vec<u8>,
        sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        self.stage_direct_packed_prefill_va_ordered_with_grammar(
            contract,
            ctx,
            emit_pending_sentinel,
            SlotMask::EMPTY,
            None,
            scratch,
            sink,
        )
    }

    /// Stream every write of a batched packed prefill or batched resume launch
    /// directly to `sink` in strictly ascending, pairwise-disjoint,
    /// non-wrapping device-VA order, optionally streaming caller-supplied
    /// per-lane `sampling_grammar_mask` rows inline without intermediate
    /// `FrameWrite` / `Vec<u8>` allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_direct_packed_prefill_va_ordered_with_grammar<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
        skip_grammar_slots: SlotMask,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        scratch: &mut Vec<u8>,
        sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        let mut closure_sink = ClosureSpecSink(sink);
        self.stage_direct_packed_prefill_va_ordered_with_grammar_and_sink(
            contract,
            ctx,
            emit_pending_sentinel,
            skip_grammar_slots,
            grammar_override,
            scratch,
            &mut closure_sink,
        )
    }

    /// Table-skip-aware counterpart to
    /// [`Self::stage_direct_packed_prefill_va_ordered_with_grammar`], streaming
    /// writes into a [`super::DirectSpecSink`] so resident uniform `REQUEST_ROW`
    /// tables (`sampling_grammar_mask`, `copy_*`) and canonical
    /// `request_state_rows` skip in O(1) without per-lane emission.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_direct_packed_prefill_va_ordered_with_grammar_and_sink<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
        skip_grammar_slots: SlotMask,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        scratch: &mut Vec<u8>,
        sink: &mut impl super::DirectSpecSink<E>,
    ) -> Result<DirectStageOutcome, E> {
        let Some(ref plan) = self.direct_prefill else {
            return Ok(DirectStageOutcome::Fallback);
        };
        plan.stage_batched(
            contract,
            &self.inputs,
            self.state_rows_per_request,
            self.completion_frame(ctx.seq),
            self.prefill_row.as_ref(),
            self.submission_sequence.as_ref(),
            self.frame_index.as_ref(),
            ctx,
            emit_pending_sentinel,
            skip_grammar_slots,
            grammar_override,
            scratch,
            sink,
        )
    }

    /// O(1), zero-allocation check proving that a single-request (`ctx.lanes`
    /// empty, `ctx.grammar` `None`) prefill launch for `ctx` cannot fail
    /// staging (zero skipped required inputs and zero `PACKED_TOKEN` capacity
    /// refusals).
    ///
    /// Returns `false` for non-prefill or non-direct graphs and any bounds
    /// mismatch so callers fall back to eager staging fail-closed.
    #[must_use]
    #[inline]
    pub fn can_stage_single_prefill_infallibly(
        &self,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
    ) -> bool {
        self.direct_prefill
            .as_deref()
            .is_some_and(|plan| plan.can_stage_single_infallibly(ctx, emit_pending_sentinel))
    }

    /// Whether this graph's [`DirectPrefillPlan`] binds a `PageTable` input.
    #[must_use]
    #[inline]
    pub fn direct_prefill_has_page_table(&self) -> bool {
        self.direct_prefill
            .as_deref()
            .is_some_and(DirectPrefillPlan::has_page_table)
    }

    /// O(1), zero-allocation counterpart to
    /// [`Self::stage_direct_single_prefill_va_ordered`] returning the exact
    /// staged payload byte count iff [`Self::can_stage_single_prefill_infallibly`]
    /// holds, allowing ladder admission to skip allocating intermediate
    /// `FrameWrite` buffers for direct-eligible text prefill rungs.
    #[must_use]
    #[inline]
    pub fn direct_single_prefill_bytes_infallibly(
        &self,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
    ) -> Option<usize> {
        self.direct_prefill.as_deref().and_then(|plan| {
            plan.single_staged_bytes_infallibly(
                &self.inputs,
                self.prefill_row.as_ref(),
                self.submission_sequence.as_ref(),
                self.frame_index.as_ref(),
                ctx,
                emit_pending_sentinel,
            )
        })
    }

    /// Stream every write of a single-request prefill launch (`ctx.lanes`
    /// empty, e.g. DP-EP heterogeneous upcast prefill) directly to `sink` in
    /// strictly ascending, pairwise-disjoint, non-wrapping device-VA order.
    pub fn stage_direct_single_prefill_va_ordered<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
        scratch: &mut Vec<u8>,
        sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        self.stage_direct_single_prefill_va_ordered_with_grammar(
            contract,
            ctx,
            emit_pending_sentinel,
            None,
            scratch,
            sink,
        )
    }

    /// Grammar-aware counterpart to [`Self::stage_direct_single_prefill_va_ordered`]:
    /// streams an optional caller-supplied `sampling_grammar_mask` override
    /// (and/or active `ctx.grammar` mask + `GrammarEnabled` flag) inline in
    /// ascending VA order without intermediate `FrameWrite` / `Vec<u8>`
    /// allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_direct_single_prefill_va_ordered_with_grammar<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        scratch: &mut Vec<u8>,
        sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        let mut closure_sink = ClosureSpecSink(sink);
        self.stage_direct_single_prefill_va_ordered_with_grammar_and_sink(
            contract,
            ctx,
            emit_pending_sentinel,
            grammar_override,
            scratch,
            &mut closure_sink,
        )
    }

    /// Table-skip-aware counterpart to
    /// [`Self::stage_direct_single_prefill_va_ordered_with_grammar`], streaming
    /// writes into a [`super::DirectSpecSink`].
    #[allow(clippy::too_many_arguments)]
    pub fn stage_direct_single_prefill_va_ordered_with_grammar_and_sink<E>(
        &self,
        contract: &GraphContract,
        ctx: &StageCtx,
        emit_pending_sentinel: bool,
        grammar_override: Option<DirectGrammarOverride<'_>>,
        scratch: &mut Vec<u8>,
        sink: &mut impl super::DirectSpecSink<E>,
    ) -> Result<DirectStageOutcome, E> {
        let Some(ref plan) = self.direct_prefill else {
            return Ok(DirectStageOutcome::Fallback);
        };
        plan.stage_single(
            contract,
            &self.inputs,
            self.state_rows_per_request,
            self.completion_frame(ctx.seq),
            self.prefill_row.as_ref(),
            self.submission_sequence.as_ref(),
            self.frame_index.as_ref(),
            ctx,
            emit_pending_sentinel,
            grammar_override,
            scratch,
            sink,
        )
    }

    /// Stream every write of a zero-live DP-EP participant launch (`lanes == []`,
    /// `padded_submission_rows == true`, `slot < 0`) directly to `sink` in
    /// strictly ascending, pairwise-disjoint, non-wrapping device-VA order.
    pub fn stage_direct_zero_live_va_ordered<E>(
        &self,
        contract: &GraphContract,
        concurrency: u64,
        seq: i64,
        scratch: &mut Vec<u8>,
        sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        let Some(ref plan) = self.direct_zero_live else {
            return Ok(DirectStageOutcome::Fallback);
        };
        plan.stage_zero_live(
            contract,
            &self.inputs,
            self.completion_frame(seq),
            self.prefill_row.as_ref(),
            self.submission_sequence.as_ref(),
            self.frame_index.as_ref(),
            concurrency,
            seq,
            scratch,
            sink,
        )
    }
}

fn classify_fast_non_request(
    input: &ContractInput,
    source: ValueSource,
    is_spec_prefix_limit: bool,
    is_prefill: bool,
    target: &CompiledTarget,
) -> FastNonRequest {
    if input.indexing == indexing::PACKED_TOKEN && target.width > 0 {
        return FastNonRequest::ZeroLivePackedToken;
    }
    if input.value_offset != 0 || input.is_audio_tensor() {
        return FastNonRequest::None;
    }
    match input.indexing {
        indexing::SUBMISSION_ROW if target.row == 1 => {
            if source == ValueSource::GrammarEnabled && matches!(target.width, 1 | 4 | 8) {
                return FastNonRequest::GrammarEnabledSub;
            }
            if !matches!(target.width, 4 | 8) {
                return FastNonRequest::None;
            }
            if is_spec_prefix_limit {
                return FastNonRequest::BatchedSubScalar(BatchedSubScalar::SpecPrefixLimit);
            }
            match source {
                ValueSource::RequestSlot => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::RequestSlot)
                }
                ValueSource::RequestGeneration => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::RequestGeneration)
                }
                ValueSource::LiveStateRow => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::LiveStateRow)
                }
                ValueSource::SampleEnabled => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::SampleEnabled)
                }
                ValueSource::ConsumedTokens | ValueSource::SnapshotConsumedTokens => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::ConsumedTokens)
                }
                ValueSource::QueryLength => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::QueryLength)
                }
                ValueSource::PendingToken => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::PendingToken)
                }
                ValueSource::SamplingSeed => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::SamplingSeed)
                }
                ValueSource::SamplingTopK => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::SamplingTopK)
                }
                ValueSource::PromptToken | ValueSource::PromptAndPendingToken if !is_prefill => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::PromptPendingDecode)
                }
                ValueSource::ImageFeatureSlot => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::ImageFeatureSlot)
                }
                ValueSource::EosCount => {
                    FastNonRequest::BatchedSubScalar(BatchedSubScalar::EosCount)
                }
                _ => FastNonRequest::None,
            }
        }
        indexing::SCALAR => {
            if source == ValueSource::LiveRows
                && matches!(target.width, 4 | 8)
                && target.width <= target.capacity
            {
                FastNonRequest::LiveRows
            } else if source == ValueSource::GrammarEnabled
                && matches!(target.width, 1 | 4 | 8)
                && target.row_bytes.is_some()
            {
                FastNonRequest::GrammarEnabledScalar
            } else {
                FastNonRequest::None
            }
        }
        _ => FastNonRequest::None,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn try_stage_compiled_non_request_row(
    compiled: &CompiledInput,
    target: &CompiledTarget,
    input: &ContractInput,
    ctx: &StageCtx,
    launch: usize,
    batched: bool,
    zero_live: bool,
    out: &mut Planned,
) -> bool {
    let data = match compiled.fast_non_request {
        FastNonRequest::None => return false,
        FastNonRequest::ZeroLivePackedToken => {
            if !zero_live {
                return false;
            }
            Some(Vec::new())
        }
        FastNonRequest::LiveRows => {
            if !batched {
                return false;
            }
            let v = ctx.lanes.len() as i64;
            Some(if target.width == 8 {
                v.to_le_bytes().to_vec()
            } else {
                (v as i32).to_le_bytes().to_vec()
            })
        }
        FastNonRequest::GrammarEnabledScalar => {
            let Some(elems) = usize::try_from(target.row).ok() else {
                return false;
            };
            let Some(bytes) =
                encode_unconstrained_grammar_enabled_bytes(target.width, elems, compiled.padding)
            else {
                return false;
            };
            Some(bytes)
        }
        FastNonRequest::GrammarEnabledSub => {
            let count = if !batched || ctx.padded_submission_rows {
                ctx.concurrency.max(1)
            } else {
                ctx.lanes.len() as u64
            };
            let total_elems = if batched {
                count.max(ctx.lanes.len() as u64)
            } else {
                count
            };
            let Some(nbytes) = total_elems.checked_mul(target.width) else {
                return false;
            };
            if batched && ctx.padded_submission_rows && nbytes > target.capacity {
                None
            } else {
                let Some(n) = usize::try_from(total_elems).ok() else {
                    return false;
                };
                let Some(bytes) =
                    encode_unconstrained_grammar_enabled_bytes(target.width, n, compiled.padding)
                else {
                    return false;
                };
                Some(bytes)
            }
        }
        FastNonRequest::BatchedSubScalar(kind) => {
            if !batched {
                return false;
            }
            let width = target.width;
            let live_n = ctx.lanes.len();
            let Some(live_bytes) = (live_n as u64).checked_mul(width) else {
                return false;
            };
            if live_bytes > target.capacity {
                if kind == BatchedSubScalar::EosCount {
                    // `EosCount` is not in `per_lane`, so overflow falls back
                    // to single-request `row_values` rather than skipping.
                    return false;
                }
                None
            } else {
                let count = if ctx.padded_submission_rows {
                    ctx.concurrency.max(1)
                } else {
                    live_n as u64
                };
                let out_rows = if count > live_n as u64 {
                    let Some(n) = usize::try_from(count).ok() else {
                        return false;
                    };
                    n
                } else {
                    live_n
                };
                let Some(out_bytes) = (out_rows as u64).checked_mul(width) else {
                    return false;
                };
                if ctx.padded_submission_rows && out_bytes > target.capacity {
                    None
                } else {
                    let feature_slot = ctx.feature_slot;
                    let Some(bytes) = encode_submission_scalar_bytes(
                        width,
                        ctx.lanes,
                        out_rows,
                        compiled.padding,
                        |l| match kind {
                            BatchedSubScalar::SpecPrefixLimit | BatchedSubScalar::QueryLength => {
                                l.tokens.len() as i64
                            }
                            BatchedSubScalar::RequestSlot => l.slot,
                            BatchedSubScalar::RequestGeneration => l.generation,
                            BatchedSubScalar::LiveStateRow => l.state_slot,
                            BatchedSubScalar::SampleEnabled => i64::from(l.sample),
                            BatchedSubScalar::ConsumedTokens => l.consumed,
                            BatchedSubScalar::PendingToken
                            | BatchedSubScalar::PromptPendingDecode => l.pending,
                            BatchedSubScalar::SamplingSeed => l.seed as i64,
                            BatchedSubScalar::SamplingTopK => i64::from(admission_top_k(l.top_k)),
                            BatchedSubScalar::ImageFeatureSlot => feature_slot,
                            BatchedSubScalar::EosCount => l.eos_count as i64,
                        },
                    ) else {
                        return false;
                    };
                    Some(bytes)
                }
            }
        }
    };

    match data {
        Some(bytes) => {
            out.writes.push(FrameWrite {
                launch,
                buffer: input.name.clone(),
                offset: target.offset,
                alloc: Some(target.device.clone()),
                len: bytes.len(),
                data: Some(bytes),
                addr: target.alloc_va + target.offset,
                synchronous: false,
                stream: None,
            });
        }
        None => out.skipped.push(input.name.clone()),
    }
    true
}

fn is_direct_spec_input(
    source: ValueSource,
    is_spec_prefix_limit: bool,
    indexing_mode: u64,
    value_offset: i64,
    padding: i64,
    target: &CompiledTarget,
) -> bool {
    use ValueSource::*;
    if value_offset != 0 || !matches!(target.width, 1 | 4 | 8) || target.row_bytes.is_none() {
        return false;
    }
    match indexing_mode {
        indexing::REQUEST_ROW => match source {
            GrammarMask | CopyTokenIds | CopyConsumedTokens | CopyGrammarMask => true,
            CopyTokenCount | CopyGeneration | CopyGrammarCount => matches!(padding, 0 | -1),
            LiveStateRows => target.width == 8,
            PageTable => target.width == 4,
            _ => false,
        },
        indexing::SUBMISSION_ROW => {
            if target.row != 1 {
                return false;
            }
            if is_spec_prefix_limit {
                return matches!(target.width, 4 | 8);
            }
            match source {
                RequestSlot
                | RequestGeneration
                | LiveStateRow
                | SampleEnabled
                | ConsumedTokens
                | SnapshotConsumedTokens
                | QueryLength
                | PendingToken
                | SamplingSeed
                | SamplingTopK => matches!(target.width, 4 | 8),
                GrammarEnabled => true,
                _ => false,
            }
        }
        indexing::SCALAR => match source {
            LiveRows => matches!(target.width, 4 | 8),
            GrammarEnabled => true,
            _ => false,
        },
        _ => false,
    }
}

fn compute_direct_va_caps(
    va_order: &[VaOrderEntry],
    inputs: &[CompiledInput],
    submission_sequence: Option<&CompiledScalarTarget>,
    frame_index: Option<&CompiledScalarTarget>,
) -> (bool, u64, usize, bool, bool) {
    let mut bases = Vec::with_capacity(va_order.len());
    for &entry in va_order {
        let base = match entry {
            VaOrderEntry::SubmissionSequence => {
                let Some(t) = submission_sequence else {
                    continue;
                };
                t.alloc_va.checked_add(t.offset)
            }
            VaOrderEntry::FrameIndex => {
                let Some(t) = frame_index else {
                    continue;
                };
                t.alloc_va.checked_add(t.offset)
            }
            VaOrderEntry::Input(idx) => {
                let Some(ref t) = inputs[idx].target else {
                    return (false, 0, 0, false, false);
                };
                t.alloc_va.checked_add(t.offset)
            }
        };
        let Some(base) = base else {
            return (false, 0, 0, false, false);
        };
        bases.push((entry, base));
    }

    let mut max_slots = u64::MAX;
    let mut max_sub_rows = usize::MAX;
    let mut has_page_table = false;
    let mut page_table_needs_len_check = false;

    for i in 0..bases.len() {
        let (entry, base) = bases[i];
        let avail = if i + 1 < bases.len() {
            let Some(diff) = bases[i + 1].1.checked_sub(base) else {
                return (false, 0, 0, false, false);
            };
            diff
        } else {
            u64::MAX - base
        };

        match entry {
            VaOrderEntry::SubmissionSequence => {
                if 8 > avail {
                    return (false, 0, 0, false, false);
                }
            }
            VaOrderEntry::FrameIndex => {
                if 4 > avail {
                    return (false, 0, 0, false, false);
                }
            }
            VaOrderEntry::Input(idx) => {
                let compiled = &inputs[idx];
                let Some(ref target) = compiled.target else {
                    return (false, 0, 0, false, false);
                };
                let Some(row_bytes) = target.row_bytes else {
                    return (false, 0, 0, false, false);
                };
                if row_bytes == 0 {
                    return (false, 0, 0, false, false);
                }
                match compiled.indexing {
                    indexing::REQUEST_ROW => {
                        if compiled.source == ValueSource::PageTable {
                            has_page_table = true;
                            if target
                                .row
                                .checked_mul(4)
                                .is_none_or(|nb| nb > target.capacity)
                            {
                                page_table_needs_len_check = true;
                            }
                        } else if row_bytes > target.capacity {
                            return (false, 0, 0, false, false);
                        }
                        max_slots = max_slots.min(avail / row_bytes);
                    }
                    indexing::SUBMISSION_ROW => {
                        let cap_rows = target.capacity.min(avail) / row_bytes;
                        max_sub_rows =
                            max_sub_rows.min(usize::try_from(cap_rows).unwrap_or(usize::MAX));
                    }
                    indexing::SCALAR => {
                        let span = if compiled.source == ValueSource::LiveRows {
                            target.width
                        } else {
                            row_bytes
                        };
                        if span > target.capacity || span > avail {
                            return (false, 0, 0, false, false);
                        }
                    }
                    _ => return (false, 0, 0, false, false),
                }
            }
        }
    }

    (
        true,
        max_slots,
        max_sub_rows,
        has_page_table,
        page_table_needs_len_check,
    )
}

#[inline]
pub(super) fn write_submission_scalars(
    scratch: &mut Vec<u8>,
    width: u64,
    lanes: &[super::Lane<'_>],
    out_submission_rows: usize,
    padding: i64,
    mut value_of: impl FnMut(&super::Lane<'_>) -> i64,
) {
    let w = width as usize;
    let nbytes = out_submission_rows * w;
    let live_n = lanes.len().min(out_submission_rows);
    let live_bytes = live_n * w;
    if scratch.len() < nbytes {
        scratch.resize(nbytes, 0);
    } else {
        scratch.truncate(nbytes);
    }
    let (live_dst, pad_dst) = scratch[..nbytes].split_at_mut(live_bytes);
    match width {
        8 => {
            for (dst, lane) in live_dst.chunks_exact_mut(8).zip(&lanes[..live_n]) {
                dst.copy_from_slice(&value_of(lane).to_le_bytes());
            }
            if !pad_dst.is_empty() {
                match padding {
                    0 => pad_dst.fill(0x00),
                    -1 => pad_dst.fill(0xFF),
                    p => {
                        let pad_bytes = p.to_le_bytes();
                        for dst in pad_dst.chunks_exact_mut(8) {
                            dst.copy_from_slice(&pad_bytes);
                        }
                    }
                }
            }
        }
        4 => {
            for (dst, lane) in live_dst.chunks_exact_mut(4).zip(&lanes[..live_n]) {
                dst.copy_from_slice(&(value_of(lane) as i32).to_le_bytes());
            }
            if !pad_dst.is_empty() {
                match padding {
                    0 => pad_dst.fill(0x00),
                    -1 => pad_dst.fill(0xFF),
                    p => {
                        let pad_bytes = (p as i32).to_le_bytes();
                        for dst in pad_dst.chunks_exact_mut(4) {
                            dst.copy_from_slice(&pad_bytes);
                        }
                    }
                }
            }
        }
        1 => {
            for (dst, lane) in live_dst.iter_mut().zip(&lanes[..live_n]) {
                *dst = value_of(lane) as u8;
            }
            if !pad_dst.is_empty() {
                pad_dst.fill(padding as u8);
            }
        }
        _ => unreachable!("validated width 1|4|8"),
    }
}

#[inline]
pub(super) fn push_scalar_le(dst: &mut Vec<u8>, width: u64, value: i64) {
    match width {
        8 => dst.extend_from_slice(&value.to_le_bytes()),
        4 => dst.extend_from_slice(&(value as i32).to_le_bytes()),
        1 => dst.push(value as u8),
        _ => unreachable!("validated width 1|4|8"),
    }
}

#[cfg(test)]
mod tests;
