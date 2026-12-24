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
mod tests {
    use super::*;
    use crate::contract::{CacheContract, PageTableView};
    use crate::stage::Sampling;
    use crate::stage_contract::{plan_graph_skip_resident_masks, Lane};
    use std::collections::BTreeMap;

    fn make_spec_fixture(
        abi6: bool,
        overlapping: bool,
    ) -> (GraphContract, LoadPlan, CacheContract) {
        let mut buffers = Vec::new();
        let mut off = 0x1000u64;
        let mut add = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
            let cur = off;
            buffers.push(BufferBinding {
                name: name.to_string(),
                capacity: cap,
                dtype: dtype.to_string(),
                shape,
                device: Some("device-0".to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
            off = if overlapping && name == "row_generations" {
                cur + 8
            } else {
                (cur + cap.max(64) + 63) & !63
            };
        };
        let conc = 8u64;
        add("row_slot_ids", "int32", vec![conc], conc * 4);
        add("row_generations", "int64", vec![conc], conc * 8);
        add("live_rows", "int32", vec![1], 4);
        add("sample_enabled", "int32", vec![conc], conc * 4);
        if abi6 {
            add(
                crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER,
                "int32",
                vec![conc],
                conc * 4,
            );
        } else {
            add("query_lengths", "int32", vec![conc], conc * 4);
            add("sampling_grammar_enabled", "int32", vec![conc], conc * 4);
            add("copy_token_ids", "int32", vec![conc, 4], conc * 16);
            add("copy_token_count", "int32", vec![conc, 1], conc * 4);
            add("copy_expected_consumed", "int64", vec![conc, 4], conc * 32);
            add("copy_generation", "int64", vec![conc, 1], conc * 8);
            add("copy_grammar_mask", "int32", vec![conc, 16], conc * 64);
            add("copy_grammar_mask_count", "int32", vec![conc, 1], conc * 4);
            add("draft_page_tables", "int32", vec![conc, 16], conc * 64);
        }
        add("request_state_rows", "int64", vec![conc, 8], conc * 64);
        add("page_tables", "int32", vec![conc, 16], conc * 64);
        add("sampling_grammar_mask", "int32", vec![conc, 16], conc * 64);
        add(
            "completion_records",
            "int64",
            vec![2, conc, 32],
            2 * conc * 32 * 8,
        );
        add("submission_sequence", "int64", vec![1], 8);
        add("frame_index", "int32", vec![1], 4);

        let mut inputs = vec![
            ContractInput {
                name: "row_slot_ids".into(),
                source: 2,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "row_generations".into(),
                source: 3,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "live_rows".into(),
                source: 4,
                indexing: indexing::SCALAR,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "sample_enabled".into(),
                source: 6,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "request_state_rows".into(),
                source: 15,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            },
            ContractInput {
                name: "page_tables".into(),
                source: 14,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
            ContractInput {
                name: "sampling_grammar_mask".into(),
                source: 29,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            },
        ];
        if abi6 {
            inputs.push(ContractInput {
                name: crate::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER.into(),
                source: crate::contract::SPECULATIVE_PREFIX_LIMIT,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
        } else {
            inputs.push(ContractInput {
                name: "query_lengths".into(),
                source: 5,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
            inputs.push(ContractInput {
                name: "sampling_grammar_enabled".into(),
                source: 30,
                indexing: indexing::SUBMISSION_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            });
            inputs.push(ContractInput {
                name: "draft_page_tables".into(),
                source: 14,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            });
            inputs.push(ContractInput {
                name: "copy_token_ids".into(),
                source: 31,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            });
            inputs.push(ContractInput {
                name: "copy_token_count".into(),
                source: 32,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
            inputs.push(ContractInput {
                name: "copy_expected_consumed".into(),
                source: 33,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            });
            inputs.push(ContractInput {
                name: "copy_generation".into(),
                source: 34,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
            inputs.push(ContractInput {
                name: "copy_grammar_mask".into(),
                source: 35,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: -1,
                tensor: None,
            });
            inputs.push(ContractInput {
                name: "copy_grammar_mask_count".into(),
                source: 36,
                indexing: indexing::REQUEST_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            });
        }

        let contract = GraphContract {
            name: if abi6 {
                "packed-speculative8x8-drafts7-tokens32".into()
            } else {
                "speculative8x4".into()
            },
            kind: SPECULATIVE_KIND,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
            pending_token: if abi6 {
                Some("request_pending_token".into())
            } else {
                None
            },
            inputs,
        };
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "device-0".into(),
                va: 0x10_0000_0000,
                size: (off + 4096) & !4095,
                declared: (off + 4096) & !4095,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency: conc,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let cache = CacheContract {
            page_tokens: 16,
            regions: if abi6 { 1 } else { 2 },
            page_tables: vec![
                PageTableView {
                    buffer: "page_tables".into(),
                    page_offset: 0,
                },
                PageTableView {
                    buffer: "draft_page_tables".into(),
                    page_offset: 1,
                },
            ],
        };
        (contract, plan, cache)
    }

    fn make_ctx<'a>(
        lanes: &'a [Lane<'a>],
        cache: &'a CacheContract,
        sampling: &'a Sampling,
        concurrency: u64,
        seq: i64,
    ) -> StageCtx<'a> {
        StageCtx {
            slot: 0,
            generation: 1,
            seq,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: -1,
            pages: &[],
            state_slot: 1,
            execution_rows: 8,
            snapshot_slot: 2,
            prefix_slot: 1,
            concurrency,
            lanes,
            compact_request_rows: false,
            padded_submission_rows: true,
            cache: Some(cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: 0,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling,
            max_new_tokens: 64,
            eos_ids: &[],
            eos_count: 0,
            sample: true,
            grammar: None,
        }
    }

    #[test]
    fn compiled_plan_and_direct_stream_match_uncompiled_on_abi6_abi4_and_permuted_slots() {
        let sampling = Sampling::default();
        let toks4 = [0u32; 4];
        let toks8 = [0u32; 8];
        let p0 = [11i32]; // 1 page -> draft_page_tables has 0-byte slice (must not fail!)
        let p1 = [21i32, 22, 23];
        let p2 = [31i32, 32];
        let p3 = [41i32, 42, 43, 44];
        let lanes = [
            Lane {
                slot: 5,
                generation: 10,
                consumed: 16,
                pending: -1,
                tokens: &toks8,
                pages: &p0,
                state_slot: 41,
                seed: 1,
                top_k: -1,
                sample: true,
                eos_count: 0,
            },
            Lane {
                slot: 1,
                generation: 20,
                consumed: 32,
                pending: -1,
                tokens: &toks4,
                pages: &p1,
                state_slot: 9,
                seed: 2,
                top_k: 40,
                sample: true,
                eos_count: 0,
            },
            Lane {
                slot: 7,
                generation: 30,
                consumed: 48,
                pending: -1,
                tokens: &toks8,
                pages: &p2,
                state_slot: 57,
                seed: 3,
                top_k: -1,
                sample: true,
                eos_count: 0,
            },
            Lane {
                slot: 2,
                generation: 40,
                consumed: 64,
                pending: -1,
                tokens: &toks4,
                pages: &p3,
                state_slot: 17,
                seed: 4,
                top_k: 10,
                sample: true,
                eos_count: 0,
            },
        ];

        for abi6 in [true, false] {
            let (contract, plan, cache) = make_spec_fixture(abi6, false);
            let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
            assert_eq!(compiled.device_prefix(), abi6);
            assert_eq!(compiled.consumes_pending(), abi6);
            let ctx = make_ctx(&lanes, &cache, &sampling, plan.concurrency, 17);

            for skip_mask in [
                SlotMask::EMPTY,
                SlotMask::from_u64((1u64 << 1) | (1u64 << 7)),
                SlotMask::all(8),
            ] {
                let ref_planned =
                    plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, skip_mask);
                let got_planned =
                    compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, skip_mask);
                assert_eq!(got_planned.writes, ref_planned.writes);
                assert_eq!(got_planned.skipped, ref_planned.skipped);
                assert_eq!(got_planned.capacity_refused, ref_planned.capacity_refused);
            }

            // Direct VA-ordered stream must produce exact same device byte map
            // and strictly ascending disjoint non-wrapping VAs.
            let ref_planned =
                plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
            let mut ref_img: BTreeMap<u64, u8> = BTreeMap::new();
            for w in &ref_planned.writes {
                for (i, &b) in w.data.as_ref().unwrap().iter().enumerate() {
                    assert!(ref_img.insert(w.addr + i as u64, b).is_none());
                }
            }
            let mut got_img: BTreeMap<u64, u8> = BTreeMap::new();
            let mut prev_end = 0u64;
            let mut scratch = Vec::new();
            let outcome = compiled
                .stage_direct_speculative_va_ordered(&contract, &ctx, &mut scratch, |w| {
                    let len = w.payload.byte_len();
                    if len == 0 {
                        return Ok::<(), ()>(());
                    }
                    assert!(w.addr >= prev_end, "writes must be ascending and disjoint");
                    prev_end = w.addr + len as u64;
                    match w.payload {
                        StagedPayload::Bytes(b) => {
                            for (i, &byte) in b.iter().enumerate() {
                                got_img.insert(w.addr + i as u64, byte);
                            }
                        }
                        StagedPayload::Uniform { byte, len } => {
                            for i in 0..len {
                                got_img.insert(w.addr + i as u64, byte);
                            }
                        }
                        StagedPayload::LeI32s(vals) => {
                            for (idx, &v) in vals.iter().enumerate() {
                                for (k, &byte) in v.to_le_bytes().iter().enumerate() {
                                    got_img.insert(w.addr + (idx * 4 + k) as u64, byte);
                                }
                            }
                        }
                        StagedPayload::LeU32s(_) | StagedPayload::LeU32sAsI64(_) => {
                            unreachable!("speculative wave does not emit token payloads")
                        }
                    }
                    Ok(())
                })
                .unwrap();
            let DirectStageOutcome::Staged(summary) = outcome else {
                panic!("expected direct staging to succeed for abi6={abi6}");
            };
            assert_eq!(summary.total_bytes, ref_planned.total_bytes());
            assert_eq!(
                summary.completion_frame,
                crate::stage_contract::completion_frame(&plan, 17)
            );
            assert_eq!(got_img, ref_img);
        }
    }

    #[test]
    fn direct_stream_falls_back_safely_on_overlap_empty_pages_and_invalid_lanes() {
        let sampling = Sampling::default();
        let toks = [0u32; 4];
        let pages = [1i32, 2];
        let mut scratch = Vec::new();

        // Overlapping buffers must fall back without invoking sink.
        let (contract_ov, plan_ov, cache_ov) = make_spec_fixture(true, true);
        let compiled_ov = CompiledGraphStage::compile(&contract_ov, &plan_ov, Some(&cache_ov));
        let lane = [Lane {
            slot: 0,
            generation: 1,
            consumed: 0,
            pending: -1,
            tokens: &toks,
            pages: &pages,
            state_slot: 1,
            seed: 0,
            top_k: -1,
            sample: true,
            eos_count: 0,
        }];
        let ctx_ov = make_ctx(&lane, &cache_ov, &sampling, plan_ov.concurrency, 5);
        let mut called = false;
        let out = compiled_ov
            .stage_direct_speculative_va_ordered(&contract_ov, &ctx_ov, &mut scratch, |_| {
                called = true;
                Ok::<(), ()>(())
            })
            .unwrap();
        assert_eq!(out, DirectStageOutcome::Fallback);
        assert!(!called);

        // Empty pages, negative slot, duplicate slot, active grammar, compact rows -> Fallback.
        let (contract, plan, cache) = make_spec_fixture(true, false);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let empty_lane = [Lane {
            pages: &[],
            ..lane[0]
        }];
        let neg_lane = [Lane {
            slot: -1,
            ..lane[0]
        }];
        let dup_lanes = [lane[0], lane[0]];
        for bad_lanes in [&empty_lane[..], &neg_lane[..], &dup_lanes[..]] {
            let ctx = make_ctx(bad_lanes, &cache, &sampling, plan.concurrency, 5);
            let mut called = false;
            let out = compiled
                .stage_direct_speculative_va_ordered(&contract, &ctx, &mut scratch, |_| {
                    called = true;
                    Ok::<(), ()>(())
                })
                .unwrap();
            assert_eq!(out, DirectStageOutcome::Fallback);
            assert!(!called);
        }

        let mask = [u32::MAX; 16];
        let mut grammar_ctx = make_ctx(&lane, &cache, &sampling, plan.concurrency, 5);
        grammar_ctx.grammar = Some((&mask, true));
        assert_eq!(
            compiled
                .stage_direct_speculative_va_ordered(&contract, &grammar_ctx, &mut scratch, |_| {
                    Ok::<(), ()>(())
                })
                .unwrap(),
            DirectStageOutcome::Fallback
        );
    }

    #[test]
    fn direct_single_round_exact_matches_single_request_plan_graph_and_rejects_divergent_contracts()
    {
        let sampling = Sampling::default();
        let toks = [0u32; 4];
        let pages = [11i32, 12, 13, 14];
        let empty: [u32; 0] = [];
        let mut scratch = Vec::new();

        for abi6 in [false, true] {
            let (contract, plan, cache) = make_spec_fixture(abi6, false);
            let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
            assert!(
                compiled.direct_single_round_exact(),
                "standard spec contract (abi6={abi6}) must be single-round exact"
            );

            for slot in [0i64, 3, 7] {
                let state_slot = 1 + slot * 8;
                let single_ctx = StageCtx {
                    lanes: &[],
                    compact_request_rows: false,
                    padded_submission_rows: false,
                    slot,
                    generation: 5,
                    seq: 42 + slot,
                    tokens: &toks,
                    prompt: &empty,
                    positions_start: 99,
                    consumed: 99,
                    snapshot_consumed: 99,
                    pending: 777,
                    pages: &pages,
                    state_slot,
                    execution_rows: 8,
                    snapshot_slot: 2,
                    prefix_slot: 1,
                    concurrency: plan.concurrency,
                    cache: Some(&cache),
                    image: None,
                    images: &[],
                    feature_slot: -1,
                    feature_offset: 0,
                    image_token: 0,
                    audio: None,
                    audio_feature_slot: -1,
                    audio_feature_offset: 0,
                    audio_token: 0,
                    sampling: &sampling,
                    max_new_tokens: 64,
                    eos_ids: &empty,
                    eos_count: 0,
                    sample: true,
                    grammar: None,
                };
                let ref_planned = plan_graph_skip_resident_masks(
                    &contract,
                    &plan,
                    &single_ctx,
                    0,
                    SlotMask::EMPTY,
                );
                assert!(ref_planned.skipped.is_empty());
                assert!(ref_planned.capacity_refused().is_none());
                let mut ref_img: BTreeMap<u64, u8> = BTreeMap::new();
                for w in &ref_planned.writes {
                    let data = w.data.as_deref().unwrap();
                    for (i, &b) in data.iter().enumerate() {
                        ref_img.insert(w.addr + i as u64, b);
                    }
                }

                let lane = [Lane {
                    slot,
                    generation: 5,
                    consumed: 99,
                    pending: 777,
                    tokens: &toks,
                    pages: &pages,
                    state_slot,
                    seed: sampling.seed,
                    top_k: sampling.top_k,
                    sample: true,
                    eos_count: 0,
                }];
                let batch_ctx = make_ctx(&lane, &cache, &sampling, plan.concurrency, 42 + slot);
                let mut got_img: BTreeMap<u64, u8> = BTreeMap::new();
                let outcome = compiled
                    .stage_direct_speculative_va_ordered(&contract, &batch_ctx, &mut scratch, |w| {
                        match w.payload {
                            StagedPayload::Bytes(b) => {
                                for (i, &v) in b.iter().enumerate() {
                                    got_img.insert(w.addr + i as u64, v);
                                }
                            }
                            StagedPayload::Uniform { byte, len } => {
                                for i in 0..len {
                                    got_img.insert(w.addr + i as u64, byte);
                                }
                            }
                            StagedPayload::LeI32s(vals) => {
                                for (k, &v) in vals.iter().enumerate() {
                                    for (j, &b) in v.to_le_bytes().iter().enumerate() {
                                        got_img.insert(w.addr + (k * 4 + j) as u64, b);
                                    }
                                }
                            }
                            StagedPayload::LeU32s(_) | StagedPayload::LeU32sAsI64(_) => {
                                unreachable!("speculative wave does not emit token payloads")
                            }
                        }
                        Ok::<(), ()>(())
                    })
                    .unwrap();
                let DirectStageOutcome::Staged(summary) = outcome else {
                    panic!("expected Staged outcome");
                };
                assert_eq!(summary.total_bytes, ref_planned.total_bytes());
                assert_eq!(
                    got_img, ref_img,
                    "byte mismatch for abi6={abi6} slot={slot}"
                );
            }
        }

        // Nonzero copy_token_count padding diverges between single-request ([0, -1..])
        // and batched ([-1..]) staging -> direct_single_round_exact must be false.
        let (mut bad_pad, plan, cache) = make_spec_fixture(false, false);
        bad_pad
            .inputs
            .iter_mut()
            .find(|i| i.name == "copy_token_count")
            .unwrap()
            .padding = -1;
        let compiled_bad_pad = CompiledGraphStage::compile(&bad_pad, &plan, Some(&cache));
        assert!(!compiled_bad_pad.direct_single_round_exact());

        // Oversized scalar live_rows (capacity > width) diverges -> false.
        let (contract, mut bad_live, cache) = make_spec_fixture(true, false);
        bad_live
            .buffers
            .iter_mut()
            .find(|b| b.name == "live_rows")
            .unwrap()
            .capacity = 16;
        let compiled_bad_live = CompiledGraphStage::compile(&contract, &bad_live, Some(&cache));
        assert!(!compiled_bad_live.direct_single_round_exact());
    }

    #[test]
    fn compile_time_direct_va_caps_reject_overflow_and_empty_pages() {
        let (contract, plan, cache) = make_spec_fixture(true, false);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        assert!(compiled.direct_static_valid);
        assert!(compiled.direct_max_slots > 0);
        assert!(compiled.direct_max_submission_rows > 0);
        assert!(compiled.direct_has_page_table);

        let sampling = Sampling::default();
        let mut scratch = Vec::new();
        let empty_u32: [u32; 0] = [];
        let empty_i32: [i32; 0] = [];
        fn build_ctx<'a>(
            lanes: &'a [Lane<'a>],
            concurrency: u64,
            cache: &'a CacheContract,
            sampling: &'a Sampling,
            empty_u32: &'a [u32],
            empty_i32: &'a [i32],
        ) -> StageCtx<'a> {
            StageCtx {
                lanes,
                concurrency,
                padded_submission_rows: true,
                compact_request_rows: false,
                slot: 0,
                generation: 1,
                seq: 1,
                tokens: empty_u32,
                prompt: empty_u32,
                positions_start: 0,
                consumed: 0,
                snapshot_consumed: 0,
                pending: -1,
                pages: empty_i32,
                state_slot: 0,
                execution_rows: 8,
                snapshot_slot: 0,
                prefix_slot: 0,
                cache: Some(cache),
                image: None,
                images: &[],
                feature_slot: -1,
                feature_offset: 0,
                image_token: 0,
                audio: None,
                audio_feature_slot: -1,
                audio_feature_offset: 0,
                audio_token: 0,
                sampling,
                max_new_tokens: 64,
                eos_ids: empty_u32,
                eos_count: 0,
                sample: true,
                grammar: None,
            }
        }

        // Empty pages must return Fallback without invoking sink.
        let empty_lane = [Lane {
            slot: 0,
            state_slot: 0,
            generation: 1,
            consumed: 4,
            tokens: &[1, 2],
            pending: -1,
            pages: &[],
            sample: true,
            seed: 0,
            top_k: -1,
            eos_count: 0,
        }];
        let mut calls = 0usize;
        let out = compiled
            .stage_direct_speculative_va_ordered(
                &contract,
                &build_ctx(&empty_lane, 4, &cache, &sampling, &empty_u32, &empty_i32),
                &mut scratch,
                |_| {
                    calls += 1;
                    Ok::<(), ()>(())
                },
            )
            .unwrap();
        assert_eq!(out, DirectStageOutcome::Fallback);
        assert_eq!(calls, 0);

        // Slot past `direct_max_slots` must return Fallback without invoking sink.
        let pages = [0i32, 1];
        let oob_slot_lane = [Lane {
            slot: compiled.direct_max_slots as i64,
            state_slot: 0,
            generation: 1,
            consumed: 4,
            tokens: &[1, 2],
            pending: -1,
            pages: &pages,
            sample: true,
            seed: 0,
            top_k: -1,
            eos_count: 0,
        }];
        let out = compiled
            .stage_direct_speculative_va_ordered(
                &contract,
                &build_ctx(&oob_slot_lane, 4, &cache, &sampling, &empty_u32, &empty_i32),
                &mut scratch,
                |_| {
                    calls += 1;
                    Ok::<(), ()>(())
                },
            )
            .unwrap();
        assert_eq!(out, DirectStageOutcome::Fallback);
        assert_eq!(calls, 0);

        // Concurrency past `direct_max_submission_rows` must return Fallback without invoking sink.
        let ok_lane = [Lane {
            slot: 0,
            state_slot: 0,
            generation: 1,
            consumed: 4,
            tokens: &[1, 2],
            pending: -1,
            pages: &pages,
            sample: true,
            seed: 0,
            top_k: -1,
            eos_count: 0,
        }];
        let out = compiled
            .stage_direct_speculative_va_ordered(
                &contract,
                &build_ctx(
                    &ok_lane,
                    compiled.direct_max_submission_rows as u64 + 1,
                    &cache,
                    &sampling,
                    &empty_u32,
                    &empty_i32,
                ),
                &mut scratch,
                |_| {
                    calls += 1;
                    Ok::<(), ()>(())
                },
            )
            .unwrap();
        assert_eq!(out, DirectStageOutcome::Fallback);
        assert_eq!(calls, 0);
    }

    fn with_zero_live_fixture(
        run: impl FnOnce(&GraphContract, &LoadPlan, &CompiledGraphStage, StageCtx<'_>),
    ) {
        let (contract, plan, cache) = make_spec_fixture(true, false);
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let sampling = Sampling::default();
        let empty_u32: [u32; 0] = [];
        let empty_i32: [i32; 0] = [];
        let ctx = StageCtx {
            lanes: &[],
            concurrency: 4,
            padded_submission_rows: true,
            compact_request_rows: false,
            slot: -1,
            generation: 0,
            seq: 1,
            tokens: &empty_u32,
            prompt: &empty_u32,
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: 0,
            pages: &empty_i32,
            state_slot: 0,
            execution_rows: 1,
            snapshot_slot: 0,
            prefix_slot: 0,
            cache: Some(&cache),
            image: None,
            images: &[],
            feature_slot: 0,
            feature_offset: 0,
            image_token: 0,
            audio: None,
            audio_feature_slot: 0,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 1,
            eos_ids: &empty_u32,
            eos_count: 0,
            sample: false,
            grammar: None,
        };
        run(&contract, &plan, &compiled, ctx);
    }

    #[test]
    fn compiled_plan_matches_plan_graph_for_zero_live_dp_ep_submission() {
        with_zero_live_fixture(check_zero_live_plan);
    }

    #[test]
    fn compiled_non_request_and_dense_page_table_parity() {
        let sampling = Sampling::default();
        let toks2 = [10u32, 20];
        let toks5 = [30u32, 40, 50, 60, 70];
        let p0 = [11i32, 12, 13];
        let p1 = [21i32, 22, 23, 24, 25];
        let lanes = [
            Lane {
                slot: 3,
                generation: 11,
                consumed: 100,
                pending: 501,
                tokens: &toks2,
                pages: &p0,
                state_slot: 25,
                seed: 12345,
                top_k: -1,
                sample: true,
                eos_count: 2,
            },
            Lane {
                slot: 1,
                generation: 22,
                consumed: 200,
                pending: 502,
                tokens: &toks5,
                pages: &p1,
                state_slot: 9,
                seed: 67890,
                top_k: 40,
                sample: false,
                eos_count: 3,
            },
        ];

        // Dense decode contract exercising every compiled SUBMISSION_ROW scalar,
        // SCALAR LiveRows/GrammarEnabled, non-speculative PageTable with
        // page_offset > 0, custom padding, and non-zero value_offset fallback.
        let conc = 8u64;
        let mut buffers = Vec::new();
        let mut off = 0x1000u64;
        let mut add = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
            let cur = off;
            buffers.push(BufferBinding {
                name: name.to_string(),
                capacity: cap,
                dtype: dtype.to_string(),
                shape,
                device: Some("device-0".to_string()),
                offset: Some(cur),
                arena_selector: None,
            });
            off = (cur + cap.max(64) + 63) & !63;
        };
        add("row_slot_ids", "int32", vec![conc], conc * 4);
        add("row_generations", "int64", vec![conc], conc * 8);
        add("live_state_row", "int64", vec![conc], conc * 8);
        add("sample_enabled", "int32", vec![conc], conc * 4);
        add("consumed_tokens", "int64", vec![conc], conc * 8);
        add("snapshot_consumed", "int64", vec![conc], conc * 8);
        add("query_lengths", "int32", vec![conc], conc * 4);
        add("pending_token", "int32", vec![conc], conc * 4);
        add("prompt_pending_decode", "int32", vec![conc], conc * 4);
        add("sampling_seed", "int64", vec![conc], conc * 8);
        add("sampling_top_k", "int32", vec![conc], conc * 4);
        add("image_feature_slot", "int32", vec![conc], conc * 4);
        add("eos_count", "int32", vec![conc], conc * 4);
        add("offset_slot_ids", "int32", vec![conc], conc * 4);
        add("live_rows_i64", "int64", vec![1], 8);
        add("grammar_enabled_sub_neg", "int32", vec![conc], conc * 4);
        add("grammar_enabled_sub_custom", "int8", vec![conc], conc);
        add("grammar_enabled_scalar_multi", "int32", vec![4], 16);
        add("page_tables_zero", "int32", vec![conc, 8], conc * 32);
        add("page_tables_neg", "int32", vec![conc, 8], conc * 32);
        add("page_tables_custom", "int32", vec![conc, 8], conc * 32);
        add("sampling_grammar_mask", "int32", vec![conc, 8], conc * 32);
        add(
            "completion_records",
            "int64",
            vec![2, conc, 32],
            2 * conc * 32 * 8,
        );
        add("submission_sequence", "int64", vec![1], 8);
        add("frame_index", "int32", vec![1], 4);

        let mk_in = |name: &str, source: u64, idx: u64, vo: i64, pad: i64| ContractInput {
            name: name.into(),
            source,
            indexing: idx,
            value_offset: vo,
            padding: pad,
            tensor: None,
        };
        let contract = GraphContract {
            name: "decode8".into(),
            kind: 5,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: Some("pending_token".into()),
            inputs: vec![
                mk_in("row_slot_ids", 2, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("row_generations", 3, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("live_state_row", 16, indexing::SUBMISSION_ROW, 0, 42),
                mk_in("sample_enabled", 6, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("consumed_tokens", 19, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("snapshot_consumed", 20, indexing::SUBMISSION_ROW, 0, 7),
                mk_in("query_lengths", 5, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("pending_token", 8, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("prompt_pending_decode", 9, indexing::SUBMISSION_ROW, 0, 99),
                mk_in("sampling_seed", 22, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("sampling_top_k", 24, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("image_feature_slot", 38, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("eos_count", 27, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("offset_slot_ids", 2, indexing::SUBMISSION_ROW, 1, -1),
                mk_in("live_rows_i64", 4, indexing::SCALAR, 0, 0),
                mk_in(
                    "grammar_enabled_sub_neg",
                    30,
                    indexing::SUBMISSION_ROW,
                    0,
                    -1,
                ),
                mk_in(
                    "grammar_enabled_sub_custom",
                    30,
                    indexing::SUBMISSION_ROW,
                    0,
                    7,
                ),
                mk_in("grammar_enabled_scalar_multi", 30, indexing::SCALAR, 0, -1),
                mk_in("page_tables_zero", 14, indexing::REQUEST_ROW, 0, 0),
                mk_in("page_tables_neg", 14, indexing::REQUEST_ROW, 0, -1),
                mk_in("page_tables_custom", 14, indexing::REQUEST_ROW, 0, 77),
                mk_in("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0, -1),
            ],
        };
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "device-0".into(),
                va: 0x20_0000_0000,
                size: (off + 4096) & !4095,
                declared: (off + 4096) & !4095,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency: conc,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let cache = CacheContract {
            page_tokens: 16,
            regions: 3,
            page_tables: vec![
                PageTableView {
                    buffer: "page_tables_zero".into(),
                    page_offset: 0,
                },
                PageTableView {
                    buffer: "page_tables_neg".into(),
                    page_offset: 2,
                },
                PageTableView {
                    buffer: "page_tables_custom".into(),
                    page_offset: 1,
                },
            ],
        };
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
        let mask_words = [u32::MAX; 8];

        // 1) Batched dense decode: padded vs unpadded, compact vs physical slot,
        //    unconstrained vs active grammar, resident skip masks.
        for padded in [true, false] {
            for compact in [false, true] {
                for grammar in [
                    None,
                    Some((&mask_words[..], false)),
                    Some((&mask_words[..], true)),
                ] {
                    let mut ctx = make_ctx(&lanes, &cache, &sampling, conc, 9);
                    ctx.padded_submission_rows = padded;
                    ctx.compact_request_rows = compact;
                    ctx.feature_slot = -1;
                    ctx.grammar = grammar;
                    let skip = if compact {
                        SlotMask::EMPTY
                    } else {
                        SlotMask::bit(3)
                    };
                    let expected = plan_graph_skip_resident_masks(&contract, &plan, &ctx, 2, skip);
                    let actual =
                        compiled.plan_graph_skip_resident_masks(&contract, &plan, &ctx, 2, skip);
                    assert_eq!(actual.writes, expected.writes);
                    assert_eq!(actual.skipped, expected.skipped);
                    assert_eq!(actual.grammar_skipped, expected.grammar_skipped);
                    assert_eq!(actual.grammar_mask, expected.grammar_mask);
                    assert_eq!(actual.grammar_flag, expected.grammar_flag);
                    assert_eq!(actual.capacity_refused, expected.capacity_refused);
                }
            }
        }

        // 2) Zero-live dense decode (including custom padding and SCALAR/SUBMISSION_ROW grammar).
        let mut zero_ctx = make_ctx(&[], &cache, &sampling, conc, 11);
        zero_ctx.slot = -1;
        zero_ctx.padded_submission_rows = true;
        let expected_zero =
            plan_graph_skip_resident_masks(&contract, &plan, &zero_ctx, 0, SlotMask::EMPTY);
        let actual_zero = compiled.plan_graph_skip_resident_masks(
            &contract,
            &plan,
            &zero_ctx,
            0,
            SlotMask::EMPTY,
        );
        assert_eq!(actual_zero.writes, expected_zero.writes);
        assert_eq!(actual_zero.skipped, expected_zero.skipped);

        // 3) Single-request (non-batched) parity.
        let mut single_ctx = make_ctx(&[], &cache, &sampling, conc, 12);
        single_ctx.slot = 2;
        single_ctx.pages = &p0;
        single_ctx.padded_submission_rows = false;
        let expected_single =
            plan_graph_skip_resident_masks(&contract, &plan, &single_ctx, 0, SlotMask::EMPTY);
        let actual_single = compiled.plan_graph_skip_resident_masks(
            &contract,
            &plan,
            &single_ctx,
            0,
            SlotMask::EMPTY,
        );
        assert_eq!(actual_single.writes, expected_single.writes);
        assert_eq!(actual_single.skipped, expected_single.skipped);

        // 4) Capacity refusals: EosCount falls back when unpadded, skips when padded;
        //    per-lane RequestSlot skips on overflow; PageTable skips on empty pages or tiny cap.
        let mut tight_plan = plan.clone();
        for b in &mut tight_plan.buffers {
            if matches!(
                b.name.as_str(),
                "row_slot_ids" | "eos_count" | "grammar_enabled_sub_neg" | "page_tables_zero"
            ) {
                b.capacity = 4; // fits 1 int32, overflows 2 lanes and 8-col page table
            }
        }
        let tight_compiled = CompiledGraphStage::compile(&contract, &tight_plan, Some(&cache));
        for padded in [true, false] {
            let mut ctx = make_ctx(&lanes, &cache, &sampling, conc, 13);
            ctx.padded_submission_rows = padded;
            let expected =
                plan_graph_skip_resident_masks(&contract, &tight_plan, &ctx, 0, SlotMask::EMPTY);
            let actual = tight_compiled.plan_graph_skip_resident_masks(
                &contract,
                &tight_plan,
                &ctx,
                0,
                SlotMask::EMPTY,
            );
            assert_eq!(actual.writes, expected.writes);
            assert_eq!(actual.skipped, expected.skipped);
        }

        // Zero-live with undersized REQUEST_ROW buffer must match plan_graph
        // (0 writes for REQUEST_ROW, NOT skipped).
        let expected_tight_zero =
            plan_graph_skip_resident_masks(&contract, &tight_plan, &zero_ctx, 0, SlotMask::EMPTY);
        let actual_tight_zero = tight_compiled.plan_graph_skip_resident_masks(
            &contract,
            &tight_plan,
            &zero_ctx,
            0,
            SlotMask::EMPTY,
        );
        assert_eq!(actual_tight_zero.writes, expected_tight_zero.writes);
        assert_eq!(actual_tight_zero.skipped, expected_tight_zero.skipped);

        // Empty pages on a live dense lane must skip PageTable identically.
        let empty_page_lanes = [Lane {
            pages: &[],
            ..lanes[0]
        }];
        let empty_page_ctx = make_ctx(&empty_page_lanes, &cache, &sampling, conc, 14);
        let expected_empty =
            plan_graph_skip_resident_masks(&contract, &plan, &empty_page_ctx, 0, SlotMask::EMPTY);
        let actual_empty = compiled.plan_graph_skip_resident_masks(
            &contract,
            &plan,
            &empty_page_ctx,
            0,
            SlotMask::EMPTY,
        );
        assert_eq!(actual_empty.writes, expected_empty.writes);
        assert_eq!(actual_empty.skipped, expected_empty.skipped);
    }

    #[test]
    fn compiled_zero_live_prefill_packed_token_and_abi4_grammar_parity() {
        let sampling = Sampling::default();
        let (abi4_contract, abi4_plan, abi4_cache) = make_spec_fixture(false, false);
        let abi4_compiled =
            CompiledGraphStage::compile(&abi4_contract, &abi4_plan, Some(&abi4_cache));
        let mut zctx = make_ctx(&[], &abi4_cache, &sampling, 4, 3);
        zctx.slot = -1;
        zctx.padded_submission_rows = true;
        let expected =
            plan_graph_skip_resident_masks(&abi4_contract, &abi4_plan, &zctx, 0, SlotMask::EMPTY);
        let actual = abi4_compiled.plan_graph_skip_resident_masks(
            &abi4_contract,
            &abi4_plan,
            &zctx,
            0,
            SlotMask::EMPTY,
        );
        assert_eq!(actual.writes, expected.writes);
        assert_eq!(actual.skipped, expected.skipped);

        // Zero-live prefill graph with PACKED_TOKEN + prefill_row.
        let buffers = vec![
            BufferBinding {
                name: "input_ids".into(),
                capacity: 64 * 4,
                dtype: "int32".into(),
                shape: vec![64],
                device: Some("device-0".into()),
                offset: Some(0x1000),
                arena_selector: None,
            },
            BufferBinding {
                name: "row_slot_ids".into(),
                capacity: 16,
                dtype: "int32".into(),
                shape: vec![4],
                device: Some("device-0".into()),
                offset: Some(0x1200),
                arena_selector: None,
            },
            BufferBinding {
                name: "live_rows".into(),
                capacity: 4,
                dtype: "int32".into(),
                shape: vec![1],
                device: Some("device-0".into()),
                offset: Some(0x1240),
                arena_selector: None,
            },
            BufferBinding {
                name: "prefill_row".into(),
                capacity: 4,
                dtype: "int32".into(),
                shape: vec![1],
                device: Some("device-0".into()),
                offset: Some(0x1280),
                arena_selector: None,
            },
            BufferBinding {
                name: "submission_sequence".into(),
                capacity: 8,
                dtype: "int64".into(),
                shape: vec![1],
                device: Some("device-0".into()),
                offset: Some(0x12c0),
                arena_selector: None,
            },
            BufferBinding {
                name: "frame_index".into(),
                capacity: 4,
                dtype: "int32".into(),
                shape: vec![1],
                device: Some("device-0".into()),
                offset: Some(0x1300),
                arena_selector: None,
            },
        ];
        let contract = GraphContract {
            name: "prefill64".into(),
            kind: 3,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                ContractInput {
                    name: "input_ids".into(),
                    source: 7,
                    indexing: indexing::PACKED_TOKEN,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "row_slot_ids".into(),
                    source: 2,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: 0,
                    padding: -1,
                    tensor: None,
                },
                ContractInput {
                    name: "live_rows".into(),
                    source: 4,
                    indexing: indexing::SCALAR,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
            ],
        };
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "device-0".into(),
                va: 0x30_0000_0000,
                size: 0x4000,
                declared: 0x4000,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 1,
            kernels: 1,
            graphs: 1,
            concurrency: 4,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&abi4_cache));
        let expected = plan_graph_skip_resident_masks(&contract, &plan, &zctx, 0, SlotMask::EMPTY);
        let actual =
            compiled.plan_graph_skip_resident_masks(&contract, &plan, &zctx, 0, SlotMask::EMPTY);
        assert_eq!(actual.writes, expected.writes);
        assert_eq!(actual.skipped, expected.skipped);
        assert_eq!(actual.capacity_refused, expected.capacity_refused);
    }

    fn check_zero_live_plan(
        contract: &GraphContract,
        plan: &LoadPlan,
        compiled: &CompiledGraphStage,
        mut ctx: StageCtx<'_>,
    ) {
        for seq in 1..=4 {
            ctx.seq = seq;
            let expected = crate::stage_contract::plan_graph(contract, plan, &ctx, 7);
            let actual =
                compiled.plan_graph_skip_resident_masks(contract, plan, &ctx, 7, SlotMask::EMPTY);
            assert_eq!(actual.skipped, expected.skipped);
            assert_eq!(actual.writes.len(), expected.writes.len());
            for (a, e) in actual.writes.iter().zip(&expected.writes) {
                assert_eq!(a.buffer, e.buffer);
                assert_eq!(a.offset, e.offset);
                assert_eq!(a.addr, e.addr);
                assert_eq!(a.data, e.data);
            }
            assert!(
                !actual.writes.iter().any(|w| w.buffer == "page_table"),
                "zero-live compiled plan must leave REQUEST_ROW buffers untouched"
            );
        }
    }

    #[test]
    #[ignore = "CPU microbenchmark; run in release mode with --ignored --nocapture"]
    fn zero_live_warm_frame_planning_bench() {
        use std::{hint::black_box, time::Instant};

        with_zero_live_fixture(|contract, plan, compiled, mut ctx| {
            let stages = HashMap::from([(contract.name.clone(), compiled)]);
            let name = black_box(contract.name.as_str());
            let mut spans = [Vec::new(), Vec::new()];
            for arm in [0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1] {
                let at = Instant::now();
                for seq in 1..=8192 {
                    ctx.seq = seq;
                    let writes = if arm == 0 {
                        let owned = black_box(contract).clone();
                        crate::stage_contract::plan_graph(&owned, plan, &ctx, 0)
                    } else {
                        stages[black_box(name)].plan_graph_skip_resident_masks(
                            contract,
                            plan,
                            &ctx,
                            0,
                            SlotMask::EMPTY,
                        )
                    };
                    black_box(writes);
                }
                spans[arm].push(at.elapsed().as_nanos() / 8192);
            }
            println!("ns/warm frame plan (clone+plan, cached): {spans:?}");
        });
    }

    #[test]
    fn prompt_histogram_zero_fault_matches_reference_across_fills_and_prompts() {
        let vocab = 1024u64;
        let hist_bytes = vocab * 4;
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "state".to_string(),
                va: 0x2000_0000,
                size: hist_bytes,
                declared: hist_bytes,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 16,
            state_pool_bytes: 0,
            scheduler_buffers: 1,
            buffers: vec![BufferBinding {
                name: "admission_histogram".to_string(),
                dtype: "int32".to_string(),
                shape: vec![1, vocab],
                capacity: hist_bytes,
                device: Some("state".to_string()),
                offset: Some(0),
                arena_selector: None,
            }],
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let sampling = Sampling::default();
        let prompts: [&[u32]; 3] = [
            &[],
            &[0, 17, 17, 1023, 1024, 999_999],
            &[5, 5, 5, 5, 512, 1023, 0],
        ];
        for fill in [0i64, -1, 7, 1i64 << 32, i64::from(i32::MAX)] {
            let contract = GraphContract {
                name: "init1".to_string(),
                kind: 1,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: vec![ContractInput {
                    name: "admission_histogram".to_string(),
                    source: 28,
                    indexing: indexing::ACTIVE_ROW,
                    value_offset: 0,
                    padding: fill,
                    tensor: None,
                }],
            };
            for prompt in prompts {
                let mut expected_counts = vec![fill as i32; vocab as usize];
                for &t in prompt {
                    if let Some(c) = expected_counts.get_mut(t as usize) {
                        *c = c.wrapping_add(1);
                    }
                }
                let expected_bytes: Vec<u8> = expected_counts
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let ctx = StageCtx {
                    slot: 0,
                    generation: 1,
                    seq: 1,
                    tokens: &[],
                    prompt,
                    positions_start: 0,
                    consumed: 0,
                    snapshot_consumed: 0,
                    pending: -1,
                    pages: &[],
                    state_slot: 1,
                    execution_rows: 1,
                    snapshot_slot: 1,
                    prefix_slot: -1,
                    concurrency: 16,
                    lanes: &[],
                    compact_request_rows: false,
                    padded_submission_rows: false,
                    cache: None,
                    image: None,
                    images: &[],
                    feature_slot: -1,
                    feature_offset: 0,
                    image_token: crate::stage::IMAGE_TOKEN,
                    audio: None,
                    audio_feature_slot: -1,
                    audio_feature_offset: 0,
                    audio_token: 0,
                    sampling: &sampling,
                    max_new_tokens: 16,
                    eos_ids: &[],
                    eos_count: 0,
                    sample: false,
                    grammar: None,
                };
                let planned = crate::stage_contract::plan_graph(&contract, &plan, &ctx, 0);
                assert_eq!(planned.writes.len(), 1);
                assert_eq!(
                    planned.writes[0].data.as_deref(),
                    Some(expected_bytes.as_slice()),
                    "fill={fill} prompt_len={}",
                    prompt.len()
                );
            }
        }
    }

    #[test]
    fn plan_local_state_matches_plan_graph_bit_exact_and_marks_uniform_payloads() {
        let vocab = 129_280u64;
        let mask_words = 4_040u64;
        let concurrency = 32u64;
        let hist_bytes = vocab * 4;
        let mask_bytes = mask_words * 4;
        let mut buffers = Vec::new();
        let mut off = 0u64;
        let mut push_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
            buffers.push(BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some("state".to_string()),
                offset: Some(off),
                arena_selector: None,
            });
            off += cap;
        };
        push_buf("admission_histogram", "int32", vec![1, vocab], hist_bytes);
        push_buf(
            "admission_grammar_mask",
            "int32",
            vec![concurrency, mask_words],
            mask_bytes * concurrency,
        );
        push_buf(
            "admission_grammar_enabled",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf("admission_parameters", "float32", vec![1, 6], 24);
        push_buf(
            "state_source_slots",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "state_destination_slots",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "state_operation",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf(
            "state_expected_consumed",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf("request_slots", "int64", vec![concurrency], concurrency * 8);
        push_buf(
            "request_generations",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf("live_rows", "int32", vec![1], 4);
        push_buf(
            "copy_token_ids",
            "int32",
            vec![concurrency, 8],
            concurrency * 32,
        );
        push_buf(
            "copy_token_count",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf(
            "copy_generation",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf("submission_sequence", "int64", vec![1], 8);
        push_buf("frame_index", "int32", vec![1], 4);
        push_buf(
            "completion_records",
            "int64",
            vec![2, concurrency, 8],
            2 * concurrency * 64,
        );
        let plan = LoadPlan {
            reservations: Vec::new(),
            allocations: vec![Allocation {
                name: "state".to_string(),
                va: 0x3000_0000,
                size: off,
                declared: off,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: crate::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };
        let contract = GraphContract {
            name: "init1".to_string(),
            kind: 1,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                ContractInput {
                    name: "admission_histogram".to_string(),
                    source: 28,
                    indexing: indexing::ACTIVE_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "admission_grammar_mask".to_string(),
                    source: 29,
                    indexing: indexing::REQUEST_ROW,
                    value_offset: 0,
                    padding: -1,
                    tensor: None,
                },
                ContractInput {
                    name: "admission_grammar_enabled".to_string(),
                    source: 30,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "admission_parameters".to_string(),
                    source: 23,
                    indexing: indexing::ACTIVE_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "state_source_slots".to_string(),
                    source: 1,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: -1,
                    padding: -1,
                    tensor: None,
                },
                ContractInput {
                    name: "state_destination_slots".to_string(),
                    source: 16,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: 0,
                    padding: -1,
                    tensor: None,
                },
                ContractInput {
                    name: "state_operation".to_string(),
                    source: 1,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: 1,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "request_slots".to_string(),
                    source: 2,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: 0,
                    padding: -1,
                    tensor: None,
                },
                ContractInput {
                    name: "request_generations".to_string(),
                    source: 3,
                    indexing: indexing::SUBMISSION_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "live_rows".to_string(),
                    source: 4,
                    indexing: indexing::SCALAR,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "copy_token_ids".to_string(),
                    source: 31,
                    indexing: indexing::REQUEST_ROW,
                    value_offset: 0,
                    padding: -1,
                    tensor: None,
                },
                ContractInput {
                    name: "copy_token_count".to_string(),
                    source: 32,
                    indexing: indexing::REQUEST_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ContractInput {
                    name: "copy_generation".to_string(),
                    source: 34,
                    indexing: indexing::REQUEST_ROW,
                    value_offset: 0,
                    padding: -1,
                    tensor: None,
                },
                ContractInput {
                    name: "missing_optional_input".to_string(),
                    source: 1,
                    indexing: indexing::SCALAR,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
            ],
        };
        let compiled = CompiledGraphStage::compile(&contract, &plan, None);
        let sampling = Sampling::default();
        let valid_mask = vec![0xA5A5_5A5Au32; mask_words as usize];
        let zero_mask = vec![0u32; mask_words as usize];
        let penalized_prompt = vec![0u32, 42, 42, 129_279, 999_999];

        type LocalScenario<'a> = (&'a str, i64, bool, &'a [u32], Option<(&'a [u32], bool)>);
        let scenarios: [LocalScenario<'_>; 5] = [
            ("default_unconstrained", 5, false, &[], None),
            ("compact_slot_7", 7, true, &[], None),
            ("penalized_prompt", 3, false, &penalized_prompt, None),
            (
                "constrained_grammar",
                2,
                false,
                &[],
                Some((&valid_mask, true)),
            ),
            (
                "broken_zero_grammar",
                2,
                false,
                &[],
                Some((&zero_mask, true)),
            ),
        ];
        for (label, slot, compact, prompt, grammar) in scenarios {
            let ctx = StageCtx {
                slot,
                generation: 11,
                seq: 17,
                tokens: &[],
                prompt,
                positions_start: 0,
                consumed: 0,
                snapshot_consumed: 0,
                pending: -1,
                pages: &[],
                state_slot: slot + 1,
                execution_rows: 1,
                snapshot_slot: slot + 1,
                prefix_slot: -1,
                concurrency,
                lanes: &[],
                compact_request_rows: compact,
                padded_submission_rows: false,
                cache: None,
                image: None,
                images: &[],
                feature_slot: -1,
                feature_offset: 0,
                image_token: crate::stage::IMAGE_TOKEN,
                audio: None,
                audio_feature_slot: -1,
                audio_feature_offset: 0,
                audio_token: 0,
                sampling: &sampling,
                max_new_tokens: 64,
                eos_ids: &[],
                eos_count: 0,
                sample: false,
                grammar,
            };
            let expected = crate::stage_contract::plan_graph(&contract, &plan, &ctx, 0);
            let local = compiled.plan_local_state(&contract, &plan, &ctx);
            let materialized = local.to_planned(0);
            assert_eq!(
                materialized.writes, expected.writes,
                "scenario {label}: materialized writes must match plan_graph bit-for-bit"
            );
            assert_eq!(materialized.skipped, expected.skipped, "scenario {label}");
            assert_eq!(
                materialized.grammar_skipped, expected.grammar_skipped,
                "scenario {label}"
            );
            assert_eq!(
                materialized.grammar_mask, expected.grammar_mask,
                "scenario {label}"
            );
            assert_eq!(
                materialized.grammar_flag, expected.grammar_flag,
                "scenario {label}"
            );
            assert_eq!(
                materialized.capacity_refused, expected.capacity_refused,
                "scenario {label}"
            );
            assert_eq!(local.total_bytes(), expected.total_bytes());
            if label == "default_unconstrained" {
                let hist = local
                    .writes
                    .iter()
                    .find(|w| w.buffer.as_ref() == "admission_histogram")
                    .expect("histogram write");
                assert_eq!(
                    hist.payload,
                    LocalWritePayload::Uniform {
                        byte: 0x00,
                        len: hist_bytes as usize,
                    }
                );
                let gmask = local
                    .writes
                    .iter()
                    .find(|w| w.buffer.as_ref() == "admission_grammar_mask")
                    .expect("grammar mask write");
                assert_eq!(
                    gmask.payload,
                    LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: mask_bytes as usize,
                    }
                );
                let copy_cnt = local
                    .writes
                    .iter()
                    .find(|w| w.buffer.as_ref() == "copy_token_count")
                    .expect("copy_token_count write");
                assert_eq!(
                    copy_cnt.payload,
                    LocalWritePayload::Uniform { byte: 0x00, len: 4 }
                );
                let copy_gen = local
                    .writes
                    .iter()
                    .find(|w| w.buffer.as_ref() == "copy_generation")
                    .expect("copy_generation write");
                assert!(
                    matches!(copy_gen.payload, LocalWritePayload::Inline { len: 8, .. }),
                    "nonzero padding on single-lane CopyGeneration must emit exact inline bytes rather than Uniform"
                );
                assert_eq!(copy_gen.payload.to_bytes(), 0i64.to_le_bytes());
                let req_slots = local
                    .writes
                    .iter()
                    .find(|w| w.buffer.as_ref() == "request_slots")
                    .expect("request_slots write");
                assert!(
                    matches!(
                        req_slots.payload,
                        LocalWritePayload::PrefixUniform {
                            head_len: 8,
                            pad_byte: 0xFF,
                            ..
                        }
                    ),
                    "SUBMISSION_ROW request_slots should emit PrefixUniform without heap alloc, got {:?}",
                    req_slots.payload
                );
                let adm_params = local
                    .writes
                    .iter()
                    .find(|w| w.buffer.as_ref() == "admission_parameters")
                    .expect("admission_parameters write");
                assert!(
                    matches!(
                        adm_params.payload,
                        LocalWritePayload::Inline { len: 24, .. }
                    ),
                    "admission_parameters should emit 24-B Inline payload"
                );
            }
        }
    }

    #[test]
    fn direct_prefill_va_ordered_matches_reference_batched_and_single_and_falls_back_on_overlap() {
        use crate::contract::{ContractInput, GraphContract};
        use crate::plan::{Allocation, BufferBinding, LoadPlan};

        fn build_prefill_fixture(
            token_dtype: &str,
            page_pad: i64,
            page_offset: u64,
            overlap: bool,
        ) -> (GraphContract, LoadPlan, CacheContract) {
            let mut buffers = Vec::new();
            let mut off = 0x1000u64;
            let mut add = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
                let cur = off;
                buffers.push(BufferBinding {
                    name: name.to_string(),
                    capacity: cap,
                    dtype: dtype.to_string(),
                    shape,
                    device: Some("device-0".to_string()),
                    offset: Some(cur),
                    arena_selector: None,
                });
                off = if overlap && name == "row_generations" {
                    cur + 8
                } else {
                    (cur + cap.max(64) + 63) & !63
                };
            };
            let conc = 16u64;
            let packed = 512u64;
            let page_cols = 32u64;
            let state_cols = 8u64;
            let tok_w: u64 = if token_dtype == "int64" { 8 } else { 4 };
            add(
                "request_state_rows",
                "int64",
                vec![conc, state_cols],
                conc * state_cols * 8,
            );
            add("row_slot_ids", "int32", vec![conc], conc * 4);
            add("row_generations", "int64", vec![conc], conc * 8);
            add("live_rows", "int32", vec![1], 4);
            add("query_lengths", "int32", vec![conc], conc * 4);
            add("token_ids", token_dtype, vec![packed], packed * tok_w);
            add("positions", "int64", vec![packed, 3], packed * 3 * 8);
            add(
                "page_tables",
                "int32",
                vec![conc, page_cols],
                conc * page_cols * 4,
            );
            add("sample_enabled", "int32", vec![conc], conc * 4);
            add(
                "sampling_grammar_mask",
                "int32",
                vec![conc, 64],
                conc * 64 * 4,
            );
            add("vision_token_indices", "int32", vec![packed], packed * 4);
            add("vision_left_ctx", "int32", vec![packed], packed * 4);
            add("vision_right_ctx", "int32", vec![packed], packed * 4);
            add("vision_feature_slot", "int32", vec![conc], conc * 4);
            add("admission_eos_count", "int32", vec![conc], conc * 4);
            add("prefill_row", "int32", vec![1], 4);
            add("request_pending_token", "int64", vec![conc], conc * 8);
            add("submission_sequence", "int64", vec![1], 8);
            add("frame_index", "int32", vec![1], 4);
            add(
                "completion_records",
                "int64",
                vec![2, conc, 16],
                2 * conc * 16 * 8,
            );

            let input = |name: &str, source: u64, idx: u64, padding: i64| ContractInput {
                name: name.to_string(),
                source,
                indexing: idx,
                value_offset: 0,
                padding,
                tensor: None,
            };
            let contract = GraphContract {
                name: "terminal_packed_prefill4x128".to_string(),
                kind: 14,
                state_rows_per_request: state_cols,
                draft_cursor_lag: None,
                pending_token: None,
                inputs: vec![
                    input("request_state_rows", 15, indexing::REQUEST_ROW, 0),
                    input("row_slot_ids", 2, indexing::SUBMISSION_ROW, -1),
                    input("row_generations", 3, indexing::SUBMISSION_ROW, 0),
                    input("live_rows", 4, indexing::SCALAR, 0),
                    input("query_lengths", 5, indexing::SUBMISSION_ROW, 0),
                    input("token_ids", 7, indexing::PACKED_TOKEN, 0),
                    input("positions", 10, indexing::PACKED_TOKEN, 0),
                    input("page_tables", 14, indexing::REQUEST_ROW, page_pad),
                    input("sample_enabled", 6, indexing::SUBMISSION_ROW, 0),
                    input("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0),
                    input("vision_token_indices", 11, indexing::PACKED_TOKEN, 0),
                    input("vision_left_ctx", 12, indexing::PACKED_TOKEN, 0),
                    input("vision_right_ctx", 13, indexing::PACKED_TOKEN, 0),
                    input("vision_feature_slot", 38, indexing::SCALAR, -1),
                    input("admission_eos_count", 27, indexing::SUBMISSION_ROW, 0),
                ],
            };
            let plan = LoadPlan {
                reservations: Vec::new(),
                allocations: vec![Allocation {
                    name: "device-0".to_string(),
                    va: 0x4000_0000,
                    size: off + 4096,
                    declared: off + 4096,
                    storage: "device-0".to_string(),
                    extents: 1,
                    stored: 0,
                    arena: 0,
                    memory: crate::manifest::Memory::Device,
                }],
                buffers,
                model_bytes: 0,
                stored_bytes: 0,
                modules: 0,
                kernels: 0,
                graphs: 1,
                concurrency: conc,
                state_pool_bytes: 0,
                scheduler_buffers: 0,
                notes: Vec::new(),
                violations: Vec::new(),
            };
            let cache = CacheContract {
                page_tokens: 128,
                page_tables: vec![PageTableView {
                    buffer: "page_tables".to_string(),
                    page_offset,
                }],
                ..Default::default()
            };
            (contract, plan, cache)
        }

        fn apply_payload(img: &mut BTreeMap<u64, u8>, addr: u64, payload: StagedPayload<'_>) {
            match payload {
                StagedPayload::Bytes(b) => {
                    for (i, &byte) in b.iter().enumerate() {
                        img.insert(addr + i as u64, byte);
                    }
                }
                StagedPayload::Uniform { byte, len } => {
                    for i in 0..len {
                        img.insert(addr + i as u64, byte);
                    }
                }
                StagedPayload::LeI32s(vals) => {
                    for (k, &v) in vals.iter().enumerate() {
                        for (j, &b) in v.to_le_bytes().iter().enumerate() {
                            img.insert(addr + (k * 4 + j) as u64, b);
                        }
                    }
                }
                StagedPayload::LeU32s(vals) => {
                    for (k, &v) in vals.iter().enumerate() {
                        for (j, &b) in v.to_le_bytes().iter().enumerate() {
                            img.insert(addr + (k * 4 + j) as u64, b);
                        }
                    }
                }
                StagedPayload::LeU32sAsI64(vals) => {
                    for (k, &v) in vals.iter().enumerate() {
                        for (j, &b) in u64::from(v).to_le_bytes().iter().enumerate() {
                            img.insert(addr + (k * 8 + j) as u64, b);
                        }
                    }
                }
            }
        }

        let sampling = Sampling::default();
        let toks_a: Vec<u32> = (100..132).collect();
        let toks_b: Vec<u32> = (500..548).collect();
        let toks_c: Vec<u32> = (900..916).collect();
        let pages_a = [3i32, 7, 11, 15];
        let pages_b = [20i32, 21, 22];
        let pages_c = [40i32, 41, 42, 43, 44];

        for &(token_dtype, page_pad, page_offset) in
            &[("int64", 0i64, 0u64), ("int32", -1, 1), ("int64", 7, 0)]
        {
            let (contract, plan, cache) =
                build_prefill_fixture(token_dtype, page_pad, page_offset, false);
            let compiled = CompiledGraphStage::compile(&contract, &plan, Some(&cache));
            let sentinel_base = compiled
                .pending_token_sentinel_va()
                .expect("pending_token_sentinel_va resolved");

            // 1. Multi-lane batched packed prefill with permuted slots & mixed sampling.
            let lanes = [
                Lane {
                    slot: 9,
                    generation: 11,
                    consumed: 256,
                    pending: -1,
                    tokens: &toks_a,
                    pages: &pages_a,
                    state_slot: 72,
                    seed: 1,
                    top_k: 0,
                    sample: true,
                    eos_count: 2,
                },
                Lane {
                    slot: 2,
                    generation: 12,
                    consumed: 0,
                    pending: -1,
                    tokens: &toks_b,
                    pages: &pages_b,
                    state_slot: 16,
                    seed: 2,
                    top_k: 40,
                    sample: false,
                    eos_count: 0,
                },
                Lane {
                    slot: 5,
                    generation: 13,
                    consumed: 512,
                    pending: -1,
                    tokens: &toks_c,
                    pages: &pages_c,
                    state_slot: 40,
                    seed: 3,
                    top_k: 1,
                    sample: true,
                    eos_count: 2,
                },
            ];
            let ctx = StageCtx {
                lanes: &lanes,
                compact_request_rows: false,
                padded_submission_rows: true,
                slot: 0,
                generation: 1,
                seq: 37,
                tokens: &[],
                prompt: &[],
                positions_start: 0,
                consumed: 0,
                snapshot_consumed: 0,
                pending: -1,
                pages: &[],
                state_slot: 1,
                execution_rows: 8,
                snapshot_slot: 2,
                prefix_slot: 1,
                concurrency: plan.concurrency,
                cache: Some(&cache),
                image: None,
                images: &[],
                feature_slot: -1,
                feature_offset: 0,
                image_token: 0,
                audio: None,
                audio_feature_slot: -1,
                audio_feature_offset: 0,
                audio_token: 0,
                sampling: &sampling,
                max_new_tokens: 64,
                eos_ids: &[1, 2],
                eos_count: 2,
                sample: true,
                grammar: None,
            };
            let ref_planned =
                plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, SlotMask::EMPTY);
            let mut ref_img: BTreeMap<u64, u8> = BTreeMap::new();
            for w in &ref_planned.writes {
                let data = w.data.as_deref().unwrap();
                for (i, &b) in data.iter().enumerate() {
                    ref_img.insert(w.addr + i as u64, b);
                }
            }
            for l in lanes.iter().filter(|l| l.sample) {
                let va = sentinel_base + (l.slot as u64) * 8;
                for i in 0..8u64 {
                    ref_img.insert(va + i, 0xFF);
                }
            }

            let mut scratch = Vec::new();
            let mut got_img: BTreeMap<u64, u8> = BTreeMap::new();
            let mut prev_end = 0u64;
            let outcome = compiled
                .stage_direct_packed_prefill_va_ordered(&contract, &ctx, true, &mut scratch, |w| {
                    let len = w.payload.byte_len();
                    if len == 0 {
                        return Ok::<(), ()>(());
                    }
                    assert!(
                        w.addr >= prev_end,
                        "packed prefill writes must be ascending & disjoint ({:#x} < {:#x})",
                        w.addr,
                        prev_end
                    );
                    prev_end = w.addr + len as u64;
                    apply_payload(&mut got_img, w.addr, w.payload);
                    Ok(())
                })
                .unwrap();
            let DirectStageOutcome::Staged(summary) = outcome else {
                panic!("expected Staged for batched ({token_dtype}, pad={page_pad}, off={page_offset})");
            };
            assert_eq!(summary.total_bytes, ref_planned.total_bytes());
            assert_eq!(got_img, ref_img);

            // 2. Single-request prefill (`lanes = &[]`) when `page_offset == 0`.
            if page_offset == 0 {
                let single_ctx = StageCtx {
                    lanes: &[],
                    padded_submission_rows: false,
                    slot: 4,
                    generation: 29,
                    seq: 40,
                    tokens: &toks_b,
                    prompt: &toks_b,
                    positions_start: 128,
                    consumed: 128,
                    snapshot_consumed: 128,
                    pages: &pages_c,
                    state_slot: 32,
                    sample: true,
                    ..ctx
                };
                let ref_single = plan_graph_skip_resident_masks(
                    &contract,
                    &plan,
                    &single_ctx,
                    0,
                    SlotMask::EMPTY,
                );
                let mut ref_single_img: BTreeMap<u64, u8> = BTreeMap::new();
                for w in &ref_single.writes {
                    let data = w.data.as_deref().unwrap();
                    for (i, &b) in data.iter().enumerate() {
                        ref_single_img.insert(w.addr + i as u64, b);
                    }
                }
                for i in 0..8u64 {
                    ref_single_img.insert(sentinel_base + 4 * 8 + i, 0xFF);
                }

                let mut got_single_img: BTreeMap<u64, u8> = BTreeMap::new();
                let mut prev_end = 0u64;
                let single_out = compiled
                    .stage_direct_single_prefill_va_ordered(
                        &contract,
                        &single_ctx,
                        true,
                        &mut scratch,
                        |w| {
                            let len = w.payload.byte_len();
                            if len == 0 {
                                return Ok::<(), ()>(());
                            }
                            assert!(w.addr >= prev_end);
                            prev_end = w.addr + len as u64;
                            apply_payload(&mut got_single_img, w.addr, w.payload);
                            Ok(())
                        },
                    )
                    .unwrap();
                let DirectStageOutcome::Staged(single_sum) = single_out else {
                    panic!("expected Staged for single prefill");
                };
                assert_eq!(single_sum.total_bytes, ref_single.total_bytes());
                assert_eq!(got_single_img, ref_single_img);
                assert_eq!(
                    compiled.direct_single_prefill_bytes_infallibly(&single_ctx, true),
                    Some(single_sum.total_bytes),
                    "O(1) direct_single_prefill_bytes_infallibly must match stage_single total_bytes"
                );
                assert_eq!(
                    compiled.direct_single_prefill_bytes_infallibly(&single_ctx, false),
                    Some(single_sum.total_bytes),
                    "pending sentinel does not alter report total_bytes"
                );
                // Fail-closed edge cases for direct_single_prefill_bytes_infallibly:
                let mut empty_toks = single_ctx.clone();
                empty_toks.tokens = &[];
                assert_eq!(
                    compiled.direct_single_prefill_bytes_infallibly(&empty_toks, true),
                    None
                );
                let mut neg_slot = single_ctx.clone();
                neg_slot.slot = -1;
                assert_eq!(
                    compiled.direct_single_prefill_bytes_infallibly(&neg_slot, true),
                    None
                );
                let mut oob_slot = single_ctx.clone();
                oob_slot.slot = 10_000;
                assert_eq!(
                    compiled.direct_single_prefill_bytes_infallibly(&oob_slot, true),
                    None
                );
                let mut empty_pages = single_ctx.clone();
                empty_pages.pages = &[];
                assert_eq!(
                    compiled.direct_single_prefill_bytes_infallibly(&empty_pages, true),
                    if compiled.direct_prefill_has_page_table() {
                        None
                    } else {
                        Some(single_sum.total_bytes)
                    }
                );
                let mask = [u32::MAX; 4];
                let mut with_gram = single_ctx.clone();
                with_gram.grammar = Some((&mask, true));
                assert_eq!(
                    compiled.direct_single_prefill_bytes_infallibly(&with_gram, true),
                    None
                );

                // The same 512-row buffers can back a smaller, signed 256-row
                // co-execution capture. Do not touch the sink on overflow.
                let mut terminal = contract.clone();
                terminal.name = "coexec_terminal_prefill256".into();
                terminal.pending_token = Some("request_pending_token".into());
                let direct = CompiledGraphStage::compile(&terminal, &plan, Some(&cache));
                let prompt: Vec<u32> = (100..485).collect();
                let mut closing = StageCtx {
                    prompt: &prompt,
                    tokens: &prompt[128..],
                    ..single_ctx
                };
                assert_eq!(
                    direct.direct_single_prefill_bytes_infallibly(&closing, true),
                    None
                );
                assert_eq!(
                    direct
                        .stage_direct_single_prefill_va_ordered::<()>(
                            &terminal,
                            &closing,
                            true,
                            &mut scratch,
                            |_| panic!("oversize terminal launch wrote to the sink"),
                        )
                        .unwrap(),
                    DirectStageOutcome::Fallback
                );
                closing.prompt = &prompt[..384];
                closing.tokens = &prompt[128..384];
                let mut image = BTreeMap::new();
                let result = direct
                    .stage_direct_single_prefill_va_ordered(
                        &terminal,
                        &closing,
                        true,
                        &mut scratch,
                        |w| {
                            apply_payload(&mut image, w.addr, w.payload);
                            Ok::<(), ()>(())
                        },
                    )
                    .unwrap();
                let DirectStageOutcome::Staged(summary) = result else {
                    panic!("full terminal capture must stage directly");
                };
                let reference =
                    plan_graph_skip_resident_masks(&contract, &plan, &closing, 0, SlotMask::EMPTY);
                assert_eq!(summary.total_bytes, reference.total_bytes());
                let mut expected = BTreeMap::new();
                for w in &reference.writes {
                    apply_payload(
                        &mut expected,
                        w.addr,
                        StagedPayload::Bytes(w.data.as_deref().unwrap()),
                    );
                }
                apply_payload(
                    &mut expected,
                    sentinel_base + 4 * 8,
                    StagedPayload::Uniform { byte: 0xff, len: 8 },
                );
                assert_eq!(image, expected);
            }
        }

        // 3. Overlapping buffer layout must safely return Fallback before
        //    invoking the sink (just like speculative VA-cap validation).
        let (ov_contract, ov_plan, ov_cache) = build_prefill_fixture("int64", 0, 0, true);
        let ov_compiled = CompiledGraphStage::compile(&ov_contract, &ov_plan, Some(&ov_cache));
        let ov_lanes = [Lane {
            slot: 0,
            generation: 1,
            consumed: 0,
            pending: -1,
            tokens: &toks_a,
            pages: &pages_a,
            state_slot: 0,
            seed: 0,
            top_k: 0,
            sample: false,
            eos_count: 0,
        }];
        let ov_ctx = StageCtx {
            lanes: &ov_lanes,
            compact_request_rows: false,
            padded_submission_rows: true,
            slot: 0,
            generation: 1,
            seq: 1,
            tokens: &[],
            prompt: &[],
            positions_start: 0,
            consumed: 0,
            snapshot_consumed: 0,
            pending: -1,
            pages: &[],
            state_slot: 0,
            execution_rows: 8,
            snapshot_slot: 0,
            prefix_slot: 0,
            concurrency: ov_plan.concurrency,
            cache: Some(&ov_cache),
            image: None,
            images: &[],
            feature_slot: -1,
            feature_offset: 0,
            image_token: 0,
            audio: None,
            audio_feature_slot: -1,
            audio_feature_offset: 0,
            audio_token: 0,
            sampling: &sampling,
            max_new_tokens: 16,
            eos_ids: &[],
            eos_count: 0,
            sample: false,
            grammar: None,
        };
        let mut scratch = Vec::new();
        let res = ov_compiled
            .stage_direct_packed_prefill_va_ordered(
                &ov_contract,
                &ov_ctx,
                false,
                &mut scratch,
                |_| -> Result<(), ()> {
                    panic!("overlapping prefill must fall back before invoking sink")
                },
            )
            .unwrap();
        assert_eq!(res, DirectStageOutcome::Fallback);
    }
}
