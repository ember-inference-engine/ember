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

use crate::contract::{CacheContract, ContractInput, GraphContract};
use crate::frame::FrameWrite;
use crate::plan::{dtype_width, Allocation, BufferBinding, LoadPlan};
use crate::stage::admission_top_k;

use super::{
    indexing, source_of, stage_with_layout, Planned, StageCtx, ValueSource, SPECULATIVE_KIND,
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

/// The completion frame selected by one direct staging pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectStageSummary {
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

#[derive(Debug, Clone)]
struct CompiledScalarTarget {
    name: &'static str,
    device: String,
    offset: u64,
    alloc_va: u64,
    alloc_size: u64,
}

impl CompiledScalarTarget {
    #[inline]
    fn base_va(&self) -> u64 {
        self.alloc_va.wrapping_add(self.offset)
    }
}

#[derive(Debug, Clone)]
struct CompiledTarget {
    buffer_idx: usize,
    device: String,
    offset: u64,
    alloc_va: u64,
    alloc_size: u64,
    base_va: u64,
    capacity: u64,
    width: u64,
    row: u64,
    row_bytes: Option<u64>,
    page_offset: usize,
    mask_row_valid: bool,
}

#[derive(Debug, Clone)]
struct CompiledInput {
    input_idx: usize,
    source: ValueSource,
    is_spec_prefix_limit: bool,
    is_reserved_executor: bool,
    is_grammar: bool,
    indexing: u64,
    value_offset: i64,
    padding: i64,
    target: Option<CompiledTarget>,
}

#[derive(Debug, Clone, Copy)]
enum VaOrderEntry {
    Input(usize),
    SubmissionSequence,
    FrameIndex,
}

/// Pre-resolved staging table for one [`GraphContract`] against one
/// [`LoadPlan`] and optional [`CacheContract`].
#[derive(Debug, Clone)]
pub struct CompiledGraphStage {
    graph_kind: u64,
    state_rows_per_request: u64,
    device_prefix: bool,
    consumes_pending: bool,
    completion_frames: i64,
    inputs: Vec<CompiledInput>,
    prefill_row: Option<CompiledScalarTarget>,
    submission_sequence: Option<CompiledScalarTarget>,
    frame_index: Option<CompiledScalarTarget>,
    va_order: Vec<VaOrderEntry>,
    direct_spec_eligible: bool,
    direct_static_valid: bool,
    direct_max_slots: u64,
    direct_max_submission_rows: usize,
    direct_has_page_table: bool,
    direct_page_table_needs_len_check: bool,
    direct_single_round_exact: bool,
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
        let mut alloc_map: HashMap<&str, &Allocation> =
            HashMap::with_capacity(plan.allocations.len());
        for a in &plan.allocations {
            alloc_map.entry(a.name.as_str()).or_insert(a);
        }

        let resolve_scalar = |name: &'static str| -> Option<CompiledScalarTarget> {
            let &(_, buffer) = buffer_map.get(name)?;
            let device = buffer.device.as_ref()?;
            let offset = buffer.offset?;
            let allocation = *alloc_map.get(device.as_str())?;
            Some(CompiledScalarTarget {
                name,
                device: device.clone(),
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
        let mut inputs = Vec::with_capacity(contract.inputs.len());
        let mut estimated_per_lane_writes = 0usize;
        let mut estimated_fixed_writes = 3usize;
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
                    let allocation = *alloc_map.get(device.as_str())?;
                    let width = dtype_width(&buffer.dtype);
                    let non_scalar_row = buffer
                        .shape
                        .get(1..)
                        .map_or(1, |s| s.iter().product::<u64>())
                        .max(1);
                    let row = if input.indexing == indexing::SCALAR {
                        if width > 0 {
                            (buffer.capacity / width).max(1)
                        } else {
                            1
                        }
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
                        offset,
                        alloc_va: allocation.va,
                        alloc_size: allocation.size,
                        base_va: allocation.va.wrapping_add(offset),
                        capacity: buffer.capacity,
                        width,
                        row,
                        row_bytes,
                        page_offset,
                        mask_row_valid,
                    })
                });

            if !is_reserved_executor {
                if input.indexing == indexing::REQUEST_ROW {
                    estimated_per_lane_writes += 1;
                } else {
                    estimated_fixed_writes += 1;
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
                source,
                is_spec_prefix_limit,
                is_reserved_executor,
                is_grammar,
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

        Self {
            graph_kind: contract.kind,
            state_rows_per_request: contract.state_rows_per_request,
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
        skip_unconstrained_grammar_slots: u64,
    ) -> Planned {
        let mut out = Planned::default();
        let lane_cap = ctx.lanes.len().max(1);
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
            let buffer = &plan.buffers[target.buffer_idx];

            if !ctx.lanes.is_empty() && compiled.indexing == indexing::REQUEST_ROW {
                let skip_resident_mask = skip_unconstrained_grammar_slots != 0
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
                    && !ctx.compact_request_rows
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

                let mut lane_ctx = ctx.clone();
                for lane in ctx.lanes {
                    if skip_resident_mask
                        && u64::try_from(lane.slot).is_ok_and(|slot| {
                            slot < 64 && (skip_unconstrained_grammar_slots & (1u64 << slot)) != 0
                        })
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

            if skip_unconstrained_grammar_slots != 0
                && compiled.indexing == indexing::REQUEST_ROW
                && compiled.source == ValueSource::GrammarMask
                && compiled.value_offset == 0
                && ctx.grammar.is_none()
                && !ctx.compact_request_rows
                && target.mask_row_valid
                && u64::try_from(ctx.slot).is_ok_and(|slot| {
                    slot < 64 && (skip_unconstrained_grammar_slots & (1u64 << slot)) != 0
                })
            {
                continue;
            }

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
        skip_unconstrained_grammar_slots: u64,
        out_writes: &mut Vec<FrameWrite>,
        failed: &mut bool,
    ) -> bool {
        use ValueSource::*;
        let Some(row_bytes) = target.row_bytes else {
            return false;
        };
        match compiled.source {
            GrammarMask | CopyTokenIds | CopyConsumedTokens | CopyGrammarMask => {
                if row_bytes > target.capacity {
                    *failed = true;
                    return true;
                }
                let Ok(len) = usize::try_from(row_bytes) else {
                    *failed = true;
                    return true;
                };
                for lane in ctx.lanes {
                    if skip_resident_mask
                        && u64::try_from(lane.slot).is_ok_and(|slot| {
                            slot < 64 && (skip_unconstrained_grammar_slots & (1u64 << slot)) != 0
                        })
                    {
                        continue;
                    }
                    let Some(row_offset) = (lane.slot.max(0) as u64).checked_mul(row_bytes) else {
                        *failed = true;
                        return true;
                    };
                    let at = target.offset + row_offset;
                    out_writes.push(FrameWrite {
                        launch,
                        buffer: input.name.clone(),
                        offset: at,
                        alloc: Some(target.device.clone()),
                        len,
                        data: Some(vec![0xFFu8; len]),
                        addr: target.alloc_va + at,
                        synchronous: false,
                        stream: None,
                    });
                }
                true
            }
            CopyTokenCount | CopyGeneration | CopyGrammarCount
                if matches!(compiled.padding, 0 | -1) =>
            {
                if row_bytes > target.capacity {
                    *failed = true;
                    return true;
                }
                let Ok(len) = usize::try_from(row_bytes) else {
                    *failed = true;
                    return true;
                };
                let fill_byte = if compiled.padding == 0 {
                    0x00u8
                } else {
                    0xFFu8
                };
                for lane in ctx.lanes {
                    let Some(row_offset) = (lane.slot.max(0) as u64).checked_mul(row_bytes) else {
                        *failed = true;
                        return true;
                    };
                    let at = target.offset + row_offset;
                    out_writes.push(FrameWrite {
                        launch,
                        buffer: input.name.clone(),
                        offset: at,
                        alloc: Some(target.device.clone()),
                        len,
                        data: Some(vec![fill_byte; len]),
                        addr: target.alloc_va + at,
                        synchronous: false,
                        stream: None,
                    });
                }
                true
            }
            LiveStateRows if target.width == 8 => {
                if row_bytes > target.capacity {
                    *failed = true;
                    return true;
                }
                let Ok(len) = usize::try_from(row_bytes) else {
                    *failed = true;
                    return true;
                };
                let Ok(row_usize) = usize::try_from(target.row) else {
                    *failed = true;
                    return true;
                };
                let occupied = ctx
                    .execution_rows
                    .max(contract.state_rows_per_request)
                    .max(1);
                let live_cols = (occupied as usize).min(row_usize);
                for lane in ctx.lanes {
                    let Some(row_offset) = (lane.slot.max(0) as u64).checked_mul(row_bytes) else {
                        *failed = true;
                        return true;
                    };
                    let mut bytes = vec![0u8; len];
                    for c in 0..live_cols {
                        let v = lane.state_slot + c as i64;
                        bytes[c * 8..(c + 1) * 8].copy_from_slice(&v.to_le_bytes());
                    }
                    let at = target.offset + row_offset;
                    out_writes.push(FrameWrite {
                        launch,
                        buffer: input.name.clone(),
                        offset: at,
                        alloc: Some(target.device.clone()),
                        len,
                        data: Some(bytes),
                        addr: target.alloc_va + at,
                        synchronous: false,
                        stream: None,
                    });
                }
                true
            }
            PageTable if self.graph_kind == SPECULATIVE_KIND && target.width == 4 => {
                let page_offset = target.page_offset;
                let row_usize = target.row as usize;
                for lane in ctx.lanes {
                    if lane.pages.is_empty() {
                        *failed = true;
                        return true;
                    }
                    let Some(row_offset) = (lane.slot.max(0) as u64).checked_mul(row_bytes) else {
                        *failed = true;
                        return true;
                    };
                    let slice = lane.pages.get(page_offset..).unwrap_or(&[]);
                    let n = slice.len().min(row_usize);
                    let Some(nbytes) = (n as u64).checked_mul(4) else {
                        *failed = true;
                        return true;
                    };
                    if nbytes > target.capacity {
                        *failed = true;
                        return true;
                    }
                    let mut bytes = vec![0u8; n * 4];
                    for (dst, &p) in bytes.chunks_exact_mut(4).zip(&slice[..n]) {
                        dst.copy_from_slice(&p.to_le_bytes());
                    }
                    let at = target.offset + row_offset;
                    out_writes.push(FrameWrite {
                        launch,
                        buffer: input.name.clone(),
                        offset: at,
                        alloc: Some(target.device.clone()),
                        len: bytes.len(),
                        data: Some(bytes),
                        addr: target.alloc_va + at,
                        synchronous: false,
                        stream: None,
                    });
                }
                true
            }
            _ => false,
        }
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
        mut sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        if !self.direct_spec_eligible
            || !self.direct_static_valid
            || ctx.lanes.is_empty()
            || ctx.compact_request_rows
            || ctx.grammar.is_some_and(|(_, on)| on)
        {
            return Ok(DirectStageOutcome::Fallback);
        }

        // Compute max physical slot, verify non-negative slots (and non-empty
        // page tables when required), and detect whether lanes are already
        // ascending by slot in one single pass.
        let lanes = ctx.lanes;
        let mut max_slot = 0u64;
        let mut slots_ascending = true;
        let mut prev_slot = -1i64;
        let has_page_table = self.direct_has_page_table;
        for lane in lanes {
            if lane.slot < 0 || (has_page_table && lane.pages.is_empty()) {
                return Ok(DirectStageOutcome::Fallback);
            }
            if lane.slot <= prev_slot {
                slots_ascending = false;
            }
            prev_slot = lane.slot;
            max_slot = max_slot.max(lane.slot as u64);
        }

        // Sort lane indices by physical slot when lanes are permuted, using an
        // inline stack buffer for C <= 32 waves (zero heap allocation).
        const INLINE_LANES: usize = 32;
        let mut stack_order = [0usize; INLINE_LANES];
        let mut heap_order: Vec<usize> = Vec::new();
        let lane_order: Option<&[usize]> = if slots_ascending {
            None
        } else if lanes.len() <= INLINE_LANES {
            for (i, slot_idx) in stack_order[..lanes.len()].iter_mut().enumerate() {
                *slot_idx = i;
            }
            stack_order[..lanes.len()].sort_unstable_by_key(|&i| lanes[i].slot);
            if stack_order[..lanes.len()]
                .windows(2)
                .any(|w| lanes[w[0]].slot == lanes[w[1]].slot)
            {
                return Ok(DirectStageOutcome::Fallback);
            }
            Some(&stack_order[..lanes.len()])
        } else {
            heap_order.extend(0..lanes.len());
            heap_order.sort_unstable_by_key(|&i| lanes[i].slot);
            if heap_order
                .windows(2)
                .any(|w| lanes[w[0]].slot == lanes[w[1]].slot)
            {
                return Ok(DirectStageOutcome::Fallback);
            }
            Some(&heap_order)
        };

        // O(1) capacity & pairwise-disjoint VA proof against compile-time caps
        // computed once in `CompiledGraphStage::compile`.
        let live_n = lanes.len();
        let out_submission_rows = if ctx.padded_submission_rows {
            usize::try_from(ctx.concurrency.max(1))
                .unwrap_or(usize::MAX)
                .max(live_n)
        } else {
            live_n
        };
        if out_submission_rows == usize::MAX
            || out_submission_rows > self.direct_max_submission_rows
            || max_slot
                .checked_add(1)
                .is_none_or(|slots| slots > self.direct_max_slots)
        {
            return Ok(DirectStageOutcome::Fallback);
        }

        if self.direct_page_table_needs_len_check {
            for &entry in &self.va_order {
                let VaOrderEntry::Input(idx) = entry else {
                    continue;
                };
                let compiled = &self.inputs[idx];
                if compiled.indexing != indexing::REQUEST_ROW
                    || compiled.source != ValueSource::PageTable
                {
                    continue;
                }
                let target = compiled
                    .target
                    .as_ref()
                    .expect("validated direct target exists");
                for lane in lanes {
                    let n = lane
                        .pages
                        .len()
                        .saturating_sub(target.page_offset)
                        .min(target.row as usize);
                    let Some(nb) = (n as u64).checked_mul(4) else {
                        return Ok(DirectStageOutcome::Fallback);
                    };
                    if nb > target.capacity {
                        return Ok(DirectStageOutcome::Fallback);
                    }
                }
            }
        }

        // All invariants verified: stream every write in ascending device VA
        // order with zero per-write allocations.
        for &entry in &self.va_order {
            match entry {
                VaOrderEntry::SubmissionSequence => {
                    let Some(ref t) = self.submission_sequence else {
                        continue;
                    };
                    let bytes = ctx.seq.to_le_bytes();
                    sink(StagedWrite {
                        buffer: t.name,
                        alloc: &t.device,
                        alloc_va: t.alloc_va,
                        alloc_size: t.alloc_size,
                        offset: t.offset,
                        addr: t.alloc_va + t.offset,
                        payload: StagedPayload::Bytes(&bytes),
                    })?;
                }
                VaOrderEntry::FrameIndex => {
                    let Some(ref t) = self.frame_index else {
                        continue;
                    };
                    let bytes = (self.completion_frame(ctx.seq) as i32).to_le_bytes();
                    sink(StagedWrite {
                        buffer: t.name,
                        alloc: &t.device,
                        alloc_va: t.alloc_va,
                        alloc_size: t.alloc_size,
                        offset: t.offset,
                        addr: t.alloc_va + t.offset,
                        payload: StagedPayload::Bytes(&bytes),
                    })?;
                }
                VaOrderEntry::Input(idx) => {
                    let compiled = &self.inputs[idx];
                    let input = &contract.inputs[compiled.input_idx];
                    let target = compiled
                        .target
                        .as_ref()
                        .expect("validated direct target exists");
                    emit_direct_input(
                        compiled,
                        target,
                        input,
                        ctx,
                        self.state_rows_per_request,
                        out_submission_rows,
                        lane_order,
                        scratch,
                        &mut sink,
                    )?;
                }
            }
        }

        Ok(DirectStageOutcome::Staged(DirectStageSummary {
            completion_frame: self.completion_frame(ctx.seq),
        }))
    }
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
fn for_each_ordered_lane<E>(
    lanes: &[super::Lane<'_>],
    lane_order: Option<&[usize]>,
    mut f: impl FnMut(&super::Lane<'_>) -> Result<(), E>,
) -> Result<(), E> {
    match lane_order {
        None => {
            for lane in lanes {
                f(lane)?;
            }
        }
        Some(order) => {
            for &idx in order {
                f(&lanes[idx])?;
            }
        }
    }
    Ok(())
}

#[inline]
fn write_submission_scalars(
    scratch: &mut Vec<u8>,
    width: u64,
    lanes: &[super::Lane<'_>],
    out_submission_rows: usize,
    padding: i64,
    mut value_of: impl FnMut(&super::Lane<'_>) -> i64,
) {
    let w = width as usize;
    let nbytes = out_submission_rows * w;
    scratch.clear();
    scratch.resize(nbytes, 0);
    match width {
        8 => {
            let (live_dst, pad_dst) = scratch.split_at_mut(lanes.len() * 8);
            for (slot, lane) in live_dst.chunks_exact_mut(8).zip(lanes) {
                slot.copy_from_slice(&value_of(lane).to_le_bytes());
            }
            if !pad_dst.is_empty() {
                let pad_bytes = padding.to_le_bytes();
                for slot in pad_dst.chunks_exact_mut(8) {
                    slot.copy_from_slice(&pad_bytes);
                }
            }
        }
        4 => {
            let (live_dst, pad_dst) = scratch.split_at_mut(lanes.len() * 4);
            for (slot, lane) in live_dst.chunks_exact_mut(4).zip(lanes) {
                slot.copy_from_slice(&(value_of(lane) as i32).to_le_bytes());
            }
            if !pad_dst.is_empty() {
                let pad_bytes = (padding as i32).to_le_bytes();
                for slot in pad_dst.chunks_exact_mut(4) {
                    slot.copy_from_slice(&pad_bytes);
                }
            }
        }
        1 => {
            let (live_dst, pad_dst) = scratch.split_at_mut(lanes.len());
            for (slot, lane) in live_dst.iter_mut().zip(lanes) {
                *slot = value_of(lane) as u8;
            }
            pad_dst.fill(padding as u8);
        }
        _ => unreachable!("validated width 1|4|8"),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_direct_input<E>(
    compiled: &CompiledInput,
    target: &CompiledTarget,
    input: &ContractInput,
    ctx: &StageCtx,
    state_rows_per_request: u64,
    out_submission_rows: usize,
    lane_order: Option<&[usize]>,
    scratch: &mut Vec<u8>,
    sink: &mut impl FnMut(StagedWrite<'_>) -> Result<(), E>,
) -> Result<(), E> {
    use ValueSource::*;
    let row_bytes = target.row_bytes.expect("validated row_bytes");
    let lanes = ctx.lanes;

    match compiled.indexing {
        indexing::REQUEST_ROW => match compiled.source {
            GrammarMask | CopyTokenIds | CopyConsumedTokens | CopyGrammarMask => {
                let len = row_bytes as usize;
                for_each_ordered_lane(lanes, lane_order, |lane| {
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    sink(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::Uniform { byte: 0xFF, len },
                    })
                })
            }
            CopyTokenCount | CopyGeneration | CopyGrammarCount => {
                let len = row_bytes as usize;
                let byte = if compiled.padding == 0 {
                    0x00u8
                } else {
                    0xFFu8
                };
                for_each_ordered_lane(lanes, lane_order, |lane| {
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    sink(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::Uniform { byte, len },
                    })
                })
            }
            LiveStateRows => {
                let len = row_bytes as usize;
                let occupied = ctx.execution_rows.max(state_rows_per_request).max(1);
                let live_cols = (occupied as usize).min(target.row as usize);
                for_each_ordered_lane(lanes, lane_order, |lane| {
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    scratch.clear();
                    scratch.resize(len, 0);
                    for (c, dst) in scratch[..live_cols * 8].chunks_exact_mut(8).enumerate() {
                        let v = lane.state_slot + c as i64;
                        dst.copy_from_slice(&v.to_le_bytes());
                    }
                    sink(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::Bytes(&scratch[..len]),
                    })
                })
            }
            PageTable => {
                let page_offset = target.page_offset;
                let max_row = target.row as usize;
                for_each_ordered_lane(lanes, lane_order, |lane| {
                    let at = target.offset + (lane.slot as u64) * row_bytes;
                    let slice = lane.pages.get(page_offset..).unwrap_or(&[]);
                    let n = slice.len().min(max_row);
                    let vals = &slice[..n];
                    sink(StagedWrite {
                        buffer: &input.name,
                        alloc: &target.device,
                        alloc_va: target.alloc_va,
                        alloc_size: target.alloc_size,
                        offset: at,
                        addr: target.alloc_va + at,
                        payload: StagedPayload::LeI32s(vals),
                    })
                })
            }
            _ => unreachable!("direct_spec_eligible validated REQUEST_ROW source"),
        },
        indexing::SUBMISSION_ROW => {
            let width = target.width;
            let nbytes = out_submission_rows * (width as usize);
            if compiled.source == GrammarEnabled && compiled.padding == 0 {
                return sink(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform {
                        byte: 0x00,
                        len: nbytes,
                    },
                });
            }
            if compiled.source == GrammarEnabled {
                scratch.clear();
                scratch.reserve(nbytes);
                push_scalar_le(scratch, width, 0);
                for _ in 1..out_submission_rows {
                    push_scalar_le(scratch, width, compiled.padding);
                }
            } else if compiled.is_spec_prefix_limit {
                write_submission_scalars(
                    scratch,
                    width,
                    lanes,
                    out_submission_rows,
                    compiled.padding,
                    |l| l.tokens.len() as i64,
                );
            } else {
                match compiled.source {
                    RequestSlot => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.slot,
                    ),
                    RequestGeneration => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.generation,
                    ),
                    LiveStateRow => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.state_slot,
                    ),
                    SampleEnabled => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| i64::from(l.sample),
                    ),
                    ConsumedTokens | SnapshotConsumedTokens => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.consumed,
                    ),
                    QueryLength => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.tokens.len() as i64,
                    ),
                    PendingToken => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.pending,
                    ),
                    SamplingSeed => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| l.seed as i64,
                    ),
                    SamplingTopK => write_submission_scalars(
                        scratch,
                        width,
                        lanes,
                        out_submission_rows,
                        compiled.padding,
                        |l| i64::from(admission_top_k(l.top_k)),
                    ),
                    _ => unreachable!("direct_spec_eligible validated SUBMISSION_ROW"),
                }
            }
            sink(StagedWrite {
                buffer: &input.name,
                alloc: &target.device,
                alloc_va: target.alloc_va,
                alloc_size: target.alloc_size,
                offset: target.offset,
                addr: target.alloc_va + target.offset,
                payload: StagedPayload::Bytes(&scratch[..nbytes]),
            })
        }
        indexing::SCALAR => {
            let width = target.width;
            if compiled.source == LiveRows {
                let len = width as usize;
                let mut buf = [0u8; 8];
                match width {
                    8 => buf.copy_from_slice(&(lanes.len() as i64).to_le_bytes()),
                    4 => buf[..4].copy_from_slice(&(lanes.len() as i32).to_le_bytes()),
                    _ => unreachable!("validated LiveRows width 4|8"),
                }
                return sink(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Bytes(&buf[..len]),
                });
            }
            let elems = target.row as usize;
            let len = elems * (width as usize);
            if compiled.padding == 0 {
                return sink(StagedWrite {
                    buffer: &input.name,
                    alloc: &target.device,
                    alloc_va: target.alloc_va,
                    alloc_size: target.alloc_size,
                    offset: target.offset,
                    addr: target.alloc_va + target.offset,
                    payload: StagedPayload::Uniform { byte: 0x00, len },
                });
            }
            scratch.clear();
            scratch.reserve(len);
            push_scalar_le(scratch, width, 0);
            for _ in 1..elems {
                push_scalar_le(scratch, width, compiled.padding);
            }
            sink(StagedWrite {
                buffer: &input.name,
                alloc: &target.device,
                alloc_va: target.alloc_va,
                alloc_size: target.alloc_size,
                offset: target.offset,
                addr: target.alloc_va + target.offset,
                payload: StagedPayload::Bytes(&scratch[..len]),
            })
        }
        _ => unreachable!("direct_spec_eligible validated indexing"),
    }
}

#[inline]
fn push_scalar_le(dst: &mut Vec<u8>, width: u64, value: i64) {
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

            for skip_mask in [0u64, (1u64 << 1) | (1u64 << 7), (1u64 << 8) - 1] {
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
            let ref_planned = plan_graph_skip_resident_masks(&contract, &plan, &ctx, 0, 0);
            let mut ref_img: BTreeMap<u64, u8> = BTreeMap::new();
            for w in &ref_planned.writes {
                for (i, &b) in w.data.as_ref().unwrap().iter().enumerate() {
                    assert!(ref_img.insert(w.addr + i as u64, b).is_none());
                }
            }
            let mut got_img: BTreeMap<u64, u8> = BTreeMap::new();
            let mut emitted_bytes = 0;
            let mut prev_end = 0u64;
            let mut scratch = Vec::new();
            let outcome = compiled
                .stage_direct_speculative_va_ordered(&contract, &ctx, &mut scratch, |w| {
                    let len = w.payload.byte_len();
                    emitted_bytes += len;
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
                    }
                    Ok(())
                })
                .unwrap();
            let DirectStageOutcome::Staged(summary) = outcome else {
                panic!("expected direct staging to succeed for abi6={abi6}");
            };
            assert_eq!(emitted_bytes, ref_planned.total_bytes());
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
                let ref_planned =
                    plan_graph_skip_resident_masks(&contract, &plan, &single_ctx, 0, 0);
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
                let mut emitted_bytes = 0;
                let outcome = compiled
                    .stage_direct_speculative_va_ordered(&contract, &batch_ctx, &mut scratch, |w| {
                        emitted_bytes += w.payload.byte_len();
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
                        }
                        Ok::<(), ()>(())
                    })
                    .unwrap();
                let DirectStageOutcome::Staged(_) = outcome else {
                    panic!("expected Staged outcome");
                };
                assert_eq!(emitted_bytes, ref_planned.total_bytes());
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
}
