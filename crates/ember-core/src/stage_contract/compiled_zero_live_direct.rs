//! Zero-allocation VA-ordered direct staging for zero-live DP-EP participant
//! launches (`lanes == []`, `padded_submission_rows == true`, `slot < 0`,
//! `sample == false`, `grammar == None`) across all collective graph families
//! (`decode*`, `packed-speculative*`, `packed-proposal*`, `prefill*`,
//! `terminal_prefill*`, `packed_prefill*`, `terminal_packed_prefill*`,
//! `resume*`).
//!
//! When a DP4-EP4 rank has no active lanes for a world-elected collective
//! wave, it still launches the elected graph with `live_rows = 0` and padded
//! submission rows so every `PCIeEpAllToAll` barrier stays in lockstep. Under
//! `is_zero_live_batch(ctx)`, every `REQUEST_ROW` input is skipped, every
//! `PACKED_TOKEN` input emits zero bytes, and every remaining `SUBMISSION_ROW`
//! / `SCALAR` / executor scalar write has a compile-time-known VA layout and
//! uniform fill pattern (varying only in `submission_sequence` and
//! `frame_index`).
//!
//! [`DirectZeroLivePlan`] pre-validates those invariants once per
//! [`super::CompiledGraphStage`], proving strictly ascending pairwise-disjoint
//! VA intervals and capacity bounds at compile time so each zero-live wave
//! streams directly into the caller's pinned upload arena with zero
//! intermediate `Planned`, `FrameWrite`, `String`, or `Vec<u8>` allocations.

use crate::contract::GraphContract;

use super::compiled::{
    push_scalar_le, CompiledInput, CompiledScalarTarget, DirectStageOutcome, DirectStageSummary,
    StagedPayload, StagedWrite,
};
use super::{indexing, ValueSource};

#[derive(Debug, Clone, Copy)]
enum ZeroLiveInputKind {
    /// `SUBMISSION_ROW` input filled uniformly with `compiled.padding` across
    /// `concurrency * row` elements (`lanes == []`).
    PaddedSub,
    /// `SUBMISSION_ROW` `PromptLookaheadToken | PromptLookaheadLength` filled
    /// uniformly with `0x00` across `concurrency * row` elements.
    ZeroSub,
    /// `SUBMISSION_ROW` `GrammarEnabled` (`row == 1`): element 0 = `0`,
    /// elements `1..concurrency` = `compiled.padding`.
    GrammarEnabledSub,
    /// `SCALAR` `LiveRows`: single `0i32` / `0i64` scalar (`target.width` zero bytes).
    LiveRowsZero,
    /// `SCALAR` `GrammarEnabled`: element 0 = `0`, elements `1..target.row` =
    /// `compiled.padding`.
    GrammarEnabledScalar,
    /// `SCALAR` `PromptLookaheadToken | PromptLookaheadLength`: `elements * width`
    /// zero bytes.
    ZeroScalar,
}

#[derive(Debug, Clone, Copy)]
enum ZeroLiveVaEntry {
    Input { idx: usize, kind: ZeroLiveInputKind },
    PrefillRow,
    SubmissionSequence,
    FrameIndex,
}

/// Pre-validated VA-ordered direct staging plan for zero-live DP-EP launches
/// of one graph contract.
#[derive(Debug, Clone)]
pub(super) struct DirectZeroLivePlan {
    va_order: Vec<ZeroLiveVaEntry>,
    max_submission_rows: usize,
}

impl DirectZeroLivePlan {
    /// Compile and validate a zero-live VA-ordered staging plan for `contract`.
    /// Returns `None` when any input is unresolved, uses a non-direct source,
    /// or has potentially overlapping or overflowing VA intervals; callers then
    /// fall back transparently to `plan_graph_skip_resident_masks`.
    pub(super) fn compile(
        contract: &GraphContract,
        inputs: &[CompiledInput],
        prefill_row: Option<&CompiledScalarTarget>,
        submission_sequence: Option<&CompiledScalarTarget>,
        frame_index: Option<&CompiledScalarTarget>,
    ) -> Option<Self> {
        let is_prefill =
            crate::contract::is_prefill_operation(contract.kind) || contract.kind == 12;
        let prefill_row = is_prefill.then_some(prefill_row).flatten();

        let mut va_items: Vec<(u64, usize, ZeroLiveVaEntry)> = Vec::with_capacity(inputs.len() + 3);
        let mut order = 0usize;

        for (idx, compiled) in inputs.iter().enumerate() {
            if compiled.is_reserved_executor {
                continue;
            }
            let target = compiled.target.as_ref()?;
            match compiled.indexing {
                indexing::REQUEST_ROW => {
                    // Under `lanes.is_empty()` (`zero_live`), every `REQUEST_ROW`
                    // input emits zero writes without touching `skipped`.
                    continue;
                }
                indexing::PACKED_TOKEN => {
                    // Under `zero_live`, `count == 0`, so `stage_with_layout`
                    // emits an empty 0-byte write (no H2D bytes). Require
                    // `target.width > 0` to match `FastNonRequest::ZeroLivePackedToken`.
                    if target.width == 0 {
                        return None;
                    }
                    continue;
                }
                indexing::SUBMISSION_ROW => {
                    if compiled.is_audio_tensor
                        || !matches!(target.width, 1 | 4 | 8)
                        || target.row_bytes.is_none_or(|b| b == 0)
                    {
                        return None;
                    }
                    let kind = match compiled.source {
                        ValueSource::PromptLookaheadToken | ValueSource::PromptLookaheadLength => {
                            ZeroLiveInputKind::ZeroSub
                        }
                        ValueSource::GrammarEnabled
                            if target.row == 1 && compiled.value_offset == 0 =>
                        {
                            ZeroLiveInputKind::GrammarEnabledSub
                        }
                        _ if compiled.value_offset == 0 && is_zero_live_padded_sub(compiled) => {
                            ZeroLiveInputKind::PaddedSub
                        }
                        _ => return None,
                    };
                    va_items.push((target.base_va, order, ZeroLiveVaEntry::Input { idx, kind }));
                    order += 1;
                }
                indexing::SCALAR => {
                    if compiled.is_audio_tensor
                        || compiled.value_offset != 0
                        || !matches!(target.width, 1 | 4 | 8)
                    {
                        return None;
                    }
                    let kind = match compiled.source {
                        ValueSource::LiveRows
                            if matches!(target.width, 4 | 8) && target.width <= target.capacity =>
                        {
                            ZeroLiveInputKind::LiveRowsZero
                        }
                        ValueSource::ImageFeatureSlot => {
                            // `batched && lanes.is_empty()` writes 0 bytes.
                            continue;
                        }
                        ValueSource::GrammarEnabled
                            if target
                                .row_bytes
                                .is_some_and(|b| b > 0 && b <= target.capacity) =>
                        {
                            ZeroLiveInputKind::GrammarEnabledScalar
                        }
                        ValueSource::PromptLookaheadToken | ValueSource::PromptLookaheadLength
                            if target.elements > 0
                                && target
                                    .elements
                                    .checked_mul(target.width)
                                    .is_some_and(|b| b <= target.capacity) =>
                        {
                            ZeroLiveInputKind::ZeroScalar
                        }
                        _ => return None,
                    };
                    va_items.push((target.base_va, order, ZeroLiveVaEntry::Input { idx, kind }));
                    order += 1;
                }
                _ => return None,
            }
        }

        if let Some(t) = prefill_row {
            va_items.push((t.base_va(), order, ZeroLiveVaEntry::PrefillRow));
            order += 1;
        }
        if let Some(t) = submission_sequence {
            va_items.push((t.base_va(), order, ZeroLiveVaEntry::SubmissionSequence));
            order += 1;
        }
        if let Some(t) = frame_index {
            va_items.push((t.base_va(), order, ZeroLiveVaEntry::FrameIndex));
        }

        va_items.sort_unstable_by_key(|&(va, ord, _)| (va, ord));
        let va_order: Vec<ZeroLiveVaEntry> = va_items.into_iter().map(|(_, _, e)| e).collect();

        let mut bases = Vec::with_capacity(va_order.len());
        for &entry in &va_order {
            let base = match entry {
                ZeroLiveVaEntry::PrefillRow => {
                    prefill_row?.alloc_va.checked_add(prefill_row?.offset)
                }
                ZeroLiveVaEntry::SubmissionSequence => submission_sequence?
                    .alloc_va
                    .checked_add(submission_sequence?.offset),
                ZeroLiveVaEntry::FrameIndex => {
                    frame_index?.alloc_va.checked_add(frame_index?.offset)
                }
                ZeroLiveVaEntry::Input { idx, .. } => {
                    let t = inputs[idx].target.as_ref()?;
                    t.alloc_va.checked_add(t.offset)
                }
            }?;
            bases.push((entry, base));
        }

        let mut max_submission_rows = usize::MAX;
        for i in 0..bases.len() {
            let (entry, base) = bases[i];
            let avail = if i + 1 < bases.len() {
                bases[i + 1].1.checked_sub(base)?
            } else {
                u64::MAX - base
            };

            match entry {
                ZeroLiveVaEntry::PrefillRow => {
                    let t = prefill_row?;
                    if 4 > avail || (t.alloc_size != 0 && t.offset.checked_add(4)? > t.alloc_size) {
                        return None;
                    }
                }
                ZeroLiveVaEntry::SubmissionSequence => {
                    let t = submission_sequence?;
                    if 8 > avail || (t.alloc_size != 0 && t.offset.checked_add(8)? > t.alloc_size) {
                        return None;
                    }
                }
                ZeroLiveVaEntry::FrameIndex => {
                    let t = frame_index?;
                    if 4 > avail || (t.alloc_size != 0 && t.offset.checked_add(4)? > t.alloc_size) {
                        return None;
                    }
                }
                ZeroLiveVaEntry::Input { idx, kind } => {
                    let target = inputs[idx].target.as_ref()?;
                    let alloc_avail = if target.alloc_size != 0 {
                        target.alloc_size.checked_sub(target.offset)?
                    } else {
                        u64::MAX
                    };
                    match kind {
                        ZeroLiveInputKind::PaddedSub
                        | ZeroLiveInputKind::ZeroSub
                        | ZeroLiveInputKind::GrammarEnabledSub => {
                            let row_bytes = target.row_bytes?;
                            if row_bytes == 0 {
                                return None;
                            }
                            let cap_rows = target.capacity.min(avail).min(alloc_avail) / row_bytes;
                            max_submission_rows = max_submission_rows
                                .min(usize::try_from(cap_rows).unwrap_or(usize::MAX));
                        }
                        ZeroLiveInputKind::LiveRowsZero => {
                            let len = target.width;
                            if len > avail || len > alloc_avail {
                                return None;
                            }
                        }
                        ZeroLiveInputKind::GrammarEnabledScalar => {
                            let len = target.row_bytes?;
                            if len > avail || len > alloc_avail {
                                return None;
                            }
                        }
                        ZeroLiveInputKind::ZeroScalar => {
                            let len = target.elements.checked_mul(target.width)?;
                            if len > avail || len > alloc_avail {
                                return None;
                            }
                        }
                    }
                }
            }
        }

        Some(Self {
            va_order,
            max_submission_rows,
        })
    }

    /// Stream every write of a zero-live DP-EP participant launch for
    /// `(concurrency, seq)` in strictly ascending, pairwise-disjoint device-VA
    /// order. Returns [`DirectStageOutcome::Fallback`] if `concurrency` exceeds
    /// any submission buffer's validated capacity.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_zero_live<E>(
        &self,
        contract: &GraphContract,
        inputs: &[CompiledInput],
        completion_frame: usize,
        prefill_row: Option<&CompiledScalarTarget>,
        submission_sequence: Option<&CompiledScalarTarget>,
        frame_index: Option<&CompiledScalarTarget>,
        concurrency: u64,
        seq: i64,
        scratch: &mut Vec<u8>,
        mut sink: impl FnMut(StagedWrite<'_>) -> Result<(), E>,
    ) -> Result<DirectStageOutcome, E> {
        let rows = usize::try_from(concurrency.max(1)).unwrap_or(usize::MAX);
        if rows == usize::MAX || rows > self.max_submission_rows {
            return Ok(DirectStageOutcome::Fallback);
        }

        let mut total_bytes = 0usize;
        for &entry in &self.va_order {
            match entry {
                ZeroLiveVaEntry::PrefillRow => {
                    if let Some(t) = prefill_row {
                        let bytes = 1i32.to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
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
                }
                ZeroLiveVaEntry::SubmissionSequence => {
                    if let Some(t) = submission_sequence {
                        let bytes = seq.to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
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
                }
                ZeroLiveVaEntry::FrameIndex => {
                    if let Some(t) = frame_index {
                        let bytes = (completion_frame as i32).to_le_bytes();
                        total_bytes = total_bytes.saturating_add(bytes.len());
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
                }
                ZeroLiveVaEntry::Input { idx, kind } => {
                    let compiled = &inputs[idx];
                    let input = &contract.inputs[compiled.input_idx];
                    let target = compiled
                        .target
                        .as_ref()
                        .expect("validated direct zero-live target exists");
                    let written = match kind {
                        ZeroLiveInputKind::PaddedSub => {
                            let row_bytes = target.row_bytes.expect("validated row_bytes") as usize;
                            let nbytes = rows * row_bytes;
                            if compiled.padding == 0 {
                                sink(StagedWrite {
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
                                })?;
                            } else if compiled.padding == -1 {
                                sink(StagedWrite {
                                    buffer: &input.name,
                                    alloc: &target.device,
                                    alloc_va: target.alloc_va,
                                    alloc_size: target.alloc_size,
                                    offset: target.offset,
                                    addr: target.alloc_va + target.offset,
                                    payload: StagedPayload::Uniform {
                                        byte: 0xFF,
                                        len: nbytes,
                                    },
                                })?;
                            } else {
                                let elems = rows * (target.row as usize);
                                scratch.clear();
                                scratch.reserve(nbytes);
                                for _ in 0..elems {
                                    push_scalar_le(scratch, target.width, compiled.padding);
                                }
                                sink(StagedWrite {
                                    buffer: &input.name,
                                    alloc: &target.device,
                                    alloc_va: target.alloc_va,
                                    alloc_size: target.alloc_size,
                                    offset: target.offset,
                                    addr: target.alloc_va + target.offset,
                                    payload: StagedPayload::Bytes(&scratch[..nbytes]),
                                })?;
                            }
                            nbytes
                        }
                        ZeroLiveInputKind::ZeroSub => {
                            let row_bytes = target.row_bytes.expect("validated row_bytes") as usize;
                            let nbytes = rows * row_bytes;
                            sink(StagedWrite {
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
                            })?;
                            nbytes
                        }
                        ZeroLiveInputKind::GrammarEnabledSub => {
                            let width = target.width;
                            let nbytes = rows * (width as usize);
                            emit_unconstrained_grammar_enabled(
                                &input.name,
                                target,
                                rows,
                                compiled.padding,
                                scratch,
                                &mut sink,
                            )?;
                            nbytes
                        }
                        ZeroLiveInputKind::LiveRowsZero => {
                            let nbytes = target.width as usize;
                            sink(StagedWrite {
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
                            })?;
                            nbytes
                        }
                        ZeroLiveInputKind::GrammarEnabledScalar => {
                            let elems = target.row as usize;
                            let nbytes = elems * (target.width as usize);
                            emit_unconstrained_grammar_enabled(
                                &input.name,
                                target,
                                elems,
                                compiled.padding,
                                scratch,
                                &mut sink,
                            )?;
                            nbytes
                        }
                        ZeroLiveInputKind::ZeroScalar => {
                            let nbytes = (target.elements * target.width) as usize;
                            sink(StagedWrite {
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
                            })?;
                            nbytes
                        }
                    };
                    total_bytes = total_bytes.saturating_add(written);
                }
            }
        }

        Ok(DirectStageOutcome::Staged(DirectStageSummary {
            total_bytes,
            completion_frame,
        }))
    }
}

fn is_zero_live_padded_sub(compiled: &CompiledInput) -> bool {
    use ValueSource::*;
    compiled.is_spec_prefix_limit
        || matches!(
            compiled.source,
            RequestSlot
                | RequestGeneration
                | LiveStateRow
                | SampleEnabled
                | ConsumedTokens
                | SnapshotConsumedTokens
                | QueryLength
                | PendingToken
                | PromptToken
                | PromptAndPendingToken
                | PromptPosition
                | SamplingSeed
                | SamplingTopK
                | EosCount
                | ImageFeatureSlot
        )
}

fn emit_unconstrained_grammar_enabled<E>(
    name: &str,
    target: &super::compiled::CompiledTarget,
    elems: usize,
    padding: i64,
    scratch: &mut Vec<u8>,
    sink: &mut impl FnMut(StagedWrite<'_>) -> Result<(), E>,
) -> Result<(), E> {
    let width = target.width;
    let nbytes = elems * (width as usize);
    if padding == 0 {
        sink(StagedWrite {
            buffer: name,
            alloc: &target.device,
            alloc_va: target.alloc_va,
            alloc_size: target.alloc_size,
            offset: target.offset,
            addr: target.alloc_va + target.offset,
            payload: StagedPayload::Uniform {
                byte: 0x00,
                len: nbytes,
            },
        })?;
        return Ok(());
    }
    scratch.clear();
    if padding == -1 {
        scratch.resize(nbytes, 0xFF);
        let w = width as usize;
        if scratch.len() >= w {
            scratch[..w].fill(0);
        }
    } else {
        scratch.reserve(nbytes);
        if elems > 0 {
            push_scalar_le(scratch, width, 0);
            for _ in 1..elems {
                push_scalar_le(scratch, width, padding);
            }
        }
    }
    sink(StagedWrite {
        buffer: name,
        alloc: &target.device,
        alloc_va: target.alloc_va,
        alloc_size: target.alloc_size,
        offset: target.offset,
        addr: target.alloc_va + target.offset,
        payload: StagedPayload::Bytes(&scratch[..nbytes]),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::stage::Sampling;
    use crate::stage_contract::{
        CompiledGraphStage, DirectStageOutcome, SlotMask, StageCtx, StagedPayload,
    };

    #[test]
    fn direct_zero_live_matches_plan_graph_on_all_dsv41_171_graphs() {
        use flate2::read::GzDecoder;
        use std::io::Read;

        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures");
        let gz = std::fs::read(base.join("terminal-39dbfb93/model-contract.pb.gz"))
            .expect("read terminal-39dbfb93/model-contract.pb.gz");
        let mut raw_contract = Vec::new();
        GzDecoder::new(gz.as_slice())
            .read_to_end(&mut raw_contract)
            .expect("gunzip model-contract.pb.gz");
        let model =
            crate::contract::parse_model_contract(&raw_contract).expect("parse DSV4.1 contract");
        assert_eq!(model.graphs.len(), 171);

        let raw = std::fs::read(base.join("gb202-manifest.bin")).expect("read gb202-manifest.bin");
        let manifest = crate::Manifest::parse(&raw).expect("parse gb202-manifest.bin");
        let dir = manifest.directory().expect("directory");
        let mut plan = crate::plan::LoadPlan::build(&dir).expect("build LoadPlan");
        let device = plan
            .allocations
            .iter()
            .find(|a| a.memory == crate::manifest::Memory::Device)
            .map(|a| a.name.clone())
            .unwrap_or_else(|| "device-5".to_string());
        let conc = plan.concurrency.max(1);
        let mut next_off = plan
            .buffers
            .iter()
            .filter(|b| b.device.as_deref() == Some(device.as_str()))
            .filter_map(|b| b.offset.map(|o| o.saturating_add(b.capacity)))
            .max()
            .unwrap_or(0x10_0000);
        let mut ensure_buf = |name: &str, dtype: &str, shape: &[u64]| {
            if plan.buffers.iter().any(|b| b.name == name) {
                return;
            }
            let width = crate::plan::dtype_width(dtype);
            let elems: u64 = shape.iter().copied().product::<u64>().max(1);
            let cap = elems * width;
            let aligned = (next_off + 255) & !255;
            next_off = aligned + cap;
            plan.buffers.push(crate::plan::BufferBinding {
                name: name.to_string(),
                capacity: cap,
                dtype: dtype.to_string(),
                shape: shape.to_vec(),
                device: Some(device.clone()),
                offset: Some(aligned),
                arena_selector: None,
            });
        };
        ensure_buf("request_state_rows", "int64", &[conc, 8]);
        ensure_buf("page_tables", "int32", &[conc, 2048]);
        ensure_buf("live_rows", "int32", &[1]);
        ensure_buf("row_generations", "int64", &[conc]);
        ensure_buf("row_slot_ids", "int32", &[conc]);
        ensure_buf("sampling_grammar_mask", "int32", &[conc, 4040]);
        ensure_buf("sample_enabled", "int32", &[conc]);
        ensure_buf("speculative_prefix_limits", "int32", &[conc]);
        ensure_buf("query_lengths", "int32", &[conc]);
        ensure_buf("token_ids", "int32", &[8192]);
        ensure_buf("vision_feature_slot", "int32", &[1]);
        ensure_buf("vision_token_indices", "int32", &[8192]);
        ensure_buf("row_consumed", "int64", &[conc]);
        ensure_buf("row_pending", "int64", &[conc]);
        ensure_buf("row_sampling_seed", "int64", &[conc]);
        ensure_buf("row_sampling_top_k", "int32", &[conc]);
        ensure_buf("row_eos_count", "int32", &[conc]);
        if let Some(alloc) = plan.allocations.iter_mut().find(|a| a.name == device) {
            alloc.size = alloc.size.max(next_off);
        }

        let sampling = Sampling::default();
        let eos = [1u32, 2u32];

        let mut tested = 0usize;
        let mut staged_direct = 0usize;
        for contract in &model.graphs {
            let is_participant = matches!(contract.kind, 4 | 5 | 6 | 8 | 9 | 10 | 11 | 12 | 14);
            if !is_participant {
                continue;
            }
            let compiled = CompiledGraphStage::compile(contract, &plan, Some(&model.cache));
            let concurrency = plan.concurrency.max(1);
            let seq = 77i64;
            let ctx = StageCtx {
                slot: -1,
                generation: 0,
                seq,
                tokens: &[],
                prompt: &[],
                positions_start: 0,
                consumed: 0,
                snapshot_consumed: 0,
                pending: 0,
                pages: &[],
                state_slot: 0,
                execution_rows: contract.state_rows_per_request.max(1),
                snapshot_slot: 0,
                prefix_slot: 0,
                concurrency,
                lanes: &[],
                compact_request_rows: false,
                padded_submission_rows: true,
                cache: Some(&model.cache),
                image: None,
                images: &[],
                feature_slot: 0,
                feature_offset: 0,
                image_token: crate::stage::IMAGE_TOKEN,
                audio: None,
                audio_feature_slot: 0,
                audio_feature_offset: 0,
                audio_token: 0,
                sampling: &sampling,
                max_new_tokens: 1,
                eos_ids: &eos,
                eos_count: 0,
                sample: false,
                grammar: None,
            };
            let planned =
                compiled.plan_graph_skip_resident_masks(contract, &plan, &ctx, 0, SlotMask::EMPTY);
            assert!(
                planned.capacity_refused().is_none() && planned.skipped.is_empty(),
                "DSV4.1 participant {} (kind={}) refused={:?} skipped={:?}",
                contract.name,
                contract.kind,
                planned.capacity_refused(),
                planned.skipped
            );
            tested += 1;

            let mut scratch = Vec::new();
            let mut dir_img: BTreeMap<u64, u8> = BTreeMap::new();
            let mut prev_end = 0u64;
            let outcome = compiled
                .stage_direct_zero_live_va_ordered(
                    contract,
                    concurrency,
                    seq,
                    &mut scratch,
                    |w| -> Result<(), ()> {
                        let len = w.payload.byte_len();
                        if len == 0 {
                            return Ok(());
                        }
                        assert!(
                            w.addr >= prev_end,
                            "{}: non-ascending VA {:#x} < {:#x}",
                            contract.name,
                            w.addr,
                            prev_end
                        );
                        prev_end = w.addr + len as u64;
                        let mut tmp = Vec::with_capacity(len);
                        match w.payload {
                            StagedPayload::Bytes(b) => tmp.extend_from_slice(b),
                            StagedPayload::Uniform { byte, len } => tmp.resize(len, byte),
                            StagedPayload::LeI32s(xs) => {
                                for &x in xs {
                                    tmp.extend_from_slice(&x.to_le_bytes());
                                }
                            }
                            StagedPayload::LeU32s(xs) => {
                                for &x in xs {
                                    tmp.extend_from_slice(&x.to_le_bytes());
                                }
                            }
                            StagedPayload::LeU32sAsI64(xs) => {
                                for &x in xs {
                                    tmp.extend_from_slice(&i64::from(x).to_le_bytes());
                                }
                            }
                        }
                        for (i, &b) in tmp.iter().enumerate() {
                            dir_img.insert(w.addr + i as u64, b);
                        }
                        Ok(())
                    },
                )
                .expect("zero-live direct ok");

            let DirectStageOutcome::Staged(summary) = outcome else {
                panic!(
                    "expected DirectStageOutcome::Staged for DSV4.1 graph {} (kind={})",
                    contract.name, contract.kind
                );
            };
            staged_direct += 1;

            let mut ref_img: BTreeMap<u64, u8> = BTreeMap::new();
            for w in &planned.writes {
                if let Some(data) = w.data.as_ref() {
                    for (i, &b) in data.iter().enumerate() {
                        ref_img.insert(w.addr + i as u64, b);
                    }
                }
            }
            assert_eq!(
                summary.total_bytes,
                planned.total_bytes(),
                "{}: total_bytes mismatch",
                contract.name
            );
            assert_eq!(
                summary.completion_frame,
                compiled.completion_frame(seq),
                "{}: frame mismatch",
                contract.name
            );
            assert_eq!(dir_img, ref_img, "{}: device image mismatch", contract.name);

            // Overflow concurrency must fall back cleanly instead of writing past capacity.
            let overflow = compiled
                .stage_direct_zero_live_va_ordered(
                    contract,
                    u64::from(u32::MAX),
                    seq,
                    &mut scratch,
                    |_w| -> Result<(), ()> {
                        panic!("overflow must not emit writes");
                    },
                )
                .expect("overflow ok");
            assert!(
                matches!(overflow, DirectStageOutcome::Fallback),
                "{}: overflow must fall back",
                contract.name
            );
        }
        assert!(
            tested >= 100 && staged_direct == tested,
            "expected >= 100 DSV4.1 participant graphs staged directly, got {staged_direct}/{tested}"
        );
    }
}
