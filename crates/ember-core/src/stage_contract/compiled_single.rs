//! Precompiled single-lane, uniform local-state, and batched packed-token
//! staging fast paths for [`super::CompiledGraphStage`].
//!
//! Eliminates per-launch `dtype_width` string parsing, `buffer.shape[1..]`
//! product recomputation, `cache.page_tables` linear scans, and throwaway
//! `Vec<i64>` allocations across DSV4.1 `init*`, `restore*`, `snapshot*`,
//! `prefill*`, `terminal_prefill*`, and packed prefill launches while keeping
//! every staged write, skip, grammar flag, and capacity refusal bit-identical
//! to [`super::plan_graph_skip_resident_masks`].

use super::compiled::{CompiledInput, CompiledTarget, LocalWritePayload};
use super::{
    encode_batched_prompt_positions_bytes, encode_batched_prompt_tokens_bytes,
    encode_eos_token_ids_bytes, encode_i32s_le_bytes, encode_prompt_histogram_bytes,
    encode_sampling_parameters_array, encode_sampling_parameters_bytes,
    encode_single_dense_page_table_bytes, encode_single_live_state_rows_bytes,
    encode_single_prompt_positions_3axis_bytes, encode_single_prompt_tokens_bytes,
    encode_single_row_scalar_bytes, encode_u32s_le_bytes, encode_uniform_value_bytes, indexing,
    single_lane_scalar_value, words_all_zero, StageCtx, ValueSource, SPECULATIVE_KIND,
};

pub(super) enum CompiledStageOutcome {
    /// Emit one staged write at `row_offset` relative to `target.offset`.
    Write {
        row_offset: u64,
        payload: LocalWritePayload,
        /// Enforce `PACKED_TOKEN` prompt-array capacity guard (`capacity_refused`).
        check_packed_capacity: bool,
    },
    /// Input cannot be staged for this launch; report in `skipped`.
    Skip,
    /// Not covered by the fast path; fall back to `stage_with_layout`.
    Fallback,
}

#[inline]
fn uniform_byte_for_i64(v: i64) -> Option<u8> {
    if v == 0 {
        Some(0x00)
    } else if v == -1 {
        Some(0xFF)
    } else {
        None
    }
}

#[inline]
fn uniform_or_bytes(byte: u8, len: usize, prefer_uniform: bool) -> LocalWritePayload {
    if prefer_uniform {
        LocalWritePayload::Uniform { byte, len }
    } else {
        LocalWritePayload::Bytes(vec![byte; len])
    }
}

#[inline]
fn encode_scalar_head(width: u64, v: i64) -> Option<([u8; 8], u8)> {
    let mut head = [0u8; 8];
    match width {
        8 => {
            head.copy_from_slice(&v.to_le_bytes());
            Some((head, 8))
        }
        4 => {
            head[..4].copy_from_slice(&(v as i32).to_le_bytes());
            Some((head, 4))
        }
        1 => {
            head[0] = v as u8;
            Some((head, 1))
        }
        _ => None,
    }
}

#[inline]
fn encode_single_row_scalar_local(
    width: u64,
    total_elems: usize,
    v0: i64,
    tail: i64,
) -> Option<LocalWritePayload> {
    if total_elems == 0 {
        return Some(LocalWritePayload::Inline {
            bytes: [0u8; LocalWritePayload::MAX_INLINE_BYTES],
            len: 0,
        });
    }
    if total_elems == 1 {
        let (head, head_len) = encode_scalar_head(width, v0)?;
        return Some(LocalWritePayload::inline(&head[..usize::from(head_len)]));
    }
    let total_len = total_elems.checked_mul(width as usize)?;
    if let Some(pad_byte) = uniform_byte_for_i64(tail) {
        let (head, head_len) = encode_scalar_head(width, v0)?;
        return Some(LocalWritePayload::PrefixUniform {
            head,
            head_len,
            pad_byte,
            total_len,
        });
    }
    if total_len <= LocalWritePayload::MAX_INLINE_BYTES {
        let (first_head, w) = encode_scalar_head(width, v0)?;
        let (tail_head, _) = encode_scalar_head(width, tail)?;
        let w = usize::from(w);
        let mut buf = [0u8; LocalWritePayload::MAX_INLINE_BYTES];
        buf[..w].copy_from_slice(&first_head[..w]);
        for chunk in buf[w..total_len].chunks_exact_mut(w) {
            chunk.copy_from_slice(&tail_head[..w]);
        }
        return Some(LocalWritePayload::Inline {
            bytes: buf,
            len: total_len as u8,
        });
    }
    encode_single_row_scalar_bytes(width, total_elems, v0, tail).map(LocalWritePayload::Bytes)
}

#[inline]
fn encode_uniform_value_local(
    width: u64,
    total_elems: usize,
    val: i64,
) -> Option<LocalWritePayload> {
    if total_elems == 0 {
        return Some(LocalWritePayload::Inline {
            bytes: [0u8; LocalWritePayload::MAX_INLINE_BYTES],
            len: 0,
        });
    }
    let total_len = total_elems.checked_mul(width as usize)?;
    if total_len <= LocalWritePayload::MAX_INLINE_BYTES {
        let (head, w) = encode_scalar_head(width, val)?;
        let w = usize::from(w);
        let mut buf = [0u8; LocalWritePayload::MAX_INLINE_BYTES];
        for chunk in buf[..total_len].chunks_exact_mut(w) {
            chunk.copy_from_slice(&head[..w]);
        }
        return Some(LocalWritePayload::Inline {
            bytes: buf,
            len: total_len as u8,
        });
    }
    encode_uniform_value_bytes(width, total_elems, val).map(LocalWritePayload::Bytes)
}

#[inline]
fn is_packed_capacity_checked(indexing_mode: u64, source: ValueSource) -> bool {
    indexing_mode == indexing::PACKED_TOKEN
        && matches!(
            source,
            ValueSource::PromptToken
                | ValueSource::PromptAndPendingToken
                | ValueSource::PromptPosition
                | ValueSource::ImageFeatureIndex
                | ValueSource::ImageLeftContext
                | ValueSource::ImageRightContext
                | ValueSource::PromptTargetToken
        )
}

/// Precompiled single-lane (`!batched`) staging for one contract input.
///
/// When `prefer_uniform` is `true` ([`super::CompiledGraphStage::plan_local_state`]),
/// uniform `0x00` / `0xFF` writes are kept symbolic as
/// [`LocalWritePayload::Uniform`] so multi-lane rank-local bursts avoid heap
/// allocations and pack directly into pre-seeded pinned slabs.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn try_stage_compiled_single_lane(
    compiled: &CompiledInput,
    target: &CompiledTarget,
    input_name: &str,
    graph_kind: u64,
    state_rows_per_request: u64,
    has_compiled_cache: bool,
    ctx: &StageCtx,
    prefer_uniform: bool,
) -> CompiledStageOutcome {
    use ValueSource::*;
    if compiled.is_audio_tensor || compiled.source == ImageTensor {
        return CompiledStageOutcome::Fallback;
    }

    let count = match compiled.indexing {
        indexing::PACKED_TOKEN => ctx.tokens.len() as u64,
        indexing::SUBMISSION_ROW => ctx.concurrency.max(1),
        _ if compiled.source == PageTable => ctx.pages.len() as u64,
        _ => 1,
    };
    if count == 0 {
        return CompiledStageOutcome::Skip;
    }

    let start = match compiled.indexing {
        indexing::REQUEST_ROW if ctx.compact_request_rows => 0,
        indexing::REQUEST_ROW => {
            let Some(s) = (ctx.slot.max(0) as u64).checked_mul(target.row) else {
                return CompiledStageOutcome::Fallback;
            };
            s
        }
        _ => 0,
    };
    let Some(byte_off) = start.checked_mul(target.width) else {
        return CompiledStageOutcome::Fallback;
    };

    if matches!(
        compiled.source,
        PromptLookaheadToken | PromptLookaheadLength
    ) {
        let Some(entries) = count
            .checked_mul(target.row)
            .map(|n| n.min(target.elements.saturating_sub(start)))
        else {
            return CompiledStageOutcome::Fallback;
        };
        let Some(len) = entries
            .checked_mul(target.width)
            .and_then(|b| usize::try_from(b).ok())
        else {
            return CompiledStageOutcome::Fallback;
        };
        return CompiledStageOutcome::Write {
            row_offset: byte_off,
            payload: uniform_or_bytes(0x00, len, prefer_uniform),
            check_packed_capacity: false,
        };
    }

    if compiled.source == SamplingParameters {
        let payload = if prefer_uniform {
            LocalWritePayload::inline(&encode_sampling_parameters_array(ctx.sampling))
        } else {
            LocalWritePayload::Bytes(encode_sampling_parameters_bytes(ctx.sampling))
        };
        return CompiledStageOutcome::Write {
            row_offset: 0,
            payload,
            check_packed_capacity: false,
        };
    }

    if !matches!(target.width, 1 | 4 | 8) {
        return CompiledStageOutcome::Fallback;
    }
    let width = target.width;
    let is_prefill = crate::contract::is_prefill_operation(graph_kind);

    // Single-lane scalar / `Constant` / `LiveRows` inputs, including
    // `value_offset != 0` (`init1`'s `state_source_slots` / `state_operation`).
    if (compiled.indexing == indexing::SUBMISSION_ROW && target.row == 1)
        || matches!(
            compiled.indexing,
            indexing::SCALAR | indexing::ACTIVE_ROW | indexing::REQUEST_ROW
        )
    {
        let total_elems_u64 = if compiled.indexing == indexing::SUBMISSION_ROW {
            count
        } else {
            target.row
        };
        if let Ok(total_elems) = usize::try_from(total_elems_u64) {
            if matches!(compiled.source, Constant | LiveRows) {
                let base = i64::from(compiled.source == LiveRows);
                let Some(v_eff) = base.checked_add(compiled.value_offset) else {
                    return CompiledStageOutcome::Skip;
                };
                let tail = if compiled.indexing == indexing::SUBMISSION_ROW {
                    compiled.padding
                } else {
                    v_eff
                };
                if prefer_uniform && (total_elems == 1 || v_eff == tail) {
                    if let Some(byte) = uniform_byte_for_i64(v_eff) {
                        if let Some(len) = total_elems.checked_mul(width as usize) {
                            return CompiledStageOutcome::Write {
                                row_offset: byte_off,
                                payload: LocalWritePayload::Uniform { byte, len },
                                check_packed_capacity: false,
                            };
                        }
                    }
                }
                let payload = if prefer_uniform {
                    if compiled.indexing == indexing::SUBMISSION_ROW {
                        encode_single_row_scalar_local(width, total_elems, v_eff, compiled.padding)
                    } else {
                        encode_uniform_value_local(width, total_elems, v_eff)
                    }
                } else if compiled.indexing == indexing::SUBMISSION_ROW {
                    encode_single_row_scalar_bytes(width, total_elems, v_eff, compiled.padding)
                        .map(LocalWritePayload::Bytes)
                } else {
                    encode_uniform_value_bytes(width, total_elems, v_eff)
                        .map(LocalWritePayload::Bytes)
                };
                return match payload {
                    Some(payload) => CompiledStageOutcome::Write {
                        row_offset: byte_off,
                        payload,
                        check_packed_capacity: false,
                    },
                    None => CompiledStageOutcome::Fallback,
                };
            }

            if let Some(v0) = single_lane_scalar_value(
                compiled.source,
                compiled.is_spec_prefix_limit,
                is_prefill,
                ctx,
            ) {
                let Some(v0_eff) = v0.checked_add(compiled.value_offset) else {
                    return CompiledStageOutcome::Skip;
                };
                let tail_eff = if compiled.indexing == indexing::SUBMISSION_ROW || total_elems <= 1
                {
                    compiled.padding
                } else {
                    let Some(t) = compiled.padding.checked_add(compiled.value_offset) else {
                        return CompiledStageOutcome::Skip;
                    };
                    t
                };
                let allow_uniform = !matches!(
                    compiled.source,
                    CopyTokenCount | CopyGeneration | CopyGrammarCount
                ) || compiled.padding == 0;
                if prefer_uniform && allow_uniform && (total_elems == 1 || v0_eff == tail_eff) {
                    if let Some(byte) = uniform_byte_for_i64(v0_eff) {
                        if let Some(len) = total_elems.checked_mul(width as usize) {
                            return CompiledStageOutcome::Write {
                                row_offset: byte_off,
                                payload: LocalWritePayload::Uniform { byte, len },
                                check_packed_capacity: false,
                            };
                        }
                    }
                }
                let payload = if prefer_uniform {
                    encode_single_row_scalar_local(width, total_elems, v0_eff, tail_eff)
                } else {
                    encode_single_row_scalar_bytes(width, total_elems, v0_eff, tail_eff)
                        .map(LocalWritePayload::Bytes)
                };
                return match payload {
                    Some(payload) => CompiledStageOutcome::Write {
                        row_offset: byte_off,
                        payload,
                        check_packed_capacity: false,
                    },
                    None => CompiledStageOutcome::Fallback,
                };
            }
        }
    }

    if compiled.value_offset != 0 {
        return CompiledStageOutcome::Fallback;
    }

    let check_packed = is_packed_capacity_checked(compiled.indexing, compiled.source);

    match compiled.source {
        GrammarMask if compiled.indexing != indexing::SUBMISSION_ROW => {
            if let Some((words, true)) = ctx.grammar {
                if width != 4 || count != 1 {
                    return CompiledStageOutcome::Fallback;
                }
                let Ok(row_usize) = usize::try_from(target.row) else {
                    return CompiledStageOutcome::Fallback;
                };
                if words.len() != row_usize || words_all_zero(words) {
                    return CompiledStageOutcome::Skip;
                }
                let bytes = encode_u32s_le_bytes(words);
                CompiledStageOutcome::Write {
                    row_offset: byte_off,
                    payload: LocalWritePayload::Bytes(bytes),
                    check_packed_capacity: false,
                }
            } else {
                let Some(len) = count
                    .checked_mul(target.row)
                    .and_then(|e| e.checked_mul(width))
                    .and_then(|b| usize::try_from(b).ok())
                else {
                    return CompiledStageOutcome::Fallback;
                };
                CompiledStageOutcome::Write {
                    row_offset: byte_off,
                    payload: uniform_or_bytes(0xFF, len, prefer_uniform),
                    check_packed_capacity: false,
                }
            }
        }
        CopyTokenIds | CopyConsumedTokens | CopyGrammarMask
            if compiled.indexing != indexing::SUBMISSION_ROW =>
        {
            let Some(len) = count
                .checked_mul(target.row)
                .and_then(|e| e.checked_mul(width))
                .and_then(|b| usize::try_from(b).ok())
            else {
                return CompiledStageOutcome::Fallback;
            };
            CompiledStageOutcome::Write {
                row_offset: byte_off,
                payload: uniform_or_bytes(0xFF, len, prefer_uniform),
                check_packed_capacity: false,
            }
        }
        PromptHistogram
            if width == 4 && count == 1 && compiled.indexing != indexing::SUBMISSION_ROW =>
        {
            let Ok(row_usize) = usize::try_from(target.row) else {
                return CompiledStageOutcome::Fallback;
            };
            if prefer_uniform && ctx.prompt.is_empty() {
                let fill_i32 = compiled.padding as i32;
                if fill_i32 == 0 || fill_i32 == -1 {
                    let Some(len) = row_usize.checked_mul(4) else {
                        return CompiledStageOutcome::Fallback;
                    };
                    let byte = if fill_i32 == 0 { 0x00 } else { 0xFF };
                    return CompiledStageOutcome::Write {
                        row_offset: byte_off,
                        payload: LocalWritePayload::Uniform { byte, len },
                        check_packed_capacity: false,
                    };
                }
            }
            match encode_prompt_histogram_bytes(row_usize, compiled.padding, ctx.prompt) {
                Some(bytes) => CompiledStageOutcome::Write {
                    row_offset: byte_off,
                    payload: LocalWritePayload::Bytes(bytes),
                    check_packed_capacity: false,
                },
                None => CompiledStageOutcome::Fallback,
            }
        }
        EosTokenIds
            if matches!(width, 4 | 8)
                && count == 1
                && compiled.indexing != indexing::SUBMISSION_ROW =>
        {
            let Ok(row_usize) = usize::try_from(target.row) else {
                return CompiledStageOutcome::Fallback;
            };
            if prefer_uniform {
                let Some(nbytes) = row_usize.checked_mul(width as usize) else {
                    return CompiledStageOutcome::Fallback;
                };
                if ctx.eos_ids.is_empty() {
                    return CompiledStageOutcome::Write {
                        row_offset: byte_off,
                        payload: LocalWritePayload::Uniform {
                            byte: 0xFF,
                            len: nbytes,
                        },
                        check_packed_capacity: false,
                    };
                }
                if nbytes <= LocalWritePayload::MAX_INLINE_BYTES {
                    let mut buf = [0u8; LocalWritePayload::MAX_INLINE_BYTES];
                    buf[..nbytes].fill(0xFF);
                    let n = ctx.eos_ids.len().min(row_usize);
                    if width == 4 {
                        for (dst, &e) in buf[..n * 4].chunks_exact_mut(4).zip(&ctx.eos_ids[..n]) {
                            dst.copy_from_slice(&(e as i32).to_le_bytes());
                        }
                    } else {
                        for (dst, &e) in buf[..n * 8].chunks_exact_mut(8).zip(&ctx.eos_ids[..n]) {
                            dst.copy_from_slice(&i64::from(e).to_le_bytes());
                        }
                    }
                    return CompiledStageOutcome::Write {
                        row_offset: byte_off,
                        payload: LocalWritePayload::Inline {
                            bytes: buf,
                            len: nbytes as u8,
                        },
                        check_packed_capacity: false,
                    };
                }
            }
            match encode_eos_token_ids_bytes(width, row_usize, ctx.eos_ids) {
                Some(bytes) => CompiledStageOutcome::Write {
                    row_offset: byte_off,
                    payload: LocalWritePayload::Bytes(bytes),
                    check_packed_capacity: false,
                },
                None => CompiledStageOutcome::Fallback,
            }
        }
        LiveStateRows if compiled.indexing == indexing::REQUEST_ROW && width == 8 && count == 1 => {
            let Ok(row_usize) = usize::try_from(target.row) else {
                return CompiledStageOutcome::Fallback;
            };
            let occupied = ctx.execution_rows.max(state_rows_per_request).max(1);
            if prefer_uniform {
                let Some(nbytes) = row_usize.checked_mul(8) else {
                    return CompiledStageOutcome::Fallback;
                };
                if nbytes <= LocalWritePayload::MAX_INLINE_BYTES {
                    let mut buf = [0u8; LocalWritePayload::MAX_INLINE_BYTES];
                    let live_cols = (occupied as usize).min(row_usize);
                    for (c, dst) in buf[..live_cols * 8].chunks_exact_mut(8).enumerate() {
                        let v = ctx.state_slot + c as i64;
                        dst.copy_from_slice(&v.to_le_bytes());
                    }
                    return CompiledStageOutcome::Write {
                        row_offset: byte_off,
                        payload: LocalWritePayload::Inline {
                            bytes: buf,
                            len: nbytes as u8,
                        },
                        check_packed_capacity: false,
                    };
                }
            }
            match encode_single_live_state_rows_bytes(row_usize, occupied, ctx.state_slot) {
                Some(bytes) => CompiledStageOutcome::Write {
                    row_offset: byte_off,
                    payload: LocalWritePayload::Bytes(bytes),
                    check_packed_capacity: false,
                },
                None => CompiledStageOutcome::Fallback,
            }
        }
        PageTable if width == 4 && compiled.indexing != indexing::SUBMISSION_ROW => {
            let page_offset = if has_compiled_cache || ctx.cache.is_none() {
                target.page_offset
            } else {
                ctx.cache
                    .and_then(|c| c.page_tables.iter().find(|t| t.buffer == input_name))
                    .map_or(0, |t| t.page_offset as usize)
            };
            if graph_kind == SPECULATIVE_KIND {
                let slice = ctx.pages.get(page_offset..).unwrap_or(&[]);
                let n = slice.len().min(target.row as usize);
                if (n as u64).checked_mul(4).is_none() {
                    return CompiledStageOutcome::Fallback;
                }
                let bytes = encode_i32s_le_bytes(&slice[..n]);
                CompiledStageOutcome::Write {
                    row_offset: byte_off,
                    payload: LocalWritePayload::Bytes(bytes),
                    check_packed_capacity: false,
                }
            } else {
                match encode_single_dense_page_table_bytes(ctx.pages, page_offset, compiled.padding)
                {
                    Some(bytes) => CompiledStageOutcome::Write {
                        row_offset: byte_off,
                        payload: LocalWritePayload::Bytes(bytes),
                        check_packed_capacity: false,
                    },
                    None => CompiledStageOutcome::Fallback,
                }
            }
        }
        PromptToken | PromptAndPendingToken
            if compiled.indexing == indexing::PACKED_TOKEN
                && target.row == 1
                && matches!(width, 4 | 8)
                && (compiled.source == PromptToken || is_prefill)
                && ctx.tokens.len() as u64 == count =>
        {
            CompiledStageOutcome::Write {
                row_offset: byte_off,
                payload: LocalWritePayload::Bytes(encode_single_prompt_tokens_bytes(
                    ctx.tokens, width,
                )),
                check_packed_capacity: check_packed,
            }
        }
        PromptPosition
            if compiled.indexing == indexing::PACKED_TOKEN
                && ctx.images.is_empty()
                && target.row == 3
                && matches!(width, 4 | 8)
                && ctx.tokens.len() as u64 == count =>
        {
            match encode_single_prompt_positions_3axis_bytes(
                ctx.tokens.len(),
                ctx.positions_start as i64,
                width,
            ) {
                Some(bytes) => CompiledStageOutcome::Write {
                    row_offset: byte_off,
                    payload: LocalWritePayload::Bytes(bytes),
                    check_packed_capacity: check_packed,
                },
                None => CompiledStageOutcome::Fallback,
            }
        }
        ImageFeatureIndex
            if compiled.indexing == indexing::PACKED_TOKEN
                && ctx.images.is_empty()
                && target.row == 1
                && ctx.tokens.len() as u64 == count =>
        {
            let Some(nbytes) = count.checked_mul(width) else {
                return CompiledStageOutcome::Fallback;
            };
            if nbytes > target.capacity {
                return CompiledStageOutcome::Skip;
            }
            let Ok(len) = usize::try_from(nbytes) else {
                return CompiledStageOutcome::Fallback;
            };
            CompiledStageOutcome::Write {
                row_offset: byte_off,
                payload: uniform_or_bytes(0xFF, len, prefer_uniform),
                check_packed_capacity: check_packed,
            }
        }
        ImageLeftContext | ImageRightContext
            if compiled.indexing == indexing::PACKED_TOKEN
                && ctx.images.is_empty()
                && target.row == 1
                && ctx.tokens.len() as u64 == count =>
        {
            let Some(nbytes) = count.checked_mul(width) else {
                return CompiledStageOutcome::Fallback;
            };
            if nbytes > target.capacity {
                return CompiledStageOutcome::Skip;
            }
            let Ok(len) = usize::try_from(nbytes) else {
                return CompiledStageOutcome::Fallback;
            };
            CompiledStageOutcome::Write {
                row_offset: byte_off,
                payload: uniform_or_bytes(0x00, len, prefer_uniform),
                check_packed_capacity: check_packed,
            }
        }
        _ => CompiledStageOutcome::Fallback,
    }
}

/// Precompiled batched (`batched && !zero_live`) fast path for `PACKED_TOKEN`
/// and `SCALAR ImageFeatureSlot` inputs (such as DSV4.1 packed prefill
/// `token_ids`, `vision_token_indices`, `vision_feature_slot`, and text
/// `PromptPosition`).
#[inline]
pub(super) fn try_stage_compiled_batched_packed_or_feature_slot(
    compiled: &CompiledInput,
    target: &CompiledTarget,
    graph_kind: u64,
    ctx: &StageCtx,
) -> CompiledStageOutcome {
    use ValueSource::*;
    if compiled.value_offset != 0 || compiled.is_audio_tensor || !matches!(target.width, 1 | 4 | 8)
    {
        return CompiledStageOutcome::Fallback;
    }
    let width = target.width;

    if compiled.indexing == indexing::SCALAR && compiled.source == ImageFeatureSlot {
        let live_n = ctx.lanes.len();
        let Some(nbytes) = (live_n as u64).checked_mul(width) else {
            return CompiledStageOutcome::Fallback;
        };
        if nbytes > target.capacity {
            return CompiledStageOutcome::Skip;
        }
        return match encode_uniform_value_bytes(width, live_n, ctx.feature_slot) {
            Some(bytes) => CompiledStageOutcome::Write {
                row_offset: 0,
                payload: LocalWritePayload::Bytes(bytes),
                check_packed_capacity: false,
            },
            None => CompiledStageOutcome::Fallback,
        };
    }

    if compiled.indexing != indexing::PACKED_TOKEN {
        return CompiledStageOutcome::Fallback;
    }
    let count: u64 = ctx.lanes.iter().map(|l| l.tokens.len() as u64).sum();
    if count == 0 {
        return CompiledStageOutcome::Skip;
    }
    let is_prefill = crate::contract::is_prefill_operation(graph_kind);
    let check_packed = is_packed_capacity_checked(compiled.indexing, compiled.source);

    match compiled.source {
        PromptToken | PromptAndPendingToken
            if is_prefill && target.row == 1 && matches!(width, 4 | 8) =>
        {
            let Ok(total_tokens) = usize::try_from(count) else {
                return CompiledStageOutcome::Fallback;
            };
            let Some(nbytes) = count.checked_mul(width) else {
                return CompiledStageOutcome::Fallback;
            };
            if nbytes > target.capacity {
                return CompiledStageOutcome::Skip;
            }
            match encode_batched_prompt_tokens_bytes(ctx.lanes, total_tokens, width) {
                Some(bytes) => CompiledStageOutcome::Write {
                    row_offset: 0,
                    payload: LocalWritePayload::Bytes(bytes),
                    check_packed_capacity: check_packed,
                },
                None => CompiledStageOutcome::Fallback,
            }
        }
        PromptPosition if ctx.images.is_empty() && matches!(width, 4 | 8) => {
            let Ok(axes) = usize::try_from(target.row.max(1)) else {
                return CompiledStageOutcome::Fallback;
            };
            let Ok(total_tokens) = usize::try_from(count) else {
                return CompiledStageOutcome::Fallback;
            };
            let Some(total_elems) = total_tokens.checked_mul(axes) else {
                return CompiledStageOutcome::Fallback;
            };
            let Some(nbytes) = (total_elems as u64).checked_mul(width) else {
                return CompiledStageOutcome::Fallback;
            };
            if nbytes > target.capacity {
                return CompiledStageOutcome::Skip;
            }
            match encode_batched_prompt_positions_bytes(ctx.lanes, total_tokens, axes, width) {
                Some(bytes) => CompiledStageOutcome::Write {
                    row_offset: 0,
                    payload: LocalWritePayload::Bytes(bytes),
                    check_packed_capacity: check_packed,
                },
                None => CompiledStageOutcome::Fallback,
            }
        }
        ImageFeatureIndex if ctx.images.is_empty() && target.row == 1 => {
            let Some(nbytes) = count.checked_mul(width) else {
                return CompiledStageOutcome::Fallback;
            };
            if nbytes > target.capacity {
                return CompiledStageOutcome::Skip;
            }
            let Ok(len) = usize::try_from(nbytes) else {
                return CompiledStageOutcome::Fallback;
            };
            CompiledStageOutcome::Write {
                row_offset: 0,
                payload: LocalWritePayload::Bytes(vec![0xFFu8; len]),
                check_packed_capacity: check_packed,
            }
        }
        ImageLeftContext | ImageRightContext if ctx.images.is_empty() && target.row == 1 => {
            let Some(nbytes) = count.checked_mul(width) else {
                return CompiledStageOutcome::Fallback;
            };
            if nbytes > target.capacity {
                return CompiledStageOutcome::Skip;
            }
            let Ok(len) = usize::try_from(nbytes) else {
                return CompiledStageOutcome::Fallback;
            };
            CompiledStageOutcome::Write {
                row_offset: 0,
                payload: LocalWritePayload::Bytes(vec![0x00u8; len]),
                check_packed_capacity: check_packed,
            }
        }
        _ => CompiledStageOutcome::Fallback,
    }
}
