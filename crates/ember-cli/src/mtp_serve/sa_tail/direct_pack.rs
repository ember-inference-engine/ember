//! Sparse triggered-row SA Phase-2 H2D packer and single-pass direct
//! write-combined pinned upload methods (`[CARD-B7-63]` / `[AMEND-B7-63 v4]`).
//!
//! Eliminates the full-matrix `[B, E]` `0xFF` memset and pageable-to-WC double
//! copy on Wide DP4-EP4 and Narrow TP4 split rounds while maintaining two
//! fail-closed device invariants:
//! 1. **Boot-clear floor (`sa_lengths_boot_cleared`):** before the first
//!    successful SA upload commits, `effective_prev_dirty` conservatively
//!    treats all `buffers.max_batch` rows as dirty so any pre-poisoned device
//!    `sa_extension_lengths` are zeroed on first touch.
//! 2. **Tight high-water dirty tracking (`dirty_sa_rows`):** on `Ok`, commits
//!    `dirty_sa_rows = (last_triggered + 1).min(max_batch)` and latches
//!    `sa_lengths_boot_cleared = true`; on `Err`, leaves
//!    `sa_lengths_boot_cleared` unchanged and widens
//!    `dirty_sa_rows = prev.max(new_dirty).min(max_batch)` fail-closed.

use anyhow::Result;

use super::{NarrowSaMergedBatch, SaTailRuntime};
use crate::mtp_serve::NamedSpecGraph;
use crate::serve::mtp::split_stage::sa_pinned_upload::MAX_SA_SPARSE_RUNS;
use crate::session::sa_extension::SaExtensionBuffers;

/// Unified direct-pack upload closure type shared across all four direct SA
/// Phase-2 upload methods (`zero_dirty`, Wide trimmed, Wide active, Narrow).
pub(crate) type SaDirectPackFn<'a> =
    &'a mut dyn FnMut(&mut [u8], &mut [(u64, usize, usize)]) -> Result<(usize, usize)>;

/// Exact precomputed byte budget and dirty-row bounds for one sparse (or
/// `> MAX_SA_SPARSE_RUNS` bounding-span) SA Phase-2 direct WC upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SparseSaPlan {
    pub(super) first_row: usize,
    pub(super) last_row: usize,
    pub(super) triggered_rows: usize,
    pub(super) run_count: usize,
    pub(super) new_dirty: usize,
    pub(super) len_rows: usize,
    pub(super) drafts_bytes: usize,
    pub(super) lengths_bytes: usize,
    pub(super) limits_bytes: usize,
    pub(super) max_bytes: usize,
}

impl SparseSaPlan {
    /// Compute exact byte budget from `sa_lens[..row_count]` and `prev_dirty`.
    /// Caller guarantees at least one row in `sa_lens[..row_count]` has `> 0`.
    pub(super) fn compute(
        buffers: SaExtensionBuffers,
        sa_ext_d: usize,
        row_count: usize,
        sa_lens: &[i32],
        prev_dirty: usize,
    ) -> Self {
        let mut first_row = usize::MAX;
        let mut last_row = 0usize;
        let mut triggered_rows = 0usize;
        let mut run_count = 0usize;
        let mut in_run = false;
        for (r, &raw_len) in sa_lens[..row_count].iter().enumerate() {
            if raw_len > 0 {
                if first_row == usize::MAX {
                    first_row = r;
                }
                last_row = r;
                triggered_rows += 1;
                if !in_run {
                    run_count += 1;
                    in_run = true;
                }
            } else {
                in_run = false;
            }
        }
        debug_assert!(triggered_rows > 0 && first_row != usize::MAX);
        let new_dirty = (last_row + 1).min(buffers.max_batch);
        let len_rows = new_dirty.max(prev_dirty).min(buffers.max_batch);
        let row_stride_bytes = sa_ext_d * 4;
        let drafts_bytes = if run_count <= MAX_SA_SPARSE_RUNS {
            triggered_rows * row_stride_bytes
        } else {
            (last_row - first_row + 1) * row_stride_bytes
        };
        let lengths_bytes = len_rows * 4;
        let limits_bytes = row_count * 4;
        let max_bytes = drafts_bytes + lengths_bytes + limits_bytes;
        Self {
            first_row,
            last_row,
            triggered_rows,
            run_count,
            new_dirty,
            len_rows,
            drafts_bytes,
            lengths_bytes,
            limits_bytes,
            max_bytes,
        }
    }
}

/// Forward write-only packer into `dst[..plan.max_bytes]` (typically a
/// write-combined pinned slab) and `copies` descriptors, emitting at most
/// `MAX_SA_SPARSE_RUNS + 2` VA-sorted disjoint descriptors.
///
/// Active draft columns are written as LE `i32` tokens and trailing columns in
/// each packed row are filled with `0xFF` (`-1i32`); trailing dirty rows in
/// `active_len_rows..plan.len_rows` are zero-filled (`0x00`).
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_sparse_sa_into_slab<'a>(
    dst: &mut [u8],
    copies: &mut [(u64, usize, usize)],
    plan: SparseSaPlan,
    buffers: SaExtensionBuffers,
    sa_ext_d: usize,
    row_count: usize,
    sa_lens: &[i32],
    row_tokens: impl Fn(usize) -> &'a [u32],
    limit_for_row: impl Fn(usize) -> i32,
) -> Result<(usize, usize)> {
    let mut cursor = 0usize;
    let mut ncopies = 0usize;
    let row_stride_bytes = sa_ext_d * 4;

    if plan.run_count <= MAX_SA_SPARSE_RUNS {
        let mut r = plan.first_row;
        while r <= plan.last_row {
            if sa_lens[r] <= 0 {
                r += 1;
                continue;
            }
            let run_start = r;
            let run_start_off = cursor;
            while r <= plan.last_row && sa_lens[r] > 0 {
                let toks = row_tokens(r);
                let sa_len = (sa_lens[r] as usize).min(sa_ext_d).min(toks.len());
                let active_bytes = sa_len * 4;
                for (slot, &tok) in dst[cursor..cursor + active_bytes]
                    .chunks_exact_mut(4)
                    .zip(&toks[..sa_len])
                {
                    let word = i32::try_from(tok).unwrap_or(-1);
                    slot.copy_from_slice(&word.to_le_bytes());
                }
                if active_bytes < row_stride_bytes {
                    dst[cursor + active_bytes..cursor + row_stride_bytes].fill(0xFF);
                }
                cursor += row_stride_bytes;
                r += 1;
            }
            let run_bytes = (r - run_start) * row_stride_bytes;
            debug_assert_eq!(cursor, run_start_off + run_bytes);
            copies[ncopies] = (
                buffers.drafts_va + (run_start * row_stride_bytes) as u64,
                run_start_off,
                run_bytes,
            );
            ncopies += 1;
        }
    } else {
        let span_start_off = cursor;
        for (r, &len_i32) in sa_lens
            .iter()
            .enumerate()
            .take(plan.last_row + 1)
            .skip(plan.first_row)
        {
            let raw_len = usize::try_from(len_i32).unwrap_or(0).min(sa_ext_d);
            let active_bytes = if raw_len > 0 {
                let toks = row_tokens(r);
                let sa_len = raw_len.min(toks.len());
                let ab = sa_len * 4;
                for (slot, &tok) in dst[cursor..cursor + ab]
                    .chunks_exact_mut(4)
                    .zip(&toks[..sa_len])
                {
                    let word = i32::try_from(tok).unwrap_or(-1);
                    slot.copy_from_slice(&word.to_le_bytes());
                }
                ab
            } else {
                0
            };
            if active_bytes < row_stride_bytes {
                dst[cursor + active_bytes..cursor + row_stride_bytes].fill(0xFF);
            }
            cursor += row_stride_bytes;
        }
        let span_bytes = (plan.last_row - plan.first_row + 1) * row_stride_bytes;
        debug_assert_eq!(cursor, span_start_off + span_bytes);
        copies[ncopies] = (
            buffers.drafts_va + (plan.first_row * row_stride_bytes) as u64,
            span_start_off,
            span_bytes,
        );
        ncopies += 1;
    }

    let lengths_off = cursor;
    let active_len_rows = plan.len_rows.min(row_count).min(sa_lens.len());
    let active_len_bytes = active_len_rows * 4;
    for (slot, &len) in dst[lengths_off..lengths_off + active_len_bytes]
        .chunks_exact_mut(4)
        .zip(&sa_lens[..active_len_rows])
    {
        slot.copy_from_slice(&len.to_le_bytes());
    }
    if plan.len_rows > active_len_rows {
        dst[lengths_off + active_len_bytes..lengths_off + plan.lengths_bytes].fill(0x00);
    }
    if plan.lengths_bytes > 0 {
        copies[ncopies] = (buffers.lengths_va, lengths_off, plan.lengths_bytes);
        ncopies += 1;
    }
    cursor += plan.lengths_bytes;

    let limits_off = cursor;
    for (row, slot) in dst[limits_off..limits_off + plan.limits_bytes]
        .chunks_exact_mut(4)
        .enumerate()
    {
        slot.copy_from_slice(&limit_for_row(row).to_le_bytes());
    }
    if plan.limits_bytes > 0 {
        copies[ncopies] = (buffers.prefix_limits_va, limits_off, plan.limits_bytes);
        ncopies += 1;
    }
    cursor += plan.limits_bytes;

    copies[..ncopies].sort_unstable_by_key(|&(va, _, _)| va);
    debug_assert_eq!(cursor, plan.max_bytes);
    Ok((cursor, ncopies))
}

impl SaTailRuntime {
    #[inline]
    pub(super) fn effective_prev_dirty(&self, max_batch: usize) -> usize {
        if self.sa_lengths_boot_cleared {
            self.dirty_sa_rows.min(max_batch)
        } else {
            max_batch
        }
    }

    #[inline]
    pub(super) fn commit_dirty_sa_rows(&mut self, new_dirty: usize, max_batch: usize) {
        self.dirty_sa_rows = new_dirty.min(max_batch);
        self.sa_lengths_boot_cleared = true;
    }

    #[inline]
    pub(super) fn widen_dirty_sa_rows_on_err(&mut self, new_dirty: usize, max_batch: usize) {
        self.dirty_sa_rows = self.dirty_sa_rows.max(new_dirty).min(max_batch);
    }

    /// Direct WC zeroing of any dirty `sa_extension_lengths` prefix (respecting
    /// the boot-clear floor on first touch). Uploads `0` bytes once clean.
    pub(crate) fn zero_dirty_sa_lengths_direct(
        &mut self,
        buffers: SaExtensionBuffers,
        upload_direct: impl for<'a> FnOnce(usize, SaDirectPackFn<'a>) -> Result<usize>,
    ) -> Result<u64> {
        let dirty = self.effective_prev_dirty(buffers.max_batch);
        if dirty == 0 {
            self.sa_lengths_boot_cleared = true;
            return Ok(0);
        }
        let bytes = dirty * 4;
        let mut pack = |dst: &mut [u8], copies: &mut [(u64, usize, usize)]| {
            dst[..bytes].fill(0x00);
            copies[0] = (buffers.lengths_va, 0, bytes);
            Ok((bytes, 1))
        };
        match upload_direct(bytes, &mut pack) {
            Ok(used) => {
                self.commit_dirty_sa_rows(0, buffers.max_batch);
                Ok(used as u64)
            }
            Err(err) => {
                self.widen_dirty_sa_rows_on_err(0, buffers.max_batch);
                Err(err)
            }
        }
    }

    /// Direct sparse write-combined Narrow Phase-2 SA packer/uploader writing
    /// updated per-row prefix limits into caller-supplied
    /// `updated_prefix_limits` (`len == base_ceilings.len()`), packing only
    /// triggered draft runs + tight `len_rows` + prefix limits straight into
    /// the pinned WC slab with zero intermediate `h2d_pack_scratch` copy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_and_upload_narrow_phase2_direct(
        &mut self,
        buffers: SaExtensionBuffers,
        merged: &NarrowSaMergedBatch,
        base_ceilings: &[usize],
        agreed_sa_lens: &[u8],
        agreed_prefix_limits: &[u8],
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        owned_slot_gens: &[Option<(usize, u64)>],
        updated_prefix_limits: &mut [usize],
        upload_direct: impl for<'a> FnOnce(usize, SaDirectPackFn<'a>) -> Result<usize>,
    ) -> Result<(usize, Option<usize>)> {
        let row_count = base_ceilings.len();
        debug_assert_eq!(updated_prefix_limits.len(), row_count);
        let prop_depth = chosen_verify.graph.drafts;
        let prop_width = prop_depth + 1;
        let mut base_total = 0usize;
        for (dst, &b) in updated_prefix_limits.iter_mut().zip(base_ceilings.iter()) {
            let lim = b.max(1);
            *dst = lim;
            base_total += lim;
        }

        if row_count == 0
            || row_count != agreed_sa_lens.len()
            || sa_ext_d == 0
            || buffers.ext_depth != sa_ext_d
        {
            let _ = self.zero_dirty_sa_lengths_direct(buffers, upload_direct)?;
            self.clear_pending_round();
            return Ok((base_total, None));
        }

        const INLINE_NARROW_SA_ROWS: usize = 32;
        let mut lengths_stack = [0i32; INLINE_NARROW_SA_ROWS];
        let mut lengths_heap: Vec<i32> = if row_count > INLINE_NARROW_SA_ROWS {
            vec![0i32; row_count]
        } else {
            Vec::new()
        };
        let sa_lengths: &mut [i32] = if row_count <= INLINE_NARROW_SA_ROWS {
            &mut lengths_stack[..row_count]
        } else {
            &mut lengths_heap
        };

        let mut triggered_lanes = 0usize;
        let mut total_sa_tokens = 0usize;
        let mut total_rows = base_total;
        for row_idx in 0..row_count {
            let base_lim = updated_prefix_limits[row_idx];
            if base_lim != prop_width {
                continue;
            }
            let req_len = usize::from(agreed_sa_lens[row_idx]).min(sa_ext_d);
            if req_len == 0 {
                continue;
            }
            let actual_len = merged
                .rows
                .get(row_idx)
                .and_then(Option::as_ref)
                .map_or(0, |e| req_len.min(e.sa_tokens.len()));
            if actual_len > 0 {
                sa_lengths[row_idx] = actual_len as i32;
                updated_prefix_limits[row_idx] = prop_width + actual_len;
                triggered_lanes += 1;
                total_sa_tokens += actual_len;
                total_rows += actual_len;
            }
        }

        if agreed_prefix_limits.len() == row_count {
            total_rows = 0;
            for row_idx in 0..row_count {
                if sa_lengths[row_idx] == 0 {
                    let base_lim = base_ceilings[row_idx].max(1);
                    updated_prefix_limits[row_idx] =
                        usize::from(agreed_prefix_limits[row_idx]).clamp(1, base_lim);
                }
                total_rows = total_rows.saturating_add(updated_prefix_limits[row_idx]);
            }
        }

        let prev_dirty = self.effective_prev_dirty(buffers.max_batch);
        if total_sa_tokens == 0 {
            let limits_changed = updated_prefix_limits[..row_count]
                .iter()
                .enumerate()
                .any(|(row, &lim)| lim != base_ceilings[row].max(1));
            if limits_changed {
                let lengths_bytes = prev_dirty * 4;
                let limits_bytes = row_count * 4;
                let total_bytes = lengths_bytes + limits_bytes;
                let used = if total_bytes == 0 {
                    self.commit_dirty_sa_rows(0, buffers.max_batch);
                    0usize
                } else {
                    let limits_slice = &updated_prefix_limits[..row_count];
                    let mut pack = |dst: &mut [u8], copies: &mut [(u64, usize, usize)]| {
                        let mut ncopies = 0usize;
                        if lengths_bytes > 0 {
                            dst[..lengths_bytes].fill(0x00);
                            copies[ncopies] = (buffers.lengths_va, 0, lengths_bytes);
                            ncopies += 1;
                        }
                        if limits_bytes > 0 {
                            for (slot, &lim) in dst[lengths_bytes..total_bytes]
                                .chunks_exact_mut(4)
                                .zip(limits_slice)
                            {
                                slot.copy_from_slice(&(lim as i32).to_le_bytes());
                            }
                            copies[ncopies] =
                                (buffers.prefix_limits_va, lengths_bytes, limits_bytes);
                            ncopies += 1;
                        }
                        copies[..ncopies].sort_unstable_by_key(|&(va, _, _)| va);
                        Ok((total_bytes, ncopies))
                    };
                    match upload_direct(total_bytes, &mut pack) {
                        Ok(used) => {
                            self.commit_dirty_sa_rows(0, buffers.max_batch);
                            used
                        }
                        Err(err) => {
                            self.widen_dirty_sa_rows_on_err(0, buffers.max_batch);
                            return Err(err);
                        }
                    }
                };
                self.record_narrow_pending_round(
                    prop_depth,
                    owned_slot_gens,
                    sa_lengths,
                    0,
                    0,
                    used as u64,
                );
                return Ok((total_rows, Some(limits_bytes)));
            }
            let h2d_bytes = self.zero_dirty_sa_lengths_direct(buffers, upload_direct)?;
            self.record_narrow_pending_round(
                prop_depth,
                owned_slot_gens,
                sa_lengths,
                0,
                0,
                h2d_bytes,
            );
            return Ok((total_rows, None));
        }

        let plan = SparseSaPlan::compute(buffers, sa_ext_d, row_count, sa_lengths, prev_dirty);
        let limits_slice = &updated_prefix_limits[..row_count];
        let mut pack = |dst: &mut [u8], copies: &mut [(u64, usize, usize)]| {
            pack_sparse_sa_into_slab(
                dst,
                copies,
                plan,
                buffers,
                sa_ext_d,
                row_count,
                sa_lengths,
                |r| {
                    merged.rows[r]
                        .as_ref()
                        .expect("sa_len > 0 implies Some")
                        .sa_tokens
                        .as_slice()
                },
                |r| limits_slice[r] as i32,
            )
        };
        let used = match upload_direct(plan.max_bytes, &mut pack) {
            Ok(used) => {
                self.commit_dirty_sa_rows(plan.new_dirty, buffers.max_batch);
                used
            }
            Err(err) => {
                self.widen_dirty_sa_rows_on_err(plan.new_dirty, buffers.max_batch);
                return Err(err);
            }
        };

        self.record_narrow_pending_round(
            prop_depth,
            owned_slot_gens,
            sa_lengths,
            triggered_lanes as u64,
            total_sa_tokens as u64,
            used as u64,
        );
        Ok((total_rows, Some(plan.limits_bytes)))
    }
}

impl SaTailRuntime {
    /// Zero-allocation Narrow Phase-2 SA packer/uploader writing updated
    /// per-row prefix limits into caller-supplied `updated_prefix_limits`
    /// (`len == base_ceilings.len()`), packing `(sa_extension_drafts,
    /// sa_extension_lengths, speculative_prefix_limits)` directly into
    /// `self.h2d_pack_scratch` without intermediate `sa_drafts`/`sa_lengths`
    /// heap allocations, and returning `(total_rows, dirty_prefix_bytes)`.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_and_upload_narrow_phase2_into(
        &mut self,
        buffers: SaExtensionBuffers,
        merged: &NarrowSaMergedBatch,
        base_ceilings: &[usize],
        agreed_sa_lens: &[u8],
        agreed_prefix_limits: &[u8],
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        owned_slot_gens: &[Option<(usize, u64)>],
        updated_prefix_limits: &mut [usize],
        upload: impl FnOnce(&[u8], &mut [(u64, usize, usize)]) -> Result<()>,
    ) -> Result<(usize, Option<usize>)> {
        let row_count = base_ceilings.len();
        debug_assert_eq!(updated_prefix_limits.len(), row_count);
        let prop_depth = chosen_verify.graph.drafts;
        let prop_width = prop_depth + 1;
        let mut base_total = 0usize;
        for (dst, &b) in updated_prefix_limits.iter_mut().zip(base_ceilings.iter()) {
            let lim = b.max(1);
            *dst = lim;
            base_total += lim;
        }

        if row_count == 0
            || row_count != agreed_sa_lens.len()
            || sa_ext_d == 0
            || buffers.ext_depth != sa_ext_d
        {
            // Zero any stale device `sa_extension_lengths` from a prior round
            // before returning early (`#2401 rev 9420` NOTE).
            let _ = self.zero_dirty_sa_lengths_with(buffers, upload)?;
            self.clear_pending_round();
            return Ok((base_total, None));
        }

        const INLINE_NARROW_SA_ROWS: usize = 32;
        let mut lengths_stack = [0i32; INLINE_NARROW_SA_ROWS];
        let mut lengths_heap: Vec<i32> = if row_count > INLINE_NARROW_SA_ROWS {
            vec![0i32; row_count]
        } else {
            Vec::new()
        };
        let sa_lengths: &mut [i32] = if row_count <= INLINE_NARROW_SA_ROWS {
            &mut lengths_stack[..row_count]
        } else {
            &mut lengths_heap
        };

        let mut triggered_lanes = 0usize;
        let mut total_sa_tokens = 0usize;
        let mut total_rows = base_total;
        for row_idx in 0..row_count {
            let base_lim = updated_prefix_limits[row_idx];
            if base_lim != prop_width {
                continue;
            }
            let req_len = usize::from(agreed_sa_lens[row_idx]).min(sa_ext_d);
            if req_len == 0 {
                continue;
            }
            let actual_len = merged
                .rows
                .get(row_idx)
                .and_then(Option::as_ref)
                .map_or(0, |e| req_len.min(e.sa_tokens.len()));
            if actual_len > 0 {
                sa_lengths[row_idx] = actual_len as i32;
                updated_prefix_limits[row_idx] = prop_width + actual_len;
                triggered_lanes += 1;
                total_sa_tokens += actual_len;
                total_rows += actual_len;
            }
        }

        if agreed_prefix_limits.len() == row_count {
            total_rows = 0;
            for row_idx in 0..row_count {
                if sa_lengths[row_idx] == 0 {
                    let base_lim = base_ceilings[row_idx].max(1);
                    updated_prefix_limits[row_idx] =
                        usize::from(agreed_prefix_limits[row_idx]).clamp(1, base_lim);
                }
                total_rows = total_rows.saturating_add(updated_prefix_limits[row_idx]);
            }
        }

        let prev_dirty = self.dirty_sa_rows;
        if total_sa_tokens == 0 {
            // A zero-SA unified-waterfill round can still trim DSpark prefix
            // limits to stay within the chosen verifier's packed capacity.
            // Upload those trimmed limits (and clear any dirty lengths) when
            // they differ from the Phase-1 base ceilings.
            let limits_changed = updated_prefix_limits[..row_count]
                .iter()
                .enumerate()
                .any(|(row, &lim)| lim != base_ceilings[row].max(1));
            if limits_changed {
                let dirty = prev_dirty.min(buffers.max_batch);
                let lengths_bytes = dirty * 4;
                let limits_bytes = row_count * 4;
                let total_bytes = lengths_bytes + limits_bytes;
                self.h2d_pack_scratch.clear();
                self.h2d_pack_scratch.resize(total_bytes, 0);
                for (slot, &lim) in self.h2d_pack_scratch[lengths_bytes..]
                    .chunks_exact_mut(4)
                    .zip(&updated_prefix_limits[..row_count])
                {
                    slot.copy_from_slice(&(lim as i32).to_le_bytes());
                }
                let mut copies = [
                    (buffers.lengths_va, 0usize, lengths_bytes),
                    (buffers.prefix_limits_va, lengths_bytes, limits_bytes),
                ];
                let copies_slice: &mut [(u64, usize, usize)] = if lengths_bytes == 0 {
                    &mut copies[1..]
                } else {
                    &mut copies[..]
                };
                copies_slice.sort_unstable_by_key(|&(va, _, _)| va);
                upload(&self.h2d_pack_scratch, copies_slice)?;
                self.dirty_sa_rows = 0;
                self.record_narrow_pending_round(
                    prop_depth,
                    owned_slot_gens,
                    sa_lengths,
                    0,
                    0,
                    total_bytes as u64,
                );
                return Ok((total_rows, Some(limits_bytes)));
            }
            let h2d_bytes = self.zero_dirty_sa_lengths_with(buffers, upload)?;
            self.record_narrow_pending_round(
                prop_depth,
                owned_slot_gens,
                sa_lengths,
                0,
                0,
                h2d_bytes,
            );
            return Ok((total_rows, None));
        }

        let len_rows = row_count.max(prev_dirty).min(buffers.max_batch);
        let drafts_words = row_count * sa_ext_d;
        let drafts_bytes = drafts_words * 4;
        let lengths_bytes = len_rows * 4;
        let limits_bytes = row_count * 4;
        let total_bytes = drafts_bytes + lengths_bytes + limits_bytes;

        self.h2d_pack_scratch.clear();
        // Pre-fill all bytes with `0xFF` (`-1i32.to_le_bytes()`) in one memset
        // so unused draft slots need zero per-element padding writes, then fill
        // active drafts, lengths, and prefix limits directly via fixed-size
        // chunks with zero per-word capacity checks.
        self.h2d_pack_scratch.resize(total_bytes, 0xFF);
        let drafts_off = 0usize;
        let lengths_off = drafts_bytes;
        let limits_off = drafts_bytes + lengths_bytes;
        let buf = &mut self.h2d_pack_scratch[..total_bytes];
        let row_stride_bytes = sa_ext_d * 4;
        for row_idx in 0..row_count {
            let actual_len = sa_lengths[row_idx] as usize;
            if actual_len > 0 {
                let toks = merged.rows[row_idx]
                    .as_ref()
                    .expect("actual_len > 0 implies Some")
                    .sa_tokens
                    .as_slice();
                let row_dst = &mut buf[row_idx * row_stride_bytes..][..actual_len * 4];
                for (slot, &tok) in row_dst.chunks_exact_mut(4).zip(&toks[..actual_len]) {
                    let word = i32::try_from(tok).unwrap_or(-1);
                    slot.copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        let active_len_rows = row_count.min(len_rows);
        let len_dst = &mut buf[lengths_off..lengths_off + active_len_rows * 4];
        for (slot, &len) in len_dst
            .chunks_exact_mut(4)
            .zip(&sa_lengths[..active_len_rows])
        {
            slot.copy_from_slice(&len.to_le_bytes());
        }
        if len_rows > active_len_rows {
            buf[lengths_off + active_len_rows * 4..lengths_off + lengths_bytes].fill(0x00);
        }
        let lim_dst = &mut buf[limits_off..limits_off + limits_bytes];
        for (slot, &lim) in lim_dst
            .chunks_exact_mut(4)
            .zip(&updated_prefix_limits[..row_count])
        {
            slot.copy_from_slice(&(lim as i32).to_le_bytes());
        }

        let mut copies = [
            (buffers.drafts_va, drafts_off, drafts_bytes),
            (buffers.lengths_va, lengths_off, lengths_bytes),
            (buffers.prefix_limits_va, limits_off, limits_bytes),
        ];
        copies.sort_unstable_by_key(|&(va, _, _)| va);
        upload(&self.h2d_pack_scratch, &mut copies)?;
        self.dirty_sa_rows = row_count;

        self.record_narrow_pending_round(
            prop_depth,
            owned_slot_gens,
            sa_lengths,
            triggered_lanes as u64,
            total_sa_tokens as u64,
            total_bytes as u64,
        );
        Ok((total_rows, Some(limits_bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{NarrowSaOwnedRow, SaMidpointPreview};
    use super::*;
    use crate::mtp_serve::RoundPlan;
    use crate::serve::mtp::split_stage::sa_pinned_upload::MAX_SA_SPARSE_COPIES;
    use ember_core::mtp::SpecGraph;

    fn test_buffers() -> SaExtensionBuffers {
        SaExtensionBuffers {
            drafts_va: 0x1_0000,
            lengths_va: 0x2_0000,
            prefix_limits_va: 0x3_0000,
            packed_drafts_va: 0x4_0000,
            max_batch: 64,
            ext_depth: 10,
            prop_depth: 5,
        }
    }

    fn test_verify_graph(batch: usize) -> NamedSpecGraph {
        NamedSpecGraph {
            name: format!("packed-verify{batch}x16-drafts5-tokens{}", batch * 16),
            graph: SpecGraph {
                batch,
                width: 16,
                drafts: 5,
                packed: batch * 16,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 1,
            draft_cursor_lag: Some(0),
        }
    }

    struct SimDeviceSa {
        drafts: Vec<i32>,
        lengths: Vec<i32>,
        limits: Vec<i32>,
        buffers: SaExtensionBuffers,
    }

    impl SimDeviceSa {
        fn poisoned(buffers: SaExtensionBuffers) -> Self {
            Self {
                drafts: vec![0x7FFF_1234; buffers.max_batch * buffers.ext_depth],
                lengths: vec![7; buffers.max_batch],
                limits: vec![99; buffers.max_batch],
                buffers,
            }
        }

        fn apply(&mut self, payload: &[u8], copies: &[(u64, usize, usize)]) {
            // Assert strictly ascending, pairwise-disjoint descriptors.
            for w in copies.windows(2) {
                let end0 = w[0].0 + w[0].2 as u64;
                assert!(
                    end0 <= w[1].0,
                    "descriptors not strictly ascending/disjoint: {copies:?}"
                );
            }
            for &(va, off, len) in copies {
                assert_eq!(len % 4, 0);
                let words = &payload[off..off + len];
                let d_end = self.buffers.drafts_va
                    + (self.buffers.max_batch * self.buffers.ext_depth * 4) as u64;
                let l_end = self.buffers.lengths_va + (self.buffers.max_batch * 4) as u64;
                let p_end = self.buffers.prefix_limits_va + (self.buffers.max_batch * 4) as u64;
                let (dst_slice, base_va) = if va >= self.buffers.drafts_va && va < d_end {
                    (&mut self.drafts[..], self.buffers.drafts_va)
                } else if va >= self.buffers.lengths_va && va < l_end {
                    (&mut self.lengths[..], self.buffers.lengths_va)
                } else if va >= self.buffers.prefix_limits_va && va < p_end {
                    (&mut self.limits[..], self.buffers.prefix_limits_va)
                } else {
                    panic!("unknown VA {va:#x}");
                };
                let start_word = ((va - base_va) as usize) / 4;
                for (i, chunk) in words.chunks_exact(4).enumerate() {
                    dst_slice[start_word + i] = i32::from_le_bytes(chunk.try_into().unwrap());
                }
            }
        }

        /// Exact Rust replica of `_split_verify_sa_grant_kernel` masking.
        fn verify_kernel_oracle(
            &self,
            expected_lens: &[i32],
            expected_tokens: &[(usize, &[u32])],
            vocab_size: i32,
        ) {
            for r in 0..self.buffers.max_batch {
                let exp_len = expected_lens.get(r).copied().unwrap_or(0);
                assert_eq!(
                    self.lengths[r], exp_len,
                    "device sa_extension_lengths[{r}] mismatch"
                );
            }
            for r in 0..self.buffers.max_batch {
                let sa_len = self.lengths[r];
                let exp_row = expected_tokens
                    .iter()
                    .find(|&&(row, _)| row == r)
                    .map(|&(_, t)| t);
                for c in 0..self.buffers.ext_depth {
                    let used = (c as i32) < sa_len;
                    let d_tok = self.drafts[r * self.buffers.ext_depth + c];
                    let ok = (!used) || (d_tok >= 0 && d_tok < vocab_size);
                    assert!(ok, "kernel SaOkOut false at row={r} col={c} d_tok={d_tok}");
                    let safe_tok = if used { d_tok } else { 0 };
                    if used {
                        assert_eq!(safe_tok, exp_row.unwrap()[c] as i32);
                    } else {
                        assert_eq!(safe_tok, 0);
                    }
                }
            }
        }
    }

    fn run_capture(
        dev: &mut SimDeviceSa,
        max_bytes: usize,
        pack: SaDirectPackFn<'_>,
    ) -> Result<(usize, Vec<(u64, usize, usize)>)> {
        let mut buf = vec![0x5Au8; max_bytes];
        let mut copies = [(0u64, 0usize, 0usize); MAX_SA_SPARSE_COPIES];
        let (used, ncopies) = pack(&mut buf, &mut copies)?;
        assert!(used <= max_bytes);
        assert!(ncopies <= MAX_SA_SPARSE_COPIES);
        let slice = copies[..ncopies].to_vec();
        dev.apply(&buf[..used], &slice);
        Ok((used, slice))
    }

    fn build_narrow_case(
        row_count: usize,
        triggered: &[(usize, &[u32])],
    ) -> (NarrowSaMergedBatch, Vec<usize>, Vec<u8>) {
        let mut rows = vec![None; row_count];
        let mut agreed_sa_lens = vec![0u8; row_count];
        for &(r, toks) in triggered {
            rows[r] = Some(NarrowSaOwnedRow {
                row_idx: r,
                slot: r,
                generation: 1,
                legal_phase2_ceiling: 16,
                sa_tokens: toks.to_vec(),
                sa_hazard: 0.9,
                sa_diverged_hazard: 0.8,
                sa_agree_len: toks.len() as u8,
            });
            agreed_sa_lens[r] = toks.len() as u8;
        }
        (
            NarrowSaMergedBatch {
                prop_depth: 5,
                sa_ext_depth: 10,
                rows,
            },
            vec![6usize; row_count],
            agreed_sa_lens,
        )
    }

    #[test]
    fn t1_sparse_sa_oracle_rounds_1_through_5_and_first_touch_poison_clears() {
        let buffers = test_buffers();
        let verify = test_verify_graph(64);
        let row_count = 60usize;
        let sa_ext_d = 10usize;
        let owned_gens = vec![None; row_count];
        let mut updated_limits = vec![1usize; row_count];
        let mut rt = SaTailRuntime::default();
        let mut dev = SimDeviceSa::poisoned(buffers);

        // Round 1: first-touch sparse `triggered = [10, 50]`, boot floor `prev_dirty = 64`.
        let t10 = [101u32, 102, 103];
        let t50 = [501u32, 502];
        let (merged, ceilings, lens) = build_narrow_case(row_count, &[(10, &t10), (50, &t50)]);
        let mut descs = Vec::new();
        let (_, lim_bytes) = rt
            .stage_and_upload_narrow_phase2_direct(
                buffers,
                &merged,
                &ceilings,
                &lens,
                &[],
                &verify,
                sa_ext_d,
                &owned_gens,
                &mut updated_limits,
                |max_bytes, pack| {
                    let (used, c) = run_capture(&mut dev, max_bytes, pack)?;
                    descs = c;
                    Ok(used)
                },
            )
            .unwrap();
        assert_eq!(lim_bytes, Some(240));
        assert_eq!(
            descs,
            vec![
                (0x1_0190, 0, 40),
                (0x1_07d0, 40, 40),
                (0x2_0000, 80, 256),
                (0x3_0000, 336, 240),
            ]
        );
        assert_eq!(rt.dirty_sa_rows(), 51);
        let mut exp_lens = vec![0i32; 64];
        exp_lens[10] = 3;
        exp_lens[50] = 2;
        dev.verify_kernel_oracle(&exp_lens, &[(10, &t10), (50, &t50)], 1000);
        // Verify exact `0xFF` (`-1i32`) padding in trailing columns of triggered rows.
        assert_eq!(dev.drafts[10 * 10 + 3], -1);
        assert_eq!(dev.drafts[50 * 10 + 2], -1);

        // Round 2: shrinking dirty rows `triggered = [3, 7]`, `prev_dirty = 51` -> `len_rows = 51`.
        let t3 = [31u32, 32, 33, 34];
        let t7 = [71u32];
        let (merged, ceilings, lens) = build_narrow_case(row_count, &[(3, &t3), (7, &t7)]);
        rt.stage_and_upload_narrow_phase2_direct(
            buffers,
            &merged,
            &ceilings,
            &lens,
            &[],
            &verify,
            sa_ext_d,
            &owned_gens,
            &mut updated_limits,
            |max_bytes, pack| {
                let (used, c) = run_capture(&mut dev, max_bytes, pack)?;
                descs = c;
                Ok(used)
            },
        )
        .unwrap();
        assert_eq!(
            descs,
            vec![
                (0x1_0078, 0, 40),
                (0x1_0118, 40, 40),
                (0x2_0000, 80, 204),
                (0x3_0000, 284, 240),
            ]
        );
        assert_eq!(rt.dirty_sa_rows(), 8);
        let mut exp_lens = vec![0i32; 64];
        exp_lens[3] = 4;
        exp_lens[7] = 1;
        dev.verify_kernel_oracle(&exp_lens, &[(3, &t3), (7, &t7)], 1000);

        // Round 3: steady-state `prev_dirty = 8`, `triggered = [3, 7]` -> `352 B` (vs `2,880 B` dense).
        rt.stage_and_upload_narrow_phase2_direct(
            buffers,
            &merged,
            &ceilings,
            &lens,
            &[],
            &verify,
            sa_ext_d,
            &owned_gens,
            &mut updated_limits,
            |max_bytes, pack| {
                let (used, c) = run_capture(&mut dev, max_bytes, pack)?;
                descs = c;
                Ok(used)
            },
        )
        .unwrap();
        assert_eq!(
            descs,
            vec![
                (0x1_0078, 0, 40),
                (0x1_0118, 40, 40),
                (0x2_0000, 80, 32),
                (0x3_0000, 112, 240),
            ]
        );

        // Round 4: `> 16` alternating rows `[0, 2, ..., 38]` (`run_count = 20 > 16`) ->
        // single bounding span `0..=38` (`1,560 B`), `used = 1,956 B`, `ncopies = 3`.
        let alt_toks = [42u32, 43];
        let alt_rows: Vec<(usize, &[u32])> =
            (0..20).map(|i| (i * 2, alt_toks.as_slice())).collect();
        let (merged4, ceilings4, lens4) = build_narrow_case(row_count, &alt_rows);
        let mut used4 = 0usize;
        rt.stage_and_upload_narrow_phase2_direct(
            buffers,
            &merged4,
            &ceilings4,
            &lens4,
            &[],
            &verify,
            sa_ext_d,
            &owned_gens,
            &mut updated_limits,
            |max_bytes, pack| {
                let (used, c) = run_capture(&mut dev, max_bytes, pack)?;
                used4 = used;
                descs = c;
                Ok(used)
            },
        )
        .unwrap();
        assert_eq!(used4, 1956);
        assert_eq!(
            descs,
            vec![
                (0x1_0000, 0, 1560),
                (0x2_0000, 1560, 156),
                (0x3_0000, 1716, 240),
            ]
        );
        assert_eq!(rt.dirty_sa_rows(), 39);

        // Zero-SA clear before Round 5 so `prev_dirty = 0`.
        let zero_bytes = rt
            .zero_dirty_sa_lengths_direct(buffers, |max_bytes, pack| {
                let (used, _) = run_capture(&mut dev, max_bytes, pack)?;
                Ok(used)
            })
            .unwrap();
        assert_eq!(zero_bytes, 39 * 4);
        assert_eq!(rt.dirty_sa_rows(), 0);

        // Round 5: coalesced multi-row run `[10, 11]` + `[50]`, `prev_dirty = 0` -> `564 B`.
        let t11 = [111u32, 112, 113, 114];
        let (merged5, ceilings5, lens5) =
            build_narrow_case(row_count, &[(10, &t10), (11, &t11), (50, &t50)]);
        let mut used5 = 0usize;
        rt.stage_and_upload_narrow_phase2_direct(
            buffers,
            &merged5,
            &ceilings5,
            &lens5,
            &[],
            &verify,
            sa_ext_d,
            &owned_gens,
            &mut updated_limits,
            |max_bytes, pack| {
                let (used, c) = run_capture(&mut dev, max_bytes, pack)?;
                used5 = used;
                descs = c;
                Ok(used)
            },
        )
        .unwrap();
        assert_eq!(used5, 564);
        assert_eq!(
            descs,
            vec![
                (0x1_0190, 0, 80),
                (0x1_07d0, 80, 40),
                (0x2_0000, 120, 204),
                (0x3_0000, 324, 240),
            ]
        );
        let mut exp5 = vec![0i32; 64];
        exp5[10] = 3;
        exp5[11] = 4;
        exp5[50] = 2;
        dev.verify_kernel_oracle(&exp5, &[(10, &t10), (11, &t11), (50, &t50)], 1000);

        // First-touch trimmed-prefix poison test (fresh runtime, `lengths = 7`).
        let mut rt_trim = SaTailRuntime::default();
        let mut dev_trim = SimDeviceSa::poisoned(buffers);
        let (empty_m, ceilings_t, empty_l) = build_narrow_case(row_count, &[]);
        let trimmed = vec![3u8; row_count];
        let mut used_trim = 0usize;
        let (_, lim_b) = rt_trim
            .stage_and_upload_narrow_phase2_direct(
                buffers,
                &empty_m,
                &ceilings_t,
                &empty_l,
                &trimmed,
                &verify,
                sa_ext_d,
                &owned_gens,
                &mut updated_limits,
                |max_bytes, pack| {
                    let (used, _) = run_capture(&mut dev_trim, max_bytes, pack)?;
                    used_trim = used;
                    Ok(used)
                },
            )
            .unwrap();
        assert_eq!(lim_b, Some(240));
        assert_eq!(used_trim, 256 + 240);
        assert_eq!(dev_trim.lengths, vec![0; 64]);
        assert_eq!(rt_trim.dirty_sa_rows(), 0);

        // First-touch validation early-return poison test (`sa_ext_d == 0`).
        let mut rt_val = SaTailRuntime::default();
        let mut dev_val = SimDeviceSa::poisoned(buffers);
        let mut used_val = 0usize;
        let (_, lim_v) = rt_val
            .stage_and_upload_narrow_phase2_direct(
                buffers,
                &empty_m,
                &ceilings_t,
                &empty_l,
                &[],
                &verify,
                0,
                &owned_gens,
                &mut updated_limits,
                |max_bytes, pack| {
                    let (used, _) = run_capture(&mut dev_val, max_bytes, pack)?;
                    used_val = used;
                    Ok(used)
                },
            )
            .unwrap();
        assert_eq!(lim_v, None);
        assert_eq!(used_val, 256);
        assert_eq!(dev_val.lengths, vec![0; 64]);
        assert_eq!(rt_val.dirty_sa_rows(), 0);
    }

    #[test]
    fn t2_expansion_error_widens_dirty_rows_fail_closed_and_wide_zero_byte_trimmed_edge() {
        let buffers = test_buffers();
        let verify = test_verify_graph(64);
        let row_count = 60usize;
        let owned_gens = vec![None; row_count];
        let mut updated_limits = vec![1usize; row_count];
        let mut rt = SaTailRuntime::default();
        let mut dev = SimDeviceSa::poisoned(buffers);

        // Establish steady `dirty_sa_rows == 8` with `sa_lengths_boot_cleared == true`.
        let t7 = [70u32, 71];
        let (m8, c8, l8) = build_narrow_case(row_count, &[(7, &t7)]);
        rt.stage_and_upload_narrow_phase2_direct(
            buffers,
            &m8,
            &c8,
            &l8,
            &[],
            &verify,
            10,
            &owned_gens,
            &mut updated_limits,
            |max_bytes, pack| Ok(run_capture(&mut dev, max_bytes, pack)?.0),
        )
        .unwrap();
        assert_eq!(rt.dirty_sa_rows(), 8);

        // Expand `8 -> 51` with injected upload failure: `dirty_sa_rows` must
        // fail-closed widen to `51` so next zero-SA round clears `51 * 4 = 204 B`.
        let t50 = [500u32];
        let (m51, c51, l51) = build_narrow_case(row_count, &[(50, &t50)]);
        assert!(rt
            .stage_and_upload_narrow_phase2_direct(
                buffers,
                &m51,
                &c51,
                &l51,
                &[],
                &verify,
                10,
                &owned_gens,
                &mut updated_limits,
                |_max_bytes, _pack| anyhow::bail!("injected upload failure"),
            )
            .is_err());
        assert_eq!(rt.dirty_sa_rows(), 51);

        let cleared = rt
            .zero_dirty_sa_lengths_direct(buffers, |max_bytes, pack| {
                Ok(run_capture(&mut dev, max_bytes, pack)?.0)
            })
            .unwrap();
        assert_eq!(cleared, 51 * 4);
        assert_eq!(rt.dirty_sa_rows(), 0);

        // Wide zero-byte trimmed edge (`submitted_len == 0 && prev_dirty == 0`):
        // must skip upload (0 B H2D) while running all post-Ok updates.
        let mut verify_plan = RoundPlan {
            named: verify.clone(),
            lengths: Vec::new(),
            submitted: Vec::new(),
            total_rows: 17,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let preview = SaMidpointPreview::default();
        let mut called = false;
        let out = rt
            .upload_trimmed_prefix_limits_direct(
                buffers,
                &verify,
                &preview,
                &[],
                &[],
                &mut verify_plan,
                |_max_bytes, _pack| {
                    called = true;
                    Ok(0)
                },
            )
            .unwrap();
        assert!(!called, "0-byte trimmed edge must skip upload_direct");
        assert_eq!(out, Some(0));
        assert_eq!(verify_plan.total_rows, 0);
        assert_eq!(rt.dirty_sa_rows(), 0);
    }

    #[test]
    fn t3_wide_sparse_direct_pack_oracle_and_error_widening() {
        let buffers = test_buffers();
        let verify = test_verify_graph(64);
        let row_count = 60usize;
        let sa_ext_d = 10usize;
        let mut rt = SaTailRuntime::default();
        let mut dev = SimDeviceSa::poisoned(buffers);

        let t10 = [201u32, 202, 203];
        let t50 = [601u32, 602];
        let mut sa_tokens_flat = Vec::new();
        let mut sa_token_spans = vec![(0usize, 0usize); row_count];
        sa_token_spans[10] = (0, t10.len());
        sa_tokens_flat.extend_from_slice(&t10);
        sa_token_spans[50] = (sa_tokens_flat.len(), t50.len());
        sa_tokens_flat.extend_from_slice(&t50);

        let preview = SaMidpointPreview {
            prop_depth: 5,
            sa_ext_depth: sa_ext_d,
            effective_ext: sa_ext_d,
            slots: (0..row_count).collect(),
            generations: vec![1; row_count],
            base_ceilings: vec![6; row_count],
            dspark_drafts_u32: vec![0; row_count * 5],
            phase2_ceilings: vec![16; row_count],
            sa_eligible: vec![true; row_count],
            preview_ceilings: vec![16; row_count],
            sa_tokens_flat,
            sa_token_spans,
            sa_agree_lens: vec![3; row_count],
            any_sa_candidate: true,
            ..Default::default()
        };

        let mut sa_lens = vec![0i32; row_count];
        sa_lens[10] = 3;
        sa_lens[50] = 2;
        let mut updated_limits = vec![6i32; row_count];
        updated_limits[10] = 9;
        updated_limits[50] = 8;
        let mut verify_plan = RoundPlan {
            named: verify.clone(),
            lengths: vec![Some(6); row_count],
            submitted: (0..row_count).collect(),
            total_rows: row_count * 6,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };

        // Round 1 (first-touch Wide): boot floor clears all 64 lengths, packs 2 sparse runs.
        let mut descs = Vec::new();
        let dirty_lim = rt
            .pack_and_upload_wide_phase2_direct(
                buffers,
                &verify,
                sa_ext_d,
                &preview,
                &sa_lens,
                &updated_limits,
                2,
                5,
                &mut verify_plan,
                |max_bytes, pack| {
                    let (used, c) = run_capture(&mut dev, max_bytes, pack)?;
                    descs = c;
                    Ok(used)
                },
            )
            .unwrap();
        assert_eq!(dirty_lim, Some(240));
        assert_eq!(
            descs,
            vec![
                (0x1_0190, 0, 40),
                (0x1_07d0, 40, 40),
                (0x2_0000, 80, 256),
                (0x3_0000, 336, 240),
            ]
        );
        assert_eq!(rt.dirty_sa_rows(), 51);
        assert_eq!(verify_plan.total_rows, row_count * 6 + 5);
        assert_eq!(dev.drafts[10 * 10 + 3], -1);
        assert_eq!(dev.drafts[50 * 10 + 2], -1);
        dev.verify_kernel_oracle(&sa_lens, &[(10, &t10), (50, &t50)], 1000);

        // Shrink to row 3 only -> `dirty_sa_rows` drops from 51 to 4.
        let mut sa_lens2 = vec![0i32; row_count];
        sa_lens2[3] = 2;
        let t3 = [301u32, 302];
        let mut preview2 = preview.clone();
        preview2.sa_tokens_flat = t3.to_vec();
        preview2.sa_token_spans = vec![(0, 0); row_count];
        preview2.sa_token_spans[3] = (0, 2);
        let mut lim2 = vec![6i32; row_count];
        lim2[3] = 8;
        rt.pack_and_upload_wide_phase2_direct(
            buffers,
            &verify,
            sa_ext_d,
            &preview2,
            &sa_lens2,
            &lim2,
            1,
            2,
            &mut verify_plan,
            |max_bytes, pack| Ok(run_capture(&mut dev, max_bytes, pack)?.0),
        )
        .unwrap();
        assert_eq!(rt.dirty_sa_rows(), 4);

        // Upload failure on `4 -> 51` expansion widens `dirty_sa_rows` fail-closed to 51.
        assert!(rt
            .pack_and_upload_wide_phase2_direct(
                buffers,
                &verify,
                sa_ext_d,
                &preview,
                &sa_lens,
                &updated_limits,
                2,
                5,
                &mut verify_plan,
                |_max_bytes, _pack| anyhow::bail!("simulated Wide upload err"),
            )
            .is_err());
        assert_eq!(rt.dirty_sa_rows(), 51);

        // Subsequent zero-SA Wide round zeroes all 51 rows (204 B).
        let zeros = vec![0i32; row_count];
        let base_lims = vec![6i32; row_count];
        let mut verify_plan_z = RoundPlan {
            named: verify.clone(),
            lengths: vec![Some(6); row_count],
            submitted: (0..row_count).collect(),
            total_rows: row_count * 6,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let mut cleared_bytes = 0usize;
        let out = rt
            .pack_and_upload_wide_phase2_direct(
                buffers,
                &verify,
                sa_ext_d,
                &preview,
                &zeros,
                &base_lims,
                0,
                0,
                &mut verify_plan_z,
                |max_bytes, pack| {
                    let (used, _) = run_capture(&mut dev, max_bytes, pack)?;
                    cleared_bytes = used;
                    Ok(used)
                },
            )
            .unwrap();
        assert_eq!(out, None);
        assert_eq!(cleared_bytes, 51 * 4);
        assert_eq!(rt.dirty_sa_rows(), 0);
        dev.verify_kernel_oracle(&zeros, &[], 1000);
    }
}
