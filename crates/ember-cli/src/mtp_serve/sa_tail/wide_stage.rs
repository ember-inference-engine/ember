//! Zero-allocation Wide SA Phase-2 staging and H2D packing (`stage_and_upload_wide_sa_phase2_with`).
//!
//! Computes exact Phase-2 `(sa_extension_lengths, updated_prefix_limits)` into
//! stack-allocated buffers (`B <= INLINE_HYBRID_LANES`, 512) and packs
//! `(sa_extension_drafts, sa_extension_lengths, speculative_prefix_limits)`
//! directly from [`SaMidpointPreview`] into `SaTailRuntime::h2d_pack_scratch`,
//! eliminating 4 per-round heap `Vec` allocations and the intermediate `10 KiB`
//! `sa_extension_drafts` copy on every Wide SA round (with an O(1) zero-alloc
//! fast path whenever `!preview.any_sa_candidate`).

use anyhow::Result;
use ember_core::SUFFIX_AGREE_SINGLE;

use super::direct_pack::{pack_sparse_sa_into_slab, SaDirectPackFn, SparseSaPlan};
use super::waterfill::high_c_burst::{HighCBurstPlan, HighCBurstScratch};
use super::waterfill::{unified_causal_waterfill_with_scratch, WaterfillCand};
#[cfg(test)]
use super::StagedSaPhase2;
use super::{SaMidpointPreview, SaTailRuntime};
#[cfg(test)]
use crate::dp_ep_spec_policy::hybrid::Phase2HybridPlan;
use crate::dp_ep_spec_policy::hybrid::{
    HybridSpecConfig, INLINE_HYBRID_LANES, SA_HAZARD_MAX, SA_HAZARD_MIN,
};
use crate::mtp_serve::split_depth::{sanitized_conf, SplitDepthController};
use crate::mtp_serve::{NamedSpecGraph, RoundPlan};
use crate::session::sa_extension::SaExtensionBuffers;

mod burst_wiring;
#[cfg(test)]
mod burst_wiring_tests;

#[derive(Clone, Copy)]
struct WideSaFrontier {
    gain: f64,
    h_cons: f64,
    h_div: f64,
    agree_len: usize,
    row: usize,
    step: usize,
    max_extra: usize,
}

impl WideSaFrontier {
    const EMPTY: Self = Self {
        gain: 0.0,
        h_cons: 0.0,
        h_div: 0.0,
        agree_len: usize::MAX,
        row: 0,
        step: 0,
        max_extra: 0,
    };

    #[inline(always)]
    fn beats(&self, other: &Self) -> bool {
        match self.gain.total_cmp(&other.gain) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Less => false,
            std::cmp::Ordering::Equal => (self.step, self.row) < (other.step, other.row),
        }
    }
}

#[inline]
fn sift_down(heap: &mut [WideSaFrontier], len: usize, mut pos: usize) {
    let item = heap[pos];
    loop {
        let left = (pos << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let best = if right < len && heap[right].beats(&heap[left]) {
            right
        } else {
            left
        };
        if heap[best].beats(&item) {
            heap[pos] = heap[best];
            pos = best;
        } else {
            break;
        }
    }
    heap[pos] = item;
}

impl SaTailRuntime {
    /// Compute per-row Phase-2 `(sa_extension_lengths, updated_prefix_limits)`
    /// into caller-supplied slices (`len >= preview.slots.len()`) without heap
    /// allocation for `row_count <= INLINE_HYBRID_LANES`, returning
    /// `(triggered_lanes, total_sa_tokens, base_total)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_wide_phase2_lens_into(
        &self,
        preview: &SaMidpointPreview,
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        calibration: Option<&SplitDepthController>,
        waterfill_scratch: &mut Vec<WaterfillCand>,
        high_c_scratch: &mut HighCBurstScratch,
        high_c_plan: &mut HighCBurstPlan,
        sa_lens_out: &mut [i32],
        updated_limits_out: &mut [i32],
    ) -> (usize, usize, usize) {
        let prop_depth = chosen_verify.graph.drafts;
        let prop_width = prop_depth + 1;
        let verify_width = chosen_verify.graph.width;
        let row_count = preview.slots.len();
        debug_assert!(sa_lens_out.len() >= row_count);
        debug_assert!(updated_limits_out.len() >= row_count);

        let effective_ext = HybridSpecConfig {
            dspark_drafts: prop_depth,
            sa_tail_max_ext: self.config.effective_ext_depth(sa_ext_d),
            min_match_len: self.config.min_match_len,
            ..HybridSpecConfig::default()
        }
        .effective_tail_ext()
        .min(sa_ext_d);

        let mut base_total = 0usize;
        for row in 0..row_count {
            let base_lim = preview.base_ceilings[row].max(1);
            sa_lens_out[row] = 0;
            updated_limits_out[row] = base_lim as i32;
            base_total = base_total.saturating_add(base_lim);
        }

        let packed_cap = chosen_verify.graph.packed;
        let mut spare = packed_cap.saturating_sub(base_total);
        let min_unified_cap = row_count.saturating_add(prop_width);
        let use_high_c_burst = preview.any_interactive || preview.any_grammar_forced;
        let no_headroom = if preview.have_confidence || use_high_c_burst {
            packed_cap < min_unified_cap && spare == 0
        } else {
            spare == 0
        };
        if row_count == 0
            || effective_ext == 0
            || sa_ext_d == 0
            || prop_depth == 0
            || no_headroom
            || !preview.any_sa_candidate
        {
            return (0, 0, base_total);
        }

        let mut stack_max_extra = [0u8; INLINE_HYBRID_LANES];
        let mut heap_max_extra = if row_count > INLINE_HYBRID_LANES {
            vec![0u8; row_count]
        } else {
            Vec::new()
        };
        let max_extras: &mut [u8] = if row_count <= INLINE_HYBRID_LANES {
            &mut stack_max_extra[..row_count]
        } else {
            &mut heap_max_extra
        };
        let mut total_feasible = 0usize;
        for (row, max_extra_slot) in max_extras.iter_mut().enumerate().take(row_count) {
            let base_lim = preview.base_ceilings[row].max(1);
            if base_lim != prop_width
                || !preview.sa_eligible.get(row).copied().unwrap_or(false)
                || preview.dspark_drafts(row).len() < prop_depth
            {
                continue;
            }
            let max_extra = preview
                .phase2_ceilings
                .get(row)
                .copied()
                .unwrap_or(base_lim)
                .min(verify_width)
                .saturating_sub(prop_width)
                .min(effective_ext)
                .min(sa_ext_d)
                .min(preview.sa_tokens(row).len());
            *max_extra_slot = max_extra as u8;
            total_feasible = total_feasible.saturating_add(max_extra);
        }

        if total_feasible == 0 {
            return (0, 0, base_total);
        }

        let mut unified_applied = false;
        if total_feasible <= spare {
            for (row, &extra) in max_extras.iter().enumerate() {
                sa_lens_out[row] = i32::from(extra);
            }
        } else if use_high_c_burst
            && burst_wiring::run_wide_high_c_burst_into(
                preview,
                max_extras,
                prop_depth,
                verify_width,
                packed_cap,
                calibration,
                high_c_scratch,
                high_c_plan,
                sa_lens_out,
                updated_limits_out,
            )
        {
            unified_applied = true;
        } else if preview.have_confidence {
            let mut stack_alloc = [1usize; INLINE_HYBRID_LANES];
            let mut heap_alloc = if row_count > INLINE_HYBRID_LANES {
                vec![1usize; row_count]
            } else {
                Vec::new()
            };
            let alloc_lens: &mut [usize] = if row_count <= INLINE_HYBRID_LANES {
                &mut stack_alloc[..row_count]
            } else {
                &mut heap_alloc
            };
            let (_, _) = unified_causal_waterfill_with_scratch(
                row_count,
                prop_depth,
                packed_cap,
                &preview.base_ceilings,
                max_extras,
                |row| {
                    (
                        preview.slots[row],
                        i64::try_from(preview.generations[row]).unwrap_or(0),
                    )
                },
                |row, d| {
                    let &(start, len) = preview.preview_conf_spans.get(row)?;
                    let slice = preview.preview_conf_flat.get(start..start + len)?;
                    slice.get(d).copied()
                },
                |row, sa_step| sanitized_conf(preview.sa_hazard_for_step(row, sa_step) as f32),
                calibration,
                waterfill_scratch,
                alloc_lens,
            );
            // Even when waterfill selects zero SA tokens, it may still trim
            // DSpark tail prefixes to fit `packed_cap`; always publish its
            // causal prefix limits instead of leaving base ceilings that can
            // sum above the chosen verify graph's packed capacity.
            unified_applied = true;
            for row in 0..row_count {
                let len = alloc_lens[row].max(1);
                updated_limits_out[row] = len as i32;
                sa_lens_out[row] = len.saturating_sub(prop_width) as i32;
            }
        } else {
            let mut stack_heap = [WideSaFrontier::EMPTY; INLINE_HYBRID_LANES];
            let mut vec_heap: Vec<WideSaFrontier> = if row_count > INLINE_HYBRID_LANES {
                Vec::with_capacity(row_count)
            } else {
                Vec::new()
            };
            let mut heap_len = 0usize;
            for (row, &extra) in max_extras.iter().enumerate() {
                let max_extra = usize::from(extra);
                if max_extra == 0 {
                    continue;
                }
                let h_d = preview
                    .dspark_hazards
                    .get(row)
                    .copied()
                    .unwrap_or(0.70)
                    .clamp(SA_HAZARD_MIN, SA_HAZARD_MAX);
                let h_cons = preview
                    .sa_hazards
                    .get(row)
                    .copied()
                    .unwrap_or(SA_HAZARD_MIN)
                    .clamp(SA_HAZARD_MIN, SA_HAZARD_MAX);
                let h_div = preview
                    .sa_diverged_hazards
                    .get(row)
                    .copied()
                    .unwrap_or(h_cons)
                    .clamp(SA_HAZARD_MIN, SA_HAZARD_MAX)
                    .min(h_cons);
                let agree_len = usize::from(
                    preview
                        .sa_agree_lens
                        .get(row)
                        .copied()
                        .unwrap_or(SUFFIX_AGREE_SINGLE),
                );
                let h0 = if 0 < agree_len { h_cons } else { h_div };
                let entry = WideSaFrontier {
                    gain: h_d.powi(prop_depth as i32) * h0,
                    h_cons,
                    h_div,
                    agree_len,
                    row,
                    step: 0,
                    max_extra,
                };
                if row_count <= INLINE_HYBRID_LANES {
                    stack_heap[heap_len] = entry;
                    heap_len += 1;
                } else {
                    vec_heap.push(entry);
                }
            }
            let heap: &mut [WideSaFrontier] = if row_count <= INLINE_HYBRID_LANES {
                &mut stack_heap[..heap_len]
            } else {
                heap_len = vec_heap.len();
                &mut vec_heap
            };
            for pos in (0..heap_len / 2).rev() {
                sift_down(heap, heap_len, pos);
            }
            while spare > 0 && heap_len > 0 {
                let top = heap[0];
                let next_len = (sa_lens_out[top.row] as usize) + 1;
                sa_lens_out[top.row] = next_len as i32;
                spare -= 1;
                let next_step = top.step + 1;
                if next_step < top.max_extra {
                    let h_next = if next_step < top.agree_len {
                        top.h_cons
                    } else {
                        top.h_div
                    };
                    heap[0] = WideSaFrontier {
                        gain: top.gain * h_next,
                        h_cons: top.h_cons,
                        h_div: top.h_div,
                        agree_len: top.agree_len,
                        row: top.row,
                        step: next_step,
                        max_extra: top.max_extra,
                    };
                    sift_down(heap, heap_len, 0);
                } else {
                    heap_len -= 1;
                    if heap_len > 0 {
                        heap[0] = heap[heap_len];
                        sift_down(heap, heap_len, 0);
                    }
                }
            }
        }

        let mut triggered_lanes = 0usize;
        let mut total_sa_tokens = 0usize;
        for row in 0..row_count {
            let sa_len = sa_lens_out[row] as usize;
            if sa_len > 0 {
                triggered_lanes += 1;
                total_sa_tokens += sa_len;
                if !unified_applied {
                    updated_limits_out[row] = (prop_width + sa_len) as i32;
                }
            }
        }
        (triggered_lanes, total_sa_tokens, base_total)
    }

    /// Upload trimmed `speculative_prefix_limits` (and zero any previously
    /// dirty `sa_extension_lengths` rows) for a no-SA unified-waterfill round
    /// whose DSpark prefixes were shrunk to fit the chosen packed rung.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_trimmed_prefix_limits_with(
        &mut self,
        buffers: SaExtensionBuffers,
        chosen_verify: &NamedSpecGraph,
        preview: &SaMidpointPreview,
        sa_lens: &[i32],
        updated_prefix_limits: &[i32],
        verify_plan: &mut RoundPlan,
        upload: impl FnOnce(&[u8], &mut [(u64, usize, usize)]) -> Result<()>,
    ) -> Result<Option<usize>> {
        let submitted_len = verify_plan.submitted.len();
        let limits_bytes = submitted_len * 4;
        let dirty = self.dirty_sa_rows.min(buffers.max_batch);
        let lengths_bytes = dirty * 4;
        let total_bytes = lengths_bytes + limits_bytes;

        self.h2d_pack_scratch.clear();
        self.h2d_pack_scratch.resize(total_bytes, 0);
        for (slot, &lim) in self.h2d_pack_scratch[lengths_bytes..]
            .chunks_exact_mut(4)
            .zip(&updated_prefix_limits[..submitted_len])
        {
            slot.copy_from_slice(&lim.to_le_bytes());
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

        let mut new_total = 0usize;
        for (sub_row, &lane_idx) in verify_plan.submitted.iter().enumerate() {
            let new_len = usize::try_from(updated_prefix_limits[sub_row])
                .unwrap_or(1)
                .max(1);
            if let Some(slot_len) = verify_plan.lengths.get_mut(lane_idx) {
                *slot_len = Some(new_len);
            }
            new_total = new_total.saturating_add(new_len);
        }
        verify_plan.total_rows = new_total;

        self.record_pending_round_from_lens(
            chosen_verify.graph.drafts,
            preview,
            sa_lens,
            0,
            0,
            total_bytes as u64,
        );
        Ok(Some(limits_bytes))
    }

    /// Pack `(sa_extension_drafts, sa_extension_lengths, speculative_prefix_limits)`
    /// directly from `preview` + computed `(sa_lens, updated_prefix_limits)` into
    /// `self.h2d_pack_scratch`, invoke `upload` with ascending-VA descriptors,
    /// update `verify_plan`, and arm post-commit SA accounting with zero
    /// intermediate heap allocations.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_and_upload_wide_phase2_with(
        &mut self,
        buffers: SaExtensionBuffers,
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        preview: &SaMidpointPreview,
        sa_lens: &[i32],
        updated_prefix_limits: &[i32],
        triggered_lanes: usize,
        total_sa_tokens: usize,
        verify_plan: &mut RoundPlan,
        upload: impl FnOnce(&[u8], &mut [(u64, usize, usize)]) -> Result<()>,
    ) -> Result<Option<usize>> {
        let submitted_len = verify_plan.submitted.len();
        let max_graph_sa = chosen_verify
            .graph
            .width
            .saturating_sub(chosen_verify.graph.drafts.saturating_add(1));
        if submitted_len == 0
            || submitted_len != preview.slots.len()
            || sa_ext_d == 0
            || sa_ext_d > max_graph_sa
            || buffers.ext_depth != sa_ext_d
        {
            // A prior SA round may have left nonzero `sa_extension_lengths`
            // on device. This round will not overwrite them (and may select a
            // verifier with a smaller SA stride), so clear the dirty prefix
            // before returning, matching the Narrow staging path.
            self.zero_dirty_sa_lengths_with(buffers, upload)?;
            self.clear_pending_round();
            return Ok(None);
        }

        let prev_dirty = self.dirty_sa_rows;
        if total_sa_tokens == 0 {
            let limits_changed = updated_prefix_limits.len() >= submitted_len
                && updated_prefix_limits[..submitted_len]
                    .iter()
                    .enumerate()
                    .any(|(row, &lim)| {
                        let staged_lim = verify_plan
                            .submitted
                            .get(row)
                            .and_then(|&lane_idx| verify_plan.lengths.get(lane_idx))
                            .copied()
                            .flatten()
                            .or_else(|| preview.base_ceilings.get(row).copied())
                            .unwrap_or(1)
                            .max(1);
                        usize::try_from(lim).unwrap_or(1).max(1) != staged_lim
                    });
            if limits_changed {
                return self.upload_trimmed_prefix_limits_with(
                    buffers,
                    chosen_verify,
                    preview,
                    sa_lens,
                    updated_prefix_limits,
                    verify_plan,
                    upload,
                );
            }
            let h2d_bytes = self.zero_dirty_sa_lengths_with(buffers, upload)?;
            self.record_pending_round_from_lens(
                chosen_verify.graph.drafts,
                preview,
                sa_lens,
                0,
                0,
                h2d_bytes,
            );
            return Ok(None);
        }

        let len_rows = submitted_len.max(prev_dirty).min(buffers.max_batch);
        let drafts_words = submitted_len * sa_ext_d;
        let drafts_bytes = drafts_words * 4;
        let lengths_bytes = len_rows * 4;
        let limits_bytes = submitted_len * 4;
        let total_bytes = drafts_bytes + lengths_bytes + limits_bytes;

        // `-1i32.to_le_bytes() == [0xff; 4]`: fill the draft matrix with `0xff`
        // and the `lengths + limits` tail with `0x00` in one pass (no double
        // memset), then overwrite only triggered lanes' active tokens.
        self.h2d_pack_scratch.clear();
        self.h2d_pack_scratch.resize(drafts_bytes, 0xff);
        self.h2d_pack_scratch.resize(total_bytes, 0);

        let drafts_off = 0usize;
        let lengths_off = drafts_bytes;
        let limits_off = drafts_bytes + lengths_bytes;
        let buf = &mut self.h2d_pack_scratch[..total_bytes];
        for (row, &raw_len) in sa_lens.iter().enumerate().take(submitted_len) {
            let sa_len = usize::try_from(raw_len).unwrap_or(0);
            if sa_len == 0 {
                continue;
            }
            let src = &preview.sa_tokens(row)[..sa_len];
            let row_byte_base = row * sa_ext_d * 4;
            for (col, &tok) in src.iter().enumerate() {
                let off = row_byte_base + col * 4;
                buf[off..off + 4].copy_from_slice(&(tok as i32).to_le_bytes());
            }
        }
        let active_len_rows = len_rows.min(sa_lens.len());
        for (slot, &len) in buf[lengths_off..lengths_off + active_len_rows * 4]
            .chunks_exact_mut(4)
            .zip(&sa_lens[..active_len_rows])
        {
            slot.copy_from_slice(&len.to_le_bytes());
        }
        for (slot, &lim) in buf[limits_off..limits_off + limits_bytes]
            .chunks_exact_mut(4)
            .zip(&updated_prefix_limits[..submitted_len])
        {
            slot.copy_from_slice(&lim.to_le_bytes());
        }

        let mut copies = [
            (buffers.drafts_va, drafts_off, drafts_bytes),
            (buffers.lengths_va, lengths_off, lengths_bytes),
            (buffers.prefix_limits_va, limits_off, limits_bytes),
        ];
        copies.sort_unstable_by_key(|&(va, _, _)| va);
        upload(&self.h2d_pack_scratch, &mut copies)?;
        self.dirty_sa_rows = submitted_len;

        let mut new_total = 0usize;
        for (sub_row, &lane_idx) in verify_plan.submitted.iter().enumerate() {
            let new_len = usize::try_from(updated_prefix_limits[sub_row])
                .unwrap_or(1)
                .max(1);
            if let Some(slot_len) = verify_plan.lengths.get_mut(lane_idx) {
                *slot_len = Some(new_len);
            }
            new_total = new_total.saturating_add(new_len);
        }
        verify_plan.total_rows = new_total;
        verify_plan.named.graph = chosen_verify.graph.with_sa_extension_depth(sa_ext_d);

        self.record_pending_round_from_lens(
            chosen_verify.graph.drafts,
            preview,
            sa_lens,
            triggered_lanes as u64,
            total_sa_tokens as u64,
            total_bytes as u64,
        );
        Ok(Some(limits_bytes))
    }

    /// Direct write-combined upload of trimmed `speculative_prefix_limits`
    /// (and boot-floor-aware zeroing of any dirty `sa_extension_lengths` rows)
    /// for a no-SA unified-waterfill round.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_trimmed_prefix_limits_direct(
        &mut self,
        buffers: SaExtensionBuffers,
        chosen_verify: &NamedSpecGraph,
        preview: &SaMidpointPreview,
        sa_lens: &[i32],
        updated_prefix_limits: &[i32],
        verify_plan: &mut RoundPlan,
        upload_direct: impl for<'a> FnOnce(usize, SaDirectPackFn<'a>) -> Result<usize>,
    ) -> Result<Option<usize>> {
        let submitted_len = verify_plan.submitted.len();
        let limits_bytes = submitted_len * 4;
        let dirty = self.effective_prev_dirty(buffers.max_batch);
        let lengths_bytes = dirty * 4;
        let total_bytes = lengths_bytes + limits_bytes;

        let used = if total_bytes == 0 {
            self.commit_dirty_sa_rows(0, buffers.max_batch);
            0usize
        } else {
            let limits_slice = &updated_prefix_limits[..submitted_len];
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
                        slot.copy_from_slice(&lim.to_le_bytes());
                    }
                    copies[ncopies] = (buffers.prefix_limits_va, lengths_bytes, limits_bytes);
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

        let mut new_total = 0usize;
        for (sub_row, &lane_idx) in verify_plan.submitted.iter().enumerate() {
            let new_len = usize::try_from(updated_prefix_limits[sub_row])
                .unwrap_or(1)
                .max(1);
            if let Some(slot_len) = verify_plan.lengths.get_mut(lane_idx) {
                *slot_len = Some(new_len);
            }
            new_total = new_total.saturating_add(new_len);
        }
        verify_plan.total_rows = new_total;

        self.record_pending_round_from_lens(
            chosen_verify.graph.drafts,
            preview,
            sa_lens,
            0,
            0,
            used as u64,
        );
        Ok(Some(limits_bytes))
    }

    /// Direct sparse write-combined Wide Phase-2 SA packer/uploader packing
    /// only triggered draft runs + tight `len_rows` + prefix limits straight
    /// into the pinned WC slab with zero intermediate `h2d_pack_scratch` copy.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_and_upload_wide_phase2_direct(
        &mut self,
        buffers: SaExtensionBuffers,
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        preview: &SaMidpointPreview,
        sa_lens: &[i32],
        updated_prefix_limits: &[i32],
        triggered_lanes: usize,
        total_sa_tokens: usize,
        verify_plan: &mut RoundPlan,
        upload_direct: impl for<'a> FnOnce(usize, SaDirectPackFn<'a>) -> Result<usize>,
    ) -> Result<Option<usize>> {
        let submitted_len = verify_plan.submitted.len();
        let max_graph_sa = chosen_verify
            .graph
            .width
            .saturating_sub(chosen_verify.graph.drafts.saturating_add(1));
        if submitted_len == 0
            || submitted_len != preview.slots.len()
            || sa_ext_d == 0
            || sa_ext_d > max_graph_sa
            || buffers.ext_depth != sa_ext_d
        {
            let _ = self.zero_dirty_sa_lengths_direct(buffers, upload_direct)?;
            self.clear_pending_round();
            return Ok(None);
        }

        let prev_dirty = self.effective_prev_dirty(buffers.max_batch);
        if total_sa_tokens == 0 {
            let limits_changed = updated_prefix_limits.len() >= submitted_len
                && updated_prefix_limits[..submitted_len]
                    .iter()
                    .enumerate()
                    .any(|(row, &lim)| {
                        let staged_lim = verify_plan
                            .submitted
                            .get(row)
                            .and_then(|&lane_idx| verify_plan.lengths.get(lane_idx))
                            .copied()
                            .flatten()
                            .or_else(|| preview.base_ceilings.get(row).copied())
                            .unwrap_or(1)
                            .max(1);
                        usize::try_from(lim).unwrap_or(1).max(1) != staged_lim
                    });
            if limits_changed {
                return self.upload_trimmed_prefix_limits_direct(
                    buffers,
                    chosen_verify,
                    preview,
                    sa_lens,
                    updated_prefix_limits,
                    verify_plan,
                    upload_direct,
                );
            }
            let h2d_bytes = self.zero_dirty_sa_lengths_direct(buffers, upload_direct)?;
            self.record_pending_round_from_lens(
                chosen_verify.graph.drafts,
                preview,
                sa_lens,
                0,
                0,
                h2d_bytes,
            );
            return Ok(None);
        }

        let plan = SparseSaPlan::compute(buffers, sa_ext_d, submitted_len, sa_lens, prev_dirty);
        let mut pack = |dst: &mut [u8], copies: &mut [(u64, usize, usize)]| {
            pack_sparse_sa_into_slab(
                dst,
                copies,
                plan,
                buffers,
                sa_ext_d,
                submitted_len,
                sa_lens,
                |r| preview.sa_tokens(r),
                |r| updated_prefix_limits[r],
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

        let mut new_total = 0usize;
        for (sub_row, &lane_idx) in verify_plan.submitted.iter().enumerate() {
            let new_len = usize::try_from(updated_prefix_limits[sub_row])
                .unwrap_or(1)
                .max(1);
            if let Some(slot_len) = verify_plan.lengths.get_mut(lane_idx) {
                *slot_len = Some(new_len);
            }
            new_total = new_total.saturating_add(new_len);
        }
        verify_plan.total_rows = new_total;
        verify_plan.named.graph = chosen_verify.graph.with_sa_extension_depth(sa_ext_d);

        self.record_pending_round_from_lens(
            chosen_verify.graph.drafts,
            preview,
            sa_lens,
            triggered_lanes as u64,
            total_sa_tokens as u64,
            used as u64,
        );
        Ok(Some(plan.limits_bytes))
    }

    /// Build the exact Phase-2 SA staging payload for `chosen_verify` into
    /// owned `Vec`s (used by CPU unit tests and parity checks against the
    /// zero-allocation direct-pack path).
    #[cfg(test)]
    pub(crate) fn build_phase2_plan(
        &self,
        preview: &SaMidpointPreview,
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        calibration: Option<&SplitDepthController>,
    ) -> StagedSaPhase2 {
        let prop_depth = chosen_verify.graph.drafts;
        let row_count = preview.slots.len();
        let effective_ext = HybridSpecConfig {
            dspark_drafts: prop_depth,
            sa_tail_max_ext: self.config.effective_ext_depth(sa_ext_d),
            min_match_len: self.config.min_match_len,
            ..HybridSpecConfig::default()
        }
        .effective_tail_ext()
        .min(sa_ext_d);
        let cfg = HybridSpecConfig {
            dspark_drafts: prop_depth,
            sa_tail_max_ext: effective_ext,
            min_match_len: self.config.min_match_len,
            ..HybridSpecConfig::default()
        };
        let h2d_bytes = cfg.h2d_staging_bytes(row_count);
        let mut sa_extension_lengths = vec![0i32; row_count];
        let mut updated_prefix_limits = vec![1i32; row_count];
        let mut scratch = Vec::new();
        let mut high_c_scratch = HighCBurstScratch::default();
        let mut high_c_plan = HighCBurstPlan::default();
        let (triggered_lanes, total_sa_tokens, base_total) = self.compute_wide_phase2_lens_into(
            preview,
            chosen_verify,
            sa_ext_d,
            calibration,
            &mut scratch,
            &mut high_c_scratch,
            &mut high_c_plan,
            &mut sa_extension_lengths,
            &mut updated_prefix_limits,
        );
        let mut sa_extension_drafts = vec![-1i32; row_count * sa_ext_d];
        if total_sa_tokens > 0 {
            for (row, &raw_len) in sa_extension_lengths.iter().enumerate() {
                let sa_len = usize::try_from(raw_len).unwrap_or(0);
                if sa_len > 0 {
                    let dst_base = row * sa_ext_d;
                    for (col, &tok) in preview.sa_tokens(row)[..sa_len].iter().enumerate() {
                        sa_extension_drafts[dst_base + col] = tok as i32;
                    }
                }
            }
        }
        let plan = Phase2HybridPlan {
            sa_extension_drafts,
            sa_extension_lengths,
            prefix_limits: updated_prefix_limits.clone(),
            triggered_lanes,
            total_sa_tokens,
            expected_emit_dspark_only: base_total as f64,
            expected_emit_hybrid: base_total as f64,
            h2d_bytes,
        };
        StagedSaPhase2 {
            plan,
            updated_prefix_limits,
            triggered_lanes,
            total_sa_tokens,
        }
    }
}

impl SplitDepthController {
    /// Zero-allocation Wide SA Phase-2 planning, packing, upload, and arming
    /// directly from [`SaMidpointPreview`] using this controller's live
    /// calibration state.
    ///
    /// - When `!preview.any_sa_candidate`, returns in O(1) without touching
    ///   stack scratch arrays or packing draft bytes (zeroing any prior dirty
    ///   `sa_extension_lengths` rows if needed).
    /// - When `preview.any_sa_candidate` and `row_count <= INLINE_HYBRID_LANES`
    ///   (`512`), runs the exact causal waterfill into stack buffers and packs
    ///   directly into `sa_tail.h2d_pack_scratch` with zero heap allocations.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_and_upload_wide_sa_phase2_with(
        &mut self,
        buffers: SaExtensionBuffers,
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        preview: &SaMidpointPreview,
        verify_plan: &mut RoundPlan,
        upload: impl FnOnce(&[u8], &mut [(u64, usize, usize)]) -> Result<()>,
    ) -> Result<Option<usize>> {
        let row_count = preview.slots.len();
        if !preview.any_sa_candidate || row_count == 0 {
            return self.sa_tail.pack_and_upload_wide_phase2_with(
                buffers,
                chosen_verify,
                sa_ext_d,
                preview,
                &[],
                &[],
                0,
                0,
                verify_plan,
                upload,
            );
        }
        let mut wf_scratch = std::mem::take(&mut self.sa_tail.waterfill_scratch);
        let mut high_c_scratch = std::mem::take(&mut self.sa_tail.high_c_burst_scratch);
        let mut high_c_plan = std::mem::take(&mut self.sa_tail.high_c_burst_plan);
        let res = if row_count <= INLINE_HYBRID_LANES {
            let mut stack_sa_lens = [0i32; INLINE_HYBRID_LANES];
            let mut stack_limits = [1i32; INLINE_HYBRID_LANES];
            let (triggered, total_sa, _) = self.sa_tail.compute_wide_phase2_lens_into(
                preview,
                chosen_verify,
                sa_ext_d,
                Some(self),
                &mut wf_scratch,
                &mut high_c_scratch,
                &mut high_c_plan,
                &mut stack_sa_lens[..row_count],
                &mut stack_limits[..row_count],
            );
            self.sa_tail.pack_and_upload_wide_phase2_with(
                buffers,
                chosen_verify,
                sa_ext_d,
                preview,
                &stack_sa_lens[..row_count],
                &stack_limits[..row_count],
                triggered,
                total_sa,
                verify_plan,
                upload,
            )
        } else {
            let mut heap_sa_lens = vec![0i32; row_count];
            let mut heap_limits = vec![1i32; row_count];
            let (triggered, total_sa, _) = self.sa_tail.compute_wide_phase2_lens_into(
                preview,
                chosen_verify,
                sa_ext_d,
                Some(self),
                &mut wf_scratch,
                &mut high_c_scratch,
                &mut high_c_plan,
                &mut heap_sa_lens,
                &mut heap_limits,
            );
            self.sa_tail.pack_and_upload_wide_phase2_with(
                buffers,
                chosen_verify,
                sa_ext_d,
                preview,
                &heap_sa_lens,
                &heap_limits,
                triggered,
                total_sa,
                verify_plan,
                upload,
            )
        };
        self.sa_tail.waterfill_scratch = wf_scratch;
        self.sa_tail.high_c_burst_scratch = high_c_scratch;
        self.sa_tail.high_c_burst_plan = high_c_plan;
        res
    }

    /// Direct sparse write-combined Wide SA Phase-2 planning, packing, upload,
    /// and arming directly from [`SaMidpointPreview`] using this controller's
    /// live calibration state.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_and_upload_wide_sa_phase2_direct(
        &mut self,
        buffers: SaExtensionBuffers,
        chosen_verify: &NamedSpecGraph,
        sa_ext_d: usize,
        preview: &SaMidpointPreview,
        verify_plan: &mut RoundPlan,
        upload_direct: impl for<'a> FnOnce(usize, SaDirectPackFn<'a>) -> Result<usize>,
    ) -> Result<Option<usize>> {
        let row_count = preview.slots.len();
        if !preview.any_sa_candidate || row_count == 0 {
            return self.sa_tail.pack_and_upload_wide_phase2_direct(
                buffers,
                chosen_verify,
                sa_ext_d,
                preview,
                &[],
                &[],
                0,
                0,
                verify_plan,
                upload_direct,
            );
        }
        let mut wf_scratch = std::mem::take(&mut self.sa_tail.waterfill_scratch);
        let mut high_c_scratch = std::mem::take(&mut self.sa_tail.high_c_burst_scratch);
        let mut high_c_plan = std::mem::take(&mut self.sa_tail.high_c_burst_plan);
        let res = if row_count <= INLINE_HYBRID_LANES {
            let mut stack_sa_lens = [0i32; INLINE_HYBRID_LANES];
            let mut stack_limits = [1i32; INLINE_HYBRID_LANES];
            let (triggered, total_sa, _) = self.sa_tail.compute_wide_phase2_lens_into(
                preview,
                chosen_verify,
                sa_ext_d,
                Some(self),
                &mut wf_scratch,
                &mut high_c_scratch,
                &mut high_c_plan,
                &mut stack_sa_lens[..row_count],
                &mut stack_limits[..row_count],
            );
            self.sa_tail.pack_and_upload_wide_phase2_direct(
                buffers,
                chosen_verify,
                sa_ext_d,
                preview,
                &stack_sa_lens[..row_count],
                &stack_limits[..row_count],
                triggered,
                total_sa,
                verify_plan,
                upload_direct,
            )
        } else {
            let mut heap_sa_lens = vec![0i32; row_count];
            let mut heap_limits = vec![1i32; row_count];
            let (triggered, total_sa, _) = self.sa_tail.compute_wide_phase2_lens_into(
                preview,
                chosen_verify,
                sa_ext_d,
                Some(self),
                &mut wf_scratch,
                &mut high_c_scratch,
                &mut high_c_plan,
                &mut heap_sa_lens,
                &mut heap_limits,
            );
            self.sa_tail.pack_and_upload_wide_phase2_direct(
                buffers,
                chosen_verify,
                sa_ext_d,
                preview,
                &heap_sa_lens,
                &heap_limits,
                triggered,
                total_sa,
                verify_plan,
                upload_direct,
            )
        };
        self.sa_tail.waterfill_scratch = wf_scratch;
        self.sa_tail.high_c_burst_scratch = high_c_scratch;
        self.sa_tail.high_c_burst_plan = high_c_plan;
        res
    }
}

#[cfg(test)]
mod tests {
    use crate::mtp_serve::sa_tail::{SaMidpointPreview, SaTailConfig, SaTailRuntime};
    use crate::mtp_serve::{NamedSpecGraph, RoundPlan};
    use crate::session::sa_extension::SaExtensionBuffers;
    use ember_core::mtp::SpecGraph;

    fn verify_graph(
        batch: usize,
        prop_drafts: usize,
        sa_ext: usize,
        packed: usize,
    ) -> NamedSpecGraph {
        let width = prop_drafts + 1 + sa_ext;
        NamedSpecGraph {
            name: format!("packed-verify{batch}x{width}-drafts{prop_drafts}-tokens{packed}"),
            graph: SpecGraph {
                batch,
                drafts: prop_drafts,
                width,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: Some(0),
        }
    }

    fn sample_preview() -> SaMidpointPreview {
        SaMidpointPreview {
            prop_depth: 5,
            sa_ext_depth: 10,
            effective_ext: 10,
            slots: vec![0],
            generations: vec![1],
            base_ceilings: vec![6],
            dspark_drafts_u32: vec![0; 5],
            phase2_ceilings: vec![16],
            sa_eligible: vec![true],
            preview_ceilings: vec![16],
            sa_tokens_flat: vec![123],
            sa_token_spans: vec![(0, 1)],
            sa_agree_lens: vec![1],
            any_sa_candidate: true,
            ..Default::default()
        }
    }

    #[test]
    fn wide_phase2_invalid_staging_zeroes_stale_dirty_sa_lengths() {
        let mut rt = SaTailRuntime::new(SaTailConfig::for_test(true));
        let buffers = SaExtensionBuffers {
            packed_drafts_va: 0x1000,
            drafts_va: 0x2000,
            lengths_va: 0x3000,
            prefix_limits_va: 0x4000,
            max_batch: 32,
            prop_depth: 5,
            ext_depth: 10,
        };
        let preview = sample_preview();

        // Round 1 stages one SA token, dirtying `sa_extension_lengths` row 0.
        let verify_wide = verify_graph(1, 5, 10, 16);
        let mut plan1 = RoundPlan {
            named: verify_wide.clone(),
            lengths: vec![Some(6)],
            submitted: vec![0],
            total_rows: 6,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let dirty = rt
            .pack_and_upload_wide_phase2_with(
                buffers,
                &verify_wide,
                10,
                &preview,
                &[1],
                &[7],
                1,
                1,
                &mut plan1,
                |_, _| Ok(()),
            )
            .unwrap();
        assert_eq!(dirty, Some(4));
        assert_eq!(rt.dirty_sa_rows(), 1);
        assert!(rt.is_pending());

        // Round 2 selects a verifier whose SA extension capacity is 6 while the
        // caller still requests `sa_ext_d = 10`: staging bails out early. The
        // stale nonzero length from round 1 must be zeroed on device before the
        // invalid round is launched.
        let verify_narrow = verify_graph(1, 5, 6, 12);
        let mut plan2 = RoundPlan {
            named: verify_narrow.clone(),
            lengths: vec![Some(6)],
            submitted: vec![0],
            total_rows: 6,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let mut zeroed = Vec::new();
        let dirty = rt
            .pack_and_upload_wide_phase2_with(
                buffers,
                &verify_narrow,
                10,
                &preview,
                &[1],
                &[7],
                1,
                1,
                &mut plan2,
                |src, copies| {
                    zeroed.push((src.to_vec(), copies.to_vec()));
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(dirty, None);
        assert_eq!(
            zeroed,
            vec![(vec![0u8; 4], vec![(buffers.lengths_va, 0, 4)])]
        );
        assert_eq!(rt.dirty_sa_rows(), 0);
        assert!(!rt.is_pending());
    }
}
