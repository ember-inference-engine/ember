//! Zero-allocation width-1 DSML `sampling_grammar_mask` row preparation for
//! direct VA-ordered speculative uploads (`speculative{B}x1` during Wide
//! `HeteroMain` prefill/decode overlap).

use anyhow::{Context, Result};

use super::super::super::Live;
use super::{DraftMaskRows, PackedMaskState};

const INLINE_WIDTH_ONE_SLOTS: usize = 64;

/// Reusable flat `u32` scratch holding constrained width-1 DSML grammar mask
/// rows across consecutive rounds with zero per-round `16 KiB` `Vec<u8>` or
/// `FrameWrite` heap allocations.
#[derive(Default)]
pub(in crate::serve) struct WidthOneMaskScratch {
    words: usize,
    slots: Vec<usize>,
    data: Vec<u32>,
}

impl WidthOneMaskScratch {
    #[inline]
    pub(in crate::serve) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Borrow all constrained `(slot, mask_words)` rows into a stack-inlined
    /// slice (up to 64 rows, heap fallback only above 64) for direct upload.
    pub(in crate::serve) fn with_slot_mask_slices<R>(
        &self,
        f: impl FnOnce(usize, &[(usize, &[u32])]) -> R,
    ) -> R {
        let words = self.words;
        let count = self.slots.len();
        if count <= INLINE_WIDTH_ONE_SLOTS {
            let mut stack: [(usize, &[u32]); INLINE_WIDTH_ONE_SLOTS] =
                [(0, &[]); INLINE_WIDTH_ONE_SLOTS];
            for (i, &slot) in self.slots.iter().enumerate() {
                let start = i * words;
                stack[i] = (slot, &self.data[start..start + words]);
            }
            f(words, &stack[..count])
        } else {
            let mut heap: Vec<(usize, &[u32])> = Vec::with_capacity(count);
            for (i, &slot) in self.slots.iter().enumerate() {
                let start = i * words;
                heap.push((slot, &self.data[start..start + words]));
            }
            f(words, &heap)
        }
    }

    /// Materialize the collected constrained rows into legacy `FrameWrite`s
    /// (used by unit tests).
    #[cfg(test)]
    pub(super) fn to_frame_writes(&self) -> Vec<(usize, ember_core::FrameWrite)> {
        let words = self.words;
        let mut writes = Vec::with_capacity(self.slots.len());
        for (i, &slot) in self.slots.iter().enumerate() {
            let start = i * words;
            writes.push((
                slot,
                crate::grammar_serve::mask_write(0, slot, words, &self.data[start..start + words]),
            ));
        }
        writes
    }
}

/// Populate `out` with any constrained per-slot `sampling_grammar_mask` rows
/// required for a width-1 (`speculative{B}x1`) round covering `submitted`
/// lanes, preserving capacity in `out` across rounds.
///
/// Unconstrained (`AllOnes`) and retired lanes produce no entry so prose and
/// reasoning rounds stay on the zero-copy resident fast path.
pub(super) fn fill_width_one_masks(
    state: &mut PackedMaskState,
    submitted: &[usize],
    lanes: &[crate::mtp_serve::ServingLane],
    group: &mut [Live],
    out: &mut WidthOneMaskScratch,
) -> Result<()> {
    anyhow::ensure!(
        state.width_one_attested,
        "width-1 DSML mask staging requires attested width-1 verifier bindings"
    );
    let words = state.layout.words;
    out.words = words;
    out.slots.clear();
    out.data.clear();

    for &idx in submitted {
        let live = group
            .get_mut(idx)
            .with_context(|| format!("width-1 mask lane {idx} outside group"))?;
        if !live.needs_packed_mask() {
            continue;
        }
        let lane = lanes
            .get(idx)
            .with_context(|| format!("width-1 mask lane {idx} outside wave"))?;
        let generation = lane.lane.generation;
        let armed = state.width_one_attested
            && state.width_one_armed_generations.get(&live.slot).copied() == Some(generation);
        anyhow::ensure!(
            armed,
            "slot {} generation {generation} was not armed for width-1 DSML masking",
            live.slot
        );
        let slot = usize::try_from(live.slot)
            .with_context(|| format!("width-1 mask lane has negative slot {}", live.slot))?;
        let Some(mask_lane) = live
            .native
            .as_mut()
            .and_then(|native| native.mask.as_deref_mut())
        else {
            continue;
        };
        mask_lane.catch_up(
            &state.vocabulary,
            &state.tokenizer,
            (live.slot, generation),
            &lane.lane.text,
        )?;
        if mask_lane.retired {
            continue;
        }
        state.scratch_tail_ones_from = state.scratch_tail_ones_from.max(words);
        let masks = state
            .vocabulary
            .prepare_draft_masks(
                &mask_lane.parser,
                &mask_lane.undecoded,
                &mask_lane.stop_ids,
                &[],
                &mut state.scratch[..words],
                words,
            )
            .map_err(|error| anyhow::anyhow!("width-1 DSML slot {slot}: {}", error.message))?;
        match masks {
            DraftMaskRows::AllOnes => {}
            DraftMaskRows::StopsOnly(_) => {
                masks.materialize(&mut state.scratch[..words], words, &mask_lane.stop_ids);
                out.slots.push(slot);
                out.data.extend_from_slice(&state.scratch[..words]);
            }
            DraftMaskRows::Written => {
                out.slots.push(slot);
                out.data.extend_from_slice(&state.scratch[..words]);
            }
        }
    }
    Ok(())
}
