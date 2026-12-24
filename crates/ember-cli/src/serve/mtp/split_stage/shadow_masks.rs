//! Phase-1 shadow publication of draft-independent packed mask rows.
//!
//! A split verify row whose prefix limit is `1`, whose lane has no mask, or
//! whose lane is unconditionally unconstrained never reads `packed_drafts`.
//! Those rows are complete from host parser state after the Phase-1 shadow
//! catch-up, so they can be generated and enqueued on the serving stream
//! behind the `packed-proposal` launch while that graph executes. Rows that
//! depend on Phase-1 drafts still publish after the proposal mapped-host read.
use super::*;

use crate::mtp_serve::{RoundPlan, ServingLane};
use crate::serve::mtp::packed_mask::{MaskLane, PublishRow};

/// Compact row selection storing up to [`INLINE_SPLIT_LANES`] flags inline on
/// the stack and spilling to the heap only for larger waves.
pub(super) enum RowSelection {
    Inline {
        flags: [bool; INLINE_SPLIT_LANES],
        len: usize,
    },
    Heap(Vec<bool>),
}

impl RowSelection {
    #[inline]
    pub(super) fn as_slice(&self) -> &[bool] {
        match self {
            Self::Inline { flags, len } => &flags[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(super) fn any(&self) -> bool {
        self.as_slice().iter().any(|&row| row)
    }

    #[inline]
    pub(super) fn invert(&self) -> Self {
        match self {
            Self::Inline { flags, len } => {
                let mut out = [false; INLINE_SPLIT_LANES];
                for i in 0..*len {
                    out[i] = !flags[i];
                }
                Self::Inline {
                    flags: out,
                    len: *len,
                }
            }
            Self::Heap(v) => Self::Heap(v.iter().map(|&row| !row).collect()),
        }
    }
}

#[inline]
fn split_mask_row_is_draft_independent(lane: Option<&MaskLane>, limit: usize) -> bool {
    limit <= 1 || lane.is_none_or(|lane| lane.is_unconditionally_unconstrained(limit))
}

/// Whether each compact proposal row can publish without waiting for
/// `packed_drafts`. Mirrors `PackedMaskState::publish_batch_with_inner`'s
/// exact draft-read predicate so the partition never skips a required read.
pub(super) fn early_split_mask_rows(
    proposal_plan: &RoundPlan,
    group: &[Live],
    max_width: usize,
) -> RowSelection {
    let cap = max_width.max(1);
    let len = proposal_plan.submitted.len();
    let eval = |idx: usize| -> bool {
        let Some(limit) = proposal_plan.lengths.get(idx).copied().flatten() else {
            return false;
        };
        if limit == 0 {
            return false;
        }
        let limit = limit.min(cap);
        let lane = group.get(idx).and_then(Live::packed_mask);
        split_mask_row_is_draft_independent(lane, limit)
    };
    if len <= INLINE_SPLIT_LANES {
        let mut flags = [false; INLINE_SPLIT_LANES];
        for (row, &idx) in proposal_plan.submitted.iter().enumerate() {
            flags[row] = eval(idx);
        }
        RowSelection::Inline { flags, len }
    } else {
        RowSelection::Heap(
            proposal_plan
                .submitted
                .iter()
                .map(|&idx| eval(idx))
                .collect(),
        )
    }
}

impl Serving {
    /// Compute the early mask width cap before Phase 1 when `packed_masks` is
    /// active and all reachable verifiers agree on a common cap.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_early_split_mask_cap(
        &self,
        proposal: &NamedSpecGraph,
        plan_named: &NamedSpecGraph,
        proposal_plan: &RoundPlan,
        settled_verify_ref: Option<&NamedSpecGraph>,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        dp_ep_midpoint: bool,
        has_hetero_phase2: bool,
    ) -> Option<usize> {
        self.packed_masks.as_ref()?;
        let submitted = proposal_plan.submitted.len();
        if let Some(v) = settled_verify_ref {
            return Some(mask_positions(v, submitted));
        }
        match confidence_verifiers {
            Some(v) if dp_ep_midpoint && !has_hetero_phase2 => {
                let mut local_floor = submitted;
                let mut max_lane_ceiling = 1usize;
                for &idx in &proposal_plan.submitted {
                    let c = proposal_plan
                        .lengths
                        .get(idx)
                        .copied()
                        .flatten()
                        .unwrap_or(1)
                        .max(1);
                    local_floor = local_floor.saturating_add(usize::from(c > 1));
                    max_lane_ceiling = max_lane_ceiling.max(c);
                }
                common_mask_positions_from(
                    v,
                    local_floor,
                    submitted,
                    max_lane_ceiling.min(proposal.graph.width),
                )
            }
            Some(v) => common_mask_positions(v, submitted, proposal.graph.width),
            None => Some(mask_positions(plan_named, submitted)),
        }
    }

    /// Publish selected compact rows and report whether at least one changed
    /// row enqueued a GPU upload on `self.stream`.
    pub(super) fn publish_split_masks_selected(
        &mut self,
        proposal_plan: &RoundPlan,
        lanes: &[ServingLane],
        group: &mut [Live],
        max_width: usize,
        selected: &[bool],
    ) -> Result<bool> {
        let Some(masks) = &mut self.packed_masks else {
            return Ok(false);
        };
        let mut uploaded = false;
        Self::with_split_mask_rows_selected(
            &proposal_plan.submitted,
            &proposal_plan.lengths,
            lanes,
            group,
            max_width,
            selected,
            |rows| {
                uploaded = masks.publish_batch_reporting_upload(&self.s, self.stream, rows)?;
                Ok(())
            },
        )?;
        Ok(uploaded)
    }

    /// Compact-row counterpart to [`Self::with_split_mask_rows`] restricted to
    /// selected rows. Each emitted [`PublishRow`] keeps its original compact
    /// row index so a later late-row batch addresses the same device rows.
    /// Uses zero heap allocations up to [`INLINE_SPLIT_LANES`] lanes.
    pub(super) fn with_split_mask_rows_selected(
        submitted: &[usize],
        lengths: &[Option<usize>],
        lanes: &[ServingLane],
        group: &mut [Live],
        max_width: usize,
        selected: &[bool],
        publish: impl FnOnce(&mut [PublishRow<'_>]) -> Result<()>,
    ) -> Result<()> {
        anyhow::ensure!(
            selected.len() == submitted.len(),
            "split mask selection has {} flag(s) for {} submitted row(s)",
            selected.len(),
            submitted.len()
        );
        let count = selected.iter().filter(|&&row| row).count();
        if count == 0 {
            return Ok(());
        }
        let cap = max_width.max(1);
        let contiguous = submitted.iter().enumerate().all(|(row, &idx)| row == idx);
        if submitted.len() <= INLINE_SPLIT_LANES
            && (contiguous || group.len() <= INLINE_SPLIT_LANES)
        {
            let mut rows: [PublishRow<'_>; INLINE_SPLIT_LANES] = [const {
                PublishRow {
                    row: 0,
                    limit: 1,
                    identity: (0, 0),
                    text: &[],
                    lane: None,
                }
            }; INLINE_SPLIT_LANES];
            let mut out = 0usize;
            if contiguous {
                for (row, live) in group[..submitted.len()].iter_mut().enumerate() {
                    if !selected[row] {
                        continue;
                    }
                    let lane = lanes
                        .get(row)
                        .with_context(|| format!("out-of-range submitted mask lane {row}"))?;
                    let limit = lengths
                        .get(row)
                        .copied()
                        .flatten()
                        .context("submitted mask row has no prefix limit")?
                        .min(cap);
                    rows[out] = PublishRow {
                        row,
                        limit,
                        identity: (live.slot, lane.lane.generation),
                        text: &lane.lane.text,
                        lane: live.packed_mask_mut(),
                    };
                    out += 1;
                }
            } else {
                let mut live_slots: [Option<(i64, Option<&mut MaskLane>)>; INLINE_SPLIT_LANES] =
                    [const { None }; INLINE_SPLIT_LANES];
                for (slot_slot, live) in live_slots.iter_mut().zip(group.iter_mut()) {
                    *slot_slot = Some((live.slot, live.packed_mask_mut()));
                }
                for (row, &idx) in submitted.iter().enumerate() {
                    if !selected[row] {
                        continue;
                    }
                    let (slot, mask) = live_slots
                        .get_mut(idx)
                        .and_then(Option::take)
                        .with_context(|| {
                            format!("duplicate or out-of-range submitted mask lane {idx}")
                        })?;
                    let lane = lanes
                        .get(idx)
                        .with_context(|| format!("out-of-range submitted mask lane {idx}"))?;
                    let limit = lengths
                        .get(idx)
                        .copied()
                        .flatten()
                        .context("submitted mask row has no prefix limit")?
                        .min(cap);
                    rows[out] = PublishRow {
                        row,
                        limit,
                        identity: (slot, lane.lane.generation),
                        text: &lane.lane.text,
                        lane: mask,
                    };
                    out += 1;
                }
            }
            return publish(&mut rows[..out]);
        }

        let mut live_slots: Vec<Option<(i64, Option<&mut MaskLane>)>> = group
            .iter_mut()
            .map(|live| Some((live.slot, live.packed_mask_mut())))
            .collect();
        let mut rows = Vec::with_capacity(count);
        for (row, &idx) in submitted.iter().enumerate() {
            if !selected[row] {
                continue;
            }
            let (slot, mask) = live_slots
                .get_mut(idx)
                .and_then(Option::take)
                .with_context(|| format!("duplicate or out-of-range submitted mask lane {idx}"))?;
            let lane = lanes
                .get(idx)
                .with_context(|| format!("out-of-range submitted mask lane {idx}"))?;
            let limit = lengths
                .get(idx)
                .copied()
                .flatten()
                .context("submitted mask row has no prefix limit")?
                .min(cap);
            rows.push(PublishRow {
                row,
                limit,
                identity: (slot, lane.lane.generation),
                text: &lane.lane.text,
                lane: mask,
            });
        }
        drop(live_slots);
        publish(&mut rows)
    }
}
