//! The boundary's cohort, legacy and speculative-wave round plans and
//! their decode entry points; moved out of `mtp.rs` unchanged.
use super::*;
use std::borrow::Cow;

/// Restore a lane's own pre-round `force_width_one` pin when its sidecar is
/// written back after a round.
///
/// A grouped round that was suppressed by the device retries once at width
/// one, setting `force_width_one` on the suppressed lanes for that recovery
/// launch. The write-back must restore every lane's own pin regardless of the
/// round's original `width_one` argument; restoring only when `width_one` is
/// true leaves a retried lane permanently pinned to width one after it
/// commits and silently drops it out of future packed cohorts.
#[inline]
fn restore_spec_lane_pin(lane: &mut crate::mtp_serve::ServingLane, pinned: &[bool], row: usize) {
    lane.force_width_one = pinned[row];
}

/// Remove finished (`is_done(item)`) items from `items` in place and return
/// them, preserving relative order in both vectors.
///
/// Keep the live allocation across retirements so the next join can reuse its
/// space. No item before the first retirement needs to move.
fn partition_done_in_place_by<T>(items: &mut Vec<T>, is_done: impl Fn(&T) -> bool) -> Vec<T> {
    let Some(first) = items.iter().position(&is_done) else {
        return Vec::new();
    };
    let count = 1 + items[first + 1..]
        .iter()
        .filter(|item| is_done(item))
        .count();
    if count == items.len() {
        return std::mem::take(items);
    }
    let mut done = Vec::with_capacity(count);
    if count == 1 {
        // The usual retirement: compact the surviving suffix with one memmove.
        done.push(items.remove(first));
    } else {
        done.extend(items.extract_if(first.., |item| is_done(item)));
    }
    done
}

fn partition_done_in_place(live: &mut Vec<Live>) -> Vec<Live> {
    partition_done_in_place_by(live, |lane| lane.done)
}

const COHORT_SLOT_LINEAR_LIMIT: usize = 8;
const COHORT_SLOT_INLINE_SPAN: usize = 512;
const COHORT_SLOT_HEAP_SPAN: usize = 8_192;

/// Fast physical-slot lookup index over a cohort group's pre-launch `keys`
/// preserving exact equivalence with `keys.iter().position(|&k| k == slot)`.
///
/// Eliminates the `O(|group|^2)` survivor write-back scan in
/// [`Serving::decode_cohort_plan`] (when a dense cohort runs alongside a
/// speculative cohort) and the `O(|lanes| * |keys|)` rollback scan in
/// [`restore_cohort_group`].
enum CohortSlotIndex<'a> {
    Linear(&'a [i64]),
    InlineDense {
        min: i64,
        span: u16,
        first_pos: [u16; COHORT_SLOT_INLINE_SPAN],
    },
    HeapDense {
        min: i64,
        first_pos: Vec<u32>,
    },
    Sorted(Vec<(i64, usize)>),
}

impl<'a> CohortSlotIndex<'a> {
    fn build(keys: &'a [i64]) -> Self {
        if keys.len() <= COHORT_SLOT_LINEAR_LIMIT {
            return Self::Linear(keys);
        }
        let mut min = i64::MAX;
        let mut max = i64::MIN;
        for &k in keys {
            min = min.min(k);
            max = max.max(k);
        }
        let diff = max.abs_diff(min);
        if diff < COHORT_SLOT_INLINE_SPAN as u64 && keys.len() < usize::from(u16::MAX) {
            let span = (diff as usize) + 1;
            let mut first_pos = [u16::MAX; COHORT_SLOT_INLINE_SPAN];
            // Reverse traversal preserves exact first-match semantics on duplicates.
            for (at, &k) in keys.iter().enumerate().rev() {
                first_pos[k.abs_diff(min) as usize] = at as u16;
            }
            return Self::InlineDense {
                min,
                span: span as u16,
                first_pos,
            };
        }
        if diff < COHORT_SLOT_HEAP_SPAN as u64 && keys.len() < u32::MAX as usize {
            let span = (diff as usize) + 1;
            let mut first_pos = vec![u32::MAX; span];
            for (at, &k) in keys.iter().enumerate().rev() {
                first_pos[k.abs_diff(min) as usize] = at as u32;
            }
            return Self::HeapDense { min, first_pos };
        }
        let mut pairs: Vec<(i64, usize)> = keys
            .iter()
            .copied()
            .enumerate()
            .map(|(at, k)| (k, at))
            .collect();
        pairs.sort_unstable();
        Self::Sorted(pairs)
    }

    #[inline]
    fn first_position(&self, slot: i64) -> Option<usize> {
        match self {
            Self::Linear(keys) => keys.iter().position(|&k| k == slot),
            Self::InlineDense {
                min,
                span,
                first_pos,
            } => {
                if slot < *min {
                    return None;
                }
                let off = slot.abs_diff(*min);
                if off >= u64::from(*span) {
                    return None;
                }
                let pos = first_pos[off as usize];
                (pos != u16::MAX).then_some(usize::from(pos))
            }
            Self::HeapDense { min, first_pos } => {
                if slot < *min {
                    return None;
                }
                let off = usize::try_from(slot.abs_diff(*min)).ok()?;
                let pos = *first_pos.get(off)?;
                (pos != u32::MAX).then_some(pos as usize)
            }
            Self::Sorted(pairs) => {
                let idx = pairs.partition_point(|&(k, _)| k < slot);
                pairs
                    .get(idx)
                    .and_then(|&(k, at)| (k == slot).then_some(at))
            }
        }
    }
}

/// Put one cohort group's lanes back into their wave slots after a failed
/// group, so the wave abort can answer every client.
fn restore_cohort_group(
    slots: &mut [Option<Live>],
    indices: &[usize],
    keys: &[i64],
    lanes: Vec<Live>,
) {
    if lanes.is_empty() || indices.is_empty() {
        return;
    }
    let slot_index = CohortSlotIndex::build(keys);
    // Slots only transition `None -> Some`, so the earliest free `indices`
    // position is monotonically non-decreasing across the loop.
    let mut next_free = 0usize;
    for lane in lanes {
        let at = slot_index
            .first_position(lane.slot)
            .filter(|&at| slots[indices[at]].is_none())
            .or_else(|| {
                while next_free < indices.len() && slots[indices[next_free]].is_some() {
                    next_free += 1;
                }
                (next_free < indices.len()).then_some(next_free)
            });
        if let Some(at) = at {
            slots[indices[at]] = Some(lane);
        }
    }
}

impl Serving {
    /// What this multi-lane boundary runs under the cohort mask.
    ///
    /// The mask itself is chosen by [`crate::mtp_serve::SpeculativeCatalog::plan_with_costs`]
    /// (ported in `mtp_cohort`): the graph's own `batch` bounds the cohort, the
    /// per-lane forecast bounds each ceiling, and a lane outside the mask is not
    /// submitted. This method applies the price guard: the packed plan's
    /// expected tokens per measured microsecond must beat the step it would
    /// replace. That step is the reference's `speculative{B}x1`
    /// (`helios/src/scheduler/policy.rs:280-289`: with MTP on, a decode lane is
    /// always `Speculative`; `ignition/recipes/qwen38/speculative_model.py:179-181`:
    /// width one runs no draft but still absorbs the MTP feedback), so every
    /// sidecar stays current and the next boundary can pack again. Main's
    /// `decodeN` skips that absorb, which is why `demote_dense_wave` must drop
    /// the sidecars for the rest of the request.
    ///
    /// The width-one step is priced by its own measured round (one token per
    /// lane), or by the observed dense window. At or above the boot's
    /// wide-planning floor ([`COHORT_PLAN_MIN_LANES`], or
    /// [`WIDE_COHORT_PLAN_MIN_LANES`] when the wide family raised the cap)
    /// this predicate is not used for serving: the leader prices the
    /// complete [`CohortPlan`] and carries it in `StepPlan::wide_round`.
    /// Below that floor it is the #823 measured-window rule, run by the leader
    /// at one [`std::time::Instant`] frozen for the legacy decision and
    /// carried as the original full-live [`LegacyRound`] in
    /// `StepPlan::legacy_round`; no follower executes it. A tie keeps the
    /// width-one step. An unmeasured
    /// packed shape is the reference's optimistic exploration candidate; a
    /// measured packed shape with neither price runs the width-one step,
    /// which fills its window. A wave holding a lane without a sidecar, or
    /// one no captured width-one graph can hold, keeps main's dense step.
    #[cfg(test)]
    pub(crate) fn cohort_step(&self, live: &[Live]) -> CohortStep {
        self.legacy_decision_at(live, std::time::Instant::now())
            .step()
    }

    /// The leader's historical narrow-round decision (below the boot's
    /// wide-planning floor), carrying the original full-live round exactly as
    /// the historical path planned it.
    ///
    /// A packed decision keeps its `None` lengths outside the reference's
    /// partial mask and its `submitted` order; the executor passes the whole
    /// live vector to `decode_spec_group`, so idle lanes keep the historical
    /// sidecar/`skipped` accounting. A width-one decision carries the
    /// width-one graph and lengths the leader priced; a dense decision needs
    /// no round.
    pub(crate) fn legacy_round_plan(
        &self,
        live: &[Live],
        now: std::time::Instant,
    ) -> Option<LegacyRound> {
        if live.iter().any(|lane| lane.done) {
            return None;
        }
        let lanes = LegacyRound::lane_meta(live);
        match self.legacy_decision_at(live, now) {
            LegacyDecision::Dense => Some(LegacyRound {
                lanes,
                kind: LegacyKind::Dense,
                plan: None,
                ledger_decision: crate::planner_ledger::select::current_decision("primary"),
            }),
            LegacyDecision::WidthOne(plan) => Some(LegacyRound {
                lanes,
                kind: LegacyKind::WidthOne,
                ledger_decision: plan.ledger_decision,
                plan: Some(plan),
            }),
            LegacyDecision::Packed(plan) => Some(LegacyRound {
                lanes,
                kind: LegacyKind::Packed,
                ledger_decision: plan.ledger_decision,
                plan: Some(plan),
            }),
        }
    }

    /// The complete wide-boundary plan for `live`.
    ///
    /// The decision is priced once, by the leader, through the pure planner
    /// (`mtp_cohort::round`): every live lane is in exactly one group. The
    /// package-gated wide boot compares one full-wave packed launch with the
    /// actual dense cover; the historical planner prices the complete packed /
    /// width-one / dense partition. Every rank executes the carried plan
    /// verbatim ([`Self::decode_cohort_plan`]); this method is only the
    /// leader's pricing seam.
    ///
    /// Only a mask-enabled adaptive MTP boot inside the boot's cap prices a
    /// wide boundary: at or above [`COHORT_PLAN_MIN_LANES`] under the default
    /// four-lane cap, and from [`WIDE_COHORT_PLAN_MIN_LANES`] when the
    /// package-priced wide cap is enabled. The official C4 policy lowers the
    /// floor to four lawful lanes without widening the successor path. Every
    /// other width returns `None` and keeps the stock ordinary dense path and
    /// its stock admission rule.
    pub(crate) fn wide_cohort_plan(&self, live: &[Live]) -> Option<CohortPlan> {
        if !self.mtp_policy.adaptive || self.mtp_policy.draft_tokens == 0 {
            return None;
        }
        let wide_min = self.wide_planning_floor(self.mtp_costs.cohort_mask_limit, live);
        if live.len() < wide_min || live.len() > self.mtp_costs.cohort_mask_limit {
            return None;
        }
        // One instant for this wide decision; the legacy round freezes its own.
        let now = std::time::Instant::now();
        if let Some(plan) = self.priced_cohort_plan(live, now) {
            return Some(plan);
        }
        Some(self.deterministic_cohort_plan(live))
    }

    /// The sidecar-preserving cover for a boundary the planner could not
    /// price: a true dense group for the lanes that already have no sidecar,
    /// then width-one continuations for every speculative lane. No lane is
    /// demoted by omission, and no local cost table or TTL is read. The
    /// whole-wave dense group is only the last resort when the package has no
    /// width-one graph that can hold the speculative lanes.
    pub(crate) fn deterministic_cohort_plan(&self, live: &[Live]) -> CohortPlan {
        self.partition_cohort_plan(live, false)
    }

    /// Execute one world-voted narrow-lane historical round in place.
    ///
    /// The carried `RoundPlan` is the original full-live plan: all lanes enter
    /// `decode_spec_group`, so a lane outside the reference's partial mask
    /// reaches `LaneCommit::Idle` and keeps the historical `skipped`/forecast
    /// accounting. No group is sorted, deduped, rebuilt or given a residual
    /// launch.
    pub(crate) fn decode_legacy_round(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        round: &LegacyRound,
    ) -> Result<Vec<Live>> {
        // A post-vote settlement may change these lanes. A local mismatch
        // cannot safely open another collective; fail before launching.
        if !round.matches(live) {
            anyhow::bail!("the carried legacy round no longer matches the live wave");
        }
        executor_ledger::set_group(None);
        let _ledger_decision = executor_ledger::carry_decision(round.ledger_decision);
        executor_ledger::selected_legacy(round, (trace_step >= 0).then_some(trace_step as u64));
        let LegacyKind::Dense = round.kind else {
            if self.mtp_catalog.is_none() {
                anyhow::bail!("a legacy round reached the batch without an MTP catalog");
            }
            let Some(plan) = round.plan.as_ref() else {
                anyhow::bail!("a speculative legacy round carries no plan");
            };
            if plan.lengths.len() != live.len() {
                anyhow::bail!(
                    "the carried legacy round names {} lanes for {} live lanes",
                    plan.lengths.len(),
                    live.len()
                );
            }
            if let Some(trace) = self.round_trace.as_mut() {
                trace.mark_spec();
            }
            self.reap_fenced_specs();
            if self.spec_staged.is_some() {
                self.abandon_prepared_successor();
            }
            let width_one = round.kind == LegacyKind::WidthOne;
            self.decode_spec_group(live, trace_step, width_one, Some(plan), false)?;
            return Ok(partition_done_in_place(live));
        };
        self.decode_dense_wave(live, trace_step, true)
    }

    /// Execute the complete wide shape partition the leader priced.
    ///
    /// Groups run in the planner's order. A dense group is real dense work:
    /// its sidecars are demoted exactly once before the launch and the true
    /// dense path runs, never a width-one substitute. A speculative group runs
    /// the carried graph and group-local lengths, never a locally priced one.
    /// The groups are disjoint and cover every live lane, so every lane commits
    /// exactly once and no lane is silently skipped.
    ///
    /// In a single speculative group the leader can price the next partition
    /// during the device window. Its post-commit world board still validates
    /// every lane and carried length; no successor input is uploaded early.
    pub(crate) fn decode_cohort_plan(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        plan: &CohortPlan,
    ) -> Result<Vec<Live>> {
        if !plan.matches(live) {
            anyhow::bail!("the wide cohort plan no longer matches the live wave");
        }
        if plan.device_window {
            self.note_planner_summary_device_window();
        }
        // Like decode_spec_wave, label the attempted arm even on a refusal.
        if let Some(trace) = self.round_trace.as_mut() {
            if plan.groups.iter().any(|g| g.kind != CohortKind::Dense) {
                trace.mark_spec();
            }
        }
        if self.mtp_catalog.is_none() {
            anyhow::bail!("a wide cohort plan reached the batch without an MTP catalog");
        }
        let ledger_step = (trace_step >= 0).then_some(trace_step as u64);
        let ledger_decision = if crate::planner_ledger::enabled() {
            plan.groups
                .iter()
                .find_map(|group| group.spec.as_ref().and_then(|spec| spec.ledger_decision))
                .or_else(|| crate::planner_ledger::wave::current_decision("primary"))
        } else {
            None
        };
        let _ledger_decision = executor_ledger::carry_decision(ledger_decision);
        self.reap_fenced_specs();
        if self.spec_staged.is_some() {
            self.abandon_prepared_successor();
        }
        // A dense group drops its lanes' sidecars before its launch, and a
        // deferred publication reads the sidecar's usage: settle the wave's
        // owed publications while every lane is still in place.
        if plan.groups.iter().any(|g| g.kind == CohortKind::Dense) {
            self.settle_owed_publications(live)?;
        }
        // Name the cover a receipt counts: an unpriced plan is the
        // sidecar-preserving cover; a priced whole-wave dense group on a
        // package with no dense graph becomes the width-one cover.
        if !plan.priced {
            let reason = self.wave_cover_reason(live);
            self.note_cover_reason(reason);
        }
        if plan.groups.len() == 1 && plan.groups[0].kind == CohortKind::Dense {
            if plan.priced && !self.dense_decode {
                self.note_cover_reason("dense_group");
            }
            // The whole wave takes main's dense arm; per-launch lookahead is
            // safe because no speculative group follows this step.
            executor_ledger::set_group(Some(0));
            let done = self.decode_dense_wave(live, trace_step, true);
            executor_ledger::set_group(None);
            let done = done?;
            if plan.priced {
                self.note_wide_dispatch(plan);
            }
            return Ok(done);
        }
        // The pricing overlap is the single-group steady state only: the group
        // names every live lane, no joiner is pending, and the next boundary
        // has one decode step. The next board checks the post-commit facts.
        // A deterministic safety cover keeps the purely sequential order; it
        // was not the leader's priced schedule.
        let (staged_next, wide_min) = self.wide_window_gate(plan);
        if crate::planner_ledger::enabled() {
            executor_ledger::selected_cohort(
                plan,
                ledger_step,
                ledger_decision,
                ledger_decision.map(|_| "primary"),
                staged_next,
                wide_min,
            );
        }
        // The steady wide round is one speculative group over every live lane.
        // Run it in place: there is no sibling group to address and no reason
        // to build a position/slot map for the wave's own vector.
        if let [group] = plan.groups.as_slice() {
            debug_assert_eq!(group.lanes.len(), live.len());
            let Some(exact) = group.spec.as_ref() else {
                anyhow::bail!("a speculative wide cohort carries no plan");
            };
            let width_one = group.kind == CohortKind::WidthOne;
            executor_ledger::set_group(Some(0));
            let executed =
                self.decode_spec_group(live, trace_step, width_one, Some(exact), staged_next);
            executor_ledger::set_group(None);
            let executed = executed?;
            let done = partition_done_in_place(live);
            if plan.priced && executed {
                self.note_wide_dispatch(plan);
            }
            return Ok(done);
        }
        let mut slots: Vec<Option<Live>> = std::mem::take(live).into_iter().map(Some).collect();
        let mut done = Vec::new();
        // False once a speculative group had to re-plan after a suppressed
        // device round: the carried schedule was not the one that executed, so
        // the round is not reported as a wide dispatch.
        let mut executed_as_planned = true;
        for (ordinal, group) in plan.groups.iter().enumerate() {
            let indices: &[usize] = &group.lanes;
            // The group's physical slots before any lane leaves the wave: a
            // dense launch may reorder rows, and a failed group must restore
            // each lane to its own position, not to the first free one.
            const INLINE_COHORT_KEYS: usize = 256;
            let mut keys_buf: super::wide_successor::InlineStackVec<i64, INLINE_COHORT_KEYS> =
                super::wide_successor::InlineStackVec::new();
            for &index in indices {
                keys_buf.push(
                    slots[index].as_ref().map_or(i64::MIN, |lane| lane.slot),
                    indices.len(),
                );
            }
            let keys: &[i64] = keys_buf.as_slice();
            let mut group_lanes: Vec<Live> = Vec::with_capacity(indices.len());
            for &index in indices {
                if let Some(lane) = slots[index].take() {
                    group_lanes.push(lane);
                }
            }
            if group_lanes.len() != indices.len() {
                restore_cohort_group(&mut slots, indices, keys, group_lanes);
                *live = slots.into_iter().flatten().collect();
                live.append(&mut done);
                anyhow::bail!("a wide cohort group lost one of its lanes");
            }
            match group.kind {
                CohortKind::Dense => {
                    // A package with no dense graphs runs this group at width
                    // one (`decode_width_one_cover`), so its sidecars stay.
                    if self.dense_decode {
                        executor_ledger::demote(
                            ledger_step,
                            keys,
                            "wide",
                            "dense",
                            "dense_group",
                            false,
                            false,
                        );
                        demote_cohort_dense(&mut group_lanes);
                    }
                    // A dense step may stage its rows in slot order, so the
                    // survivors are matched by their stable physical slot.
                    executor_ledger::set_group(Some(ordinal));
                    let group_result = self.decode_dense_wave_group(&mut group_lanes, trace_step);
                    executor_ledger::set_group(None);
                    match group_result {
                        Ok(mut finished) => done.append(&mut finished),
                        Err(error) => {
                            restore_cohort_group(&mut slots, indices, keys, group_lanes);
                            *live = slots.into_iter().flatten().collect();
                            live.append(&mut done);
                            return Err(error);
                        }
                    }
                    if !group_lanes.is_empty() {
                        let slot_index = CohortSlotIndex::build(keys);
                        let mut unmatched = Vec::new();
                        for lane in std::mem::take(&mut group_lanes) {
                            match slot_index.first_position(lane.slot) {
                                Some(at) => slots[indices[at]] = Some(lane),
                                None => unmatched.push(lane),
                            }
                        }
                        if !unmatched.is_empty() {
                            // A later group may already have committed lanes. Put
                            // the unmatched survivors and every earlier group's
                            // finished lanes back into the wave so the abort
                            // answers them; never drop a held lane on this path.
                            restore_cohort_group(&mut slots, indices, keys, unmatched);
                            *live = slots.into_iter().flatten().collect();
                            live.append(&mut done);
                            anyhow::bail!("a dense cohort survivor lost its slot");
                        }
                    }
                }
                CohortKind::Packed | CohortKind::WidthOne => {
                    let Some(exact) = group.spec.as_ref() else {
                        // `matches` proved a speculative group carries its
                        // plan; if that invariant is ever broken, keep the
                        // group and every earlier group's commits in the wave
                        // so the abort can answer them.
                        restore_cohort_group(&mut slots, indices, keys, group_lanes);
                        *live = slots.into_iter().flatten().collect();
                        live.append(&mut done);
                        anyhow::bail!("a speculative wide cohort carries no plan");
                    };
                    let width_one = group.kind == CohortKind::WidthOne;
                    executor_ledger::set_group(Some(ordinal));
                    let result = self.decode_spec_group(
                        &mut group_lanes,
                        trace_step,
                        width_one,
                        Some(exact),
                        staged_next,
                    );
                    executor_ledger::set_group(None);
                    let executed = match result {
                        Ok(executed) => executed,
                        Err(error) => {
                            restore_cohort_group(&mut slots, indices, keys, group_lanes);
                            *live = slots.into_iter().flatten().collect();
                            live.append(&mut done);
                            return Err(error);
                        }
                    };
                    executed_as_planned &= executed;
                    // `decode_spec_group` preserves its input order, so a
                    // group's lanes write back to their own positions.
                    for (index, lane) in indices.iter().copied().zip(group_lanes) {
                        slots[index] = Some(lane);
                    }
                }
            }
        }
        let mut keep = Vec::with_capacity(slots.len().saturating_sub(done.len()));
        for lane in slots.into_iter().flatten() {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *live = keep;
        if plan.priced && executed_as_planned {
            self.note_wide_dispatch(plan);
        }
        Ok(done)
    }

    /// Run one concurrent speculative round for every lane in `live`.
    ///
    /// Lanes are grouped into waves no wider than the catalog's widest captured
    /// batch, because one `speculative{B}x{W}` launch cannot verify more rows
    /// than it captured. The plan submits the group's cohort mask; a per-lane
    /// record is then committed against that lane's own host state, and a lane
    /// outside the mask keeps its sidecar for a later round.
    /// A refused lane is finished with its typed error and its siblings keep
    /// running (the failure is answered by `finish_lane`, not by aborting the
    /// wave), unless the launch itself failed.
    ///
    /// The group size is the largest batch that still has a draft-bearing graph
    /// ([`crate::mtp_serve::SpeculativeCatalog::wave_batch`]), not `max_batch`. A width-one graph
    /// exists at every captured batch, so the widest batch alone would pin every
    /// C32 round to width one even though the next batch down verifies drafts.
    /// Grammar and other width-one-pinned lanes are grouped separately: they
    /// are structurally width one, and in a wave that runs drafts one pinned
    /// lane must not force its wide siblings to drop drafts. `width_one` pins every lane for this
    /// round only (`LegacyKind::WidthOne`). The cohort boundary chooses it for
    /// any multi-lane wave holding a pinned lane, so under the cohort mask
    /// such a wave runs at width one as a whole: its wide siblings skip
    /// this round's drafts but keep their sidecars, where main's dense step
    /// drops them.
    pub(crate) fn decode_spec_wave(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        width_one: bool,
        pipeline: bool,
    ) -> Result<Vec<Live>> {
        // This grouped entry covers the lone lane (when the pipeline refused),
        // the packed cohort and the width-one cohort. A wide partition executes
        // its speculative groups through `decode_spec_group` directly; the
        // graphs those groups commit name the arm on the round line, and the
        // `dispatch=wide` token names the whole schedule. Marking here must
        // only cover the rounds this entry itself launches.
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        if self.mtp_catalog.is_none() {
            anyhow::bail!("a speculative lane reached the batch without an MTP catalog");
        }
        // Every class of host-blocking device call this step makes is counted;
        // the staged steady round must leave `staging_event_syncs` at zero.
        executor_ledger::set_group(None);
        self.spec_boundary_waits = SpecBoundaryWaits::default();
        self.reap_fenced_specs();
        // The single-lane steady state takes the host-boundary path: the next
        // board, plan and frame are staged while this round is on the device.
        // Every other shape keeps the grouped path below. A staged successor
        // that no longer qualifies is fenced here (or by the dense path when
        // the wave demotes) rather than left armed. A boundary the plan gave
        // no round (the gate's last refusal) falls through to the grouped
        // path: the lane is back in `live`, and the grouped planner prices the
        // round from the installed world table.
        if pipeline {
            // The one-lane pipeline publishes inline and can drop the
            // sidecar on a refusal; a lane that left a grouped wave owing its
            // last round settles it before that path takes it.
            self.settle_owed_publications(live)?;
            match self.decode_spec_pipeline(live, trace_step) {
                Ok(done) => return Ok(done),
                Err(error) if error.downcast_ref::<SpecRoundMissing>().is_some() => {
                    // A fence reason set by the pipeline names why this
                    // boundary stages its own frame; NoPlanRound is only the
                    // fallback when it fenced nothing.
                    if self.spec_queue.pipeline_refusal.is_none() {
                        self.spec_queue.pipeline_refusal = Some(QueueRefusal::NoPlanRound);
                    }
                }
                Err(error) => return Err(error),
            }
        }
        if let Some(staged) = self.spec_staged.take() {
            self.abandon_moved_staged(staged)?;
        }
        // Partition from the lanes the wave holds now: `active` indexes the
        // unfinished lanes and `groups` the launch partition
        // (`spec_wave_groups`).
        let (active, _width_one, groups) = {
            let catalog = self
                .mtp_catalog
                .as_ref()
                .expect("validated speculative catalog above");
            Self::spec_wave_partition(live, catalog, &self.mtp_policy, width_one)
        };
        executor_ledger::selected_grouped(
            &groups,
            (trace_step >= 0).then_some(trace_step as u64),
            width_one,
            self.spec_queue.pipeline_refusal.map(QueueRefusal::token),
        );
        // The wide pricing overlap belongs to the picked wide partition
        // (`decode_cohort_plan`), which alone knows that one group is the whole
        // wave and that its successor plan is the world's. This grouped cover
        // is the pre-wide path kept for a boundary whose carried plan no
        // longer matches; it stays on the post-sync order.
        let stage_next = false;
        // A one-lane boundary whose staged pipeline could not run (a joiner
        // is active, or the frame is outcome-dependent) still executes the
        // round the world plan named. The grouped path must not re-price it
        // from the installed table.
        let carried = if live.len() == 1 && groups.len() == 1 {
            self.spec_round.take()
        } else {
            None
        };
        // Steady-state single full-wave group: run directly in place without
        // moving every `Live` struct through `slots`, `group`, and `keep`.
        if let [positions] = groups.as_slice() {
            if active.len() == live.len()
                && positions.len() == live.len()
                && active.iter().copied().eq(0..live.len())
                && positions.iter().copied().eq(0..live.len())
            {
                self.decode_spec_group(live, trace_step, width_one, carried.as_ref(), stage_next)?;
                return Ok(partition_done_in_place(live));
            }
        }
        // Keep every lane addressable while a launch is in flight. A later
        // chunk's launch failure must leave the earlier finished and live lanes
        // in `live`, or `decode_or_abandon` would answer the failed wave without
        // closing clients that already have a committed prefix.
        let mut slots: Vec<Option<Live>> = std::mem::take(live).into_iter().map(Some).collect();
        for positions in groups {
            const INLINE_SPEC_GROUP: usize = 256;
            let mut indices_buf: super::wide_successor::InlineStackVec<usize, INLINE_SPEC_GROUP> =
                super::wide_successor::InlineStackVec::new();
            for &position in &positions {
                indices_buf.push(active[position], positions.len());
            }
            let indices: &[usize] = indices_buf.as_slice();
            let mut group: Vec<Live> = Vec::with_capacity(indices.len());
            for &index in indices {
                if let Some(lane) = slots[index].take() {
                    group.push(lane);
                }
            }
            let result = self
                .decode_spec_group(
                    &mut group,
                    trace_step,
                    width_one,
                    carried.as_ref(),
                    stage_next,
                )
                .map(|_| ());
            for (&index, lane) in indices.iter().zip(group) {
                slots[index] = Some(lane);
            }
            if let Err(e) = result {
                *live = slots.into_iter().flatten().collect();
                return Err(e);
            }
        }
        let mut done = Vec::new();
        let mut keep = Vec::with_capacity(slots.len());
        for lane in slots.into_iter().flatten() {
            if lane.done {
                done.push(lane);
            } else {
                keep.push(lane);
            }
        }
        *live = keep;
        Ok(done)
    }

    /// The wave's active-lane indexes and their width-one pins: a lane's
    /// structural pin, or every lane when `pin_all` is set.
    /// A lane marked `done` is absent: the plan refuses finished lanes
    /// (`plan_inner` filters them and `run_wave` bails when it submits fewer
    /// lanes than it was given), which would fail the whole wave's step.
    pub(crate) fn spec_wave_active(live: &[Live], pin_all: bool) -> (Vec<usize>, Vec<bool>) {
        let active: Vec<usize> = live
            .iter()
            .enumerate()
            .filter_map(|(index, lane)| (!lane.done).then_some(index))
            .collect();
        let width_one: Vec<bool> = active
            .iter()
            .map(|&index| pin_all || Self::lane_pins_spec_width_one(&live[index]))
            .collect();
        (active, width_one)
    }

    /// [`Self::spec_wave_active`] plus the launch partition over it.
    pub(crate) fn spec_wave_partition(
        live: &[Live],
        catalog: &crate::mtp_serve::SpeculativeCatalog,
        policy: &crate::mtp_serve::VerificationPolicy,
        pin_all: bool,
    ) -> (Vec<usize>, Vec<bool>, Vec<Vec<usize>>) {
        let (active, width_one) = Self::spec_wave_active(live, pin_all);
        let groups = crate::mtp_cohort::spec_wave_groups(&width_one, catalog, policy);
        (active, width_one, groups)
    }

    /// Whether this boot reads the repeat receipt's snapshot after a commit.
    /// A CPU replay has no session and gathers nothing.
    pub(in crate::serve) fn gathers_repeat_logits(&self) -> bool {
        self.s.session.as_ref().is_some_and(|session| {
            session
                .logits_gather
                .as_ref()
                .is_some_and(|buffers| buffers.repeat.is_some())
        })
    }

    /// Emit one committed single-lane round's repeat receipt.
    ///
    /// Grouped and staged use the same rule: `generated == text.len()` proves
    /// no emitted token was withheld anywhere in the lane's history, so the
    /// published vector is the record's whole emitted vector and a previous
    /// terminal cannot shift a later position. The snapshot is read only when
    /// the round reaches positions 1..=18.
    pub(super) fn trace_repeat_lane(
        &mut self,
        lane: &Live,
        outcome: &crate::mtp_serve::CommitOutcome,
        graph: &str,
        path: &'static str,
    ) {
        let Some(sidecar) = lane.mtp.as_ref() else {
            return;
        };
        let Some(before) = crate::logits_gather::repeat_logits::visible_base(
            sidecar.lane.generated,
            sidecar.lane.text.len(),
            outcome.publish.published.len(),
        ) else {
            return;
        };
        let Some(sequence) = sidecar.lane.last_sequence else {
            return;
        };
        crate::logits_gather::trace_repeat_round(
            &mut self.s,
            lane.public_id(),
            graph,
            path,
            sequence,
            outcome.publish.offered,
            outcome.publish.accepted,
            before,
            &outcome.publish.published,
        );
    }

    /// One staged speculative launch and its per-lane commits. The group keeps
    /// every lane, finished or not; `decode_spec_wave` partitions the finished
    /// ones only after every group's launch has succeeded. `width_one` runs the
    /// round at width one without pinning any sidecar past it.
    ///
    /// Returns `true` when the plan that entered the call is the plan that
    /// committed. A suppressed device round on a locally planned group
    /// re-plans once at width one, so the caller's priced shape was not the
    /// executed one. A world-carried multi-lane plan has no local recovery:
    /// it fails closed before a second launch (its shape was not voted).
    pub(crate) fn decode_spec_group(
        &mut self,
        group: &mut [Live],
        trace_step: i64,
        width_one: bool,
        exact: Option<&RoundPlan>,
        stage_next: bool,
    ) -> Result<bool> {
        self.decode_spec_group_with(group, trace_step, width_one, exact, stage_next, false)
    }

    pub(crate) fn decode_spec_group_with(
        &mut self,
        group: &mut [Live],
        trace_step: i64,
        width_one: bool,
        exact: Option<&RoundPlan>,
        stage_next: bool,
        bypass_dp_ep_midpoint: bool,
    ) -> Result<bool> {
        self.decode_spec_group_with_hetero(
            group,
            trace_step,
            width_one,
            exact,
            stage_next,
            bypass_dp_ep_midpoint,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_spec_group_with_hetero(
        &mut self,
        group: &mut [Live],
        trace_step: i64,
        width_one: bool,
        exact: Option<&RoundPlan>,
        stage_next: bool,
        bypass_dp_ep_midpoint: bool,
        hetero_phase2: Option<&super::split_stage::HeteroSplitPhase2Context>,
    ) -> Result<bool> {
        let result = self.decode_spec_group_with_hetero_inner(
            group,
            trace_step,
            width_one,
            exact,
            stage_next,
            bypass_dp_ep_midpoint,
            hetero_phase2,
        );
        if result.is_err() {
            self.clear_pending_split_round();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_spec_group_with_hetero_inner(
        &mut self,
        group: &mut [Live],
        trace_step: i64,
        width_one: bool,
        exact: Option<&RoundPlan>,
        stage_next: bool,
        bypass_dp_ep_midpoint: bool,
        hetero_phase2: Option<&super::split_stage::HeteroSplitPhase2Context>,
    ) -> Result<bool> {
        // A grouped round that is the whole one-lane round could not enter
        // the pipeline, so it stages its frame at this boundary. Name that
        // before `stage_spec_wave`'s cut; the post-cut token below is for the
        // round line, not the account or the census.
        if self.round_lanes == 1 && group.len() == 1 {
            let reason = self
                .spec_queue
                .pipeline_refusal
                .unwrap_or(QueueRefusal::GroupedSerial);
            self.note_round_prepared(false, Some(reason));
            self.acct_queue(false, reason.token());
            // The grouped path prepares no successor: the next round's own
            // reason is `grouped_serial` (or `first`), never this round's.
            self.spec_queue.next_serial = None;
        } else {
            // A wide (or dense-group) cycle must not inherit a one-lane
            // attempt's flag that never reached a cut.
            self.acct_queue_clear();
        }
        if group.iter().any(|lane| lane.mtp.is_none()) {
            anyhow::bail!("a dense lane entered a speculative group");
        }
        // DP-EP elects the final verifier before this rank stages anything.
        // Resolve its signed proposal even on owners without a local mask.
        // Validate before moving sidecars so a bad pair cannot consume them.
        let dp_ep = self.is_dp_ep_world();
        let mut elected_split = None;
        if let Some(plan) = exact.filter(|p| dp_ep && p.named.name.starts_with("packed-verify")) {
            let proposal = self.dp_ep_paired_proposal(&plan.named.name)?;
            let catalog = self
                .mtp_catalog
                .as_ref()
                .context("missing DP-EP MTP catalog")?;
            let verifiers = if let Some(ctx) = hetero_phase2 {
                if self.mtp_policy.adaptive && !self.deterministic && self.mtp_confidence {
                    let cands: Vec<crate::mtp_serve::NamedSpecGraph> = catalog
                        .split_verifiers_for(proposal, plan.submitted.len(), ctx.verify_budget)
                        .into_iter()
                        .filter(|v| v.device_prefix)
                        .cloned()
                        .collect();
                    (!cands.is_empty()).then_some(cands)
                } else {
                    None
                }
            } else if bypass_dp_ep_midpoint {
                None
            } else {
                self.dp_ep_split_midpoint_verifiers(catalog, proposal, plan.named.graph.packed)
            };
            elected_split = Some((
                proposal.clone(),
                verifiers,
                Cow::Borrowed(plan),
                catalog.execution_rows_for(proposal),
            ));
        }
        // The record row is the physical request slot the launch wrote through
        // `row_slot_ids`; a compact submission position is not a row when the
        // wave has a hole.
        const INLINE_GROUP: usize = 512;
        let mut slots_buf: super::wide_successor::InlineStackVec<usize, INLINE_GROUP> =
            super::wide_successor::InlineStackVec::new();
        for lane in group.iter() {
            slots_buf.push(
                usize::try_from(lane.slot)
                    .with_context(|| format!("speculative lane has negative slot {}", lane.slot))?,
                group.len(),
            );
        }
        let slots: &[usize] = slots_buf.as_slice();
        let policy = self.mtp_policy;
        let want_feedback = self.needs_spec_feedback() || exact.is_none();
        // When neither the window successor (`stage_next`), the planner ledger,
        // nor any deferred streaming publication will inspect `group[i].mtp`
        // during the launch (and no lane needs cold-round forecast seeding),
        // take ownership of each `ServingLane` directly instead of cloning its
        // `AcceptanceProfile`s and dropping the old copy at write-back.
        let preserve_stop_presence = stage_next || crate::planner_ledger::enabled();
        let take_lanes = can_take_spec_lanes(group, preserve_stop_presence, want_feedback);
        let mut lanes: Vec<crate::mtp_serve::ServingLane> = if take_lanes {
            group
                .iter_mut()
                .map(|lane| {
                    lane.mtp
                        .take()
                        .expect("validated speculative sidecar above")
                })
                .collect()
        } else {
            // Move each lane's `O(T)` published token buffer, stop strings and
            // EOS list into `lanes` rather than deep-cloning them every round;
            // every error exit below restores moved buffers back into `group`
            // so rollback semantics are unchanged.
            group
                .iter_mut()
                .map(|lane| {
                    lane.mtp
                        .as_mut()
                        .expect("validated speculative sidecar above")
                        .clone_moving_for_wave(preserve_stop_presence)
                })
                .collect()
        };
        // The step's pin is not the lane's: restore each lane's own
        // `force_width_one` at write-back so the next boundary can pack it.
        // Also record `lag_tokens` when taking ownership so an error rollback
        // restores the pre-round sidecar bit-for-bit.
        let mut pinned_buf: super::wide_successor::InlineStackVec<bool, INLINE_GROUP> =
            super::wide_successor::InlineStackVec::new();
        for lane in &lanes {
            pinned_buf.push(lane.force_width_one, lanes.len());
        }
        let pinned: &[bool] = pinned_buf.as_slice();
        let mut lags_buf: super::wide_successor::InlineStackVec<Option<usize>, INLINE_GROUP> =
            super::wide_successor::InlineStackVec::new();
        if take_lanes {
            for lane in &lanes {
                lags_buf.push(lane.limits.lag_tokens, lanes.len());
            }
        }
        let saved_lags: &[Option<usize>] = lags_buf.as_slice();
        if width_one {
            for lane in &mut lanes {
                lane.force_width_one = true;
            }
        }
        let mut graph_name: Cow<'_, str> = Cow::Borrowed("");
        if want_feedback {
            let prior = self.spec_forecast_prior(lanes.len());
            for lane in &mut lanes {
                lane.seed_forecast(prior, lane.lane.generated as u32);
            }
        }
        // The exact-plan path (wide, legacy, one-lane carried round) never
        // reads the rank's table. Clone it lazily only for the local grouped
        // path or a one-lane suppression retry.
        let mut costs: Option<crate::mtp_serve::RoundCosts> = None;
        // Every device wait below (the fused stage's, and a split verifier's
        // two) is reported here, so the round's host share is exact on a boot
        // whose only switch is `EMBER_TRACE_HOST`.
        crate::serve::host_trace::begin_round();
        let round_began = std::time::Instant::now();
        let timed = self.step_log.is_some();
        let fence_before = fence_totals();
        self.spec_wake_us = None;
        let builds_before = self.graph_builds;
        let mut launch_frame = 0usize;
        let mut launch_drafts = 0usize;
        let mut launch_batch = 0usize;
        let mut launch_width = 1usize;
        let mut launch_packed = 0usize;
        let mut launch_family = ShapeFamily::Fused;
        let mut launch_device_prefix = false;
        let mut launch_probe = false;
        let mut launch_lengths: Cow<'_, [Option<usize>]> = Cow::Borrowed(&[]);
        let mut launch_submitted: Cow<'_, [usize]> = Cow::Borrowed(&[]);
        // A device suppression has no error code and advanced nothing: the
        // whole wave is a rollback, so it may be re-run once. The retry asks
        // for width one (`ServingLane::width_one`), the round shape that needs
        // no verification state and still carries the guaranteed target token.
        // A wave with any committed sibling is never retried: re-running it
        // would advance that sibling twice.
        let mut retried = false;
        // A world-planned group executes its carried graph and lengths
        // verbatim; the retry after a device suppression is the only path
        // that may re-plan, and it asks for the width-one recovery shape.
        let mut exact_plan = exact;
        let mut prepare_next = stage_next;
        let (mut read_table, mut read_pending) = self.wave_ahead.take_read_bufs();
        let masked = group.iter().any(Live::needs_packed_mask);
        let (commits, timings) = loop {
            self.clear_pending_split_round();
            let split_seed = if dp_ep {
                elected_split.take()
            } else if self.mtp_split_enabled && (!width_one || masked) {
                let catalog = self
                    .mtp_catalog
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("a speculative group has no MTP catalog"))?;
                match exact_plan {
                    Some(plan) => self.masked_round_graphs(catalog, plan, masked).map(
                        |(proposal, verifiers)| {
                            let execution_rows = catalog.execution_rows_for(&proposal);
                            (
                                proposal,
                                Some(verifiers),
                                Cow::Borrowed(plan),
                                execution_rows,
                            )
                        },
                    ),
                    None => catalog
                        .plan_with_costs(
                            &lanes,
                            &policy,
                            costs.get_or_insert_with(|| self.serial_round_costs()),
                        )
                        .ok()
                        .and_then(|plan| {
                            self.masked_round_graphs(catalog, &plan, masked).map(
                                |(proposal, verifiers)| {
                                    let execution_rows = catalog.execution_rows_for(&proposal);
                                    (proposal, Some(verifiers), Cow::Owned(plan), execution_rows)
                                },
                            )
                        }),
                }
            } else {
                None
            };
            let width_one_masked_ok = masked
                && dp_ep
                && width_one
                && exact_plan.is_some_and(|p| p.named.graph.width == 1)
                && self.packed_masks.as_ref().is_some_and(|pm| {
                    pm.width_one_attested()
                        && exact_plan.is_some_and(|p| {
                            p.submitted.iter().all(|&idx| {
                                let live = &group[idx];
                                !live.needs_packed_mask()
                                    || pm.is_width_one_armed(live.slot, lanes[idx].lane.generation)
                            })
                        })
                });
            let result = if let Some((proposal, verifiers, seed_plan, execution_rows)) = split_seed
            {
                crate::mtp_batch::run_wave_with_split_reuse(
                    &mut lanes,
                    slots,
                    seed_plan.as_ref(),
                    &mut read_table,
                    &mut read_pending,
                    |seed_plan, wave_lanes, table_buf, pending_buf| {
                        let (layout, frame, executed_plan) = self.stage_split_spec_wave(
                            &proposal,
                            verifiers.as_deref(),
                            seed_plan,
                            wave_lanes,
                            slots,
                            group,
                            trace_step,
                            execution_rows,
                            prepare_next,
                            want_feedback,
                            hetero_phase2,
                            table_buf,
                            pending_buf,
                        )?;
                        launch_frame = frame;
                        Ok((layout, frame, executed_plan))
                    },
                )
                .map(|(commits, timings, executed_plan)| {
                    launch_family = ShapeFamily::of_graph(&executed_plan.named.name);
                    graph_name = Cow::Owned(executed_plan.named.name);
                    launch_drafts = executed_plan.named.graph.drafts;
                    launch_batch = executed_plan.named.graph.batch;
                    launch_width = executed_plan.named.graph.width;
                    launch_packed = executed_plan.named.graph.packed;
                    launch_device_prefix = executed_plan.named.device_prefix;
                    launch_probe = executed_plan.probe;
                    launch_lengths = Cow::Owned(executed_plan.lengths);
                    launch_submitted = Cow::Owned(executed_plan.submitted);
                    (commits, timings)
                })
            } else if masked && !width_one_masked_ok {
                Err(anyhow::anyhow!(
                    "no signed split verifier covers the DSML request group"
                ))
            } else {
                match exact_plan {
                    Some(plan) => {
                        let execution_rows = self
                            .mtp_catalog
                            .as_ref()
                            .ok_or_else(|| {
                                anyhow::anyhow!("a speculative group has no MTP catalog")
                            })?
                            .execution_rows_for(&plan.named);
                        graph_name = Cow::Borrowed(plan.named.name.as_str());
                        launch_drafts = plan.named.graph.drafts;
                        launch_batch = plan.named.graph.batch;
                        launch_width = plan.named.graph.width;
                        launch_packed = plan.named.graph.packed;
                        launch_family = ShapeFamily::of_graph(&plan.named.name);
                        launch_device_prefix = plan.named.device_prefix;
                        launch_probe = plan.probe;
                        launch_lengths = Cow::Borrowed(plan.lengths.as_slice());
                        launch_submitted = Cow::Borrowed(plan.submitted.as_slice());
                        crate::mtp_batch::run_wave_with_plan_reuse(
                            &mut lanes,
                            slots,
                            plan,
                            &mut read_table,
                            &mut read_pending,
                            |plan, wave_lanes, table_buf, pending_buf| {
                                let staged = self.stage_spec_wave(
                                    plan,
                                    wave_lanes,
                                    slots,
                                    group,
                                    trace_step,
                                    execution_rows,
                                    prepare_next,
                                    want_feedback,
                                    table_buf,
                                    pending_buf,
                                )?;
                                launch_frame = staged.1;
                                Ok(staged)
                            },
                        )
                    }
                    None => {
                        if lanes.is_empty() {
                            Ok((Vec::new(), crate::mtp_batch::WaveTimings::default()))
                        } else {
                            // Plan directly against the borrowed catalog before
                            // launching, avoiding a full `SpeculativeCatalog`
                            // deep clone on every locally planned wave.
                            let costs_ref = costs.get_or_insert_with(|| self.serial_round_costs());
                            let plan_began = std::time::Instant::now();
                            let local_plan = self
                                .mtp_catalog
                                .as_ref()
                                .ok_or_else(|| {
                                    anyhow::anyhow!("a speculative group has no MTP catalog")
                                })?
                                .plan_with_costs(&lanes, &policy, costs_ref)
                                .map_err(|error| {
                                    anyhow::anyhow!("planning a concurrent MTP wave: {error:#}")
                                });
                            let plan_us = plan_began
                                .elapsed()
                                .as_micros()
                                .try_into()
                                .unwrap_or(u64::MAX);
                            match local_plan {
                                Err(error) => Err(error),
                                Ok(local_plan) => {
                                    let execution_rows = self
                                        .mtp_catalog
                                        .as_ref()
                                        .expect("validated speculative catalog above")
                                        .execution_rows_for(&local_plan.named);
                                    crate::mtp_batch::run_wave_with_plan_reuse(
                                        &mut lanes,
                                        slots,
                                        &local_plan,
                                        &mut read_table,
                                        &mut read_pending,
                                        |plan, wave_lanes, table_buf, pending_buf| {
                                            let staged = self.stage_spec_wave(
                                                plan,
                                                wave_lanes,
                                                slots,
                                                group,
                                                trace_step,
                                                execution_rows,
                                                prepare_next,
                                                want_feedback,
                                                table_buf,
                                                pending_buf,
                                            )?;
                                            launch_frame = staged.1;
                                            Ok(staged)
                                        },
                                    )
                                    .map(
                                        |(commits, mut timings)| {
                                            timings.plan_us = plan_us;
                                            launch_family =
                                                ShapeFamily::of_graph(&local_plan.named.name);
                                            graph_name = Cow::Owned(local_plan.named.name);
                                            launch_drafts = local_plan.named.graph.drafts;
                                            launch_batch = local_plan.named.graph.batch;
                                            launch_width = local_plan.named.graph.width;
                                            launch_packed = local_plan.named.graph.packed;
                                            launch_device_prefix = local_plan.named.device_prefix;
                                            launch_probe = local_plan.probe;
                                            launch_lengths = Cow::Owned(local_plan.lengths);
                                            launch_submitted = Cow::Owned(local_plan.submitted);
                                            (commits, timings)
                                        },
                                    )
                                }
                            }
                        }
                    }
                }
            };
            let (commits, timings) = match result {
                Ok(staged) => staged,
                Err(error) => {
                    self.wave_ahead.restore_read_bufs(read_table, read_pending);
                    restore_spec_wave_lanes(
                        group,
                        0,
                        lanes.into_iter(),
                        take_lanes,
                        pinned,
                        saved_lags,
                    );
                    let _ = executor_ledger::fail_attempt(self.submission, "round_error");
                    return Err(error);
                }
            };
            self.acct_carve(RoundSpan::Commit, timings.commit_us.saturating_mul(1_000));
            if !retried {
                if let Some(refused) = crate::mtp_batch::suppressed_retry(&commits) {
                    if dp_ep || exact_plan.is_some() {
                        self.wave_ahead.restore_read_bufs(read_table, read_pending);
                        // A world-planned round was suppressed on the device.
                        // Re-planning a width-one recovery here would stage a
                        // shape no rank voted for (and a lone lane is still a
                        // world-planned round); fail closed before any launch
                        // instead. Only the local grouped path may re-plan.
                        if let Some(identity) = executor_ledger::take_launch(self.submission) {
                            let round_us = u64::try_from(round_began.elapsed().as_micros())
                                .unwrap_or(u64::MAX);
                            let mut tail = executor_ledger::Outcome::new("error");
                            tail.refusal = Some("world_plan_suppressed".into());
                            tail.wall = executor_ledger::Wall {
                                plan_us: timings.plan_us,
                                stage_us: self.spec_stage_us.saturating_sub(self.spec_build_us),
                                build_us: self.spec_build_us,
                                launch_us: self.spec_launch_us,
                                sync_us: self.spec_sync_us.saturating_sub(self.spec_launch_us),
                                read_us: self.spec_read_us,
                                commit_us: timings.commit_us,
                                round_us,
                                gate_us: self.spec_gate_us,
                                board_us: self.plan_board_wait_us,
                                board_wake_us: self.plan_board_wake_us,
                            };
                            executor_ledger::spec_outcome(
                                &identity, &*group, &commits, None, None, tail,
                            );
                        }
                        restore_spec_wave_lanes(
                            group,
                            0,
                            lanes.into_iter(),
                            take_lanes,
                            pinned,
                            saved_lags,
                        );
                        anyhow::bail!(
                            "the world-planned {} round was suppressed and cannot be \
                             re-planned locally",
                            graph_name
                        );
                    }
                    if self.trace_tokens {
                        serve_out!(
                            "[mtp] retry graph={graph_name} width-one lanes={refused:?} \
                             reason=suppressed-round"
                        );
                    }
                    if let Some(identity) = executor_ledger::take_launch(self.submission) {
                        let round_us =
                            u64::try_from(round_began.elapsed().as_micros()).unwrap_or(u64::MAX);
                        let mut tail = executor_ledger::Outcome::new("suppressed");
                        tail.refusal = Some("suppressed-round".into());
                        tail.wall = executor_ledger::Wall {
                            plan_us: timings.plan_us,
                            stage_us: self.spec_stage_us.saturating_sub(self.spec_build_us),
                            build_us: self.spec_build_us,
                            launch_us: self.spec_launch_us,
                            sync_us: self.spec_sync_us.saturating_sub(self.spec_launch_us),
                            read_us: self.spec_read_us,
                            commit_us: timings.commit_us,
                            round_us,
                            gate_us: self.spec_gate_us,
                            board_us: self.plan_board_wait_us,
                            board_wake_us: self.plan_board_wake_us,
                        };
                        executor_ledger::spec_outcome(
                            &identity, &*group, &commits, None, None, tail,
                        );
                        executor_ledger::retry(&identity, &graph_name, &refused);
                    }
                    for lane in refused {
                        lanes[lane].force_width_one = true;
                    }
                    // The single-lane packed shape advanced nothing; its
                    // recovery is a freshly planned width-one round.
                    exact_plan = None;
                    prepare_next = false;
                    retried = true;
                    continue;
                }
            }
            break (commits, timings);
        };
        self.wave_ahead.restore_read_bufs(read_table, read_pending);
        // The two sidecars are read once per launch, then indexed by the
        // reference's row rules: confidence by proposal row, survival by
        // physical request slot (`rounds.rs:208-219`, `scheduler.rs:2529-2531`).
        let record_trace = self.trace_tokens;
        if group.len() == 1 {
            self.note_queue_reason(
                self.spec_queue
                    .pipeline_refusal
                    .unwrap_or(QueueRefusal::GroupedSerial)
                    .token(),
            );
        }
        let feedback_clock = self.c1_trace_clock(group.len());
        let t_extra_read = timed.then(std::time::Instant::now);
        let split_conf_ready = self
            .last_split_round
            .as_ref()
            .is_some_and(|telemetry| telemetry.confidence_ready);
        let have_confidence = if split_conf_ready {
            true
        } else if want_feedback && launch_device_prefix && self.mtp_confidence {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            match self.wave_ahead.read_confidence_into_buf_rows(
                &self.s,
                launch_frame,
                launch_drafts,
                launch_batch.max(1),
            ) {
                Ok(present) => present,
                Err(error) => {
                    if record_trace {
                        serve_out!(
                            "[mtp] confidence unavailable graph={graph_name} error={error:#}"
                        );
                    }
                    false
                }
            }
        } else {
            false
        };
        let have_survival = if want_feedback && launch_width > 1 {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            match self.wave_ahead.read_survival_into_buf_rows(
                &self.s,
                launch_frame,
                crate::session::feedback_row_bound_for_slots(slots),
            ) {
                Ok(present) => present,
                Err(error) => {
                    if record_trace {
                        serve_out!("[mtp] survival unavailable graph={graph_name} error={error:#}");
                    }
                    false
                }
            }
        } else {
            false
        };
        let confidence_matrix = have_confidence.then(|| self.wave_ahead.take_confidence_matrix());
        let survival_matrix = have_survival.then(|| self.wave_ahead.take_survival_matrix());
        let feedback_us = feedback_clock.map(micros);
        let extra_read_us = t_extra_read.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        // The repeat-logits receipt is collected here and emitted after the
        // round's cost sample: its host readback must not be priced into the
        // width controller the diagnostic is meant to observe. The snapshot
        // is read before the next launch, so deferring it inside this
        // boundary cannot see another round's rows.
        let repeat_trace =
            self.repeat_logits_candidate(&graph_name, group.len(), &launch_submitted);
        // Per-round totals, never cumulative text lengths: `published_tokens`
        // is the lane's whole context and made `tok_per_s` grow with the
        // answer (`docs/191` §5.1 trace defect).
        let mut emitted = 0usize;
        let mut committed = 0usize;
        let mut offered = 0usize;
        let mut accepted = 0usize;
        for commit in &commits {
            if let crate::mtp_batch::LaneCommit::Committed(outcome) = commit {
                emitted += outcome.round_tokens;
                committed += 1;
                offered += outcome.publish.offered;
                accepted += outcome.publish.accepted;
            }
        }
        // The graph whose rows commit here is this round's, not the name the
        // next round's plan may carry.
        self.note_round_graph(&graph_name, RoundArm::Spec);
        let mut calibration = crate::mtp_serve::crowded::RoundCalibration::default();
        self.acct(RoundSpan::Learn);
        let t_tail = timed.then(std::time::Instant::now);
        // Precompute `row -> first submission_row` in O(submitted.len()) on
        // the stack (up to 64 lanes) instead of linearly scanning
        // `launch_submitted` inside the per-lane commit loop.
        let n_commits = commits.len();
        let mut sub_buf: super::wide_successor::InlineStackVec<Option<usize>, 512> =
            super::wide_successor::InlineStackVec::new();
        sub_buf.fill_exact(n_commits, None);
        let row_to_submission: &mut [Option<usize>] = sub_buf.as_mut_slice();
        for (sub_row, &row_idx) in launch_submitted.iter().enumerate() {
            if let Some(slot) = row_to_submission.get_mut(row_idx) {
                if slot.is_none() {
                    *slot = Some(sub_row);
                }
            }
        }
        let mut lanes_iter = lanes.into_iter();
        for (row, commit) in commits.iter().enumerate() {
            let Some(mut lane) = lanes_iter.next() else {
                break;
            };
            match commit {
                crate::mtp_batch::LaneCommit::Committed(outcome) => {
                    // Acceptance feeds the arm and the round forecast. It is a
                    // timing-derived input: only the leader's is planned, and a
                    // follower's copy is replaced by the next step plan.
                    if self.is_leader() {
                        self.mtp_acceptance = lane.acceptance;
                    }
                    // The reference updates both profiles for every committed
                    // packed row: `request.acceptance` from the record and the
                    // slot's survival row, then `Forecasts.requests` from the
                    // proposal row's confidence (`scheduler.rs:2519-2531`,
                    // `rounds.rs:206-224`).
                    let generated_after = u32::try_from(lane.lane.generated).unwrap_or(u32::MAX);
                    let generated_before = outcome.generated_before(lane.lane.generated);
                    let rejected = outcome.publish.device_emitted > outcome.publish.accepted;
                    let extent = crate::mtp_serve::survival_extent(
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        rejected,
                    );
                    let survival_row = survival_matrix
                        .as_ref()
                        .and_then(|rows| rows.row(slots[row]))
                        .filter(|row_values| !row_values.is_empty())
                        .and_then(|row_values| {
                            match crate::mtp_serve::validate_survival(row_values, extent) {
                                Ok(()) => Some(row_values),
                                Err(error) => {
                                    if record_trace {
                                        serve_out!(
                                            "[mtp] survival invalid graph={graph_name} slot={} \
                                             error={error}; learning offered/accepted",
                                            slots[row]
                                        );
                                    }
                                    None
                                }
                            }
                        });
                    // Forecast over the staged length, before observing this
                    // round. On a device-prefix graph that length is a ceiling;
                    // the guard prices only its allocation inside P.
                    if self.trace_batch {
                        let length = launch_lengths
                            .get(row)
                            .and_then(|length| *length)
                            .unwrap_or(0);
                        let curve = if launch_device_prefix {
                            lane.forecast.curve()
                        } else {
                            lane.survival.curve()
                        };
                        serve_out!(
                            "[ batch ] spec lane graph={graph_name} row={row} slot={} length={length} \
                             emitted={} offered={} accepted={} staged_expected={:.2}",
                            slots[row],
                            outcome.round_tokens,
                            outcome.publish.offered,
                            outcome.publish.accepted,
                            crate::mtp_cohort::expected_tokens(&curve, length, 1.0)
                        );
                    }
                    if want_feedback {
                        lane.observe_round(
                            outcome.publish.offered,
                            outcome.publish.accepted,
                            rejected,
                            generated_after,
                            survival_row,
                        );
                    }
                    // The confidence frame is row-indexed by the compact
                    // submission row, not by the lane's position in the wave.
                    let submission_row = row_to_submission[row];
                    if let Some(values) = submission_row.and_then(|submission_row| {
                        confidence_matrix
                            .as_ref()
                            .and_then(|rows| rows.row(submission_row))
                    }) {
                        // The confidence row is the compact submission row;
                        // the planned length is indexed by the lane's row in
                        // the group. A non-contiguous mask makes the two
                        // indexes differ, and reading the former here priced
                        // the lane from a sibling's prefix.
                        let length = launch_lengths
                            .get(row)
                            .and_then(|length| *length)
                            .unwrap_or(0);
                        if let Some(pricing) = &mut self.crowded_pricing {
                            pricing.observe(
                                &mut calibration,
                                slots[row],
                                lane.lane.generation,
                                &lane.forecast,
                                crate::mtp_serve::crowded::Feedback {
                                    confidence: &values
                                        [..values.len().min(length.saturating_sub(1))],
                                    observed: extent,
                                    accepted: outcome.publish.accepted,
                                    survival: survival_row,
                                    generated_before,
                                },
                            );
                        }
                        lane.observe_confidence(values, length, generated_before);
                        crate::mtp_serve::AcceptanceProfile::observe_population(
                            &mut self.mtp_forecast_prior,
                            values,
                            length,
                        );
                        self.mtp_forecast_observed = true;
                    }
                    lane.skipped = 0;
                    restore_spec_lane_pin(&mut lane, pinned, row);
                    group[row].mtp = Some(lane);
                    // The grouped path has no second publication seam: the
                    // outcome is this lane's round row.
                    self.note_round_lane(
                        &group[row],
                        RoundArm::Spec,
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.round_tokens,
                        round_trace::frame_confidence_matrix_row(
                            confidence_matrix.as_ref(),
                            submission_row,
                        ),
                    );
                    let span = self.acct(RoundSpan::Publish);
                    let out_before = group[row].out.len();
                    let prov_slot = slots
                        .get(row)
                        .copied()
                        .unwrap_or_else(|| usize::try_from(group[row].slot).unwrap_or(0));
                    let prov_gen = u64::try_from(cohort_generation(&group[row])).unwrap_or(0);
                    let applied = self.apply_mtp_commit(
                        &mut group[row],
                        outcome,
                        trace_step,
                        &graph_name,
                        true,
                    );
                    self.acct(span);
                    if applied.is_ok() && group[row].out.len() > out_before {
                        let out_after = group[row].out.len();
                        let mode = if self.last_split_round.is_some() {
                            crate::dogfood::ProvenanceMode::WideSplit
                        } else {
                            crate::dogfood::ProvenanceMode::WideFused
                        };
                        let sa_offers = self.mtp_split_depth.sa_tail.pending_lane_offers(
                            submission_row,
                            prov_slot,
                            prov_gen,
                        );
                        if let Some(native) = group[row].native.as_mut() {
                            let mask_active = native.mask_active();
                            if let Some(prov) = native.provenance.as_mut() {
                                prov.record_mtp(crate::dogfood::MtpStepProvenance {
                                    mode,
                                    start_offset: out_before,
                                    published_len: out_after - out_before,
                                    published_usage: &outcome.publish.published_usage,
                                    offered: outcome.publish.offered,
                                    accepted: outcome.publish.accepted,
                                    sa_offers,
                                    mask_active,
                                });
                            }
                        }
                    }
                    if let Err(error) = applied {
                        restore_spec_wave_lanes(
                            group,
                            row + 1,
                            lanes_iter.by_ref(),
                            take_lanes,
                            pinned,
                            saved_lags,
                        );
                        self.wave_ahead
                            .restore_matrices(confidence_matrix, survival_matrix);
                        let _ =
                            executor_ledger::fail_attempt(self.submission, "commit_tail_failed");
                        return Err(error);
                    }
                }
                crate::mtp_batch::LaneCommit::Idle => {
                    // Left out of the mask, not finished: count the skip so the
                    // next mask's age term can lift this lane.
                    lane.skipped = lane.skipped.saturating_add(1);
                    restore_spec_lane_pin(&mut lane, pinned, row);
                    group[row].mtp = Some(lane);
                }
                crate::mtp_batch::LaneCommit::Refused(refusal) => {
                    if self.trace_tokens {
                        serve_out!(
                            "[mtp] rollback graph={} slot={} row={row} reason={refusal}",
                            graph_name,
                            group[row].slot
                        );
                    }
                    let submission_row = row_to_submission[row];
                    let prov_slot = slots
                        .get(row)
                        .copied()
                        .unwrap_or_else(|| usize::try_from(group[row].slot).unwrap_or(0));
                    let cohort_len = group.len();
                    let proposal = self
                        .last_split_round
                        .as_ref()
                        .map(|t| t.proposal_name.clone());
                    self.isolate_wide_spec_lane_refusal(
                        &mut group[row],
                        Some(lane),
                        &graph_name,
                        proposal.as_deref(),
                        cohort_len,
                        launch_width,
                        submission_row,
                        prov_slot,
                        refusal,
                    );
                }
            }
        }
        let tail_us = t_tail.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        if let Some(telemetry) = self.last_split_round.take() {
            self.observe_split_round_commit(
                telemetry,
                &commits,
                group,
                slots,
                row_to_submission,
                confidence_matrix.as_ref(),
                survival_matrix.as_ref(),
                emitted,
            );
        }
        self.acct(RoundSpan::Record);
        if want_feedback {
            if let Some(pricing) = &mut self.crowded_pricing {
                pricing.finish(calibration);
            }
        }
        // One measured sample per committed group, for the dense-versus-
        // speculative policy and for the round-rate trace. The clock covers
        // planning, staging, the launch, the sync, the completion read, the
        // per-lane commits and the sink: the whole round the policy compares
        // with a dense step.
        let round_micros = u64::try_from(round_began.elapsed().as_micros()).unwrap_or(u64::MAX);
        // The host line the ladder prefers, on every speculative arm: the
        // whole round is `round_micros`, the device's share is the waits the
        // stage seams reported, and the caller's measured phases keep their
        // names. Publication is deferred to the successor's boundary, so the
        // commit tail here is the per-lane commit only (`publication_us` 0).
        if crate::serve::host_trace::armed() {
            crate::serve::host_trace::record_wall(
                crate::serve::host_trace::RoundSample {
                    rank: self.rank,
                    lanes: launch_submitted.len(),
                    stage_us: self.spec_stage_us.saturating_sub(self.spec_build_us),
                    build_us: self.spec_build_us,
                    gate_us: self.spec_launch_us.saturating_add(self.spec_gate_us),
                    sync_us: crate::serve::host_trace::sync_totals(),
                    read_us: self.spec_read_us.saturating_add(extra_read_us),
                    commit_us: timings.commit_us.saturating_add(tail_us),
                    ..crate::serve::host_trace::RoundSample::default()
                },
                round_micros,
            );
        }
        let kind = crate::mtp_serve::RoundKind::from_builds(
            self.graph_builds.saturating_sub(builds_before),
        );
        if let Some(identity) = executor_ledger::take_launch(self.submission) {
            let refusal = commits
                .iter()
                .any(|commit| matches!(commit, crate::mtp_batch::LaneCommit::Refused(_)))
                .then(|| "round_refused".to_string());
            let result = if committed > 0 {
                "success"
            } else if refusal.is_some() {
                "refused"
            } else {
                "idle"
            };
            let mut tail = executor_ledger::Outcome::new(result);
            tail.committed = committed;
            tail.retried = retried;
            tail.refusal = refusal;
            tail.leader_wall_us = self.is_leader().then_some(round_micros);
            tail.leader_kind = Some(executor_ledger::kind_name(kind));
            tail.wall = executor_ledger::Wall {
                plan_us: timings.plan_us,
                stage_us: self.spec_stage_us.saturating_sub(self.spec_build_us),
                build_us: self.spec_build_us,
                launch_us: self.spec_launch_us,
                sync_us: self.spec_sync_us.saturating_sub(self.spec_launch_us),
                read_us: self.spec_read_us.saturating_add(extra_read_us),
                commit_us: timings.commit_us.saturating_add(tail_us),
                round_us: round_micros,
                gate_us: self.spec_gate_us,
                board_us: self.plan_board_wait_us,
                board_wake_us: self.plan_board_wake_us,
            };
            let confidence_ledger = confidence_matrix.as_ref().map(|m| m.to_rows());
            let survival_ledger = survival_matrix.as_ref().map(|m| m.to_rows());
            executor_ledger::spec_outcome(
                &identity,
                &*group,
                &commits,
                confidence_ledger.as_ref(),
                survival_ledger.as_ref(),
                tail,
            );
        }
        self.wave_ahead
            .restore_matrices(confidence_matrix, survival_matrix);
        // One census key for this launch from the signed graph the executed
        // plan named, not from the live lane count: a padded `B8` graph stays
        // `b8…` even when fewer lanes submitted. A retried round recorded the
        // retry's graph; a group with no commit is not a shape decision.
        // `emitted` is the group's own committed round-token sum, so the
        // yield bucket counts exactly what these rows published.
        self.note_planner_summary_probe_plan(launch_probe);
        if committed > 0 {
            self.note_census_spec(
                launch_batch,
                launch_width,
                launch_packed,
                emitted,
                launch_probe,
                launch_family,
            );
        }
        // The launch's device window was read at its completion wait; the
        // commit's round span prices it. A zero-commit round still ran a graph
        // and is still a measured round.
        self.record_pending_perf(round_micros);
        self.record_serial_spec_round(
            &graph_name,
            launch_submitted.len(),
            emitted,
            committed,
            offered,
            accepted,
            round_micros,
            kind,
        );
        // `EMBER_PROFILE_STEPS`: one line per speculative round and rank, with
        // the same phase split a dense step writes. The board wait is the one
        // that decided this round's plan (the boundary rendezvous); the fence
        // delta is what this round spent polling a stop. Observation only.
        if self.step_log.is_some() {
            let (fence_waits, fence_sleep_us) = fence_totals();
            // One exact row per committed lane in this packed launch; a
            // refused or idle row contributed no tokens and gets no ledger row.
            let ledger = commits
                .iter()
                .enumerate()
                .filter_map(|(row, commit)| {
                    let crate::mtp_batch::LaneCommit::Committed(outcome) = commit else {
                        return None;
                    };
                    let live = group.get(row)?;
                    let sidecar = live.mtp.as_ref()?;
                    let planned = launch_lengths
                        .get(row)
                        .and_then(|length| *length)
                        .unwrap_or(0);
                    let mut ledger = crate::profile::RoundLedgerRow::from_commit(
                        live.slot,
                        launch_packed,
                        launch_drafts,
                        planned,
                        &outcome.publish,
                        &sidecar.limits,
                        &sidecar.lane,
                    );
                    ledger.observe_live(live);
                    Some(ledger)
                })
                .collect();
            let step_rec = crate::profile::StepRec {
                step: 0,
                lanes: launch_submitted.len(),
                plan_us: timings.plan_us,
                stage_us: self.spec_stage_us.saturating_sub(self.spec_build_us),
                upload_us: self.spec_upload_us,
                build_us: self.spec_build_us,
                launch_us: self.spec_launch_us,
                sync_us: self.spec_sync_us.saturating_sub(self.spec_launch_us),
                read_us: self.spec_read_us.saturating_add(extra_read_us),
                commit_us: timings.commit_us.saturating_add(tail_us),
                gate_us: self.spec_gate_us,
                board_us: self.plan_board_wait_us,
                board_wake_us: self.plan_board_wake_us,
                boundary_plan_us: self.boundary_plan_us,
                window_plan_us: self.window_plan_us,
                window_stage_us: self.wide_stage.stage_us,
                wake_us: self.spec_wake_us,
                fence_waits: fence_waits.saturating_sub(fence_before.0),
                fence_sleep_us: fence_sleep_us.saturating_sub(fence_before.1),
                tokens: emitted,
                ledger,
                width_reason: exact_plan.and_then(RoundPlan::width_reason_name),
                total_us: 0,
                account: self.acct_cycle(),
            }
            .close();
            if let Some(log) = self.step_log.as_mut() {
                log.record(&step_rec);
            }
        }
        if let Some(feedback_us) = feedback_us {
            self.note_c1_phases(round_trace::C1Phases {
                plan_us: timings.plan_us,
                stage_us: self.spec_stage_us,
                read_us: self.spec_read_us + feedback_us,
                commit_us: timings.commit_us,
                successor_queued: false,
            });
        }
        if repeat_trace {
            if let Some(crate::mtp_batch::LaneCommit::Committed(outcome)) = commits.first() {
                self.trace_repeat_lane(&group[0], outcome, &graph_name, "group");
            }
        }
        if self.trace_batch && round_micros > 0 {
            let apply_us = round_micros.saturating_sub(
                timings
                    .plan_us
                    .saturating_add(timings.launch_us)
                    .saturating_add(timings.commit_us),
            );
            let idle = self.spec_idle;
            serve_out!(
                "[ batch ] spec round graph {} lanes {} emitted {} committed={} offered={} \
                 accepted={} us={} plan_us={} stage_us={} upload_us={} sync_us={} read_us={} \
                 commit_us={} apply_us={} idle_us={:?} pre_us={} arm_us={} postsync_frames={} \
                 tok_per_s={:.2} uploads={} skipped={} staged_bytes={}",
                graph_name,
                launch_submitted.len(),
                emitted,
                committed,
                offered,
                accepted,
                round_micros,
                timings.plan_us,
                self.spec_stage_us,
                self.spec_upload_us,
                self.spec_sync_us,
                self.spec_read_us,
                timings.commit_us,
                apply_us,
                idle.idle_us,
                idle.pre_us,
                idle.arm_us,
                self.spec_frames_built_after_sync,
                emitted as f64 * 1_000_000.0 / round_micros as f64,
                self.spec_upload_counts.uploads,
                self.spec_upload_counts.skipped,
                self.spec_upload_counts.staged_bytes
            );
        }
        self.acct_leave();
        Ok(!retried)
    }

    /// Isolate one Wide speculative lane refusal (`LaneCommit::Refused`):
    /// re-attach `sidecar` if it was moved out (`take_lanes`) so any owed
    /// deferred publication settles while `live.mtp` is intact (preventing
    /// `publish_mtp_round`'s sidecar invariant violation on deferred
    /// `chat_group` or `continuous_usage_stats` + non-default `eos` lanes),
    /// capture a replayable `wide_round_fault` dogfood bundle when `--capture`
    /// is active and store its basename on `live.failure_bundle`, emit a
    /// 1-line `[  warn  ] WideSpec` diagnostic, then mark only `live` failed
    /// and drop its sidecar.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn isolate_wide_spec_lane_refusal(
        &mut self,
        live: &mut Live,
        sidecar: Option<crate::mtp_serve::ServingLane>,
        graph: &str,
        proposal: Option<&str>,
        cohort_len: usize,
        width: usize,
        submission_row: Option<usize>,
        sa_slot: usize,
        refusal: &crate::mtp_batch::WaveRefusal,
    ) {
        if let Some(sidecar) = sidecar {
            live.mtp = Some(sidecar);
        }
        let (generation, consumed, generated) = live.mtp.as_ref().map_or(
            (
                live.resume.generation,
                live.ids.len().saturating_add(live.out.len()),
                live.generated,
            ),
            |sc| (sc.lane.generation, sc.lane.consumed, sc.lane.generated),
        );
        if live.sink.owes_publication() {
            if let Err(pub_err) = self.settle_owed_publication(live) {
                serve_err!(
                    "[  warn  ] WideSpec. rank={} id={} slot={} owed publication settle \
                     failed while isolating round refusal: {pub_err:#}",
                    self.rank,
                    live.public_id(),
                    live.slot,
                );
            }
        }
        let sa_offers = self.mtp_split_depth.sa_tail.pending_lane_offers(
            submission_row,
            sa_slot,
            u64::try_from(generation).unwrap_or(0),
        );
        let bundle = self.capture_native_failure_with_provenance(
            &live.req,
            &live.out,
            &live.chunk.model,
            u64::from(live.budget),
            "wide_round_fault",
            live.public_id(),
            live.session.as_deref(),
            "error",
            live.native.as_ref().and_then(|n| n.provenance.as_deref()),
        );
        if live.failure_bundle.is_none() {
            live.failure_bundle = bundle.clone();
        }
        serve_err!(
            "[  warn  ] {}",
            crate::serve::transfer::format_wide_spec_refusal(
                &crate::serve::transfer::WideSpecRefusalDiag {
                    rank: self.rank,
                    request_id: live.public_id(),
                    graph,
                    proposal,
                    slot: live.slot,
                    generation,
                    cohort_len,
                    width,
                    consumed,
                    generated,
                    prompt_len: live.ids.len(),
                    out_len: live.out.len(),
                    mask_active: live
                        .packed_mask()
                        .is_some_and(super::packed_mask::MaskLane::is_active),
                    grammar: live.grammar.is_some(),
                    sa_offers,
                    sampling: &live.sampling,
                    bundle: bundle.as_deref(),
                    refusal,
                },
            )
        );
        if live.failure.is_none() {
            live.failure = Some(anyhow::Error::new(refusal.clone()));
        }
        live.stopped = true;
        live.done = true;
        // Drop the sidecar: the request is finished, so a later request reusing
        // this physical slot must build a fresh lane from its own admission,
        // never this one. Release its host SA entry before clearing `live.mtp`.
        self.release_sa_tail_slot_id(live.slot, generation);
        live.mtp = None;
    }

    /// Convenience wrapper for single-lane pipelined Wide speculative refusals
    /// (`serve/mtp.rs`), keeping `mtp.rs` compact while sharing the exact
    /// owed-publication settlement, forensic log, and bundle capture path.
    pub(in crate::serve) fn isolate_pipelined_spec_refusal(
        &mut self,
        live: &mut Live,
        inflight: &StagedSpecRound,
        refusal: &crate::mtp_batch::WaveRefusal,
    ) {
        let sa_slot = usize::try_from(live.slot).unwrap_or(0);
        self.isolate_wide_spec_lane_refusal(
            live,
            None,
            &inflight.graph,
            inflight.split.as_ref().map(|s| s.proposal.name.as_str()),
            1,
            inflight.plan.named.graph.width,
            Some(0),
            sa_slot,
            refusal,
        );
    }

    /// The submission sequence one wave must stage.
    ///
    /// A recorded round's `sequence` must be greater than the lane's last
    /// committed sequence. MTP prefills stage their own sequence prefix from the
    /// ladder (not from `Serving::submission`), so a lane's admission record can
    /// be ahead of the shared counter. One spec launch stages one
    /// `submission_sequence` for every row, so use the maximum of the counter and
    /// every live lane's last record, then advance.
    pub(crate) fn wave_sequence(&self, lanes: &[crate::mtp_serve::ServingLane]) -> i64 {
        spec_wave_sequence(self.submission, lanes)
    }

    /// Drop any uncommitted split-round telemetry and pending SA tail offers
    /// before a new attempt (including a suppressed-round retry) or after an
    /// aborted speculative wave, so stale split state cannot leak into a fused
    /// retry or subsequent round.
    fn clear_pending_split_round(&mut self) {
        self.last_split_round = None;
        self.mtp_split_depth.sa_tail.clear_pending_round();
    }
}

/// Whether `decode_spec_group` can take direct ownership of each lane's
/// `ServingLane` (`live.mtp.take()`) instead of cloning its metadata and
/// `AcceptanceProfile`s into a temporary `Vec<ServingLane>` every wave.
///
/// Deferred streaming publication (`hand_off_publications` -> `publish_mtp_round`
/// -> `stream_delta`) only consults `live.mtp` (via `Live::usage_generated`) when
/// a lane is part of a multi-choice `chat_group`, belongs to a `/v1/completions`
/// group (`live.completion.is_some()`), or reports `continuous_usage_stats` under
/// a non-default EOS policy. Ordinary steady-state streaming lanes
/// (`live.sink.owes_publication() == true`) never read `live.mtp` during the
/// device launch, so taking ownership directly avoids cloning every lane's
/// sidecar on every round.
pub(crate) fn can_take_spec_lanes(
    group: &[Live],
    preserve_stop_presence: bool,
    want_feedback: bool,
) -> bool {
    !preserve_stop_presence
        && !group.iter().any(|live| {
            (live.sink.owes_publication()
                && (live.chat_group.is_some()
                    || live.completion.is_some()
                    || (live.continuous_usage_stats
                        && live.eos != ember_core::mtp::EosPolicy::default())))
                || live
                    .mtp
                    .as_ref()
                    .is_some_and(|sidecar| want_feedback && sidecar.forecast.rounds() == 0)
        })
}

/// Roll the not-yet-committed sidecars of a speculative group back into its
/// live lanes after an error aborted the round. When `take_lanes` moved the
/// sidecars out (`live.mtp` is `None`), move each one back at `start_row + i`
/// with its pre-round `force_width_one` and `limits.lag_tokens` restored (the
/// wave binds the graph's declared `apply_commit_lag` on every submitted lane
/// before staging). Otherwise restore the token buffers moved by
/// `clone_moving_for_wave` into the still-attached sidecars.
fn restore_spec_wave_lanes(
    group: &mut [Live],
    start_row: usize,
    lanes: impl Iterator<Item = crate::mtp_serve::ServingLane>,
    take_lanes: bool,
    pinned: &[bool],
    saved_lags: &[Option<usize>],
) {
    if take_lanes {
        for (offset, mut lane) in lanes.enumerate() {
            let row = start_row + offset;
            lane.force_width_one = pinned[row];
            lane.limits.lag_tokens = saved_lags[row];
            group[row].mtp = Some(lane);
        }
    } else {
        for (offset, mut lane) in lanes.enumerate() {
            if let Some(target) = group[start_row + offset].mtp.as_mut() {
                target.restore_moved_text(&mut lane);
            }
        }
    }
}

#[cfg(test)]
mod spec_wave_partition_tests {
    use super::*;

    #[test]
    fn partition_done_in_place_avoids_moves_when_steady_and_preserves_order() {
        let mut live: Vec<(i64, bool)> = (0..4i64).map(|slot| (slot, false)).collect();
        let ptr_before = live.as_ptr();
        let cap_before = live.capacity();

        // Steady state (0 done): zero reallocation and zero element moves.
        let done = partition_done_in_place_by(&mut live, |lane| lane.1);
        assert!(done.is_empty());
        assert_eq!(live.as_ptr(), ptr_before);
        assert_eq!(live.capacity(), cap_before);
        assert_eq!(
            live.iter().map(|l| l.0).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );

        // Mixed done/live: preserves relative order in both vectors.
        live[1].1 = true;
        live[3].1 = true;
        let done = partition_done_in_place_by(&mut live, |lane| lane.1);
        assert_eq!(done.iter().map(|l| l.0).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(live.iter().map(|l| l.0).collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(live.as_ptr(), ptr_before);
        assert_eq!(live.capacity(), cap_before);

        // A single retirement compacts only the suffix in that allocation.
        live[0].1 = true;
        let done = partition_done_in_place_by(&mut live, |lane| lane.1);
        assert_eq!(done, [(0, true)]);
        assert_eq!(live, [(2, false)]);
        assert_eq!(live.as_ptr(), ptr_before);
        assert_eq!(live.capacity(), cap_before);
        live.push((4, false));

        // All done: drains cleanly into `done`.
        for lane in &mut live {
            lane.1 = true;
        }
        let done = partition_done_in_place_by(&mut live, |lane| lane.1);
        assert!(live.is_empty());
        assert_eq!(done, [(2, true), (4, true)]);
    }

    #[test]
    fn decode_spec_group_clears_stale_split_telemetry_and_pending_sa_round() {
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        let arm_stale_split = |serving: &mut Serving| {
            let verify_graph = crate::mtp_serve::NamedSpecGraph {
                name: "packed-verify4x16-drafts5-tokens24".to_string(),
                graph: ember_core::mtp::SpecGraph {
                    batch: 4,
                    drafts: 5,
                    width: 16,
                    packed: 24,
                },
                device_prefix: true,
                draft_bindings: false,
                state_rows_per_request: 8,
                draft_cursor_lag: Some(0),
            };
            let buffers = crate::session::sa_extension::SaExtensionBuffers {
                drafts_va: 0x3000,
                lengths_va: 0x2000,
                prefix_limits_va: 0x1000,
                packed_drafts_va: 0x4000,
                max_batch: 4,
                prop_depth: 5,
                ext_depth: 10,
            };
            let mut preview = crate::mtp_serve::sa_tail::SaMidpointPreview::default();
            preview.slots.push(0);
            preview.generations.push(1);
            let mut verify_plan = crate::mtp_serve::RoundPlan {
                named: verify_graph.clone(),
                lengths: vec![Some(6)],
                submitted: vec![0],
                total_rows: 6,
                width_reason: None,
                probe: false,
                ledger_decision: None,
            };
            serving
                .mtp_split_depth
                .sa_tail
                .pack_and_upload_wide_phase2_with(
                    buffers,
                    &verify_graph,
                    10,
                    &preview,
                    &[0],
                    &[6],
                    0,
                    0,
                    &mut verify_plan,
                    |_, _| Ok(()),
                )
                .expect("arm pending SA tail round");
            assert!(serving.mtp_split_depth.sa_tail.is_pending());
            serving.last_split_round = Some(crate::serve::mtp::split_stage::SplitRoundTelemetry {
                batch: 4,
                packed: 24,
                draft_us: 500,
                mid_us: 100,
                verify_us: 1000,
                steady: true,
                chained: false,
                confidence_ready: true,
                proposal_name: "packed-proposal4x6-drafts5".to_string(),
                verify_name: verify_graph.name,
                reason: crate::mtp_serve::split_depth::SplitVerifyReason::Dinkelbach,
            });
        };

        // 1. Entering the attempt loop for a non-split/fused attempt must
        // discard any stale split telemetry and armed SA offers so
        // `observe_split_round_commit` cannot record phantom split costs or SA
        // tail rounds on a fused retry or subsequent fused wave.
        arm_stale_split(&mut serving);
        let executed = serving
            .decode_spec_group_with_hetero(&mut [], 0, false, None, false, false, None)
            .expect("empty fused wave succeeds");
        assert!(executed);
        assert!(serving.last_split_round.is_none());
        assert!(!serving.mtp_split_depth.sa_tail.is_pending());
        assert!(
            serving.mtp_split_depth.measured_total_us(4, 24).is_none(),
            "stale split telemetry must not poison SplitDepthController"
        );
        assert!(
            serving.metrics.phase.snapshot().sa_tail.is_none(),
            "stale pending SA round must not record a phantom SA tail round"
        );

        // 2. An `Err` exit from `decode_spec_group_with_hetero` must also
        // clear split telemetry and pending SA state instead of leaking them
        // to the next wave.
        arm_stale_split(&mut serving);
        let (conn, _client) = crate::serve::tests::pair();
        let mut bad_group = vec![crate::serve::tests::test_live(conn)];
        let err = serving.decode_spec_group_with_hetero(
            &mut bad_group,
            0,
            false,
            None,
            false,
            false,
            None,
        );
        assert!(err.is_err());
        assert!(serving.last_split_round.is_none());
        assert!(!serving.mtp_split_depth.sa_tail.is_pending());
    }

    #[test]
    fn can_take_spec_lanes_allows_steady_deferred_streaming_and_publishes_without_sidecar() {
        use std::sync::{Arc, Mutex};

        let tokenizer = ember_core::Tokenizer::from_json(
            r#"{"model":{"type":"BPE","vocab":{"hello":1," world":2}}}"#.as_bytes(),
        )
        .expect("tokenizer");
        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.streaming = true;
        live.out = vec![1, 2];
        live.generated = 2;
        let frames: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
        let rec = Arc::clone(&frames);
        live.sink
            .set_writer(crate::serve::stream::StreamOut::spawn_with(
                64,
                move |frame: &[u8]| {
                    rec.lock().expect("lock").push(frame.to_vec());
                    Ok(())
                },
            ));
        let mut sidecar = crate::serve::tests::mtp_seam_lane(1, 8, 1, 16, 1024).0;
        sidecar.forecast.observe_confidence(&[0.9, 0.8], 3, 1);
        assert!(sidecar.forecast.rounds() > 0);
        live.mtp = Some(sidecar);
        live.sink.owe_publication();

        // Steady-state streaming lane with owed publication can take ownership.
        assert!(can_take_spec_lanes(
            std::slice::from_ref(&live),
            false,
            true
        ));
        // Even with continuous_usage_stats under default EOS, stream_delta reads `out.len()`.
        live.continuous_usage_stats = true;
        assert!(can_take_spec_lanes(
            std::slice::from_ref(&live),
            false,
            true
        ));
        // Non-default EOS + continuous_usage_stats consults `live.usage_generated()`, so keep sidecar.
        live.eos = ember_core::mtp::EosPolicy::new(true, 0);
        assert!(!can_take_spec_lanes(
            std::slice::from_ref(&live),
            false,
            true
        ));
        // Restore default EOS; `/v1/completions` (`live.completion.is_some()`) unconditionally
        // calls `live.usage_generated()` in `stream_completion_delta`, so it must keep the sidecar.
        live.eos = ember_core::mtp::EosPolicy::default();
        let completion_group = std::rc::Rc::new(std::cell::RefCell::new(
            crate::serve::completion::CompletionGroupState {
                id: "cmpl-test".to_string(),
                created: 0,
                model: "test".to_string(),
                streaming: true,
                include_usage: true,
                include_timings: false,
                continuous_usage_stats: true,
                echo: false,
                started: std::time::Instant::now(),
                first_token: None,
                last_token: None,
                prefill_us: 0,
                prefill_measured: false,
                itl_ms: Vec::new(),
                total: 1,
                finished: 0,
                cancelled: false,
                choices: vec![None],
                prompt_tokens: vec![2],
                cached_tokens: vec![0],
                generated: vec![0],
            },
        ));
        live.completion = Some(crate::serve::completion::CompletionLane {
            group: completion_group,
            index: 0,
            prompt_index: 0,
            first_choice: true,
            prompt_text: String::new(),
            store_prefix: false,
            echo_sent: true,
        });
        assert!(!can_take_spec_lanes(
            std::slice::from_ref(&live),
            false,
            true
        ));
        live.completion = None;
        // Verify `preserve_stop_presence` gate stays intact.
        assert!(!can_take_spec_lanes(
            std::slice::from_ref(&live),
            true,
            true
        ));

        // Prove deferred `publish_mtp_round` succeeds while `live.mtp` is temporarily taken.
        let taken = live.mtp.take().expect("take sidecar");
        let mut metrics = crate::serve::Metrics::default();
        let _ = live.sink.take_owed();
        crate::serve::publish_mtp_round(&mut live, &tokenizer, &mut metrics)
            .expect("publish deferred delta while sidecar is taken");
        live.mtp = Some(taken);
        // Dropping `live` closes and joins the `StreamOutKind::Thread` writer,
        // guaranteeing all published frames are drained into `frames`.
        drop(live);

        let body: String = frames
            .lock()
            .expect("lock")
            .iter()
            .map(|f| String::from_utf8_lossy(f))
            .collect();
        assert!(
            body.contains("data: "),
            "expected SSE delta frame from deferred publish, got {body:?}"
        );
    }

    #[test]
    #[ignore = "CPU release microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_spec_wave_take_lanes_vs_clone_moving_c128_to_c1024() {
        use std::hint::black_box;
        use std::time::Instant;

        for batch in [128usize, 512, 1024] {
            let mut template = crate::serve::tests::mtp_seam_lane(1, 8, 1, 16, 1024).0;
            template.seed_forecast(&crate::mtp_serve::MULTI_LANE_AGENT_TEXT_PRIOR, 4);
            template
                .forecast
                .observe_confidence(&[0.9, 0.85, 0.8, 0.75], 5, 4);
            template.survival.observe_round(4, 3, true, 8, None);

            let mut sidecars_clone: Vec<Option<crate::mtp_serve::ServingLane>> =
                (0..batch).map(|_| Some(template.clone())).collect();
            let mut sidecars_take: Vec<Option<crate::mtp_serve::ServingLane>> =
                (0..batch).map(|_| Some(template.clone())).collect();

            let iters = if batch >= 1024 { 200 } else { 500 };

            let t0 = Instant::now();
            for _ in 0..iters {
                let mut moved: Vec<crate::mtp_serve::ServingLane> = sidecars_clone
                    .iter_mut()
                    .map(|opt| opt.as_mut().unwrap().clone_moving_for_wave(false))
                    .collect();
                black_box(&mut moved);
                for (opt, lane) in sidecars_clone.iter_mut().zip(moved) {
                    *opt = Some(lane);
                }
            }
            let clone_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                let mut taken: Vec<crate::mtp_serve::ServingLane> = sidecars_take
                    .iter_mut()
                    .map(|opt| opt.take().unwrap())
                    .collect();
                black_box(&mut taken);
                for (opt, lane) in sidecars_take.iter_mut().zip(taken) {
                    *opt = Some(lane);
                }
            }
            let take_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

            eprintln!(
                "[bench_spec_wave_take_lanes] C={batch:>4}: clone_moving={clone_us:>7.2} us/wave | take_lanes={take_us:>7.2} us/wave | speedup={:.2}x",
                clone_us / take_us.max(1e-9)
            );
        }
    }

    /// Regression: Wide `LaneCommit::Refused` must re-attach a `take_lanes`
    /// sidecar and settle any owed deferred publication BEFORE dropping
    /// `live.mtp = None` (preventing `publish_mtp_round`'s debug assert panic
    /// and wrong `usage_generated()` on `continuous_usage_stats` + non-default
    /// `eos` lanes), capture a `wide_round_fault` failure bundle, and preserve
    /// `failure_bundle` into `request-log.jsonl` via `answer_failed_lane`.
    #[test]
    fn isolate_wide_spec_lane_refusal_settles_owed_pub_with_sidecar_and_propagates_bundle() {
        let mut serving = crate::serve::tests::replay_dsv41_serving(&[], false);
        serving.rank = 1;

        let unique = format!(
            "ember-wide-refusal-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        let cap_dir = dir.join("capture");
        let log_path = dir.join("request-log.jsonl");
        serving.capture = Some(std::sync::Arc::new(
            crate::dogfood::RequestCapture::failures_only(&cap_dir)
                .expect("failures_only capture dir"),
        ));
        serving.metrics.request_log = Some(std::sync::Arc::new(
            crate::dogfood::RequestLog::for_test(
                &log_path,
                crate::dogfood::REQUEST_LOG_ROTATE_BYTES,
                "test-wide-refusal",
            )
            .expect("open request log"),
        ));

        let (conn, mut client) = crate::serve::tests::pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.slot = 3;
        live.streaming = true;
        live.include_usage = true;
        live.continuous_usage_stats = true;
        live.eos = EosPolicy::new(true, 0);
        live.session = Some("dsh-wide-refusal/r1".to_string());
        live.req = std::sync::Arc::new(serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
        }));
        live.ids = std::sync::Arc::new(vec![10, 11, 12, 13]);
        live.out = vec![20, 21];
        live.generated = 2;
        assert!(ensure_lane_stream(&mut live).expect("start SSE stream"));
        // Simulate a deferred publication owed from the prior committed round
        // while `take_lanes` temporarily moved `live.mtp` out (`live.mtp == None`).
        live.sink.owe_publication();
        let mut sidecar = crate::serve::tests::mtp_test_sidecar();
        sidecar.lane.generation = 7;
        sidecar.lane.consumed = 6;
        sidecar.lane.generated = 3;
        sidecar.lane.usage = 3;
        assert!(live.mtp.is_none());

        let refusal = crate::mtp_batch::WaveRefusal::Round {
            lane: 0,
            at: crate::mtp_batch::PhysicalSlot { frame: 0, slot: 3 },
            fault: ember_core::mtp::RoundFault::Device { code: 1 },
        };
        serving.isolate_wide_spec_lane_refusal(
            &mut live,
            Some(sidecar),
            "packed-verify-4x16",
            Some("packed-proposal-4x16"),
            4,
            16,
            Some(0),
            3,
            &refusal,
        );

        assert!(
            !live.sink.owes_publication(),
            "owed publication must settle while sidecar is still attached"
        );
        assert!(live.done && live.stopped);
        assert!(live.mtp.is_none(), "sidecar must be dropped after teardown");
        assert_eq!(
            live.failure_bundle.as_deref(),
            Some("failure-000001.json.gz")
        );
        assert!(
            cap_dir.join("failure-000001.json.gz").exists(),
            "wide_round_fault bundle must be written"
        );
        // The owed SSE delta published with `continuous_usage_stats` + `ignore_eos`
        // must have used `sidecar.lane.usage == 3` rather than `live.generated == 2`.
        assert_eq!(live.stream_usage_sent, 3);

        let err = live.failure.take().expect("typed WaveRefusal recorded");
        serving.answer_failed_lane(&mut live, &err);
        drop(live);

        let mut wire = Vec::new();
        let _ = std::io::Read::read_to_end(&mut client, &mut wire);
        let wire_text = String::from_utf8_lossy(&wire);
        assert!(
            wire_text.contains("\"completion_tokens\":3"),
            "deferred SSE delta must carry sidecar usage count 3: {wire_text}"
        );
        assert!(
            wire_text.contains("error"),
            "terminal SSE error frame must be emitted: {wire_text}"
        );
        assert!(
            !cap_dir.join("failure-000002.json.gz").exists(),
            "answer_failed_lane must not duplicate the failure bundle"
        );
        let log_body = std::fs::read_to_string(&log_path).expect("read request-log.jsonl");
        let row: serde_json::Value =
            serde_json::from_str(log_body.trim()).expect("valid JSONL row");
        assert_eq!(
            row["failure_bundle"].as_str(),
            Some("failure-000001.json.gz"),
            "request-log.jsonl must preserve live.failure_bundle: {log_body}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression: when `apply_mtp_commit` fails in the commit tail for one
    /// row, the remaining `take_lanes` sidecars must return to their live
    /// lanes with the pre-round `limits.lag_tokens` (and pin) restored, not the
    /// `apply_commit_lag` values bound during this failed wave. An ABI-6 graph
    /// binds `Some(0)` while a fresh post-prefill lane admitted from its record
    /// carries `Some(1)`; leaking `Some(0)` into the remaining sidecars makes
    /// the next round expect the wrong draft cursor.
    #[test]
    fn commit_tail_rollback_restores_remaining_lanes_after_commit_error() {
        let mut group: Vec<Live> = (0..3)
            .map(|slot| {
                let (conn, _client) = crate::serve::tests::pair();
                let mut live = crate::serve::tests::test_live(conn);
                live.slot = slot;
                let (mut sidecar, _device) = crate::serve::tests::mtp_seam_lane(8, 7, 20, 16, 512);
                sidecar.limits.lag_tokens = Some(1);
                sidecar.force_width_one = slot == 1;
                live.mtp = Some(sidecar);
                live
            })
            .collect();
        let pinned: Vec<bool> = group
            .iter()
            .map(|live| live.mtp.as_ref().expect("sidecar").force_width_one)
            .collect();
        let saved_lags: Vec<Option<usize>> = group
            .iter()
            .map(|live| live.mtp.as_ref().expect("sidecar").limits.lag_tokens)
            .collect();

        // `take_lanes` moves every sidecar out; the wave then pins every row
        // and binds the graph's declared lag before launching.
        let mut lanes: Vec<crate::mtp_serve::ServingLane> = group
            .iter_mut()
            .map(|live| live.mtp.take().expect("sidecar"))
            .collect();
        for lane in &mut lanes {
            lane.force_width_one = true;
            lane.limits.lag_tokens = Some(0);
        }
        // Row 0 committed and already owns its sidecar; row 1's commit tail
        // fails, so rows 1 and 2 are the remaining lanes rolled back.
        group[0].mtp = Some(lanes.remove(0));
        restore_spec_wave_lanes(&mut group, 1, lanes.into_iter(), true, &pinned, &saved_lags);

        for (row, live) in group.iter().enumerate().skip(1) {
            let sidecar = live.mtp.as_ref().expect("remaining sidecar re-attached");
            assert_eq!(
                sidecar.limits.lag_tokens, saved_lags[row],
                "row {row} must restore its pre-round lag"
            );
            assert_eq!(
                sidecar.force_width_one, pinned[row],
                "row {row} must restore its pre-round pin"
            );
        }
        assert_eq!(
            group[0]
                .mtp
                .as_ref()
                .expect("committed row keeps its sidecar")
                .limits
                .lag_tokens,
            Some(0),
            "the committed row keeps the graph lag and is not rolled back"
        );
    }
}

#[cfg(test)]
mod spec_wave_lane_pin_tests {
    use super::*;

    /// Regression: a grouped round suppressed by the device retries at width
    /// one by setting `force_width_one` on the suppressed lanes. Once that
    /// retry commits (or leaves a lane idle), write-back must restore each
    /// lane's own pre-round pin even though the round was entered with
    /// `width_one == false`; otherwise the lane stays pinned to width one for
    /// every later boundary and drops out of packed cohorts.
    #[test]
    fn suppressed_retry_commit_and_idle_writeback_restore_unpinned_lanes() {
        let mut lanes: Vec<crate::mtp_serve::ServingLane> = [false, false, true]
            .into_iter()
            .map(|pinned| {
                let mut lane = crate::serve::tests::mtp_test_sidecar();
                lane.force_width_one = pinned;
                lane
            })
            .collect();
        let pinned: Vec<bool> = lanes.iter().map(|lane| lane.force_width_one).collect();
        assert_eq!(pinned, [false, false, true]);

        // The first packed launch is suppressed: every suppressed lane is
        // pinned to width one for the recovery round, while the already-pinned
        // lane keeps its own pin.
        for lane in &mut lanes[..2] {
            lane.force_width_one = true;
        }
        // The recovery round entered with `width_one == false`. Lane 0 commits
        // and lane 1 is left idle; both sidecars write back through the same
        // pin restoration.
        restore_spec_lane_pin(&mut lanes[0], &pinned, 0);
        lanes[1].skipped = lanes[1].skipped.saturating_add(1);
        restore_spec_lane_pin(&mut lanes[1], &pinned, 1);
        lanes[2].skipped = lanes[2].skipped.saturating_add(1);
        restore_spec_lane_pin(&mut lanes[2], &pinned, 2);

        assert_eq!(
            lanes
                .iter()
                .map(|lane| lane.force_width_one)
                .collect::<Vec<_>>(),
            pinned,
            "a suppressed-round retry must not leave committed or idle lanes pinned"
        );
        assert!(
            !lanes[0].width_one() && !lanes[1].width_one(),
            "recovered lanes must be packable at width > 1 on the next boundary"
        );
        assert!(lanes[2].width_one(), "a genuinely pinned lane stays pinned");
    }

    #[test]
    fn cohort_slot_index_matches_linear_position_across_all_tiers_and_extremes() {
        let cases: [(&str, Vec<i64>, Vec<i64>); 7] = [
            ("empty", vec![], vec![0, -1, i64::MIN, i64::MAX]),
            (
                "linear_with_dups",
                vec![7, 3, 7, -5, 100, 3],
                vec![-6, -5, 0, 3, 7, 100, 101, i64::MIN, i64::MAX],
            ),
            (
                "inline_dense",
                (0..64i64)
                    .map(|i| 10 + ((i * 7) % 500))
                    .chain([10, 509, 10])
                    .collect(),
                vec![i64::MIN, 9, 10, 11, 17, 250, 509, 510, 522, i64::MAX],
            ),
            (
                "inline_dense_i64_min_edge",
                (0..12i64).map(|i| i64::MIN + i * 40).collect(),
                vec![
                    i64::MIN,
                    i64::MIN + 1,
                    i64::MIN + 40,
                    i64::MIN + 440,
                    i64::MIN + 511,
                    i64::MIN + 512,
                    0,
                    i64::MAX,
                ],
            ),
            (
                "inline_dense_i64_max_edge",
                (0..12i64).map(|i| i64::MAX - i * 40).collect(),
                vec![
                    i64::MIN,
                    0,
                    i64::MAX - 512,
                    i64::MAX - 440,
                    i64::MAX - 40,
                    i64::MAX - 1,
                    i64::MAX,
                ],
            ),
            (
                "heap_dense",
                (0..128i64)
                    .map(|i| -100 + ((i * 53) % 4_000))
                    .chain([-100, 3_899, -100])
                    .collect(),
                vec![
                    i64::MIN,
                    -101,
                    -100,
                    -47,
                    0,
                    1_900,
                    3_899,
                    3_900,
                    10_000,
                    i64::MAX,
                ],
            ),
            (
                "sorted_sparse_with_sentinel",
                vec![i64::MIN, 0, 1, 2, 3, 4, 5, 6, 7, 8, i64::MAX, 5, i64::MIN],
                vec![
                    i64::MIN,
                    i64::MIN + 1,
                    -1,
                    0,
                    5,
                    8,
                    9,
                    i64::MAX - 1,
                    i64::MAX,
                ],
            ),
        ];

        for (name, keys, probes) in cases {
            let index = CohortSlotIndex::build(&keys);
            match name {
                "empty" | "linear_with_dups" => {
                    assert!(matches!(index, CohortSlotIndex::Linear(_)), "{name}")
                }
                "inline_dense" | "inline_dense_i64_min_edge" | "inline_dense_i64_max_edge" => {
                    assert!(
                        matches!(index, CohortSlotIndex::InlineDense { .. }),
                        "{name}"
                    )
                }
                "heap_dense" => {
                    assert!(matches!(index, CohortSlotIndex::HeapDense { .. }), "{name}")
                }
                "sorted_sparse_with_sentinel" => {
                    assert!(matches!(index, CohortSlotIndex::Sorted(_)), "{name}")
                }
                _ => unreachable!(),
            }
            for probe in probes {
                assert_eq!(
                    index.first_position(probe),
                    keys.iter().position(|&k| k == probe),
                    "case={name} probe={probe}"
                );
            }
            for &k in &keys {
                assert_eq!(
                    index.first_position(k),
                    keys.iter().position(|&x| x == k),
                    "case={name} member={k}"
                );
            }
        }
    }

    #[test]
    fn restore_cohort_group_matches_legacy_oracle_across_all_tiers_and_collisions() {
        fn legacy_restore(
            slots: &mut [Option<Live>],
            indices: &[usize],
            keys: &[i64],
            lanes: Vec<Live>,
        ) {
            for lane in lanes {
                let at = keys
                    .iter()
                    .position(|&slot| slot == lane.slot)
                    .filter(|&at| slots[indices[at]].is_none())
                    .or_else(|| indices.iter().position(|&index| slots[index].is_none()));
                if let Some(at) = at {
                    slots[indices[at]] = Some(lane);
                }
            }
        }

        fn make_lane(slot: i64, tag: u32) -> Live {
            let (conn, _client) = crate::serve::tests::deferred_pair();
            let mut live = crate::serve::tests::test_live(conn);
            live.slot = slot;
            live.steps = tag;
            live
        }

        let scenarios: [(&str, Vec<i64>, Vec<(i64, u32)>, Vec<usize>); 4] = [
            // Linear (<= 8): duplicates, unmatched, pre-occupied, and surplus lane.
            (
                "linear",
                vec![10, 20, 30, 20, 40],
                vec![(20, 1), (999, 2), (20, 3), (10, 4), (40, 5), (888, 6)],
                vec![2],
            ),
            // InlineDense (span <= 512): reversed survivors + collision + unmatched.
            (
                "inline_dense",
                (0..64i64).map(|i| 100 + i * 3).collect(),
                (0..64i64)
                    .rev()
                    .map(|i| {
                        let slot = if i % 11 == 0 {
                            9_999
                        } else if i % 13 == 0 {
                            100
                        } else {
                            100 + i * 3
                        };
                        (slot, i as u32 + 1)
                    })
                    .collect(),
                vec![0, 5, 31],
            ),
            // HeapDense (512 < span <= 8192).
            (
                "heap_dense",
                (0..96i64).map(|i| i * 40).collect(),
                (0..96i64)
                    .map(|i| {
                        let slot = if i % 17 == 0 {
                            -42
                        } else {
                            ((i * 29) % 96) * 40
                        };
                        (slot, i as u32 + 1)
                    })
                    .collect(),
                vec![1, 48, 95],
            ),
            // Sorted (sparse with i64::MIN sentinel + i64::MAX).
            (
                "sorted",
                (0..24i64)
                    .map(|i| match i {
                        0 => i64::MIN,
                        23 => i64::MAX,
                        _ => i * 100_000,
                    })
                    .collect(),
                vec![
                    (i64::MAX, 1),
                    (i64::MIN, 2),
                    (i64::MIN, 3),
                    (777, 4),
                    (500_000, 5),
                    (1_200_000, 6),
                ],
                vec![3, 12],
            ),
        ];

        for (name, keys, incoming, pre_occupied) in scenarios {
            // Interleave indices into a wider wave slot table (`index = 2 * pos + 1`).
            let indices: Vec<usize> = (0..keys.len()).map(|pos| pos * 2 + 1).collect();
            let total_slots = keys.len() * 2 + 2;
            let mut got_slots: Vec<Option<Live>> = (0..total_slots).map(|_| None).collect();
            let mut want_slots: Vec<Option<Live>> = (0..total_slots).map(|_| None).collect();
            for &pos in &pre_occupied {
                got_slots[indices[pos]] = Some(make_lane(keys[pos], 10_000 + pos as u32));
                want_slots[indices[pos]] = Some(make_lane(keys[pos], 10_000 + pos as u32));
            }
            let got_lanes: Vec<Live> = incoming
                .iter()
                .map(|&(slot, tag)| make_lane(slot, tag))
                .collect();
            let want_lanes: Vec<Live> = incoming
                .iter()
                .map(|&(slot, tag)| make_lane(slot, tag))
                .collect();

            restore_cohort_group(&mut got_slots, &indices, &keys, got_lanes);
            legacy_restore(&mut want_slots, &indices, &keys, want_lanes);

            let got_sig: Vec<Option<(i64, u32)>> = got_slots
                .iter()
                .map(|o| o.as_ref().map(|l| (l.slot, l.steps)))
                .collect();
            let want_sig: Vec<Option<(i64, u32)>> = want_slots
                .iter()
                .map(|o| o.as_ref().map(|l| (l.slot, l.steps)))
                .collect();
            assert_eq!(
                got_sig, want_sig,
                "restore_cohort_group mismatch for {name}"
            );
        }
    }
}
