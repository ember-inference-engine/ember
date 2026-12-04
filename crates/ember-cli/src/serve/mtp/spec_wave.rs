//! The boundary's cohort, legacy and speculative-wave round plans and
//! their decode entry points; moved out of `mtp.rs` unchanged.
use super::*;
use std::borrow::Cow;

/// Remove finished (`is_done(item)`) items from `items` in place and return
/// them, preserving relative order in both vectors.
///
/// On the steady-state decode path where no lane finished this round, avoids
/// moving every `Live` struct into a freshly allocated survivor vector.
fn partition_done_in_place_by<T>(items: &mut Vec<T>, is_done: impl Fn(&T) -> bool) -> Vec<T> {
    if !items.iter().any(&is_done) {
        return Vec::new();
    }
    let done_count = items.iter().filter(|item| is_done(item)).count();
    let mut done = Vec::with_capacity(done_count);
    let mut keep = Vec::with_capacity(items.len().saturating_sub(done_count));
    for item in std::mem::take(items) {
        if is_done(&item) {
            done.push(item);
        } else {
            keep.push(item);
        }
    }
    *items = keep;
    done
}

fn partition_done_in_place(live: &mut Vec<Live>) -> Vec<Live> {
    partition_done_in_place_by(live, |lane| lane.done)
}

impl Serving {
    /// What this multi-lane boundary runs under the cohort mask.
    ///
    /// The mask itself is chosen by [`crate::mtp_serve::SpeculativeCatalog::plan_with_costs`]
    /// (ported in `mtp_cohort`): the graph's own `batch` bounds the cohort, the
    /// per-lane forecast bounds each ceiling, and a lane outside the mask is not
    /// submitted. This method applies the price guard: the packed plan's
    /// expected tokens per measured microsecond must beat the step it would
    /// replace. That step is `speculative{B}x1`: width one runs no draft
    /// but still absorbs the MTP feedback, so every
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
    /// Below that floor it is the measured-window rule, run by the leader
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
        // Record which cover ran: an unpriced plan is the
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
            let keys: Vec<i64> = indices
                .iter()
                .map(|&index| slots[index].as_ref().map_or(i64::MIN, |lane| lane.slot))
                .collect();
            let mut group_lanes: Vec<Live> = Vec::with_capacity(indices.len());
            for &index in indices {
                if let Some(lane) = slots[index].take() {
                    group_lanes.push(lane);
                }
            }
            if group_lanes.len() != indices.len() {
                restore_cohort_group(&mut slots, indices, &keys, group_lanes);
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
                            &keys,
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
                            restore_cohort_group(&mut slots, indices, &keys, group_lanes);
                            *live = slots.into_iter().flatten().collect();
                            live.append(&mut done);
                            return Err(error);
                        }
                    }
                    let mut unmatched = Vec::new();
                    for lane in std::mem::take(&mut group_lanes) {
                        match keys.iter().position(|&slot| slot == lane.slot) {
                            Some(at) => slots[indices[at]] = Some(lane),
                            None => unmatched.push(lane),
                        }
                    }
                    if !unmatched.is_empty() {
                        // A later group may already have committed lanes. Put
                        // the unmatched survivors and every earlier group's
                        // finished lanes back into the wave so the abort
                        // answers them; never drop a held lane on this path.
                        restore_cohort_group(&mut slots, indices, &keys, unmatched);
                        *live = slots.into_iter().flatten().collect();
                        live.append(&mut done);
                        anyhow::bail!("a dense cohort survivor lost its slot");
                    }
                }
                CohortKind::Packed | CohortKind::WidthOne => {
                    let Some(exact) = group.spec.as_ref() else {
                        // `matches` proved a speculative group carries its
                        // plan; if that invariant is ever broken, keep the
                        // group and every earlier group's commits in the wave
                        // so the abort can answer them.
                        restore_cohort_group(&mut slots, indices, &keys, group_lanes);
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
                            restore_cohort_group(&mut slots, indices, &keys, group_lanes);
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
        let mut keep = Vec::new();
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
            let indices: Vec<usize> = positions.iter().map(|&position| active[position]).collect();
            let mut group: Vec<Live> = Vec::with_capacity(indices.len());
            for &index in &indices {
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
        let mut keep = Vec::new();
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

    /// Whether this boot reads the repeat-logits snapshot after a commit.
    /// A CPU replay has no session and gathers nothing.
    pub(in crate::serve) fn gathers_repeat_logits(&self) -> bool {
        self.s.session.as_ref().is_some_and(|session| {
            session
                .logits_gather
                .as_ref()
                .is_some_and(|buffers| buffers.repeat.is_some())
        })
    }

    /// Emit one committed single-lane round's repeat-logits trace.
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
            &lane.chunk.id,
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
        // The record row is the physical request slot the launch wrote through
        // `row_slot_ids`; a compact submission position is not a row when the
        // wave has a hole.
        const INLINE_GROUP: usize = 32;
        let mut slots_stack = [0usize; INLINE_GROUP];
        let slots_heap: Vec<usize>;
        let slots: &[usize] = if group.len() <= INLINE_GROUP {
            for (dst, lane) in slots_stack.iter_mut().zip(group.iter()) {
                *dst = usize::try_from(lane.slot)
                    .with_context(|| format!("speculative lane has negative slot {}", lane.slot))?;
            }
            &slots_stack[..group.len()]
        } else {
            slots_heap = group
                .iter()
                .map(|lane| {
                    usize::try_from(lane.slot).with_context(|| {
                        format!("speculative lane has negative slot {}", lane.slot)
                    })
                })
                .collect::<Result<_>>()?;
            &slots_heap
        };
        let policy = self.mtp_policy;
        let want_feedback = self.needs_spec_feedback() || exact.is_none();
        // When neither the window successor (`stage_next`), the planner ledger,
        // nor any deferred streaming publication will inspect `group[i].mtp`
        // during the launch (and no lane needs cold-round forecast seeding),
        // take ownership of each `ServingLane` directly instead of cloning its
        // `AcceptanceProfile`s and dropping the old copy at write-back.
        let preserve_stop_presence = stage_next || crate::planner_ledger::enabled();
        let take_lanes = !preserve_stop_presence
            && !group.iter().any(|live| {
                live.sink.owes_publication()
                    || live
                        .mtp
                        .as_ref()
                        .is_some_and(|sidecar| want_feedback && sidecar.forecast.rounds() == 0)
            });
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
        let mut pinned_stack = [false; INLINE_GROUP];
        let pinned_heap: Vec<bool>;
        let pinned: &[bool] = if lanes.len() <= INLINE_GROUP {
            for (dst, lane) in pinned_stack.iter_mut().zip(lanes.iter()) {
                *dst = lane.force_width_one;
            }
            &pinned_stack[..lanes.len()]
        } else {
            pinned_heap = lanes.iter().map(|lane| lane.force_width_one).collect();
            &pinned_heap
        };
        let mut lags_stack = [None::<usize>; INLINE_GROUP];
        let lags_heap: Vec<Option<usize>>;
        let saved_lags: &[Option<usize>] = if !take_lanes {
            &[]
        } else if lanes.len() <= INLINE_GROUP {
            for (dst, lane) in lags_stack.iter_mut().zip(lanes.iter()) {
                *dst = lane.limits.lag_tokens;
            }
            &lags_stack[..lanes.len()]
        } else {
            lags_heap = lanes.iter().map(|lane| lane.limits.lag_tokens).collect();
            &lags_heap
        };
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
        let (commits, timings) = loop {
            let split_seed = if self.mtp_split_enabled && !width_one {
                let catalog = self
                    .mtp_catalog
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("a speculative group has no MTP catalog"))?;
                match exact_plan {
                    Some(plan) => {
                        self.split_round_graphs(catalog, plan)
                            .map(|(proposal, verifiers)| {
                                let execution_rows = catalog.execution_rows_for(&proposal);
                                (proposal, verifiers, Cow::Borrowed(plan), execution_rows)
                            })
                    }
                    None => catalog
                        .plan_with_costs(
                            &lanes,
                            &policy,
                            costs.get_or_insert_with(|| self.serial_round_costs()),
                        )
                        .ok()
                        .and_then(|plan| {
                            self.split_round_graphs(catalog, &plan)
                                .map(|(proposal, verifiers)| {
                                    let execution_rows = catalog.execution_rows_for(&proposal);
                                    (proposal, verifiers, Cow::Owned(plan), execution_rows)
                                })
                        }),
                }
            } else {
                None
            };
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
                            &verifiers,
                            seed_plan,
                            wave_lanes,
                            group,
                            trace_step,
                            execution_rows,
                            want_feedback,
                            table_buf,
                            pending_buf,
                        )?;
                        launch_frame = frame;
                        Ok((layout, frame, executed_plan))
                    },
                )
                .map(|(commits, timings, executed_plan)| {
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
                    if take_lanes {
                        for (row, (live, mut lane)) in group.iter_mut().zip(lanes).enumerate() {
                            lane.force_width_one = pinned[row];
                            lane.limits.lag_tokens = saved_lags[row];
                            live.mtp = Some(lane);
                        }
                    } else {
                        for (live, lane) in group.iter_mut().zip(lanes.iter_mut()) {
                            if let Some(target) = live.mtp.as_mut() {
                                target.restore_moved_text(lane);
                            }
                        }
                    }
                    let _ = executor_ledger::fail_attempt(self.submission, "round_error");
                    return Err(error);
                }
            };
            self.acct_carve(RoundSpan::Commit, timings.commit_us.saturating_mul(1_000));
            if !retried {
                if let Some(refused) = crate::mtp_batch::suppressed_retry(&commits) {
                    if exact_plan.is_some() {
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
                        if take_lanes {
                            for (row, (live, mut lane)) in group.iter_mut().zip(lanes).enumerate() {
                                lane.force_width_one = pinned[row];
                                lane.limits.lag_tokens = saved_lags[row];
                                live.mtp = Some(lane);
                            }
                        } else {
                            for (live, lane) in group.iter_mut().zip(lanes.iter_mut()) {
                                if let Some(target) = live.mtp.as_mut() {
                                    target.restore_moved_text(lane);
                                }
                            }
                        }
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
            match self
                .wave_ahead
                .read_confidence_into_buf(&self.s, launch_frame, launch_drafts)
            {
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
            match self
                .wave_ahead
                .read_survival_into_buf(&self.s, launch_frame)
            {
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
        // The repeat-logits snapshot is collected here and emitted after the
        // round's cost sample: its host readback must not be priced into the
        // width controller the diagnostic is meant to observe. The snapshot
        // is read before the next launch, so deferring it inside this
        // boundary cannot see another round's rows.
        let repeat_trace =
            self.repeat_logits_candidate(&graph_name, group.len(), &launch_submitted);
        // Per-round totals, never cumulative text lengths: `published_tokens`
        // is the lane's whole context and made `tok_per_s` grow with the
        // answer.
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
        let mut sub_inline = [None::<usize>; 64];
        let mut sub_heap = if n_commits > sub_inline.len() {
            vec![None::<usize>; n_commits]
        } else {
            Vec::new()
        };
        let row_to_submission: &mut [Option<usize>] = if n_commits <= sub_inline.len() {
            &mut sub_inline[..n_commits]
        } else {
            sub_heap.as_mut_slice()
        };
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
                    let generated_before = generated_after
                        .saturating_sub(u32::try_from(outcome.round_tokens).unwrap_or(u32::MAX));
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
                    if width_one {
                        lane.force_width_one = pinned[row];
                    }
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
                    let applied = self.apply_mtp_commit(
                        &mut group[row],
                        outcome,
                        trace_step,
                        &graph_name,
                        true,
                    );
                    self.acct(span);
                    if let Err(error) = applied {
                        if take_lanes {
                            for (offset, mut rem_lane) in lanes_iter.enumerate() {
                                let rem_row = row + 1 + offset;
                                if width_one {
                                    rem_lane.force_width_one = pinned[rem_row];
                                }
                                group[rem_row].mtp = Some(rem_lane);
                            }
                        } else {
                            for (offset, mut rem_lane) in lanes_iter.enumerate() {
                                if let Some(target) = group[row + 1 + offset].mtp.as_mut() {
                                    target.restore_moved_text(&mut rem_lane);
                                }
                            }
                        }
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
                    if width_one {
                        lane.force_width_one = pinned[row];
                    }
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
                    group[row].failure = Some(anyhow::Error::new(refusal.clone()));
                    group[row].stopped = true;
                    group[row].done = true;
                    // Drop the sidecar: the request is finished, so a later
                    // request reusing this physical slot must build a fresh
                    // lane from its own admission, never this one.
                    group[row].mtp = None;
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

        // All done: drains cleanly into `done`.
        for lane in &mut live {
            lane.1 = true;
        }
        let done = partition_done_in_place_by(&mut live, |lane| lane.1);
        assert!(live.is_empty());
        assert_eq!(done.iter().map(|l| l.0).collect::<Vec<_>>(), vec![0, 2]);
    }
}
