//! MTP prefill, `run_mtp` and the speculative wave/groups; moved out of `serve.rs` unchanged (wave 0).
use super::*;
use crate::mtp_serve::{RoundPlan, VerificationPolicy};

mod c4;
mod dense_groups;
pub(crate) mod executor_ledger;
mod legacy;
pub(crate) mod packed_mask;
mod prefill_stage;
mod refused_transfer;
mod select_trace;
mod spec_stage;
mod spec_wave;
pub(crate) mod split_stage;
mod wave_input;
mod wave_read;
pub(crate) mod wave_upload;
pub(crate) mod wide_successor;
pub(crate) mod width_one_cover;
use legacy::LegacyDecision;
pub(crate) use legacy::{LegacyKind, LegacyRound};
pub(crate) use prefill_stage::MtpMedia;
#[cfg(test)]
pub(crate) use wave_read::read_spec_wave;
pub(crate) use wave_read::{AheadReads, WaveAhead};

/// The staged path reached a boundary with neither a usable successor nor a
/// plan-carried round. It is not a request failure: the lane is put back and
/// [`Serving::decode_spec_wave`] runs the grouped serial round, which plans
/// from the installed world table. The typed error only carries the fallback
/// across the two calls; no client sees it.
#[derive(Debug)]
struct SpecRoundMissing;

impl std::fmt::Display for SpecRoundMissing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the world plan named no speculative round; the grouped path plans one")
    }
}

impl std::error::Error for SpecRoundMissing {}

/// What a boundary does with the successor the previous round staged.
///
/// The decision is made once from facts both sides can see: the staged round's
/// lane cover, its ceiling, its boot probe, and whether it is the round this
/// boundary's plan names. [`Self::Launch`] is the steady path and issues no
/// host wait on the staging stream; [`Self::Fence`] is the demotion edge (a
/// dense step, a lane that moved, a boundary that chose another round) and
/// orders the device instead of blocking the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StagedBoundary {
    /// The staged successor is this boundary's round: launch it.
    Launch,
    /// The staged successor must not launch: fence it before any other launch.
    Fence,
}

/// What a multi-lane boundary runs under the cohort mask
/// ([`Serving::cohort_step`]).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CohortStep {
    /// Main's `decodeN`; `demote_dense_wave` then drops every sidecar.
    Dense,
    /// The cohort-mask packed round (`packed-speculative{B}x{W}`).
    Packed,
    /// The reference's `speculative{B}x1`: one token per lane, no draft
    /// verified, and the MTP feedback absorbed so every sidecar stays current.
    WidthOne,
}

/// The first live-lane count at which a boundary runs the leader-priced
/// complete [`CohortPlan`] (`StepPlan::wide_round`) under the default
/// four-lane cap. Below it the leader runs the historical measured cohort-mask
/// rule ([`Serving::cohort_step`]) and carries its exact full-live `RoundPlan`
/// in `StepPlan::legacy_round`; the rule is not executed on a follower.
/// The shared selector definition; the serving module keeps the original
/// name visible here for the historical floor and receipts.
pub(crate) use crate::mtp_serve::COHORT_PLAN_MIN_LANES;

/// The first live-lane count that prices a wide boundary when the verified
/// wide family raised the cap. Lanes five through seven leave the historical
/// `< 8` partial-mask rule. The narrow path stays on [`COHORT_PLAN_MIN_LANES`]'s
/// rule unless the four-lane policy independently admits the wave.
pub(crate) const WIDE_COHORT_PLAN_MIN_LANES: usize = 5;

/// The leader's wide-planning floor for this boot's mask cap and family.
///
/// Only the wide family with a package cap above four moves the floor to five;
/// a numeric cap alone keeps the historical eight-lane boundary.
pub(crate) const fn cohort_plan_min_lanes(mask_limit: usize, wide_cohort: bool) -> usize {
    if wide_cohort && mask_limit > crate::mtp_cohort::DEFAULT_COHORT_MASK_LIMIT {
        WIDE_COHORT_PLAN_MIN_LANES
    } else {
        COHORT_PLAN_MIN_LANES
    }
}

/// One launch in a wide boundary: a true dense cohort, or one speculative
/// round with the exact graph and lengths the leader priced.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CohortGroup {
    pub(crate) kind: CohortKind,
    /// Positions in [`CohortPlan::lanes`], ascending admission order.
    pub(crate) lanes: Vec<usize>,
    /// The exact executable round for a speculative group, with lengths
    /// indexed by this group's ascending lane positions. `None` only for
    /// [`CohortKind::Dense`].
    pub(crate) spec: Option<RoundPlan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CohortKind {
    /// A real dense step; the executor demotes every sidecar in the group.
    Dense,
    /// A packed speculative round (`packed-speculative{B}x{W}`).
    Packed,
    /// The reference's `speculative{B}x1`: one token per lane, sidecars kept.
    WidthOne,
}

/// The lane identity a wide plan was priced for. A plan may only execute on
/// the same physical request rows and generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CohortLane {
    pub(crate) slot: i64,
    pub(crate) generation: i64,
    pub(crate) speculable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PricingTrace {
    pub changed: bool,
    pub factor_bins: [u16; 5],
    pub calibration: crate::mtp_serve::crowded::FactorCounts,
}

/// The complete shape partition of one wide boundary, decided once by the
/// leader's world plan and executed verbatim by every rank.
///
/// Every live lane appears in exactly one group. A speculative group keeps its
/// sidecar; a dense group deliberately demotes the sidecars it names and is
/// executed only by the true dense path. The executor never re-prices the
/// selected graph: [`Self::matches`] only proves the carried plan is still
/// legal for the post-retirement lane set, ceiling and shape.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CohortPlan {
    pub(crate) lanes: Vec<CohortLane>,
    /// Execution order, as the pure planner emits it: dense groups first, then
    /// packed, then width-one.
    pub(crate) groups: Vec<CohortGroup>,
    /// True when the leader's pure planner priced this complete partition;
    /// false for the shared deterministic safety cover. The historical narrow
    /// partial-mask round is a separate `StepPlan::legacy_round`, never a
    /// `CohortPlan`. Only a priced plan that ran every group as carried is the
    /// wide dispatch the receipt names.
    pub(crate) priced: bool,
    pub(crate) pricing_trace: Option<PricingTrace>,
    /// Priced in the previous device window; counted only if this plan executes.
    pub(crate) device_window: bool,
}

impl CohortPlan {
    /// Whether the carried plan is still the plan this boundary may execute.
    ///
    /// Checks the ordered lane identity (physical slot and request
    /// generation), that no lane finished, and every speculative group's graph
    /// and per-lane lengths against the **current** sidecar ceiling. A changed
    /// lane set, a spent budget/context slot or a different graph is a fresh
    /// decision's job: the executor never re-plans and never substitutes a
    /// width-one step for the selected shape.
    pub(crate) fn matches(&self, live: &[Live]) -> bool {
        if self.lanes.len() != live.len() || self.groups.is_empty() {
            return false;
        }
        for (planned, lane) in self.lanes.iter().zip(live) {
            if lane.done
                || lane.slot != planned.slot
                || cohort_generation(lane) != planned.generation
                || planned.speculable != lane.mtp.is_some()
            {
                return false;
            }
        }
        let n = live.len();
        if n <= crate::mtp_cohort::LaneMask::CAPACITY {
            let mut seen = crate::mtp_cohort::LaneMask::EMPTY;
            for group in &self.groups {
                if group.lanes.is_empty() {
                    return false;
                }
                let mut previous = None;
                for &position in &group.lanes {
                    if position >= n || seen.contains(position) {
                        return false;
                    }
                    if previous.is_some_and(|last| position <= last) {
                        return false;
                    }
                    previous = Some(position);
                    seen.set(position);
                }
                match (group.kind, group.spec.as_ref()) {
                    (CohortKind::Dense, None) => {
                        // Dense steps one token per lane; the executor demotes any
                        // sidecar this group names, so a lane's arm is not re-read.
                    }
                    (CohortKind::Packed | CohortKind::WidthOne, Some(plan)) => {
                        if !cohort_spec_group_legal(group.kind, &group.lanes, plan, live) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            return seen == crate::mtp_cohort::LaneMask::all(n);
        }
        let mut seen = vec![false; n];
        for group in &self.groups {
            if group.lanes.is_empty() {
                return false;
            }
            let mut previous = None;
            for &position in &group.lanes {
                if position >= n || seen[position] {
                    return false;
                }
                if previous.is_some_and(|last| position <= last) {
                    return false;
                }
                previous = Some(position);
                seen[position] = true;
            }
            match (group.kind, group.spec.as_ref()) {
                (CohortKind::Dense, None) => {
                    // Dense steps one token per lane; the executor demotes any
                    // sidecar this group names, so a lane's arm is not re-read.
                }
                (CohortKind::Packed | CohortKind::WidthOne, Some(plan)) => {
                    if !cohort_spec_group_legal(group.kind, &group.lanes, plan, live) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        seen.iter().all(|covered| *covered)
    }
}

/// One lane's request generation. A speculative lane's sidecar carries the
/// generation its state row was written with; a dense lane's admission resume
/// carries the same value.
pub(crate) fn cohort_generation(lane: &Live) -> i64 {
    lane.mtp
        .as_ref()
        .map_or(lane.resume.generation, |sidecar| sidecar.lane.generation)
}

/// The executable identity of every live lane in admission order. A wide plan
/// and its dense fallback describe the same ordered rows.
pub(crate) fn cohort_lanes(live: &[Live]) -> Vec<CohortLane> {
    live.iter()
        .map(|lane| CohortLane {
            slot: lane.slot,
            generation: cohort_generation(lane),
            speculable: lane.mtp.is_some(),
        })
        .collect()
}

/// Whether one speculative group's carried round still fits the current lane
/// state. `live` is the whole wave; `lanes` are positions in it.
fn cohort_spec_group_legal(
    kind: CohortKind,
    lanes: &[usize],
    plan: &RoundPlan,
    live: &[Live],
) -> bool {
    let graph = plan.named.graph;
    let kind_ok = match kind {
        CohortKind::WidthOne => graph.width == 1 && graph.batch >= lanes.len(),
        CohortKind::Packed => graph.width > 1 && graph.batch >= lanes.len(),
        CohortKind::Dense => false,
    };
    if !kind_ok || plan.lengths.len() != lanes.len() || plan.submitted.len() != lanes.len() {
        return false;
    }
    for (row, submitted) in plan.submitted.iter().enumerate() {
        if *submitted != row {
            return false;
        }
    }
    let mut total = 0usize;
    for (row, &position) in lanes.iter().enumerate() {
        let Some(length) = plan.lengths[row] else {
            return false;
        };
        let Some(lane) = live.get(position) else {
            return false;
        };
        let Some(sidecar) = lane.mtp.as_ref() else {
            return false;
        };
        if length == 0 || length > graph.lane_limit() {
            return false;
        }
        let ceiling = ember_core::mtp::lane_ceiling(&sidecar.lane, &sidecar.limits, &graph);
        if length > ceiling {
            return false;
        }
        // A grammar, suppressed retry, or forced width-one lane keeps the
        // width-one graph; host-stop lanes speculate at full width.
        if (sidecar.width_one() && length != 1) || (sidecar.width_one_graph() && graph.width != 1) {
            return false;
        }
        if kind == CohortKind::WidthOne && length != 1 {
            return false;
        }
        total = match total.checked_add(length) {
            Some(total) => total,
            None => return false,
        };
    }
    total == plan.total_rows && (plan.named.device_prefix || total <= graph.packed)
}

/// The per-lane ceiling the pure planner prices from: the lane's legal
/// transition before any shape's width/packed cap is applied.
pub(crate) fn cohort_lane_ceiling(lane: &Live, policy: &VerificationPolicy) -> usize {
    let Some(sidecar) = lane.mtp.as_ref() else {
        // A dense lane only has to carry one target token; the dense group is
        // never a speculative prefix.
        return usize::from(!lane.done);
    };
    let remaining = sidecar.lane.remaining(&sidecar.limits);
    let by_context = sidecar
        .limits
        .context_tokens
        .saturating_sub(sidecar.lane.consumed);
    let ceiling = remaining
        .min(by_context)
        .min(policy.draft_tokens.saturating_add(1));
    if sidecar.width_one() {
        ceiling.min(1)
    } else {
        ceiling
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

/// Demote exactly the lanes a priced dense group names, then run the true
/// dense path.
///
/// [`demote_dense_wave`] deliberately leaves a **lone** sidecar lane on its
/// speculative arm (the one-lane C1 arm). This executor is the other case: the
/// world priced that lane dense, so its sidecar must go before the dense
/// commits advance `steps`; leaving it would let a later round restore state
/// from before the dense tokens. The group's size is not always ≥ 2 (a dense
/// complement can be one measured lane), so the single-lane transition is
/// spelled out here.
pub(super) fn demote_cohort_dense(lanes: &mut [Live]) {
    if let [lane] = lanes {
        if lane.mtp.is_some() {
            let committed = super::lane_committed_tokens(lane);
            lane.mtp = None;
            lane.steps = u32::try_from(committed).unwrap_or(u32::MAX);
        }
        return;
    }
    super::demote_dense_wave(lanes);
}

impl Serving {
    /// Fetch the Engram rows the previous launch asked for before a speculative
    /// round. MTP needs the handshake: the captured operation reads `width` rows
    /// per lane from these planes.
    pub(crate) fn mtp_fetch_ple(&mut self, width: usize) -> Result<()> {
        let Some(table) = self.table.as_mut() else {
            return Ok(());
        };
        let rows = crate::session::serve_ple_rows(&mut self.s, table, width)
            .context("fetching speculative Engram rows")?;
        if super::trace_ple_enabled() {
            serve_out!("[    OK    ] Ple.     MTP fetched {rows} row(s) for width {width}");
        }
        Ok(())
    }

    /// Run the publisher's prefill ladder for one MTP lane up to its admission
    /// record, without launching a speculative round.
    ///
    /// `window` is the lane's already-validated page window; `slot` is the
    /// request row this lane stages (its completion row), and `state_slot` is
    /// the physical state row. The returned launch count is the prefill prefix
    /// of the request's submission sequence. No token is published to a sink:
    /// the caller either runs the single-request round loop (`run_mtp`) or
    /// stores the lane as a batch sidecar.
    ///
    /// `bypass_cache` is the request-level cache bypass: a refused restore that
    /// re-plans as a full prefill must stage no store-boundary snapshot either.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mtp_prefill_lane(
        &mut self,
        media: MtpMedia<'_>,
        ids: &[u32],
        budget: u32,
        resume: crate::contract_stage::Resume,
        window: &[i32],
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        host_stop: bool,
        mask: Option<&packed_mask::MaskLane>,
        store_boundary: usize,
        bypass_cache: bool,
        session_boundary: usize,
        exact_end_ok: bool,
        shared_head: bool,
        mut prof: Option<&mut crate::profile::Profile>,
    ) -> Result<MtpPrefill> {
        let t_stage = std::time::Instant::now();
        let mut state = self.stage_mtp_request(
            media,
            ids,
            budget,
            resume,
            window,
            slot,
            state_slot,
            execution_rows,
            sampling,
            policy,
            host_stop,
            store_boundary,
        )?;
        if let Some(profile) = prof.as_deref_mut() {
            profile.add("mtp_prefill_stage", t_stage.elapsed().as_micros() as u64);
        }
        // Admission: arm window 0 before the ladder's `init`/`restore` rung,
        // the same arm `prefill_begin` takes for the dense and batch MTP
        // ladders. This single-request path drains the ladder in this call, so
        // the staged frame is the immediately next Engram launch.
        self.prefetch_first_engram_rung(
            ids,
            &state.reports,
            state.whole_ladder,
            &mut state.prearmed,
        )?;
        let mut pending: Option<super::prefill::pipeline::PendingMtpRung> = None;
        while state.next < state.reports.len() {
            // The single-request/unplanned ladder has no planner that could
            // retire it while its peers continue: a read fault stays terminal.
            let mode = super::prefill::pipeline::SliceTurnPlan::whole_ladder(state.whole_ladder);
            let deferred = self.advance_mtp_rung_pipelined(
                &mut state,
                ids,
                window,
                sampling,
                ReadFaultPolicy::Fatal,
                true,
                mask,
                prof.as_deref_mut(),
                &mut pending,
                None,
                mode,
            )?;
            if deferred {
                continue;
            }
            let Some(refusal) = state.refusal.take() else {
                continue;
            };
            debug_assert!(
                pending.is_none(),
                "state-transfer rung must drain synchronously before refusal handling"
            );
            state = self.mtp_refuse_single_transfer(
                &state,
                refusal,
                ids,
                budget,
                window,
                slot,
                state_slot,
                execution_rows,
                sampling,
                policy,
                host_stop,
                bypass_cache,
                session_boundary,
                exact_end_ok,
                shared_head,
            )?;
        }
        debug_assert!(
            pending.is_none(),
            "final MTP prefill rung must drain synchronously"
        );
        self.finish_mtp_lane(&state)
    }

    /// Stage an MTP publisher ladder without launching it.
    ///
    /// The caller either drains it immediately (`mtp_prefill_lane`, the wave
    /// and single-request paths) or stores it on a joining lane for the step
    /// plan (`prepare_mtp_lane`). Staging is host-only: no device write and no
    /// launch happens here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_mtp_lane(
        &mut self,
        ids: &[u32],
        budget: u32,
        resume: crate::contract_stage::Resume,
        window: &[i32],
        slot: i64,
        state_slot: i64,
        execution_rows: u64,
        sampling: &ember_core::stage::Sampling,
        policy: EosPolicy,
        host_stop: bool,
        store_boundary: usize,
        cohort: usize,
    ) -> Result<MtpPrefillState> {
        // A hit starts from the restore rung; a fresh request that may store a
        // prefix uses the same ladder with init and a snapshot at the page
        // boundary the finalizer will advertise. A fresh request that cannot
        // store launches no snapshot: nothing could restore the row it writes
        // (`contract_stage::mtp_prefill_ladder`).
        let split = self.prefill_split;
        let (contracts, plan, _, cache) = self.contract_stage_parts();
        let (names, windows) = crate::contract_stage::mtp_prefill_ladder_cached(
            cache,
            contracts,
            plan,
            ids.len(),
            resume.prefix_len,
            store_boundary,
            split,
        )?;
        let state = self.stage_mtp_ladder(
            &names,
            &windows,
            MtpMedia::TEXT,
            ids,
            budget,
            resume,
            window,
            slot,
            state_slot,
            execution_rows,
            sampling,
            policy,
            host_stop,
            cohort,
        )?;
        // The closing-rung counters (`ember_mtp_prefill_*`): a turn that
        // checkpoints its exact prompt end (`--exact-continue`) takes none.
        self.metrics.mtp_prefill_ladders += 1;
        if crate::contract_stage::mtp_ladder_closes_after_snapshot_cached(
            self.dense_resident.contract_cache(),
            &self.contracts,
            &names,
        ) {
            self.metrics.mtp_prefill_closing_rungs += 1;
        }
        Ok(state)
    }

    /// Launch and drain one staged rung, optionally deferring non-sampling,
    /// non-state-transfer whole-ladder chunks via depth-2 event-fenced
    /// pipelining (`serve/prefill/pipeline.rs`).
    ///
    /// Returns `Ok(true)` when rung `k` was deferred into `*pending` (caller
    /// advances immediately to `k + 1` with zero `cuStreamSynchronize`), or
    /// `Ok(false)` when rung `k` drained synchronously (`pending` is `None`).
    #[allow(clippy::too_many_arguments)]
    fn mtp_prefill_launch_step(
        &mut self,
        state: &mut MtpPrefillState,
        ids: &[u32],
        pages: &[i32],
        sampling: &ember_core::stage::Sampling,
        accept_admission: bool,
        mut prof: Option<&mut crate::profile::Profile>,
        pending: &mut Option<super::prefill::pipeline::PendingMtpRung>,
        rung_began: Option<std::time::Instant>,
        mode: super::prefill::pipeline::SliceTurnPlan,
    ) -> Result<bool> {
        #[cfg(test)]
        if self.scripted.is_some() {
            debug_assert!(pending.is_none());
            if let Some(report) = state.reports.get(state.next) {
                let (v_restore, v_snapshot) = state.virtual_transfers.resolve_for_graph(
                    &self.contracts.model.graphs,
                    &report.graph,
                    report.boundary,
                );
                if let Some((vsrc, xfer)) = v_restore {
                    self.enqueue_virtual_overflow_restore(vsrc, xfer)?;
                }
                if self.is_dp_ep_world() {
                    self.launch(0, &report.graph)?;
                }
                if let Some((vdst, xfer)) = v_snapshot {
                    self.enqueue_virtual_overflow_snapshot(vdst, xfer)?;
                }
                self.metrics
                    .phase
                    .live_tokens()
                    .record_prefill(report.prompt_end.saturating_sub(report.prompt_start) as u64);
            }
            return Ok(false);
        }
        // Keep the peers' plan board alive across long multi-chunk ladders.
        self.note_plan_progress();
        // The tail syncs the stream (or defers to `end_event` under depth-2
        // pipelining); the round trace charges the rung to the gap.
        let launch_began = std::time::Instant::now();
        let k = state.next;
        let Some(report) = state.reports.get(k) else {
            return Ok(false);
        };
        let graph = report.graph.clone();
        let sequence = report.sequence;
        let prompt_start = report.prompt_start;
        let prompt_end = report.prompt_end;
        let report_sample = report.sample;
        let tokens_span = prompt_end.saturating_sub(prompt_start);
        let report_frame = report.frame;
        let report_boundary = report.boundary;
        let (virtual_restore, virtual_snapshot) = state.virtual_transfers.resolve_for_graph(
            &self.contracts.model.graphs,
            &graph,
            report_boundary,
        );
        let record = Some((report_frame, state.slot));
        if let Some((vsrc, xfer)) = virtual_restore {
            if let Err(error) = self.enqueue_virtual_overflow_restore(vsrc, xfer) {
                self.abort_pending_mtp_rung(pending.take(), state, false);
                return Err(error);
            }
        }
        let profile_prefill = super::profile_prefill_enabled();
        let pref_stage = profile_prefill.then(std::time::Instant::now);
        let t_stage = std::time::Instant::now();
        let frame_us = 0u64;
        let state_override = matches!(
            graph.as_str(),
            graph if graph.starts_with("init")
                || graph.starts_with("restore")
                || graph.starts_with("snapshot")
        )
        .then(|| state_word_override(&self.s, &graph))
        .flatten();
        let pref_copy = pref_stage.map(|_| std::time::Instant::now());
        let page_table = match state.pending_page_table(pages) {
            Ok(row) => row,
            Err(error) => {
                self.abort_pending_mtp_rung(pending.take(), state, false);
                return Err(error);
            }
        };
        if let Err(error) = self.enqueue_mtp_prefill_rung_direct_or_frame(
            state,
            k,
            ids,
            pages,
            sampling,
            page_table,
            state_override,
            "MTP prefill staging",
        ) {
            self.abort_pending_mtp_rung(pending.take(), state, true);
            return Err(error);
        }
        if graph.starts_with("init") || graph.starts_with("restore") {
            self.wave_resident
                .invalidate_sampling_grammar_mask_slot(&self.s.staging, state.slot);
        }
        state.page_table_window_len = 0;
        let copy_us = pref_copy.map_or(0, |t| t.elapsed().as_micros() as u64);
        if super::state_write_enabled() {
            debug_assert!(
                pending.is_none(),
                "EMBER_STATE_WRITE disables depth-2 prefill pipelining"
            );
            self.wave_resident.invalidate();
            self.sync_stream_watched(
                "mtp prefill state override",
                super::stall::RoundShape::prefill(None),
            )?;
            self.prefill_upload.synced();
            crate::session::apply_state_writes(&mut self.s)?;
        }
        if let Some(profile) = prof.as_deref_mut() {
            profile.add("mtp_prefill_stage", t_stage.elapsed().as_micros() as u64);
        }
        // An MTP prefill takes the same lane-kernel rule as the single and
        // dense batch prefill paths: a text-only ladder may select the lane
        // kernel, a media ladder (the one-request image lane) never does.
        let text_only = !state.media;
        let lane = lane_prefill_selected(self.lane_attn_available, text_only, &graph);
        let pref_build = pref_stage.map(|_| std::time::Instant::now());
        let exec = match self.ensure_built(&graph, lane, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                self.abort_pending_mtp_rung(pending.take(), state, true);
                return Err(error);
            }
        };
        let build_us = pref_build.map_or(0, |t| t.elapsed().as_micros() as u64);
        let tokens = state.engram_rows.get(k).copied().unwrap_or(0);
        let (engram_tokens, engram_live) = if tokens > 0 {
            let live = if prompt_end > prompt_start {
                prompt_end.saturating_sub(prompt_start).min(tokens)
            } else {
                tokens
            };
            (tokens, live)
        } else {
            (0, 0)
        };
        let peer_exec = self.s.cuda.is_peer_copy_graph(exec);
        let next_deferred_engram = self.next_deferred_engram_rung(&state.reports, k);
        // A lookahead armed this rung's frame while the previous rung ran.
        // It must name the same graph and sequence; a miss is a staging
        // bug and would otherwise launch a graph against another rung's
        // rows. A rung that stages no rows leaves an admission arm for the
        // first consuming rung it names.
        let prearmed =
            Self::take_prearmed_engram(&mut state.prearmed, engram_tokens > 0, &graph, sequence);
        // Overlap the next consuming rung's CPU-only `Deferred` Engram host
        // gather before `#1236` peer-copy `LaunchGate::launch` drains the GPU
        // (or during a non-consuming `init*`/`restore*`/`snapshot*` rung when
        // `state.prearmed` is empty). Zero CUDA calls or Copy Engine writes.
        let prelaunched_lookahead = match self.try_prelaunch_deferred_engram_lookahead(
            ids,
            next_deferred_engram.as_ref(),
            super::prefill::pipeline::PrelaunchEngramDecisionInput {
                peer_exec,
                no_pending_rung: pending.is_none(),
                arm_staged_engram: mode.arm_staged_engram,
                accept_admission,
                current_consumes_engram: engram_tokens > 0,
                current_has_prearmed: prearmed.is_some(),
                state_prearmed_empty: state.prearmed.is_none(),
                has_next_engram_rung: next_deferred_engram.is_some(),
            },
            &mut state.prearmed,
        ) {
            Ok(armed) => armed,
            Err(error) => {
                drop(prearmed);
                self.abort_pending_mtp_rung(pending.take(), state, true);
                return Err(error);
            }
        };
        // `EMBER_PROFILE_PREFILL` borrows the step timeline's event pair for
        // this launch exactly as the dense ladder does: `Serving::launch`
        // records `begin` after the rank gate releases and `end` behind the
        // graph. A pair that cannot be created leaves the rung unobserved,
        // not failed.
        let pref_exec = pref_stage.map(|_| std::time::Instant::now());
        let perf_started = std::time::Instant::now();
        let pref_events = if self.s.session.is_some() {
            self.arm_spec_launch_events()
        } else {
            None
        };
        let ticket_res = match prearmed {
            Some(prearmed) => self.launch_with_engram_prearmed(exec, &graph, prearmed),
            None => self.launch_with_engram(exec, &graph, sequence, engram_tokens, engram_live),
        };
        self.timeline_launch.set(None);
        let ticket = match ticket_res {
            Ok(ticket) => ticket,
            Err(error) => {
                self.abort_pending_mtp_rung(pending.take(), state, true);
                return Err(error);
            }
        };
        let gate_us = pref_events
            .as_ref()
            .map_or(0, |_| self.timeline_gate_ns.get() / 1_000);
        let pref_events = pref_events.filter(|_| self.timeline_events_ok.get());
        let launch_us = pref_exec.map_or(0, |t| t.elapsed().as_micros() as u64);
        let current_armed = ticket.is_some();

        // Depth-2 retirement: while rung `k` executes on the GPU, wait on
        // rung `k - 1`'s `end_event`, release the alternate pinned upload bank,
        // pop `k - 1`'s Engram ticket (proving its Engram staging frame idle
        // before `prefetch_prefill_lookahead(k + 1)` arms that frame), and
        // emit `k - 1`'s telemetry in strict rung order.
        if let Some(prev) = pending.take() {
            if let Err(error) = self.retire_pending_mtp_rung(state, prev, prof.as_deref_mut()) {
                self.settle_inflight_mtp_rung(record, pref_events, ticket);
                return Err(error);
            }
        }
        if pref_events.is_none() {
            // A missing or partially recorded pair is not a graph window; the
            // next launch must not measure its wait across it. Cleared strictly
            // after `prev` retired so `prev` still reads its predecessor end.
            self.retired_timeline_end = None;
        }

        // Only a launch that armed its own ticket may arm or finish one:
        // `finish` pops the oldest ticket, so a rung with no ticket of its own
        // must leave the FIFO head for the consuming rung that owns it (an
        // admission arm for window 0 is already there). Build the next rung's
        // executable and hash and stage its Engram rows while this launch
        // executes, instead of paying both on the next rung's critical path.
        let next_rung =
            state
                .reports
                .get(k + 1)
                .map(|next| super::prefill::pipeline::NextEngramRung {
                    graph: next.graph.clone(),
                    sequence: next.sequence,
                    start: next.prompt_start,
                    end: next.prompt_end,
                });
        let prepare_next = (|| -> Result<()> {
            if let Some(next) = next_rung.as_ref() {
                let next_lane =
                    lane_prefill_selected(self.lane_attn_available, text_only, &next.graph);
                self.ensure_built(&next.graph, next_lane, None, None)?;
            }
            self.arm_post_launch_engram_lookahead(
                ids,
                next_rung.as_ref(),
                next_deferred_engram.as_ref(),
                prelaunched_lookahead,
                current_armed,
                accept_admission,
                mode.arm_staged_engram,
                peer_exec,
                &mut state.prearmed,
            )
        })();
        if let Err(error) = prepare_next {
            self.settle_inflight_mtp_rung(record, pref_events, ticket);
            drop(state.prearmed.take());
            return Err(error);
        }

        let next_engram_unarmed = next_rung.as_ref().is_some_and(|next| {
            self.engram_full()
                && self.engram_consumes(&next.graph)
                && !matches!(state.prearmed, Some(PrearmedEngram::Staged { .. }))
        });
        let eligibility = super::prefill::pipeline::PrefillPipelineEligibility {
            deterministic: self.deterministic,
            has_session: self.s.session.is_some(),
            whole_ladder: mode.allow_pipeline,
            state_write_enabled: super::state_write_enabled(),
            has_next_rung: next_rung.is_some(),
            is_sampling: k == state.last_prefill
                || report_sample
                || is_sampling_launch(&self.contracts, &graph),
            is_state_transfer: super::prefill::pipeline::is_state_transfer_graph(
                &self.contracts.model.graphs,
                &graph,
            ),
            has_events: pref_events.is_some(),
            alt_upload_unsynced: self.prefill_upload_alt.is_unsynced(),
            next_engram_unarmed,
            shutdown_requested: super::shutdown::requested(),
            next_blocks_overlap: false,
        };
        if super::prefill::pipeline::can_pipeline_prefill_rung(&eligibility) {
            let (begin_event, end_event) =
                pref_events.expect("pipeline eligibility requires recorded events");
            std::mem::swap(&mut self.prefill_upload, &mut self.prefill_upload_alt);
            *pending = Some(super::prefill::pipeline::PendingMtpRung {
                k,
                graph,
                prompt_start,
                prompt_end,
                tokens: tokens_span,
                record,
                launch_began,
                perf_started,
                pref_stage,
                rung_began,
                frame_us,
                copy_us,
                build_us,
                launch_us,
                gate_us,
                begin_event,
                end_event,
                engram_guard: ticket,
            });
            return Ok(true);
        }

        // Synchronous drain path (init, restore, snapshot, final/sampling rung,
        // `--deterministic`, chunk-stepped joiner, or unarmed Engram fallback).
        // For state-transfer rungs (`init`, `restore`, `snapshot`, `resume`),
        // enqueue the 64-byte `CompletionHeader` D2H on `self.stream` before
        // the single stream sync so post-sync validation reads directly from
        // pinned host memory without a legacy stream-0 synchronous copy.
        let mut sync_start = None;
        let mut engram_start = None;
        let queue_transfer_header = eligibility.is_state_transfer && self.s.session.is_some();
        let tail_result = run_prefill_tail(
            self,
            |s| {
                if let Some((vdst, xfer)) = virtual_snapshot {
                    s.enqueue_virtual_overflow_snapshot(vdst, xfer)?;
                }
                if queue_transfer_header {
                    let _ = s.wave_ahead.enqueue_transfer_header(
                        &s.s,
                        s.stream,
                        report_frame,
                        state.slot,
                    );
                }
                Ok(())
            },
            |s| {
                sync_start = profile_prefill.then(std::time::Instant::now);
                let synced = s.sync_stream_watched(
                    "mtp prefill drain",
                    super::stall::RoundShape::prefill(record),
                );
                s.wave_ahead.transfer_header_passed(synced.is_ok());
                if synced.is_ok() {
                    s.prefill_upload_synced();
                    s.wave_resident.commit_admission_synced();
                } else {
                    s.wave_resident.invalidate();
                }
                synced
            },
            |s| {
                if !current_armed {
                    return Ok(());
                }
                engram_start = profile_prefill.then(std::time::Instant::now);
                s.finish_engram_delivery()
            },
        );
        drop(ticket);
        tail_result?;
        self.metrics
            .phase
            .live_tokens()
            .record_prefill(tokens_span as u64);
        self.note_gap_prefill(
            state.slot,
            crate::serve::round_trace::micros(launch_began, std::time::Instant::now()),
        );
        let sync_us = sync_start.map_or(0, |t: std::time::Instant| t.elapsed().as_micros() as u64);
        let engram_us =
            engram_start.map_or(0, |t: std::time::Instant| t.elapsed().as_micros() as u64);
        let exec_us = launch_us + sync_us;
        // The stream sync above completed both events. -1 is "not observed".
        let gpu_us = pref_events
            .as_ref()
            .and_then(|(begin, end)| end.elapsed_since(begin))
            .map_or(-1, |ns| (ns / 1_000) as i64);
        if let Some((begin, end)) = pref_events {
            if let Some((device_us, wait_us)) = self.read_device_window(&begin, &end) {
                let wall_us = u64::try_from(perf_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                self.record_round_perf(1, Shape::Prefill, wall_us, device_us, wait_us);
            }
            if let Some(prev) = self.retired_timeline_end.replace(end) {
                self.retire_event(prev);
            }
            self.retire_event(begin);
        }
        if let Some(profile) = prof {
            profile.add("mtp_prefill_sync", sync_us);
            profile.add("mtp_prefill_engram", engram_us);
        }
        if let Some(start) = pref_stage {
            serve_out!(
                "[ prefill ] lane={} graph={graph} stage_us={} frame_us={frame_us} \
                     copy_us={copy_us} build_us={build_us} exec_us={exec_us} engram_us={engram_us} \
                     gate_us={gate_us} gpu_us={gpu_us} prompt_start={prompt_start} \
                     prompt_end={prompt_end}",
                state.slot,
                start.elapsed().as_micros(),
            );
        }
        Ok(false)
    }

    /// Retire a deferred MTP prefill rung after its successor has launched on
    /// `self.stream`: synchronize on `prev.end_event`, release
    /// `prefill_upload_alt`, pop `prev`'s Engram ticket, and emit exact
    /// rung-order telemetry.
    fn retire_pending_mtp_rung(
        &mut self,
        state: &MtpPrefillState,
        prev: super::prefill::pipeline::PendingMtpRung,
        prof: Option<&mut crate::profile::Profile>,
    ) -> Result<()> {
        let sync_start = prev.pref_stage.map(|_| std::time::Instant::now());
        let waited = self.wait_event_watched(
            "mtp prefill pipeline drain",
            &prev.end_event,
            super::stall::RoundShape::prefill(prev.record),
        );
        if let Err(error) = waited {
            // `prefill_upload_alt` stays unsynced (#563) so `Drop` leaks its
            // pinned arena rather than freeing host memory under DMA.
            self.wave_resident.invalidate();
            self.retired_timeline_end = None;
            if prev.engram_guard.is_some() {
                let _ = self.finish_engram_delivery();
            }
            drop(prev.engram_guard);
            return Err(error);
        }
        self.prefill_upload_alt_synced_one();
        let sync_us = sync_start.map_or(0, |t| t.elapsed().as_micros() as u64);
        let engram_start = prev
            .pref_stage
            .filter(|_| prev.engram_guard.is_some())
            .map(|_| std::time::Instant::now());
        let finished = if prev.engram_guard.is_some() {
            self.finish_engram_delivery()
        } else {
            Ok(())
        };
        drop(prev.engram_guard);
        if let Err(error) = finished {
            self.retired_timeline_end = None;
            return Err(error);
        }
        let engram_us = engram_start.map_or(0, |t| t.elapsed().as_micros() as u64);
        let now = std::time::Instant::now();
        self.metrics
            .phase
            .live_tokens()
            .record_prefill(prev.prompt_end.saturating_sub(prev.prompt_start) as u64);
        self.note_gap_prefill(
            state.slot,
            crate::serve::round_trace::micros(prev.launch_began, now),
        );
        if let Some(began) = prev.rung_began {
            let wall_us = u64::try_from(now.duration_since(began).as_micros()).unwrap_or(u64::MAX);
            self.prefill_rung_costs.observe(prev.tokens, wall_us);
        }
        let gpu_us = prev
            .end_event
            .elapsed_since(&prev.begin_event)
            .map_or(-1, |ns| (ns / 1_000) as i64);
        if let Some((device_us, wait_us)) =
            self.read_device_window(&prev.begin_event, &prev.end_event)
        {
            let wall_us = u64::try_from(now.duration_since(prev.perf_started).as_micros())
                .unwrap_or(u64::MAX);
            self.record_round_perf(1, Shape::Prefill, wall_us, device_us, wait_us);
        }
        if let Some(old_end) = self.retired_timeline_end.replace(prev.end_event) {
            self.retire_event(old_end);
        }
        self.retire_event(prev.begin_event);
        if let Some(profile) = prof {
            profile.add("mtp_prefill_sync", sync_us);
            profile.add("mtp_prefill_engram", engram_us);
        }
        let exec_us = prev.launch_us + sync_us;
        if let Some(start) = prev.pref_stage {
            serve_out!(
                "[ prefill ] lane={} graph={} stage_us={} frame_us={} \
                     copy_us={} build_us={} exec_us={} engram_us={} \
                     gate_us={} gpu_us={} prompt_start={} \
                     prompt_end={}",
                state.slot,
                prev.graph,
                start.elapsed().as_micros(),
                prev.frame_us,
                prev.copy_us,
                prev.build_us,
                exec_us,
                engram_us,
                prev.gate_us,
                gpu_us,
                prev.prompt_start,
                prev.prompt_end,
            );
        }
        crate::serve_log::trace_mtp_prefill(state.slot, prev.k + 1, state.reports.len(), None);
        self.note_plan_progress();
        Ok(())
    }

    /// Recover from a pre-launch failure on rung `k` while rung `k - 1` may be
    /// in flight in `pending`: drain `self.stream`, release synced upload banks
    /// (or preserve `#563` unsynced flags on drain failure), pop `prev`'s
    /// Engram ticket, and release any unlaunched `state.prearmed` guard.
    fn abort_pending_mtp_rung(
        &mut self,
        pending: Option<super::prefill::pipeline::PendingMtpRung>,
        state: &mut MtpPrefillState,
        enqueued_current: bool,
    ) {
        let needs_drain =
            pending.is_some() || enqueued_current || self.prefill_upload.is_unsynced();
        let drained = if needs_drain && !super::shutdown::requested() {
            self.sync_stream_watched(
                "mtp prefill pipeline error drain",
                super::stall::RoundShape::prefill(None),
            )
            .is_ok()
        } else {
            !needs_drain
        };
        if drained {
            self.prefill_upload.synced();
            if pending.is_some() {
                self.prefill_upload_alt.synced();
            }
        }
        self.wave_resident.invalidate();
        self.retired_timeline_end = None;
        if let Some(prev) = pending {
            if drained {
                self.retire_event(prev.begin_event);
                self.retire_event(prev.end_event);
            }
            if prev.engram_guard.is_some() {
                let _ = self.finish_engram_delivery();
            }
            drop(prev.engram_guard);
        }
        drop(state.prearmed.take());
    }

    /// Settle a just-launched MTP rung `k` after a post-launch error (either
    /// retiring `pending(k - 1)` or preparing `k + 1`): drain `self.stream`,
    /// clean `prefill_upload` on success, and pop `k`'s Engram ticket.
    fn settle_inflight_mtp_rung(
        &mut self,
        record: Option<(usize, i64)>,
        pref_events: Option<(DenseEvent, DenseEvent)>,
        ticket: Option<crate::engram_delivery::EngramTicketGuard>,
    ) {
        let drained = !super::shutdown::requested()
            && self
                .sync_stream_watched(
                    "mtp prefill pipeline error drain",
                    super::stall::RoundShape::prefill(record),
                )
                .is_ok();
        if drained {
            self.prefill_upload.synced();
            if let Some((begin, end)) = pref_events {
                self.retire_event(begin);
                self.retire_event(end);
            }
        }
        self.wave_resident.invalidate();
        self.retired_timeline_end = None;
        if ticket.is_some() {
            let _ = self.finish_engram_delivery();
        }
        drop(ticket);
    }

    /// Advance exactly one rung. Only the device work is replaced on replay:
    /// transfer decisions and the point at which a sample exists are shared.
    #[allow(clippy::too_many_arguments)]
    fn advance_mtp_rung(
        &mut self,
        state: &mut MtpPrefillState,
        ids: &[u32],
        pages: &[i32],
        sampling: &ember_core::stage::Sampling,
        read_fault: ReadFaultPolicy,
        accept_admission: bool,
        mask: Option<&packed_mask::MaskLane>,
        prof: Option<&mut crate::profile::Profile>,
    ) -> Result<()> {
        let mut no_pending = None;
        let mode = super::prefill::pipeline::SliceTurnPlan::serial(state.whole_ladder);
        let deferred = self.advance_mtp_rung_pipelined(
            state,
            ids,
            pages,
            sampling,
            read_fault,
            accept_admission,
            mask,
            prof,
            &mut no_pending,
            None,
            mode,
        )?;
        debug_assert!(!deferred && no_pending.is_none());
        Ok(())
    }

    /// Shared rung advance for single-step continuous joiners, contiguous
    /// multi-turn boundary slices, and whole-ladder depth-2 pipelining.
    /// Returns `Ok(true)` when rung `k` was deferred into `*pending`.
    #[allow(clippy::too_many_arguments)]
    fn advance_mtp_rung_pipelined(
        &mut self,
        state: &mut MtpPrefillState,
        ids: &[u32],
        pages: &[i32],
        sampling: &ember_core::stage::Sampling,
        read_fault: ReadFaultPolicy,
        accept_admission: bool,
        mask: Option<&packed_mask::MaskLane>,
        prof: Option<&mut crate::profile::Profile>,
        pending: &mut Option<super::prefill::pipeline::PendingMtpRung>,
        rung_began: Option<std::time::Instant>,
        mode: super::prefill::pipeline::SliceTurnPlan,
    ) -> Result<bool> {
        if let (Some(boot), Some(mask)) = (&mut self.packed_masks, mask) {
            match boot.stage_prefill(state, mask, &self.contracts) {
                Ok(true) => {
                    // Init and restore can write the slot mask on device, outside
                    // the host upload spans the resident shadow normally tracks.
                    self.wave_resident.invalidate();
                }
                Ok(false) => {}
                Err(error) => {
                    self.abort_pending_mtp_rung(pending.take(), state, false);
                    return Err(error);
                }
            }
        }
        let effective_mode = if accept_admission {
            mode
        } else {
            super::prefill::pipeline::SliceTurnPlan::serial(false)
        };
        let deferred = self.mtp_prefill_launch_step(
            state,
            ids,
            pages,
            sampling,
            accept_admission,
            prof,
            pending,
            rung_began,
            effective_mode,
        )?;
        let k = state.next;
        let report = &state.reports[k];
        if let Some(boundary) = report.boundary {
            state.cache_boundary = state.cache_boundary.max(boundary);
        }
        state.next += 1;
        if deferred {
            // Non-sampling, non-state-transfer rung deferred into `*pending`:
            // `retire_pending_mtp_rung` emits its trace and cost observation in
            // strict rung order after launching rung `k + 1`.
            return Ok(true);
        }
        // Every init/restore/snapshot rung publishes a row this request must
        // own. A refusal stops the ladder before the next launch reads the
        // state it wrote; the caller applies the dense refusal rule.
        if let Some((kind, refusal)) =
            self.mtp_state_transfer_refusal_ahead(state, k, read_fault)?
        {
            state.refusal = Some(MtpStateRefusal {
                kind,
                refusal,
                graph: report.graph.clone(),
            });
            crate::serve_log::trace_mtp_prefill(state.slot, state.next, state.reports.len(), None);
            return Ok(false);
        }
        // A refused restore still launches its planned suffix in lockstep.
        // Do not even read/validate the sampled row of that untrusted state:
        // an error there would abort the wave instead of retiring one lane.
        if k == state.last_prefill && accept_admission {
            let record = self.mtp_admission_record(state, report)?;
            // ABI-4 field 4 is the sampled admission token. The pending slot
            // can hold a stale positive word from an earlier use of the row;
            // the dense path guards against exactly that, and an MTP lane must
            // not publish the stale id as content.
            state.first_token = record.sampled;
            if state.first_token < 0 {
                state.first_token = crate::session::read_pending(&self.s, state.slot);
            }
            state.admission = Some(record);
        }
        // One line per launch, not one line for the whole ladder: a continuous
        // join advances a planned slice of rungs, so a trace shows each launch
        // on its own. The last suffix prefill carries the admission record the
        // parser reads.
        crate::serve_log::trace_mtp_prefill(
            state.slot,
            state.next,
            state.reports.len(),
            if k == state.last_prefill {
                state.admission.as_ref()
            } else {
                None
            },
        );
        Ok(false)
    }

    /// Drain a whole-ladder staged MTP prefill in `prepare_live` using depth-2
    /// event-fenced pipelining across consecutive non-sampling chunks while
    /// preserving identical refusal, admission-publication, and timing
    /// semantics to looping [`Self::mtp_prefill_step`].
    pub(super) fn drain_mtp_whole_ladder(&mut self, live: &mut Live) -> Result<()> {
        let Some(mut state) = live.mtp_prefill.take() else {
            return Ok(());
        };
        let began = match live.per_request.prefill_started {
            Some(began) => began,
            None => {
                let now = std::time::Instant::now();
                #[cfg(test)]
                let now = sample_clock::stamp(now);
                live.per_request.prefill_started = Some(now);
                now
            }
        };
        let mut pending: Option<super::prefill::pipeline::PendingMtpRung> = None;
        while state.next < state.reports.len() {
            let k = state.next;
            let tokens = state.reports.get(k).map_or(0, |report| {
                report.prompt_end.saturating_sub(report.prompt_start)
            });
            let rung_began =
                (self.s.session.is_some() && !self.deterministic).then(std::time::Instant::now);
            let mode = super::prefill::pipeline::SliceTurnPlan::whole_ladder(state.whole_ladder);
            let deferred = self.advance_mtp_rung_pipelined(
                &mut state,
                &live.ids,
                &live.pages,
                &live.sampling,
                ReadFaultPolicy::Vote,
                !live.restore_refused(),
                live.native
                    .as_ref()
                    .and_then(|native| native.mask.as_deref()),
                None,
                &mut pending,
                rung_began,
                mode,
            )?;
            if deferred {
                continue;
            }
            debug_assert!(pending.is_none());
            if let Some(refusal) = state.refusal.take() {
                let report = &state.reports[state.next - 1];
                if refusal.kind == crate::contract_stage::kind::SNAPSHOT {
                    state.cache_boundary = 0;
                }
                let world_unvalidated =
                    matches!(refusal.refusal, StateTransferRefusal::WorldUnvalidated);
                let decision = self.apply_state_transfer_decision(
                    live,
                    state.cohort,
                    report,
                    refusal.kind,
                    Some(refusal.refusal),
                )?;
                if let Some(started) = rung_began {
                    if !live.restore_refused() {
                        let wall_us =
                            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                        self.prefill_rung_costs.observe(tokens, wall_us);
                    }
                }
                if world_unvalidated || decision == TransferDecision::Stop {
                    if live.mtp_prefill.is_none() {
                        live.per_request.prefill_measured = true;
                        let finished = std::time::Instant::now();
                        #[cfg(test)]
                        let finished = sample_clock::stamp(finished);
                        live.per_request.prefill_us =
                            u64::try_from(finished.duration_since(began).as_micros())
                                .unwrap_or(u64::MAX);
                    }
                    return Ok(());
                }
            } else if let Some(started) = rung_began {
                if !live.restore_refused() {
                    let wall_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                    self.prefill_rung_costs.observe(tokens, wall_us);
                }
            }
            if state.next < state.reports.len()
                && state.next == state.last_prefill + 1
                && !live.restore_refused()
                && self.allows_early_mtp_admission_publish()
            {
                self.publish_mtp_admission(live, &mut state)?;
            }
        }
        debug_assert!(
            pending.is_none(),
            "final MTP prefill rung must drain synchronously"
        );
        if !live.restore_refused() {
            self.install_mtp_prefill(live, &mut state)?;
        }
        live.per_request.prefill_measured = true;
        let finished = std::time::Instant::now();
        #[cfg(test)]
        let finished = sample_clock::stamp(finished);
        live.per_request.prefill_us =
            u64::try_from(finished.duration_since(began).as_micros()).unwrap_or(u64::MAX);
        Ok(())
    }

    /// Execute a contiguous multi-turn planned MTP prefill slice for one
    /// continuous-admission joiner (`turns.len() >= 2`), using depth-2
    /// event-fenced pipelining and `Staged` Engram lookahead across matched
    /// interior turns and draining synchronously on the slice's terminal turn
    /// before yielding back to decode.
    ///
    /// Keeps `state.whole_ladder == false` throughout so the terminal turn arms
    /// the next boundary's Engram lookahead as `Deferred` and preserves every
    /// chunk-stepped join invariant (refusals, early admission publication,
    /// `prefill_rung_costs`, and `prefill_us`).
    pub(super) fn drain_mtp_prefill_slice(
        &mut self,
        live: &mut Live,
        turns: &[crate::launch_plan::PrefillTurn],
        runnable_joiners: usize,
        cross_rank: bool,
        advanced: &mut Vec<i64>,
    ) -> Result<()> {
        let mut pending: Option<super::prefill::pipeline::PendingMtpRung> = None;
        for (turn_idx, turn) in turns.iter().enumerate() {
            let staged = live
                .mtp_prefill
                .as_ref()
                .and_then(|state| state.reports.get(state.next))
                .map(|r| (r.prompt_start, r.prompt_end));
            if staged != Some((turn.start, turn.end)) {
                debug_assert!(
                    pending.is_none(),
                    "interior MTP turn only pipelines when the next planned turn matches \
                     reports[k + 1]"
                );
                if advanced.contains(&turn.slot) && (staged.is_none() || !cross_rank) {
                    continue;
                }
                anyhow::bail!(
                    "launch plan: slot {} plans prefill window [{}, {}) but this rank staged \
                     {staged:?}",
                    turn.slot,
                    turn.start,
                    turn.end
                );
            }
            #[cfg(test)]
            self.prefill_turns.push(turn.slot);
            if live.per_request.join_runnable == 0 {
                live.per_request.join_runnable = runnable_joiners;
            }
            let Some(mut state) = live.mtp_prefill.take() else {
                continue;
            };
            state.whole_ladder = false;
            let prefill_began = match live.per_request.prefill_started {
                Some(began) => began,
                None => {
                    let now = std::time::Instant::now();
                    #[cfg(test)]
                    let now = sample_clock::stamp(now);
                    live.per_request.prefill_started = Some(now);
                    now
                }
            };
            let k = state.next;
            let tokens = state.reports.get(k).map_or(0, |report| {
                report.prompt_end.saturating_sub(report.prompt_start)
            });
            let rung_began =
                (self.s.session.is_some() && !self.deterministic).then(std::time::Instant::now);
            let next_matches = turns.get(turn_idx + 1).is_some_and(|next_turn| {
                state.reports.get(k + 1).is_some_and(|r| {
                    (r.prompt_start, r.prompt_end) == (next_turn.start, next_turn.end)
                })
            });
            let mode = if live.restore_refused() {
                super::prefill::pipeline::SliceTurnPlan::serial(false)
            } else {
                super::prefill::pipeline::plan_slice_turn(turn_idx, turns.len(), next_matches)
            };
            let deferred = match self.advance_mtp_rung_pipelined(
                &mut state,
                &live.ids,
                &live.pages,
                &live.sampling,
                ReadFaultPolicy::Vote,
                !live.restore_refused(),
                live.native
                    .as_ref()
                    .and_then(|native| native.mask.as_deref()),
                None,
                &mut pending,
                rung_began,
                mode,
            ) {
                Ok(deferred) => deferred,
                Err(error) => {
                    if pending.is_some() {
                        self.abort_pending_mtp_rung(pending.take(), &mut state, false);
                    }
                    return Err(error);
                }
            };
            advanced.push(turn.slot);
            if deferred {
                live.mtp_prefill = Some(state);
                continue;
            }
            debug_assert!(pending.is_none());
            if let Some(refusal) = state.refusal.take() {
                let report = &state.reports[state.next - 1];
                if refusal.kind == crate::contract_stage::kind::SNAPSHOT {
                    state.cache_boundary = 0;
                }
                let world_unvalidated =
                    matches!(refusal.refusal, StateTransferRefusal::WorldUnvalidated);
                let decision = self.apply_state_transfer_decision(
                    live,
                    state.cohort,
                    report,
                    refusal.kind,
                    Some(refusal.refusal),
                )?;
                if let Some(started) = rung_began {
                    if !live.restore_refused() {
                        let wall_us =
                            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                        self.prefill_rung_costs.observe(tokens, wall_us);
                    }
                }
                if world_unvalidated || decision == TransferDecision::Stop {
                    if live.mtp_prefill.is_none() {
                        live.per_request.prefill_measured = true;
                        let finished = std::time::Instant::now();
                        #[cfg(test)]
                        let finished = sample_clock::stamp(finished);
                        live.per_request.prefill_us =
                            u64::try_from(finished.duration_since(prefill_began).as_micros())
                                .unwrap_or(u64::MAX);
                    }
                    continue;
                }
            } else if let Some(started) = rung_began {
                if !live.restore_refused() {
                    let wall_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
                    self.prefill_rung_costs.observe(tokens, wall_us);
                }
            }
            if state.next < state.reports.len() {
                if state.next == state.last_prefill + 1
                    && !live.restore_refused()
                    && self.allows_early_mtp_admission_publish()
                {
                    self.publish_mtp_admission(live, &mut state)?;
                }
                live.mtp_prefill = Some(state);
                continue;
            }
            if !live.restore_refused() {
                self.install_mtp_prefill(live, &mut state)?;
            }
            live.per_request.prefill_measured = true;
            let finished = std::time::Instant::now();
            #[cfg(test)]
            let finished = sample_clock::stamp(finished);
            live.per_request.prefill_us =
                u64::try_from(finished.duration_since(prefill_began).as_micros())
                    .unwrap_or(u64::MAX);
        }
        debug_assert!(
            pending.is_none(),
            "terminal MTP slice turn must drain synchronously"
        );
        Ok(())
    }

    pub(super) fn mtp_admission_record(
        &self,
        state: &MtpPrefillState,
        report: &crate::contract_stage::Report,
    ) -> Result<ember_core::mtp::Record> {
        #[cfg(test)]
        if self.scripted.is_some() {
            let first = (0..1_024)
                .find(|&id| self.tokenizer.token_bytes_slice(id).is_some())
                .unwrap_or(0);
            return Ok(ember_core::mtp::Record {
                generation: state.resume.generation,
                sequence: report.sequence,
                consumed: state.prompt_len as i64,
                generated: 1,
                sampled: i64::from(first),
                status: 1,
                error: 0,
                emitted: 1,
                offered: 0,
                accepted: 0,
                copy_mask: 0,
                draft_cursor: -1,
                width: 1,
                tokens: ember_core::mtp::padded_tokens(
                    ember_core::mtp::ABI4_RECORD_TOKENS,
                    &[i64::from(first)],
                ),
            });
        }
        crate::session::read_admission_record_on_stream_or_ahead(
            &self.s,
            report.frame,
            state.slot,
            state.resume.generation,
            state.prompt_len,
            self.rank,
            self.stream,
            None,
        )
    }

    /// Turn a completed staged ladder into the lane sidecar.
    pub(crate) fn finish_mtp_lane(&self, state: &MtpPrefillState) -> Result<MtpPrefill> {
        let admission = state
            .admission
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP admission record was never published"))?;
        let first_token = if state.first_token >= 0 {
            state.first_token
        } else {
            admission.sampled
        };
        let first_token = u32::try_from(first_token)
            .map_err(|_| anyhow::anyhow!("MTP admission published no token"))?;
        let vocab = u32::try_from(self.contracts.model.vocabulary).unwrap_or(u32::MAX);
        let backed_tokens = self
            .backed
            .map(|backed| backed.pages.saturating_mul(self.page_tokens as u64))
            .unwrap_or(self.max_tokens)
            .min(self.max_tokens) as usize;
        let mut lane = crate::mtp_serve::ServingLane::from_admission_record(
            admission,
            state.resume.generation,
            state.prompt_len,
            first_token,
            state.budget as usize,
            backed_tokens.max(state.prompt_len + 1),
            self.eos.clone(),
            state.eos,
            vocab,
            state.host_stop,
            false,
        )
        .context("admitting the MTP lane")?;
        // The lane's last device publication is the ladder's **last rung**, not
        // the admission record. A rung after the admission prefill (the
        // `--exact-resume` prompt-end snapshot, or a store-boundary snapshot
        // before a later suffix prefill) writes its own completion row at a
        // higher `submission_sequence`. Seeding only the admission row left a
        // state-transfer row looking like a *later round publication* to the
        // wave's row witness (`round_row_follows`), so a copy that read the
        // other frame — or a round that wrote none — committed that row and
        // `commit_round` refused its width instead of recopying a stale table.
        // The single-request runner already numbers its first round from the
        // ladder length (`seq = prefill_launches`); this is the same fence.
        if let Some(last) = state.reports.last() {
            lane.lane.last_sequence = Some(lane.lane.last_sequence.unwrap_or(0).max(last.sequence));
        }
        Ok(MtpPrefill {
            lane,
            launches: state.reports.len(),
            cache_boundary: state.cache_boundary,
            resume: state.resume,
            hit_refused: state.hit_refused,
        })
    }

    /// Launch one rung of a joining lane's staged MTP ladder and install the
    /// sidecar when it was the last.
    pub(crate) fn mtp_prefill_step(&mut self, live: &mut Live) -> Result<()> {
        let Some(mut state) = live.mtp_prefill.take() else {
            return Ok(());
        };
        if state.next < state.reports.len() {
            self.advance_mtp_rung(
                &mut state,
                &live.ids,
                &live.pages,
                &live.sampling,
                ReadFaultPolicy::Vote,
                !live.restore_refused(),
                live.native
                    .as_ref()
                    .and_then(|native| native.mask.as_deref()),
                None,
            )?;
            if let Some(refusal) = state.refusal.take() {
                let report = &state.reports[state.next - 1];
                if refusal.kind == crate::contract_stage::kind::SNAPSHOT {
                    state.cache_boundary = 0;
                }
                let world_unvalidated =
                    matches!(refusal.refusal, StateTransferRefusal::WorldUnvalidated);
                let decision = self.apply_state_transfer_decision(
                    live,
                    state.cohort,
                    report,
                    refusal.kind,
                    Some(refusal.refusal),
                )?;
                // A world vote or a single-rank refusal stops/replaces the
                // ladder. A rank-local checkpoint refusal only loses the
                // store; on the last rung it must still install the sidecar.
                if world_unvalidated || decision == TransferDecision::Stop {
                    return Ok(());
                }
            }
            if state.next < state.reports.len() {
                if state.next == state.last_prefill + 1
                    && !live.restore_refused()
                    && self.allows_early_mtp_admission_publish()
                {
                    // Only a TP multi-rank plan can discard a refused snapshot
                    // and keep the answer. On a single rank or DP-EP it ends the lane.
                    self.publish_mtp_admission(live, &mut state)?;
                }
                live.mtp_prefill = Some(state);
                return Ok(());
            }
        }
        if live.restore_refused() {
            // No local validation or sidecar install: the next plan owns
            // retirement, even if this was the last rung in its slice.
            return Ok(());
        }
        self.install_mtp_prefill(live, &mut state)
    }

    /// Publish the first admission token onto `live` and stream its delta,
    /// caching the constructed `MtpPrefill` in `state.published` so a trailing
    /// `snapshot1` rung does not delay TTFT and `install_mtp_prefill` does not
    /// double-publish.
    pub(crate) fn publish_mtp_admission(
        &mut self,
        live: &mut Live,
        state: &mut MtpPrefillState,
    ) -> Result<()> {
        let mut prefill = self.finish_mtp_lane(state)?;
        let lane = &prefill.lane;
        live.out = lane.lane.text.clone();
        live.pending = lane.lane.pending.map(i64::from).unwrap_or(-1);
        live.generated = lane.lane.generated;
        self.metrics
            .phase
            .live_tokens()
            .record_decode(live.generated as u64);
        if !live.per_request.live_cached_credited && !live.restore_refused() {
            live.per_request.live_cached_credited = true;
            self.metrics
                .phase
                .live_tokens()
                .record_cached_prompt(live.reported_cached_tokens() as u64);
        }
        live.stopped = mtp_end_is_stop(lane.lane.end);
        live.done = lane.lane.end.is_some();
        live.publication.host_stop = super::host_stop::HostStopScanner::for_live(live);
        live.mtp = Some(prefill.lane);
        let step = (|| -> Result<()> {
            super::host_stop::apply_mtp_host_stop(live, &self.tokenizer, 0, None)?;
            // The admission token is the lane's first visible content; take the
            // clock here as the dense prefill commit does, so a speculative lane
            // reports a ttft measured at publication rather than at `finish_lane`.
            live.note_token_output(std::time::Instant::now());
            // The admission token is content: publish it under the same stop
            // holdback the round loop uses, so a stream that starts inside a stop
            // string does not leak it before the next round proves the match.
            // A suppressed EOS is not content, but advances Chat's continuous
            // usage count. Publish that update with the admission sidecar.
            if !live.out.is_empty()
                || (matches!(live.reply, LaneReply::Chat) && live.chat_stream_usage().is_some())
            {
                if let Err(e) = stream_mtp_delta(live, &self.tokenizer) {
                    if !cancel_gone_lane(live, &e, &mut self.metrics) {
                        return Err(e);
                    }
                }
            }
            Ok(())
        })();
        // Keep `live.mtp == None` while `live.mtp_prefill.is_some()`.
        prefill.lane = live.mtp.take().expect("mtp lane installed");
        state.published = Some(prefill);
        step
    }

    /// Install a completed MTP prefill as the lane's sidecar and publish its
    /// admission token if it was not already published before a trailing
    /// snapshot rung.
    pub(crate) fn install_mtp_prefill(
        &mut self,
        live: &mut Live,
        state: &mut MtpPrefillState,
    ) -> Result<()> {
        if state.published.is_none() {
            self.publish_mtp_admission(live, state)?;
        }
        let prefill = state
            .published
            .take()
            .expect("published MTP admission must exist");
        // The publisher prefill completed: one more epoch for the boundary.
        self.note_plan_progress();
        live.cache_boundary = state.cache_boundary;
        // The plan must see how many rungs this ladder launched. A demotion is
        // possible only while this count is zero; a launched rung is the typed
        // prefix failure.
        live.mtp_launches = state.reports.len();
        live.mtp = Some(prefill.lane);
        live.mtp_prefill = None;
        live.state_arm = StateArm::Speculative;
        live.release_vision_resources();
        Ok(())
    }

    /// One honest MTP request: the publisher's prefill establishes the
    /// admission token, then every round is a validated ABI-4 transaction.
    /// Only `Publish.published` tokens ever reach the sink.
    ///
    /// `test` carries the request's switches: a cache bypass zeroes the
    /// prefill's store boundary, so the speculative ladder is the cacheless one.
    /// `media` is the request's images and leased feature slot; a media
    /// request prefills on the media ladder and stores no prefix.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_mtp(
        &mut self,
        request_id: &str,
        media: MtpMedia<'_>,
        ids: &[u32],
        budget: i64,
        policy: EosPolicy,
        sampling: &ember_core::stage::Sampling,
        resume: crate::contract_stage::Resume,
        pooled_pages: &[i32],
        session_boundary: usize,
        // The request's `--exact-continue` render evidence
        // (`ChatInput::exact_end_ok`).
        exact_end_ok: bool,
        // Whether the prompt carries a shared session head so a cold pioneer
        // checkpoints `session_boundary` even at `budget == 1`.
        shared_head: bool,
        mut host_stop_scan: Option<super::host_stop::HostStopScanner>,
        mut mask: Option<Box<packed_mask::MaskLane>>,
        test: TestControls,
        mut on_token: impl FnMut(&[u32]) -> Result<()>,
        prof: &mut crate::profile::Profile,
    ) -> Result<(
        Vec<u32>,
        bool,
        usize,
        usize,
        crate::contract_stage::Resume,
        bool,
    )> {
        // This path stages its own round and has no one-lane split; a flag a
        // failed wave attempt left on the shared clock must not describe it.
        self.acct_queue_clear();
        let budget = budget.max(1) as u32;
        if let Some(e) = context_refusal(
            ids.len(),
            budget as i64,
            self.context_limit_tokens(),
            self.page_tokens as u32,
            self.backed_pages(),
            0,
        ) {
            return Err(e);
        }
        let catalog = self
            .mtp_catalog
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MTP was requested without an eligible catalog"))?
            .clone();
        let t_start = std::time::Instant::now();
        let window = crate::contract_stage::validated_page_window(
            self.page_tokens as u32,
            ids.len(),
            budget,
            resume.page_base,
            self.backed_pages(),
            pooled_pages,
        )?;
        // A request-level cache bypass takes the cacheless ladder even when
        // the boot has both caches on: its speculative prefill stages no
        // store-boundary snapshot, and the finalizer suppresses any store it
        // could name anyway. A media request never stores a prefix.
        let bypass_cache = test.bypasses_cache() || !media.images.is_empty();
        let cold_shared_head =
            self.is_cold_shared_head(shared_head, session_boundary, resume.prefix_len);
        let store_boundary = self.mtp_request_store_boundary(
            ids.len(),
            session_boundary,
            resume.prefix_len,
            bypass_cache,
            self.prefix_exact_for_budget(exact_end_ok, budget, cold_shared_head),
        );
        #[cfg(test)]
        if self.scripted.is_some() {
            return self.run_mtp_scripted(
                media,
                ids,
                budget,
                resume,
                &window,
                sampling,
                policy,
                host_stop_scan,
                store_boundary,
                on_token,
            );
        }
        let host_stop = host_stop_scan.is_some();
        self.strict_clear_window(&resume, &window)?;
        crate::session::write_page_table(&mut self.s, &window)?;
        let prefill = self.mtp_prefill_lane(
            media,
            ids,
            budget,
            resume,
            &window,
            0,
            1,
            catalog.execution_rows(),
            sampling,
            policy,
            host_stop,
            mask.as_deref(),
            store_boundary,
            bypass_cache,
            session_boundary,
            exact_end_ok,
            shared_head,
            Some(prof),
        )?;
        let prefill_launches = prefill.launches;
        let cache_boundary = prefill.cache_boundary;
        let effective_resume = prefill.resume;
        let hit_refused = prefill.hit_refused;
        let mut lane = prefill.lane;
        self.metrics
            .phase
            .live_tokens()
            .record_decode(lane.lane.generated as u64);
        if !hit_refused {
            self.metrics
                .phase
                .live_tokens()
                .record_cached_prompt(effective_resume.prefix_len as u64);
        }
        // The unplanned single path has no leader board for its initial width.
        // A masked request uses the same fixed draft ceiling on every rank;
        // the normal split board still selects its verifier after proposal.
        let fixed_mask_width = self.world && mask.is_some();
        lane.force_width_one |= self.world && !self.dense_decode && !fixed_mask_width;
        super::host_stop::apply_lane_host_stop(
            &mut lane,
            &mut host_stop_scan,
            &self.tokenizer,
            0,
            None,
        )?;
        let mut stopped = lane.lane.end == Some(ember_core::mtp::End::Stop);
        let on_write_error = |error| {
            CutCheckpoint {
                cache_boundary,
                resume: effective_resume,
                hit_refused,
            }
            .on_write_error(error)
        };
        if !lane.lane.text.is_empty() {
            on_token(&lane.lane.text).map_err(on_write_error)?;
        }
        let mut seq = prefill_launches as i64;
        let mut rounds = 0usize;
        // The round's frame is mostly constant control inputs. This request
        // keeps the bytes it last wrote so only a changed write is copied; the
        // report is per request, so no other lane's image can leak in.
        self.wave_resident.invalidate();
        let mut round_stager = crate::mtp_batch::RoundStager::new();
        // Reuse the rank's persistent locked staging arena across requests so
        // every round's HtoD is asynchronous from pinned memory without paying
        // per-request `cuMemHostAlloc` / `cuMemFreeHost`. `None` falls back to
        // pageable copies rather than refusing the request.
        if self.mtp_upload_arena.is_none() && !self.mtp_upload_arena_failed {
            match crate::session::RoundUploadArena::new(128 << 10) {
                Ok(arena) => self.mtp_upload_arena = Some(arena),
                Err(_) => self.mtp_upload_arena_failed = true,
            }
        }
        // One zero fill, grown to the widest zero write and reused every
        // round, instead of a fresh `Vec` per empty write.
        let mut zero_buf: Vec<u8> = Vec::new();
        // Scratch upload tables reused across rounds so steady-state staging
        // makes zero host allocations for the write/copy lists.
        let mut changed: Vec<(u64, usize, usize, (usize, usize))> = Vec::new();
        let mut copies: Vec<(u64, usize, usize)> = Vec::new();
        let mut pageable_buf: Vec<u8> = Vec::new();
        let allow_subrange = self.dense_resident.is_enabled();
        // Once round 1 stages slot 0's unconstrained all-ones grammar mask and
        // its launch syncs cleanly, VRAM already holds those bytes for the rest
        // of this request (slot 0 is exclusively owned by `run_mtp`).
        let mut slot0_mask_resident = false;
        // Per-round width evidence: (reserved length, offered, emitted,
        // accepted). Printed once per request under `EMBER_TRACE_TOKENS`.
        let mut widths: std::collections::BTreeMap<(usize, usize, usize, usize), usize> =
            std::collections::BTreeMap::new();
        let mut planned_short = 0usize;
        let mut offered_short = 0usize;
        let max_width = catalog.max_drafts().saturating_add(1);
        // A request's first round follows a prefill and an admission, not a
        // completion wait: its cycle is not a steady round.
        self.acct_taint();
        while lane.lane.end.is_none() && lane.lane.generated < budget as usize {
            rounds += 1;
            if rounds > budget as usize + 1 {
                anyhow::bail!("MTP made no publishable progress for {rounds} rounds");
            }
            let round_began = std::time::Instant::now();
            self.begin_planner_summary_round(1);
            let fence_before = fence_totals();
            let builds_before = self.graph_builds;
            let t_plan = std::time::Instant::now();
            self.acct(RoundSpan::Plan);
            crate::planner_ledger::select::note_context(self.rank as u32, rounds as i64, 0, 0);
            lane.seed_forecast(&self.mtp_forecast_prior, lane.lane.generated as u32);
            let one = std::slice::from_ref(&lane);
            let mut plan = if fixed_mask_width {
                catalog.plan_with_policy(
                    one,
                    &crate::mtp_serve::VerificationPolicy {
                        adaptive: false,
                        ..self.mtp_policy
                    },
                )
            } else {
                catalog.plan_with_costs(one, &self.mtp_policy, &self.mtp_round_costs)
            }
            .context("planning an MTP round")?;
            let plan_us = u64::try_from(t_plan.elapsed().as_micros()).unwrap_or(u64::MAX);
            let split_pair = self.masked_round_graphs(&catalog, &plan, mask.is_some());
            anyhow::ensure!(
                mask.is_none() || split_pair.is_some(),
                "no signed split verifier covers this DSML request"
            );
            let proposal_plan = split_pair.as_ref().map(|(proposal, _)| {
                Self::split_proposal_plan(proposal, &plan, std::slice::from_ref(&lane))
            });
            let stage_plan = proposal_plan.as_ref().unwrap_or(&plan);
            self.note_planner_summary_probe_plan(plan.probe);
            let length = stage_plan.lengths[0]
                .ok_or_else(|| anyhow::anyhow!("the live MTP lane planned no inputs"))?;
            let execution_rows = catalog.execution_rows_for(&stage_plan.named);
            // The single MTP path always uses serving slot 0.
            let state_slot = crate::contract_stage::speculative_state_slot(0, execution_rows);
            stage_plan.named.apply_commit_lag(&mut lane.limits);
            // A speculative launch's compact Engram position 0 is its pending
            // token, not the request window's first token. Its draft positions
            // are generated inside the captured program, so the host can only
            // stage the pending row; the draft rows are the reference
            // mailbox's work (`docs/190-speculative-first-round.md`). The tail
            // is built from the three committed predecessors and the pending
            // token, never by concatenating the prompt and answer.
            let t_stage = std::time::Instant::now();
            round_stager.begin_round();
            let engram_us = 0u64;
            self.acct(RoundSpan::Ple);
            let t_ple = std::time::Instant::now();
            let ple_rows = match split_pair.as_ref() {
                Some((proposal, verifiers)) => verifiers
                    .iter()
                    .map(|v| v.graph.packed)
                    .max()
                    .unwrap_or(proposal.graph.packed)
                    .max(1),
                None => plan.ple_rows().max(1),
            };
            self.mtp_fetch_ple(ple_rows)?;
            let ple_us = u64::try_from(t_ple.elapsed().as_micros()).unwrap_or(u64::MAX);
            seq += 1;
            self.acct(RoundSpan::Frame);
            let t_frame = std::time::Instant::now();
            let staged = {
                let (contracts, load_plan, eos, cache) = self.contract_stage_parts();
                crate::contract_stage::speculative_round_compiled_skip_resident_masks(
                    cache,
                    contracts,
                    load_plan,
                    &stage_plan.named.name,
                    crate::contract_stage::SpecStageLane {
                        row: 0,
                        slot: 0,
                        state_slot,
                        generation: resume.generation,
                        consumed: lane.lane.consumed as i64,
                        length,
                        pending: lane.lane.pending.map(i64::from).unwrap_or(-1),
                        pages: &window,
                        seed: sampling.seed,
                        top_k: sampling.top_k,
                        eos_count: lane.device_eos_count(),
                    },
                    seq,
                    budget,
                    sampling,
                    eos,
                    execution_rows,
                    if slot0_mask_resident {
                        ember_core::stage_contract::SlotMask::bit(0)
                    } else {
                        ember_core::stage_contract::SlotMask::EMPTY
                    },
                )?
            };
            let frame_us = u64::try_from(t_frame.elapsed().as_micros()).unwrap_or(u64::MAX);
            // Stage only what changed, then enqueue every copy from the locked
            // arena behind one launch sync. A write whose bytes are exactly
            // what this request staged in the previous round is already in the
            // device buffer and is not copied again.
            let writes = staged.0.block(0);
            let staged_grammar_mask =
                !slot0_mask_resident && writes.iter().any(|w| w.buffer == "sampling_grammar_mask");
            self.acct(RoundSpan::H2d);
            let t_copy = std::time::Instant::now();
            changed.clear();
            for (index, write) in writes.iter().enumerate() {
                let va = self.s.staging.staging_va(write)?;
                let len = write.data.as_ref().map_or(write.len, Vec::len);
                if len == 0 {
                    continue;
                }
                if allow_subrange && wave_upload::is_resident_eligible(&write.buffer) {
                    let span = match write.data.as_deref() {
                        Some(data) => round_stager.changed_span(va, data),
                        None => round_stager.changed_zero_span(va, len),
                    };
                    if let Some((lo, hi)) = span {
                        if let Some(dst_va) = va.checked_add(lo as u64) {
                            changed.push((dst_va, hi - lo, index, (index, lo)));
                        } else {
                            changed.push((va, len, index, (index, 0)));
                        }
                    }
                } else {
                    let is_changed = match write.data.as_deref() {
                        Some(data) => round_stager.changed(va, data),
                        None => round_stager.changed_zero(va, len),
                    };
                    if is_changed {
                        changed.push((va, len, index, (index, 0)));
                    }
                }
            }
            wave_upload::sort_disjoint_va_ops(&mut changed);
            let copy_us = u64::try_from(t_copy.elapsed().as_micros()).unwrap_or(u64::MAX);
            round_stager.end_round();
            let t_upload = std::time::Instant::now();
            let mut arena_in_flight = false;
            let mut pageable_in_flight = false;
            match self.mtp_upload_arena.as_mut() {
                Some(arena) => {
                    let total = changed.iter().map(|(_, len, _, _)| *len).sum::<usize>();
                    arena.begin_round(total)?;
                    copies.clear();
                    for &(dst_va, len, _, (index, lo)) in &changed {
                        let write = &writes[index];
                        let data = match write.data.as_deref() {
                            Some(data) => &data[lo..lo + len],
                            None => {
                                if zero_buf.len() < len {
                                    zero_buf.resize(len, 0);
                                }
                                &zero_buf[..len]
                            }
                        };
                        let off = arena.put(data)?;
                        wave_upload::push_coalesced_copy(&mut copies, dst_va, off, len);
                    }
                    if !copies.is_empty() {
                        arena_in_flight = true;
                        if let Err(error) = self
                            .s
                            .cuda
                            .copy_htod_batch_async(self.stream, arena.staged_bytes(), &copies)
                            .context("MTP round staging")
                        {
                            if self.s.cuda.stream_sync(self.stream).is_err() {
                                std::mem::forget(self.mtp_upload_arena.take());
                            }
                            return Err(error);
                        }
                    }
                }
                None => {
                    // The arena could not lock memory at boot; pack changed
                    // spans into one coalesced pageable buffer rather than
                    // issuing one copy per scalar.
                    let total = changed.iter().map(|(_, len, _, _)| *len).sum::<usize>();
                    pageable_buf.clear();
                    pageable_buf.reserve(total);
                    copies.clear();
                    for &(dst_va, len, _, (index, lo)) in &changed {
                        let off = pageable_buf.len();
                        let write = &writes[index];
                        match write.data.as_deref() {
                            Some(data) => pageable_buf.extend_from_slice(&data[lo..lo + len]),
                            None => pageable_buf.resize(off + len, 0),
                        }
                        wave_upload::push_coalesced_copy(&mut copies, dst_va, off, len);
                    }
                    for &(va, offset, len) in &copies {
                        pageable_in_flight = true;
                        if let Err(error) = self
                            .s
                            .cuda
                            .copy_htod_async(self.stream, va, &pageable_buf[offset..offset + len])
                            .with_context(|| format!("MTP round staging at {va:#x}"))
                        {
                            if self.s.cuda.stream_sync(self.stream).is_err() {
                                std::mem::forget(std::mem::take(&mut pageable_buf));
                            }
                            return Err(error);
                        }
                    }
                }
            }
            let upload_us = u64::try_from(t_upload.elapsed().as_micros()).unwrap_or(u64::MAX);
            let mut split_telemetry: Option<split_stage::SplitRoundTelemetry> = None;
            let mut split_confidence: Option<Vec<f32>> = None;
            let (build_us, stage_us, launch_us, sync_us, gate_ns, wake_us, ledger_attempt) =
                if let (Some((proposal, verifiers)), Some(prop_plan)) =
                    (split_pair.as_ref(), proposal_plan.as_ref())
                {
                    self.acct(RoundSpan::Build);
                    let (verify_plan, conf_values, telemetry, b_us, l_us, s_us, g_ns, w_us) = self
                        .execute_split_single_launch(
                            proposal,
                            verifiers,
                            prop_plan,
                            &lane,
                            mask.as_deref_mut(),
                            seq,
                            staged.1.frame,
                            length,
                            builds_before,
                            arena_in_flight,
                            pageable_in_flight,
                            &mut pageable_buf,
                        )?;
                    if staged_grammar_mask {
                        slot0_mask_resident = true;
                    }
                    let st_us = u64::try_from(t_stage.elapsed().as_micros())
                        .unwrap_or(u64::MAX)
                        .saturating_sub(s_us);
                    plan = verify_plan;
                    let attempt = executor_ledger::launch_single(
                        &plan,
                        seq,
                        u64::try_from(rounds).unwrap_or(u64::MAX),
                        0,
                        resume.generation,
                        length,
                        self.graph_builds > builds_before,
                        b_us,
                        st_us.saturating_sub(b_us),
                    );
                    split_confidence = conf_values;
                    split_telemetry = Some(telemetry);
                    (b_us, st_us, l_us, s_us, g_ns, w_us, attempt)
                } else {
                    self.acct(RoundSpan::Build);
                    let t_build = std::time::Instant::now();
                    let exec = match self.ensure_built(&plan.named.name, false, None, None) {
                        Ok(exec) => exec,
                        Err(error) => {
                            if (arena_in_flight || pageable_in_flight)
                                && self.s.cuda.stream_sync(self.stream).is_err()
                            {
                                if arena_in_flight {
                                    std::mem::forget(self.mtp_upload_arena.take());
                                }
                                if pageable_in_flight {
                                    std::mem::forget(std::mem::take(&mut pageable_buf));
                                }
                            }
                            return Err(error);
                        }
                    };
                    let build_us = u64::try_from(t_build.elapsed().as_micros()).unwrap_or(u64::MAX);
                    let stage_us = u64::try_from(t_stage.elapsed().as_micros()).unwrap_or(u64::MAX);
                    let t_launch = std::time::Instant::now();
                    self.acct(RoundSpan::EngramArm);
                    let engram_tokens =
                        if self.engram_full() && self.engram_consumes(&plan.named.name) {
                            plan.named.graph.packed
                        } else {
                            0
                        };
                    let launch_events = self.arm_spec_launch_events();
                    let launched_ticket = self.launch_with_engram(
                        exec,
                        &plan.named.name,
                        seq,
                        engram_tokens,
                        engram_tokens,
                    );
                    self.timeline_launch.set(None);
                    let launched = t_launch.elapsed();
                    let gate_ns = self.timeline_gate_ns.get();
                    let events_ok = self.timeline_events_ok.get();
                    let _ticket = match launched_ticket {
                        Ok(ticket) => ticket,
                        Err(error) => {
                            if arena_in_flight || pageable_in_flight {
                                let synced = !shutdown::requested()
                                    && self
                                        .sync_stream_watched(
                                            "mtp launch error drain",
                                            super::stall::RoundShape::default(),
                                        )
                                        .is_ok();
                                if !synced {
                                    if arena_in_flight {
                                        std::mem::forget(self.mtp_upload_arena.take());
                                    }
                                    if pageable_in_flight {
                                        std::mem::forget(std::mem::take(&mut pageable_buf));
                                    }
                                }
                            }
                            return Err(error);
                        }
                    };
                    let ledger_attempt = executor_ledger::launch_single(
                        &plan,
                        seq,
                        u64::try_from(rounds).unwrap_or(u64::MAX),
                        0,
                        resume.generation,
                        length,
                        self.graph_builds > builds_before,
                        build_us,
                        stage_us.saturating_sub(build_us),
                    );
                    // Enqueue the round's completion table, pending page, confidence
                    // and survival copies behind the launch on `self.stream` so all
                    // readbacks land with this single sync (8 syncs -> 1).
                    self.acct(RoundSpan::ReadEnqueue);
                    let _ = self.enqueue_wave_reads(&plan, staged.1.frame);
                    self.acct(RoundSpan::Sync);
                    let waited =
                        self.sync_stream_watched_one("mtp single round", length, staged.1.frame);
                    self.acct_cut(RoundSpan::EngramFinish);
                    self.wave_ahead.passed(waited.is_ok());
                    if waited.is_err() {
                        self.wave_ahead.leak_if_inflight();
                        if arena_in_flight {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        if pageable_in_flight {
                            std::mem::forget(std::mem::take(&mut pageable_buf));
                        }
                    }
                    if let Err(error) = self.finish_engram_after(waited) {
                        let _ = executor_ledger::fail_attempt(seq, "wait_failed");
                        return Err(error);
                    }
                    if staged_grammar_mask {
                        slot0_mask_resident = true;
                    }
                    let round_elapsed = t_launch.elapsed();
                    let launch_us = u64::try_from(launched.as_micros()).unwrap_or(u64::MAX);
                    // The trace's `sync_us` keeps its historical launch+sync span; the
                    // step record splits the launch out.
                    let sync_us = u64::try_from(round_elapsed.as_micros()).unwrap_or(u64::MAX);
                    self.acct(RoundSpan::WakeProbe);
                    let wake_us = self
                        .wants_wake_probe()
                        .then(|| self.wake_after_wait(launch_events.as_ref(), events_ok, false))
                        .flatten();
                    if let Some((begin, end)) = launch_events {
                        let graph = plan.named.graph;
                        self.close_spec_timeline(
                            begin,
                            end,
                            gate_ns,
                            events_ok,
                            1,
                            Shape::named(&plan.named.name, graph),
                        );
                    }
                    (
                        build_us,
                        stage_us,
                        launch_us,
                        sync_us,
                        gate_ns,
                        wake_us,
                        ledger_attempt,
                    )
                };
            self.acct(RoundSpan::Read);
            // Exactly one dump per speculative launch, on the same rule as
            // `stage_spec_wave`: the single-request runner is a speculative
            // launch too, so its committed rounds must appear in the gate's
            // top-1 pairing. Taken after this launch's sync and before the PLE
            // read-ahead can touch the plane; disabled costs a branch.
            if self.logits_dump.is_some() {
                if let Err(error) = self.dump_logits() {
                    let _ = executor_ledger::fail_attempt(seq, "logits_dump_failed");
                    return Err(error);
                }
            }
            let t_read = std::time::Instant::now();
            // The package must declare a completion table for this round to have
            // a row at all; the reader below resolves the same layout itself.
            if self.s.staging.record_layout.is_none() {
                let _ = executor_ledger::fail_attempt(seq, "record_layout_missing");
                anyhow::bail!("the package declares no completion table");
            }
            // A copy whose record fails its check, or is not a later
            // publication for this lane, is copied again before the commit
            // refuses it. The row is read from the frame this launch staged
            // (`staged.1.frame`), never from the live `frame_index` word: that
            // word is mutable and its unwitnessed 4-byte read can return the
            // previous copy's value, i.e. the other frame (`session/settle.rs`).
            let frame = staged.1.frame;
            let mut copy = || -> Result<_> {
                let ahead = self.wave_ahead.table();
                let record = crate::session::read_completion_record_from(&self.s, frame, 0, ahead);
                let ahead = self.wave_ahead.pending();
                let words = crate::session::read_pending_words_from(
                    &self.s,
                    &mut self.pending_page,
                    &[0],
                    ahead,
                )?;
                Ok((frame, record, words[0]))
            };
            let (generation, after) = (lane.lane.generation, lane.lane.last_sequence);
            let stale = |(_, record, word): &(usize, Result<ember_core::mtp::Record>, i64)| {
                usize::from(
                    *word == crate::session::PENDING_UNLANDED
                        || !record.as_ref().is_ok_and(|record| {
                            record.generation == generation
                                && after.is_none_or(|last| record.sequence > last)
                        }),
                )
            };
            let (frame, record, pending_word) = match copy() {
                Ok(read) => match crate::session::settle_read("spec-single", read, stale, copy) {
                    Ok(settled) => settled,
                    Err(error) => {
                        let _ = executor_ledger::fail_attempt(seq, "read_failed");
                        return Err(error);
                    }
                },
                Err(error) => {
                    let _ = executor_ledger::fail_attempt(seq, "read_failed");
                    return Err(error);
                }
            };
            let pending_word = crate::session::landed_or_unsampled(pending_word);
            let record = match record
                .with_context(|| format!("reading {} completion record", plan.named.name))
            {
                Ok(record) => record,
                Err(error) => {
                    let _ = executor_ledger::fail_attempt(seq, "read_failed");
                    return Err(error);
                }
            };
            let record_trace = self.trace_tokens;
            // The two optional frames are the same launch's sidecars, read from
            // the same frame the completion row came from. `proposal_confidence`
            // is the device's marginal draft confidence; the survival frame is
            // the validated cumulative surface (`transport.rs:775-786,970-1005`).
            let confidence = if let Some(values) = split_confidence.take() {
                Some(Ok(values))
            } else if plan.named.device_prefix && self.mtp_confidence {
                let source =
                    crate::session::FeedbackSource::Ahead(self.wave_ahead.confidence_ahead());
                Some(crate::session::read_proposal_confidence_from(
                    &self.s,
                    frame,
                    0,
                    plan.named.graph.drafts,
                    source,
                ))
            } else {
                None
            };
            let survival = if plan.named.graph.width > 1 {
                let source =
                    crate::session::FeedbackSource::Ahead(self.wave_ahead.survival_ahead());
                match crate::session::read_speculative_survival_from(&self.s, frame, 0, source) {
                    Ok(row) => Some(row),
                    Err(error) => {
                        if record_trace {
                            serve_out!(
                                "[mtp] survival unavailable round={rounds} graph={} error={error:#}; \
                                 learning offered/accepted",
                                plan.named.name
                            );
                        }
                        None
                    }
                }
            } else {
                None
            };
            let read_us = u64::try_from(t_read.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.acct(RoundSpan::Commit);
            let t_commit = std::time::Instant::now();
            let prev_len = lane.lane.text.len();
            let outcome = match lane.commit(&plan.named.graph, length, &record, pending_word) {
                Ok(outcome) => outcome,
                Err(error) => {
                    // A suppression without a code advanced nothing. Retry the
                    // round once at width one, the shape that needs no
                    // verification state; only a second suppression is typed
                    // out (`docs/440`).
                    if !lane.force_width_one
                        && matches!(
                            error.downcast_ref::<ember_core::mtp::RoundFault>(),
                            Some(ember_core::mtp::RoundFault::Suppressed { .. })
                        )
                    {
                        if record_trace {
                            serve_out!(
                                "[mtp] retry round={rounds} graph={} slot=0 width-one \
                                 reason={error:#}",
                                plan.named.name
                            );
                        }
                        if let Some(identity) = ledger_attempt.as_ref() {
                            let round_us = u64::try_from(round_began.elapsed().as_micros())
                                .unwrap_or(u64::MAX);
                            let mut tail = executor_ledger::Outcome::new("suppressed");
                            tail.refusal = Some("suppressed_round".into());
                            tail.wall = executor_ledger::Wall {
                                plan_us,
                                stage_us: stage_us.saturating_sub(build_us),
                                build_us,
                                launch_us,
                                sync_us: sync_us.saturating_sub(launch_us),
                                read_us,
                                commit_us: 0,
                                round_us,
                                gate_us: gate_ns / 1_000,
                                ..executor_ledger::Wall::default()
                            };
                            executor_ledger::single_outcome(
                                identity,
                                record.offered,
                                record.accepted,
                                0,
                                None,
                                None,
                                None,
                                None,
                                tail,
                            );
                            executor_ledger::retry(identity, &plan.named.name, &[0]);
                        }
                        lane.force_width_one = true;
                        continue;
                    }
                    if record_trace {
                        serve_out!(
                            "[mtp] rollback round={rounds} graph={} slot=0 seq={seq} length={length} \
                             generation={} consumed={} generated={} sampled={} status={} error={} \
                             emitted={} offered={} accepted={} rejected={} copy_mask={:#x} cursor={} \
                             width={} vector={:?} reason={error:#}",
                            plan.named.name,
                            record.generation,
                            record.consumed,
                            record.generated,
                            record.sampled,
                            record.status,
                            record.error,
                            record.emitted,
                            record.offered,
                            record.accepted,
                            record.offered.saturating_sub(record.accepted),
                            record.copy_mask,
                            record.draft_cursor,
                            record.width,
                            record.vector()
                        );
                    }
                    if let Some(identity) = ledger_attempt.as_ref() {
                        let round_us =
                            u64::try_from(round_began.elapsed().as_micros()).unwrap_or(u64::MAX);
                        let mut tail = executor_ledger::Outcome::new("error");
                        tail.refusal = Some("commit_refused".into());
                        tail.wall = executor_ledger::Wall {
                            plan_us,
                            stage_us: stage_us.saturating_sub(build_us),
                            build_us,
                            launch_us,
                            sync_us: sync_us.saturating_sub(launch_us),
                            read_us,
                            commit_us: 0,
                            round_us,
                            gate_us: gate_ns / 1_000,
                            ..executor_ledger::Wall::default()
                        };
                        executor_ledger::single_outcome(
                            identity,
                            record.offered,
                            record.accepted,
                            0,
                            None,
                            None,
                            None,
                            None,
                            tail,
                        );
                    }
                    return Err(
                        error.context(format!("committing {} round {rounds}", plan.named.name))
                    );
                }
            };
            super::host_stop::apply_lane_host_stop(
                &mut lane,
                &mut host_stop_scan,
                &self.tokenizer,
                prev_len,
                Some(&outcome.publish),
            )?;
            let commit_us = u64::try_from(t_commit.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.acct(RoundSpan::Learn);
            // Acceptance is a timing-derived input: only the leader's copy is
            // planned, so a follower must not overwrite its own (docs/400 §4).
            if self.is_leader() {
                self.mtp_acceptance = lane.acceptance;
            }
            // The reference updates `LiveRequest.acceptance` inside completion,
            // with the record's post-round generated count and the survival row
            // by physical slot (`helios/src/scheduler.rs:2519-2531`). The
            // confidence forecast uses the pre-round count instead
            // (`helios/src/scheduler/rounds.rs:213`).
            let generated_after = u32::try_from(record.generated).unwrap_or(u32::MAX);
            let generated_before =
                generated_after.saturating_sub(u32::try_from(record.emitted).unwrap_or(u32::MAX));
            let rejected = record.emitted > record.accepted;
            let extent =
                crate::mtp_serve::survival_extent(record.offered, record.accepted, rejected);
            let survival_values =
                survival
                    .as_deref()
                    .filter(|row| !row.is_empty())
                    .and_then(
                        |row| match crate::mtp_serve::validate_survival(row, extent) {
                            Ok(()) => Some(row),
                            Err(error) => {
                                if record_trace {
                                    serve_out!(
                                "[mtp] survival invalid round={rounds} graph={} error={error}; \
                                 learning offered/accepted",
                                plan.named.name
                            );
                                }
                                None
                            }
                        },
                    );
            lane.observe_round(
                record.offered,
                record.accepted,
                rejected,
                generated_after,
                survival_values,
            );
            let ledger_confidence = confidence
                .as_ref()
                .and_then(|result| result.as_ref().ok())
                .cloned();
            let ledger_confidence_error = confidence
                .as_ref()
                .and_then(|result| result.as_ref().err())
                .map(|_| "confidence_read_failed".to_string());
            // The device reports the draft head's per-position confidence in
            // `proposal_confidence`; the reference multiplies it into a
            // cumulative prefix forecast and prices the next width from it
            // (`helios/src/scheduler/rounds.rs:206-224`). A package without
            // the frame (or a failed readback) keeps the population prior as
            // its forecast; the host-prefix profile above still learns.
            match confidence {
                Some(Ok(values)) if !values.is_empty() => {
                    if let Some(telemetry) = split_telemetry.take() {
                        if self.is_leader() || crate::rank_group::installed_ref().is_none() {
                            let lane_outcome = [crate::mtp_serve::split_depth::SplitLaneOutcome {
                                slot: 0,
                                generation: lane.lane.generation,
                                offered: extent,
                                accepted: record.accepted,
                                confidence: &values,
                                survival: survival_values,
                            }];
                            self.mtp_split_depth.observe_round(
                                telemetry.batch,
                                telemetry.packed,
                                telemetry.draft_us,
                                telemetry.mid_us,
                                telemetry.verify_us,
                                telemetry.steady,
                                outcome.round_tokens,
                                &lane_outcome,
                            );
                            if self.trace_tokens {
                                serve_out!(
                                    "[mtp] split proposal={} verify={} reason={} draft_us={} mid_us={} verify_us={} emitted={}",
                                    telemetry.proposal_name,
                                    telemetry.verify_name,
                                    telemetry.reason.as_str(),
                                    telemetry.draft_us,
                                    telemetry.mid_us,
                                    telemetry.verify_us,
                                    outcome.round_tokens
                                );
                            }
                        }
                    }
                    if let Some(pricing) = &mut self.crowded_pricing {
                        let mut round = Default::default();
                        pricing.observe(
                            &mut round,
                            0,
                            lane.lane.generation,
                            &lane.forecast,
                            crate::mtp_serve::crowded::Feedback {
                                confidence: &values[..values.len().min(length.saturating_sub(1))],
                                observed: extent,
                                accepted: record.accepted,
                                survival: survival_values,
                                generated_before,
                            },
                        );
                        pricing.finish(round);
                    }
                    lane.observe_confidence(&values, length, generated_before);
                    crate::mtp_serve::AcceptanceProfile::observe_population(
                        &mut self.mtp_forecast_prior,
                        &values,
                        length,
                    );
                    self.mtp_forecast_observed = true;
                }
                Some(Err(error)) if record_trace => {
                    serve_out!(
                        "[mtp] confidence unavailable round={rounds} graph={} error={error:#}",
                        plan.named.name
                    );
                }
                _ => {}
            }
            let previous = self.acct(RoundSpan::Publish);
            let t_sink = std::time::Instant::now();
            let published = on_token(&lane.lane.text);
            self.acct(previous);
            // Publication can lose the client after the device record was
            // committed. Preserve that row before returning the same error.
            let sink_us = u64::try_from(t_sink.elapsed().as_micros()).unwrap_or(u64::MAX);
            if outcome.publish.end == Some(ember_core::mtp::End::Stop) || lane.host_stopped {
                stopped = true;
            }
            // The whole round is the policy's unit: plan, stage, launch, sync,
            // readback, commit and sink. `emitted` is this round's count, not
            // the lane's text length.
            let round_micros = u64::try_from(round_began.elapsed().as_micros()).unwrap_or(u64::MAX);
            // The single-request speculative runner is one round at width one.
            // It feeds the same round histograms as the wave path, so a C1
            // boot's `ember_decode_lanes`/`ember_round_tokens` are not zero.
            record_decode_round(&mut self.metrics, 1, outcome.round_tokens, round_micros);
            self.metrics
                .phase
                .live_tokens()
                .record_decode(outcome.round_tokens as u64);
            self.record_pending_perf(round_micros);
            // One committed single-request round; the launch sample above
            // attaches by reference. A refused round emits no row.
            self.note_round_journal_mtp_single(
                request_id,
                lane.lane.generation,
                outcome.publish.offered,
                outcome.publish.accepted,
                outcome.round_tokens,
            );
            if outcome.round_tokens > 0 {
                let graph = plan.named.graph;
                self.note_planner_summary_spec(
                    graph.batch,
                    graph.width,
                    graph.packed,
                    outcome.round_tokens,
                    plan.probe,
                    ShapeFamily::of_graph(&plan.named.name),
                );
            }
            self.acct(RoundSpan::Record);
            // `EMBER_PROFILE_STEPS`: the same per-round line the wave arms
            // write. The board wait is zero here (no step plan on this path);
            // the fence delta is taken over the round's own span.
            if self.step_log.is_some() {
                let step_rec = crate::profile::StepRec {
                    step: 0,
                    lanes: 1,
                    plan_us,
                    stage_us: stage_us.saturating_sub(build_us),
                    upload_us,
                    build_us,
                    launch_us,
                    sync_us: sync_us.saturating_sub(launch_us),
                    read_us,
                    commit_us,
                    gate_us: gate_ns / 1_000,
                    board_us: 0,
                    board_wake_us: 0,
                    boundary_plan_us: self.boundary_plan_us,
                    window_plan_us: self.window_plan_us,
                    window_stage_us: 0,
                    wake_us,
                    fence_waits: fence_totals().0.saturating_sub(fence_before.0),
                    fence_sleep_us: fence_totals().1.saturating_sub(fence_before.1),
                    tokens: outcome.round_tokens,
                    ledger: {
                        let mut row = crate::profile::RoundLedgerRow::from_commit(
                            0,
                            plan.named.graph.packed,
                            plan.named.graph.drafts,
                            length,
                            &outcome.publish,
                            &lane.limits,
                            &lane.lane,
                        );
                        if lane.host_stopped {
                            row.round.end = crate::profile::RoundEnd::StopString;
                        }
                        if published.as_ref().is_err_and(|e| e.is::<ClientGone>()) {
                            row.round.end = crate::profile::RoundEnd::Disconnect;
                        }
                        vec![row]
                    },
                    width_reason: plan.width_reason_name(),
                    total_us: 0,
                    account: self.acct_cycle(),
                }
                .close();
                if let Some(log) = self.step_log.as_mut() {
                    log.record(&step_rec);
                }
            }
            if let Err(error) = published {
                let _ = executor_ledger::fail_attempt(seq, "publication_failed");
                return Err(on_write_error(error));
            }
            // Timing tables are measured on the leader and broadcast in the
            // step plan; a follower's wall clock must not become a decision.
            let ledger_kind = crate::mtp_serve::RoundKind::from_builds(
                self.graph_builds.saturating_sub(builds_before),
            );
            if self.is_leader() {
                self.mtp_costs
                    .observe_spec(1, outcome.round_tokens, round_micros, ledger_kind);
                self.mtp_round_costs.observe_committed(
                    &plan.named.name,
                    round_micros,
                    outcome.round_tokens,
                    record.offered,
                    record.accepted,
                    ledger_kind,
                    1,
                );
            }
            if let Some(identity) = ledger_attempt.as_ref() {
                let survival_error = survival
                    .as_ref()
                    .filter(|_| survival_values.is_none())
                    .map(|_| "validation_refused".to_string());
                let mut tail = executor_ledger::Outcome::new("success");
                tail.committed = 1;
                tail.confidence_error = ledger_confidence_error.clone();
                tail.survival_error = survival_error;
                tail.leader_wall_us = self.is_leader().then_some(round_micros);
                tail.leader_kind = Some(executor_ledger::kind_name(ledger_kind));
                tail.wall = executor_ledger::Wall {
                    plan_us,
                    stage_us: stage_us.saturating_sub(build_us),
                    build_us,
                    launch_us,
                    sync_us: sync_us.saturating_sub(launch_us),
                    read_us,
                    commit_us,
                    round_us: round_micros,
                    gate_us: gate_ns / 1_000,
                    ..executor_ledger::Wall::default()
                };
                executor_ledger::single_outcome(
                    identity,
                    record.offered,
                    record.accepted,
                    outcome.round_tokens,
                    ledger_confidence.as_deref(),
                    survival_values,
                    survival.as_ref().map(|_| survival_values.is_some()),
                    None,
                    tail,
                );
                executor_ledger::cost_sample(
                    "single",
                    Some(&plan.named.name),
                    None,
                    1,
                    outcome.round_tokens,
                    record.offered,
                    record.accepted,
                    round_micros,
                    ledger_kind,
                    self.is_leader(),
                );
            }
            if record_trace {
                *widths
                    .entry((
                        length,
                        record.offered,
                        outcome.round_tokens,
                        record.accepted,
                    ))
                    .or_insert(0) += 1;
                if length < max_width {
                    planned_short += 1;
                }
                if record.offered < length.saturating_sub(1) {
                    offered_short += 1;
                }
            }
            if record_trace {
                serve_out!(
                    "[mtp] round={rounds} graph={} slot=0 seq={seq} length={length} \
                     generation={} consumed={} generated={} sampled={} status={} error={} \
                     emitted={} offered={} accepted={} rejected={} copy_mask={:#x} cursor={} \
                     width={} vector={:?} published={:?} end={:?} us={} plan_us={} stage_us={} \
                     engram_us={} upload_us={} ple_us={} frame_us={} copy_us={} build_us={} \
                     uploads={} skipped={} staged_bytes={} sync_us={} read_us={} commit_us={} \
                     sink_us={} tok_per_s={:.2}",
                    plan.named.name,
                    record.generation,
                    record.consumed,
                    record.generated,
                    record.sampled,
                    record.status,
                    record.error,
                    // `emitted` is this round's published count, the same
                    // number `tok_per_s` and the policy use. The device record's
                    // cumulative `emitted` is not a round rate (review 373
                    // note 3).
                    outcome.round_tokens,
                    record.offered,
                    record.accepted,
                    record.offered.saturating_sub(record.accepted),
                    record.copy_mask,
                    record.draft_cursor,
                    record.width,
                    record.vector(),
                    outcome.publish.published,
                    outcome.publish.end,
                    round_micros,
                    plan_us,
                    stage_us,
                    engram_us,
                    upload_us,
                    ple_us,
                    frame_us,
                    copy_us,
                    build_us,
                    round_stager.uploads,
                    round_stager.skipped,
                    round_stager.bytes,
                    sync_us,
                    read_us,
                    commit_us,
                    sink_us,
                    outcome.round_tokens as f64 * 1_000_000.0 / round_micros.max(1) as f64
                );
            }
            if super::trace_ladder_enabled() {
                serve_out!(
                    "[    OK    ] MTP round {rounds}. {} L={length} emitted={} offered={} accepted={} out={} pending={:?}",
                    plan.named.name,
                    record.emitted,
                    record.offered,
                    record.accepted,
                    lane.lane.text.len(),
                    lane.lane.pending
                );
            }
            // The round committed and published; close its summary interval.
            self.finish_planner_summary_round(true);
        }
        // The round loop is the instrumented region; a request's next call
        // (or another lane's) starts outside it.
        self.acct_leave();
        prof.add("mtp_total", t_start.elapsed().as_micros() as u64);
        // The policy question the round-cost ticket asks: how often did the
        // host reserve fewer rows than the captured depth, and how often did
        // the device offer fewer drafts than the host reserved? `length` is the
        // staged ceiling (pending included); `offered` is the device record's
        // draft count. Printed once per request so a GPU cell can count them
        // rather than infer from a median.
        if self.trace_tokens {
            serve_out!(
                "[mtp] widths rounds={rounds} drafts={} max_width={max_width} \
                 planned_short={planned_short} offered_short={offered_short} per_round={widths:?}",
                catalog.max_drafts()
            );
        }
        // A default request keeps the pre-gate counter (the answer's length):
        // a stop token must not add one to `usage.completion_tokens` or
        // Ollama's `eval_count` when no suppression policy was requested.
        // With a gate policy the count is the lane's logical usage: the device
        // stages no stop ids for it, so `generated` includes the tail it
        // committed after an honored stop, which the client never sees.
        let usage_generated = if policy == EosPolicy::default() {
            lane.lane.text.len()
        } else {
            lane.lane.usage
        };
        Ok((
            lane.lane.text,
            stopped,
            usage_generated,
            cache_boundary,
            effective_resume,
            hit_refused,
        ))
    }
}

impl Serving {
    /// Enqueue a built frame's writes on the serving stream. Stream order puts
    /// these copies behind any earlier launch, so they cannot race a running
    /// predecessor's reads of the same input planes.
    ///
    /// Returns the zero-fallback buffers the copies read for writeless
    /// planes: the caller must keep the frame *and* them alive until the
    /// copies are proven complete (the round's `stream_sync`) —
    /// `cuMemcpyHtoDAsync` may read a source until the stream is
    /// synchronised. The counts are the copies enqueued; nothing is skipped.
    pub(crate) fn enqueue_spec_frame(
        &self,
        frame: &ember_core::frame::Frame,
    ) -> Result<(Vec<Vec<u8>>, wave_upload::UploadCounts)> {
        self.enqueue_spec_frame_on(frame, self.stream)
    }

    /// [`Self::enqueue_spec_frame`] on an explicit stream.
    ///
    /// The successor's H2D copies run on a staging stream gated by the current
    /// round's completion event. They must not be issued on the serving stream:
    /// a copy enqueued behind a running graph is executed only after the graph,
    /// which is the host boundary the redesign is removing. The caller keeps
    /// the returned zero fallbacks (and the frame) alive until the staging
    /// event has fired.
    pub(crate) fn enqueue_spec_frame_on(
        &self,
        frame: &ember_core::frame::Frame,
        stream: u64,
    ) -> Result<(Vec<Vec<u8>>, wave_upload::UploadCounts)> {
        let writes = frame.block(0);
        let mut counts = wave_upload::UploadCounts::default();
        let (packed, err) = wave_upload::enqueue_writes_coalesced_pageable_with(
            &writes,
            |write| self.s.staging.staging_va(write),
            |va, data| {
                self.s
                    .cuda
                    .copy_htod_async(stream, va, data)
                    .with_context(|| format!("MTP wave staging at {va:#x}"))?;
                counts.uploads += 1;
                counts.staged_bytes += data.len();
                Ok(())
            },
        );
        if let Some(error) = err {
            if let Some(buf) = packed {
                // At least one async copy was enqueued from `buf`. Drain
                // `stream` before dropping it; if the drain fails, leak `buf`
                // instead of freeing host memory under live DMA (#563).
                if self.s.cuda.stream_sync(stream).is_err() {
                    std::mem::forget(buf);
                }
            }
            return Err(error);
        }
        Ok((packed.into_iter().collect(), counts))
    }

    /// The round-cost table a speculative round plans from: the installed
    /// world table, which every rank received from the same step plan. The
    /// leader's live table is not a plan input (it is ahead of the world
    /// between two boards, #739); its report carries it and the plan installs
    /// it here.
    pub(crate) fn serial_round_costs(&self) -> crate::mtp_serve::RoundCosts {
        self.mtp_round_costs.clone()
    }

    /// Observed dense rate at this lane count, otherwise the sum of the
    /// calibrated seed prices for the launches the configured mode stages.
    pub(crate) fn dense_step_price_us(&self, lanes: usize) -> Option<u64> {
        if lanes == 0 {
            return None;
        }
        if let Some(rate) = self
            .mtp_costs
            .dense
            .get(lanes)
            .and_then(|window| window.rate())
        {
            if rate > 0.0 {
                return Some((lanes as f64 * 1_000_000.0 / f64::from(rate)).round() as u64);
            }
        }
        if self.decode_wave.per_lane() && lanes > 1 {
            let single = self.decode_costs.micros(1, 1);
            return single.checked_mul(u64::try_from(lanes).ok()?);
        }
        if self.decode_wave.cover() {
            let plan = self.cover_plan(lanes);
            let launches = plan.as_slice();
            if launches.is_empty() {
                return None;
            }
            let mut us = 0u64;
            for launch in launches {
                us = us.checked_add(self.decode_costs.micros(launch.width, launch.live))?;
            }
            return Some(us);
        }
        let sizes = crate::serve::decode_graph_groups_buf(
            &self.contracts.model,
            lanes,
            self.decode_wave,
            &self.decode_exclude,
        );
        let sizes = sizes.as_slice();
        if self.decode_wave.padded() {
            let &width = sizes.first()?;
            return Some(self.decode_costs.micros(width, lanes));
        }
        match sizes {
            [] => None,
            [width] => {
                // The exact-lane path launches `decode_graph_for(lanes)` with
                // `None` as the covering width; price that graph's width.
                let width = crate::serve::decode_graph_name_for(&self.contracts.model, lanes)
                    .and_then(|name| {
                        name.strip_prefix("decode")
                            .and_then(|digits| digits.parse::<usize>().ok())
                    })
                    .unwrap_or(*width);
                Some(self.decode_costs.micros(width, lanes))
            }
            widths => {
                let mut us = 0u64;
                for &width in widths {
                    us = us.checked_add(self.decode_costs.micros(width, width))?;
                }
                Some(us)
            }
        }
    }

    /// Populate `dense_us[1..]` using a single stack-only scan of the package's
    /// declared decode widths instead of scanning `model.graphs` per lane count.
    pub(in crate::serve) fn fill_dense_step_prices_us(&self, dense_us: &mut [Option<u64>]) {
        if dense_us.len() <= 1 {
            return;
        }
        let raw_widths = crate::serve::collect_decode_widths_desc(&self.contracts.model);
        let mut usable_desc = raw_widths.clone_buf();
        usable_desc.retain_usable(&self.decode_exclude);
        let mut usable_asc = if self.decode_wave.cover() {
            let mut asc = usable_desc.clone_buf();
            asc.reverse();
            Some(asc)
        } else {
            None
        };
        let raw_slice = raw_widths.as_slice();
        let usable_desc_slice = usable_desc.as_slice();
        let usable_asc_slice = usable_asc.as_mut().map(|buf| buf.as_slice());

        for (lanes, slot) in dense_us.iter_mut().enumerate().skip(1) {
            if let Some(rate) = self
                .mtp_costs
                .dense
                .get(lanes)
                .and_then(|window| window.rate())
            {
                if rate > 0.0 {
                    *slot = Some((lanes as f64 * 1_000_000.0 / f64::from(rate)).round() as u64);
                    continue;
                }
            }
            if self.decode_wave.per_lane() && lanes > 1 {
                *slot = u64::try_from(lanes)
                    .ok()
                    .and_then(|n| self.decode_costs.micros(1, 1).checked_mul(n));
                continue;
            }
            if self.decode_wave.cover() {
                let plan = if raw_slice.is_empty() {
                    crate::decode_cover::CoverPlan::Single(crate::decode_cover::CoverLaunch {
                        width: lanes,
                        live: lanes,
                    })
                } else {
                    crate::decode_cover::cover_plan(
                        lanes,
                        usable_asc_slice.unwrap_or(&[]),
                        &self.decode_costs,
                    )
                    .unwrap_or(crate::decode_cover::CoverPlan::Empty)
                };
                let launches = plan.as_slice();
                if launches.is_empty() {
                    *slot = None;
                } else {
                    let mut us = Some(0u64);
                    for launch in launches {
                        us = us.and_then(|acc| {
                            acc.checked_add(self.decode_costs.micros(launch.width, launch.live))
                        });
                    }
                    *slot = us;
                }
                continue;
            }
            if self.decode_wave.padded() {
                let width = raw_slice
                    .iter()
                    .copied()
                    .rev()
                    .find(|&w| w >= lanes)
                    .unwrap_or(lanes);
                *slot = Some(self.decode_costs.micros(width, lanes));
                continue;
            }
            let sizes = crate::serve::dense_graph_groups_from_usable_desc(
                if raw_slice.is_empty() {
                    &[]
                } else {
                    usable_desc_slice
                },
                lanes,
            );
            *slot = match sizes.as_slice() {
                [] => None,
                [width] => {
                    let width = raw_slice
                        .iter()
                        .copied()
                        .rev()
                        .find(|&w| w >= lanes)
                        .unwrap_or(*width);
                    Some(self.decode_costs.micros(width, lanes))
                }
                widths => {
                    let mut us = Some(0u64);
                    for &width in widths {
                        us = us.and_then(|acc| {
                            acc.checked_add(self.decode_costs.micros(width, width))
                        });
                    }
                    us
                }
            };
        }
    }

    /// The per-depth forecast prior a lane starts from at this boundary.
    ///
    /// A multi-lane cohort starts from the recorded agent-text acceptance
    /// ([`crate::mtp_serve::MULTI_LANE_AGENT_TEXT_PRIOR`]): the one-lane prose
    /// prior `0.5^(depth+1)` prices a full P32 packed round below the dense
    /// step even when every lane has a sidecar. The population prior takes
    /// over once a committed packed round's `proposal_confidence` frame has
    /// moved it ([`Self::mtp_forecast_observed`]). One lane keeps the
    /// reference's prior until then, as the recorded C1 arm tests expect.
    pub(crate) fn spec_forecast_prior(&self, lanes: usize) -> &[f32] {
        if lanes > 1 && !self.mtp_forecast_observed {
            &crate::mtp_serve::MULTI_LANE_AGENT_TEXT_PRIOR
        } else {
            &self.mtp_forecast_prior
        }
    }

    /// Whether `EMBER_TRACE_REPEAT_LOGITS` can attribute this launch's rows.
    ///
    /// The receipt is single-lane and batch one by construction: there the
    /// target row `j` is verification position `j` for the one submitted lane.
    /// A multi-lane or multi-row graph allocates its verification rows inside
    /// the captured program, so the host cannot prove which physical row
    /// belongs to which request and this returns false rather than guessing.
    fn repeat_logits_candidate(&self, graph: &str, lanes: usize, submitted: &[usize]) -> bool {
        self.gathers_repeat_logits()
            && lanes == 1
            && submitted.len() == 1
            && submitted[0] == 0
            && crate::logits_gather::repeat_logits::single_lane_graph(graph)
    }
}

/// The host-boundary redesign's speculative path: one round in flight, the
/// next round's board rendezvous, plan and frame staged while the device runs.
///
/// This block is the successor to [`Serving::decode_spec_wave`] for the
/// single-lane steady state. Everything here is host work: the board call, the
/// plan, the frame build, the H2D copies and the Engram ticket. The device
/// still sees one launch at a time and the same captured graph; no second
/// executable is created.
impl Serving {
    /// Run the boot's three-build probe for every captured speculative graph.
    ///
    /// A graph whose frame moves with the accepted count or the pending token
    /// cannot be staged before the round commits. Those graphs keep today's
    /// post-sync order, and the boot line says which they are. The probe builds
    /// and drops host frames only; it launches nothing and needs no session.
    pub(crate) fn probe_spec_frames(&mut self) {
        let Some(catalog) = self.mtp_catalog.clone() else {
            return;
        };
        if !self.mtp {
            return;
        }
        let mut independent = 0usize;
        let mut bound: Vec<String> = Vec::new();
        let mut unprobed: Vec<String> = Vec::new();
        // A speculative frame's page tables are staged from the request's
        // window, and an empty window stages no page row at all. Probe with a
        // window as wide as the package's page-table row, filled with one
        // valid id: every graph then stages every input, so a skipped
        // `page_tables` cannot masquerade as a counter-bound graph.
        let page_row = usize::try_from(self.page_table_reach).unwrap_or(1).max(1);
        let pages = vec![1i32; page_row];
        let graphs: Vec<&crate::mtp_serve::NamedSpecGraph> = catalog
            .boot_graphs(self.mtp_split_enabled || self.packed_masks.is_some())
            .collect();
        if graphs.is_empty() {
            return;
        }
        let specs: Vec<(&str, usize, u64)> = graphs
            .iter()
            .map(|named| {
                (
                    named.name.as_str(),
                    named.graph.width.max(1),
                    catalog.execution_rows_for(named),
                )
            })
            .collect();
        let cpus = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1);
        let ranks_in_process = crate::rank_group::installed()
            .map_or(1, |w| w.degree())
            .max(1);
        let workers = (cpus / ranks_in_process).clamp(1, 8);
        let verdicts = crate::contract_spec::probe_spec_graphs_parallel(
            &self.contracts,
            &self.s.plan,
            &self.eos,
            &pages,
            &specs,
            workers,
        );
        for (named, verdict) in graphs.into_iter().zip(verdicts) {
            match verdict {
                Ok(crate::contract_spec::SpecFrameOutcome::Independent) => {
                    independent += 1;
                    self.spec_frame_probe.insert(
                        named.name.clone(),
                        Some(crate::contract_spec::SpecFrameOutcome::Independent),
                    );
                }
                Ok(outcome) => {
                    bound.push(format!("{}={outcome:?}", named.name));
                    self.spec_frame_probe
                        .insert(named.name.clone(), Some(outcome));
                }
                Err(error) => {
                    unprobed.push(format!("{}={error:#}", named.name));
                    self.spec_frame_probe.insert(named.name.clone(), None);
                }
            }
        }
        if !bound.is_empty() || !unprobed.is_empty() {
            serve_out!(
                "[  boot  ] Spec stage.  {} graph(s) bind the outcome counters and {} could not \
                 be probed; those keep the post-sync order: {} {}",
                bound.len(),
                unprobed.len(),
                bound.join(", "),
                unprobed.join(", "),
            );
        } else if independent > 0 {
            serve_out!(
                "[  boot  ] Spec stage.  {independent} captured graph(s) stage an \
                 outcome-independent frame; the next round's board, plan and arm run while the \
                 device holds the current one"
            );
        }
    }

    /// Whether a captured graph may have its successor frame staged before the
    /// current round commits. The default is off until the three-build probe
    /// has answered `Independent`; `None` is a probe failure, not a pass.
    pub(crate) fn spec_frame_is_outcome_independent(&self, graph: &str) -> bool {
        matches!(
            self.spec_frame_probe.get(graph),
            Some(Some(crate::contract_spec::SpecFrameOutcome::Independent))
        )
    }

    /// Why a live set must wait for the post-sync path. A speculative successor
    /// needs one eligible lane, no pending join or host read, and a page row
    /// that is funded or that the successor's window can fund
    /// ([`Self::fund_window_pages`]).
    pub(crate) fn spec_pipeline_refusal(&self, live: &[Live]) -> Option<QueueRefusal> {
        if live.len() != 1 {
            return Some(QueueRefusal::NotSingle);
        }
        if self.deterministic {
            return Some(QueueRefusal::Deterministic);
        }
        #[cfg(test)]
        let cpu_replay = self.s.session.is_none() && !crate::serve::sim4::replay_votes_pipeline();
        #[cfg(not(test))]
        let cpu_replay = self.s.session.is_none();
        if cpu_replay {
            return Some(QueueRefusal::CpuReplay);
        }
        if self.logits_dump.is_some() {
            return Some(QueueRefusal::LogitsDump);
        }
        // The world's join fact, never this rank's pre-boundary sample: the
        // refusal decides the pipeline bit the decode-stage vote compares, and
        // one rank that sampled an announcement its peers had not seen split
        // the vote (#998). A prepared join cannot exist here: pre-admission is
        // off on a speculative boot (`pre_admit_next_join`).
        if self.world_join_pending {
            return Some(QueueRefusal::JoinPending);
        }
        let lane = &live[0];
        if lane.gone || lane.done {
            return Some(QueueRefusal::LaneFinished);
        }
        let Some(sidecar) = lane.mtp.as_ref() else {
            return Some(QueueRefusal::DenseLane);
        };
        if sidecar.force_width_one || sidecar.width_one() {
            return Some(QueueRefusal::WidthOnePinned);
        }
        if self
            .packed_masks
            .as_ref()
            .is_some_and(|masks| lane.needs_packed_mask() || !masks.is_row_neutral(0))
        {
            // A constrained lane needs the midpoint mask update; a neutral lane
            // runs one serial round to clear physical row 0 if a prior user left
            // it dirty, then resumes two-in-flight pipelining.
            return Some(QueueRefusal::OutcomeDependent);
        }
        if lane.logprobs.is_some() || lane.grammar.is_some() {
            return Some(QueueRefusal::HostReadsRecord);
        }
        if let Some(reason) = self.pooled_window_refusal(lane) {
            return Some(reason);
        }
        if self.spec_next_step.is_none() {
            return Some(QueueRefusal::NoNextStep);
        }
        if self.spec_inflight {
            return Some(QueueRefusal::Inflight);
        }
        self.spec_pipeline_round_refusal(lane)
    }

    /// The world-plan half of [`Self::spec_pipeline_refusal`]: the facts that
    /// decide whether this boundary has a round the staged path may launch.
    ///
    /// [`Self::staged_boundary`] is the one decision the pipeline also makes:
    /// a staged successor is this boundary's round when the prepared plan was
    /// installed, or when a fresh plan names the same planned round; it must
    /// still cover the lane and fit its post-commit ceiling. When it does not,
    /// the plan's carried round is the fallback; when the plan names none, the
    /// boundary takes the grouped serial path. A plan without a round is
    /// therefore never a request failure, and a steady staged boundary never
    /// enters the fence.
    ///
    /// The boot's three-build probe is the other gate: a package whose next
    /// frame reads the accepted count or the pending token keeps today's
    /// post-sync order for the whole boot. The round itself is the world
    /// plan's (`StepPlan::spec_round`): a rank stages the carried graph and
    /// lengths, never a rung it derived from its own table.
    pub(crate) fn spec_pipeline_round_refusal(&self, lane: &Live) -> Option<QueueRefusal> {
        if self.spec_staged.is_some() && self.staged_boundary(lane) == StagedBoundary::Launch {
            return None;
        }
        match self.spec_round.as_ref() {
            Some(round)
                if self.split_plan_is_outcome_independent(round, self.mtp_catalog.as_ref()) =>
            {
                None
            }
            Some(_) => Some(QueueRefusal::OutcomeDependent),
            None => Some(QueueRefusal::NoPlanRound),
        }
    }

    /// The round one lane would stage, planned from `costs`.
    ///
    /// `costs` is the only table the decision may read: the leader's live
    /// table when its step report decides the round, and never a follower's
    /// copy. The plan carries that decision to every rank
    /// (`StepPlan::spec_round`), so no rank re-derives a rung from a table the
    /// leader has already advanced (#739).
    pub(crate) fn spec_round_plan_for(
        &self,
        catalog: &crate::mtp_serve::SpeculativeCatalog,
        lane: &Live,
        costs: &crate::mtp_serve::RoundCosts,
    ) -> Result<crate::mtp_serve::RoundPlan> {
        let sidecar = lane
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a dense lane reached the speculative pipeline"))?;
        if sidecar.forecast.rounds() > 0 {
            return catalog
                .plan_with_costs(std::slice::from_ref(sidecar), &self.mtp_policy, costs)
                .context("planning a pipelined MTP round");
        }
        let mut seeded = sidecar.clone_for_planning();
        seeded.seed_forecast(&self.mtp_forecast_prior, seeded.lane.generated as u32);
        let plan = catalog
            .plan_with_costs(std::slice::from_ref(&seeded), &self.mtp_policy, costs)
            .context("planning a pipelined MTP round")?;
        Ok(plan)
    }

    /// Build one round's frame and enqueue its staging pass. `during_flight`
    /// selects the staging stream; the wave's first round keeps today's
    /// serving-stream order.
    ///
    /// No Engram ticket is armed here, not even for a successor staged while
    /// its predecessor runs: whether that successor is launched behind the
    /// running round or only at the next boundary is decided after this stage
    /// (`finish_spec_round`). A ticket armed for a graph that is not launched
    /// parks the table's mailbox worker on the ring for a word no graph
    /// writes, until `MAILBOX_TIMEOUT`, and the successor's own launch then
    /// reports that timeout (#998). The launch arms its ticket
    /// (`submit_spec_round`).
    fn stage_spec_round(
        &mut self,
        plan: &crate::mtp_serve::RoundPlan,
        lane: &Live,
        catalog: Option<&crate::mtp_serve::SpeculativeCatalog>,
        during_flight: bool,
    ) -> Result<StagedSpecRound> {
        let stage_began = std::time::Instant::now();
        let sidecar = lane
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a dense lane reached the speculative stager"))?;
        let (split_graphs, proposal_plan_owned, execution_rows) = {
            let resolved_catalog = catalog.or(self.mtp_catalog.as_ref()).ok_or_else(|| {
                anyhow::anyhow!("a speculative lane reached the stager without a catalog")
            })?;
            let split_graphs = self.split_round_graphs(resolved_catalog, plan);
            let proposal_plan_owned = split_graphs.as_ref().map(|(proposal, _)| {
                Self::split_proposal_plan(proposal, plan, std::slice::from_ref(sidecar))
            });
            let active_plan = proposal_plan_owned.as_ref().unwrap_or(plan);
            let execution_rows = resolved_catalog.execution_rows_for(&active_plan.named);
            (split_graphs, proposal_plan_owned, execution_rows)
        };
        let plan = proposal_plan_owned.as_ref().unwrap_or(plan);
        // The PLE mailbox is written by the previous launch, so its rows can
        // only be fetched after that launch's sync. A first round (staged on
        // the serving stream, after the sequential path's sync) fetches here;
        // a successor fetches in `decode_spec_pipeline` after its predecessor's
        // sync, because during the device window the mailbox is still being
        // written.
        if !during_flight {
            self.acct(RoundSpan::Ple);
            let rows = split_graphs
                .as_ref()
                .and_then(|(_, verifiers)| verifiers.iter().map(|v| v.graph.packed).max())
                .unwrap_or_else(|| plan.ple_rows())
                .max(1);
            self.mtp_fetch_ple(rows)?;
        }
        let length = plan.lengths[0]
            .ok_or_else(|| anyhow::anyhow!("the live MTP lane planned no inputs"))?;
        if length == 0 || length > plan.named.graph.width {
            anyhow::bail!(
                "the staged plan reserves {length} input(s) outside {}'s 1..={} width",
                plan.named.name,
                plan.named.graph.width
            );
        }
        let state_slot = crate::contract_stage::speculative_state_slot(lane.slot, execution_rows);
        let sequence = self.wave_sequence(std::slice::from_ref(sidecar));
        let stage_lane = crate::contract_stage::SpecStageLane {
            row: 0,
            slot: lane.slot,
            state_slot,
            generation: sidecar.lane.generation,
            consumed: sidecar.lane.consumed as i64,
            length,
            pending: sidecar.lane.pending.map(i64::from).unwrap_or(-1),
            pages: &lane.pages,
            seed: lane.sampling.seed,
            top_k: lane.sampling.top_k,
            eos_count: sidecar.device_eos_count(),
        };
        enum PackedC1 {
            Active(crate::contract_stage::Report),
            Ring {
                slot_idx: usize,
                report: crate::contract_stage::Report,
            },
            Fallback(ember_core::Frame, crate::contract_stage::Report),
        }
        self.acct(RoundSpan::Frame);
        let t_frame = std::time::Instant::now();
        let packed = if self.s.session.is_some() && self.wave_resident.is_enabled() {
            let slot_idx = if during_flight {
                self.wide_stage.acquire_c1_upload_slot(&self.s.cuda)
            } else {
                None
            };
            let wide = &mut self.wide_stage;
            if let Some(entry) =
                wide.compiled
                    .get_or_compile(&self.contracts, &self.s.plan, &plan.named.name)
            {
                let contract = &self.contracts.model.graphs[entry.graph_idx];
                if during_flight {
                    if let Some(idx) = slot_idx {
                        wide.c1_uploads[idx]
                            .upload
                            .pack_speculative_round_compiled(
                                &entry.compiled,
                                contract,
                                entry.spec,
                                &self.contracts,
                                &self.s.plan,
                                &plan.named.name,
                                stage_lane,
                                sequence,
                                lane.budget,
                                &lane.sampling,
                                &self.eos,
                                execution_rows,
                                &self.wave_resident,
                                true,
                            )?
                            .map(|report| PackedC1::Ring {
                                slot_idx: idx,
                                report,
                            })
                    } else {
                        None
                    }
                } else if !self.wave_upload.is_unsynced() && !self.wave_upload.is_lock_failed() {
                    self.wave_upload
                        .pack_speculative_round_compiled(
                            &entry.compiled,
                            contract,
                            entry.spec,
                            &self.contracts,
                            &self.s.plan,
                            &plan.named.name,
                            stage_lane,
                            sequence,
                            lane.budget,
                            &lane.sampling,
                            &self.eos,
                            execution_rows,
                            &self.wave_resident,
                            false,
                        )?
                        .map(PackedC1::Active)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        let packed = match packed {
            Some(packed) => packed,
            None => {
                let (contracts, load_plan, eos, cache) = self.contract_stage_parts();
                let (frame, report) =
                    crate::contract_stage::speculative_round_compiled_skip_resident_masks(
                        cache,
                        contracts,
                        load_plan,
                        &plan.named.name,
                        stage_lane,
                        sequence,
                        lane.budget,
                        &lane.sampling,
                        eos,
                        execution_rows,
                        ember_core::stage_contract::SlotMask::EMPTY,
                    )?;
                PackedC1::Fallback(frame, report)
            }
        };
        let frame_us = micros(t_frame);
        let builds_before = self.graph_builds;
        let t_build = self.step_log.is_some().then(std::time::Instant::now);
        self.acct(RoundSpan::Build);
        let exec = self.ensure_built(&plan.named.name, false, None, None)?;
        let build_us = t_build.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        self.acct(RoundSpan::H2d);
        let (report, zeros, staged, upload_event, upload_counts) = match packed {
            PackedC1::Active(report) => {
                if let Err(error) =
                    self.wave_upload
                        .enqueue_copies_on(&self.s.cuda, self.stream, "MTP C1 round")
                {
                    self.wave_upload.clear_pending_resident();
                    self.wide_stage.clear_c1_resident_tracking();
                    self.wave_resident.invalidate();
                    return Err(error);
                }
                let counts = self.wave_upload.counts();
                let mut ops = self.wave_upload.take_pending_resident();
                self.wave_resident.set_in_flight_drain(&mut ops);
                self.wide_stage.set_c1_active_wave_upload_seq(sequence);
                (report, Vec::new(), None, None, counts)
            }
            PackedC1::Ring { slot_idx, report } => {
                let upload = match self.spec_upload_stream {
                    Some(stream) => stream,
                    None => {
                        let stream = self.s.cuda.stream_create()?;
                        self.spec_upload_stream = Some(stream);
                        stream
                    }
                };
                let consumer = self.spec_consumer_event()?;
                let slot_event = match self.wide_stage.c1_uploads[slot_idx].done_event {
                    Some(ev) => ev,
                    None => {
                        let ev = self.s.cuda.event_create_disable_timing()?;
                        self.wide_stage.c1_uploads[slot_idx].done_event = Some(ev);
                        ev
                    }
                };
                if let Err(error) = self.s.cuda.stream_wait_event(upload, consumer) {
                    self.wide_stage.c1_uploads[slot_idx]
                        .upload
                        .clear_pending_resident();
                    self.wide_stage.clear_c1_resident_tracking();
                    self.wave_resident.invalidate();
                    return Err(error);
                }
                if let Err(error) = self.wide_stage.c1_uploads[slot_idx]
                    .upload
                    .enqueue_copies_on(&self.s.cuda, upload, "MTP C1 staged round")
                {
                    self.wide_stage.c1_uploads[slot_idx]
                        .upload
                        .clear_pending_resident();
                    self.wide_stage.clear_c1_resident_tracking();
                    self.wave_resident.invalidate();
                    return Err(error);
                }
                if let Err(error) = self.s.cuda.event_record(slot_event, upload) {
                    // Drop the event handle from the slot so a previously
                    // completed event can never prove this round's copies done.
                    self.wide_stage.c1_uploads[slot_idx].done_event = None;
                    self.wide_stage.c1_uploads[slot_idx]
                        .upload
                        .clear_pending_resident();
                    self.wide_stage.clear_c1_resident_tracking();
                    self.wave_resident.invalidate();
                    return Err(error);
                }
                let counts = self.wide_stage.c1_uploads[slot_idx].upload.counts();
                let ops = self.wide_stage.c1_uploads[slot_idx]
                    .upload
                    .take_pending_resident();
                self.wide_stage
                    .set_c1_pending_resident(sequence, self.wave_resident.epoch(), ops);
                self.wide_stage.c1_upload_next = 1 - slot_idx;
                (report, Vec::new(), None, Some(slot_event), counts)
            }
            PackedC1::Fallback(frame, report) => {
                self.wide_stage.clear_c1_resident_tracking();
                self.wave_resident.invalidate();
                if during_flight {
                    let upload = match self.spec_upload_stream {
                        Some(stream) => stream,
                        None => {
                            let stream = self.s.cuda.stream_create()?;
                            self.spec_upload_stream = Some(stream);
                            stream
                        }
                    };
                    let consumer = self.spec_consumer_event()?;
                    self.s.cuda.stream_wait_event(upload, consumer)?;
                    let (zeros, counts) = self.enqueue_spec_frame_on(&frame, upload)?;
                    let event = self.spec_upload_event()?;
                    self.s.cuda.event_record(event, upload)?;
                    (report, zeros, Some(frame), Some(event), counts)
                } else {
                    let (zeros, counts) = self.enqueue_spec_frame(&frame)?;
                    (report, zeros, Some(frame), None, counts)
                }
            }
        };
        self.note_spec_frame_built(during_flight);
        let ledger_decision = executor_ledger::decision_for(Some(plan));
        let ledger_step = self
            .spec_next_step
            .or_else(|| self.current_plan.as_ref().map(|plan| plan.step));
        if crate::planner_ledger::enabled() {
            let _ = executor_ledger::stage(
                "spec",
                plan,
                sequence,
                ledger_decision,
                ledger_decision.map(|_| "primary"),
                None,
                ledger_step,
                executor_ledger::next_round(),
                lane.slot,
                sidecar.lane.generation,
                self.graph_builds > builds_before,
                build_us,
                micros(stage_began),
                during_flight,
            );
        }
        Ok(StagedSpecRound {
            plan: plan.clone(),
            graph: plan.named.name.clone(),
            sequence,
            frame: report.frame,
            lengths: plan.lengths.clone(),
            slots: vec![usize::try_from(lane.slot).unwrap_or(usize::MAX)],
            generations: vec![sidecar.lane.generation],
            pages_len: lane.pages.len(),
            exec,
            staged,
            zeros,
            ticket: None,
            upload_event,
            upload_counts,
            stage_began,
            launched_at: stage_began,
            plan_us: 0,
            stage_us: frame_us,
            builds_before,
            queued: false,
            launch_us: 0,
            build_us,
            gate_us: 0,
            gate_ns: 0,
            events: None,
            events_ok: false,
            wake_us: None,
            board_wait_us: 0,
            board_wake_us: 0,
            fence_before: (0, 0),
            split: split_graphs.map(|(proposal, verifiers)| StagedSplitRound {
                proposal,
                verifiers,
                round_started_at: stage_began,
                draft_us: 0,
                mid_us: 0,
                reason: crate::mtp_serve::split_depth::SplitVerifyReason::Dinkelbach,
                verify_launched: false,
                confidence: None,
            }),
        })
    }

    /// The staging stream's consumer event: recorded after the current launch,
    /// so the successor's H2D copies wait for the graph that reads the same
    /// input planes. The event is created once and reused; the context frees it.
    pub(super) fn spec_consumer_event(&mut self) -> Result<u64> {
        if let Some(event) = self.spec_consumer_event {
            return Ok(event);
        }
        let event = self.s.cuda.event_create_disable_timing()?;
        self.spec_consumer_event = Some(event);
        // The name must read as the launch's completion: the event is recorded
        // by `submit_spec_round` after every launch, never at creation.
        Ok(event)
    }

    /// The staging stream's completion event, waited on by the serving stream
    /// immediately before the successor launch. Created once, reused.
    fn spec_upload_event(&mut self) -> Result<u64> {
        if let Some(event) = self.spec_upload_event {
            return Ok(event);
        }
        let event = self.s.cuda.event_create_disable_timing()?;
        self.spec_upload_event = Some(event);
        Ok(event)
    }

    /// Launch the staged round and keep exactly-one-in-flight as an assertion,
    /// not a comment.
    pub(crate) fn launch_staged_spec_round(
        &mut self,
        mut staged: StagedSpecRound,
        lane: &Live,
    ) -> Result<()> {
        assert!(
            !self.spec_inflight && self.spec_queue.round.is_none(),
            "exactly one speculative round may be in flight"
        );
        debug_assert!(
            lane.mtp.is_some(),
            "a staged speculative launch names a sidecar lane"
        );
        // The previous round's post-sync tail must be complete: its read and
        // commit happened, and this launch is its one allowed successor. A
        // missing read or commit is a typed failure, not a silently reordered
        // round.
        if self.spec_post_sync_tail.has_read() {
            self.spec_post_sync_tail.launch()?;
            self.spec_post_sync_tail.reset()?;
        }
        if staged.upload_event.is_some() {
            if let Some(mut ops) = self
                .wide_stage
                .take_c1_pending_resident(Some(staged.sequence), self.wave_resident.epoch())
            {
                self.wave_resident.set_in_flight_drain(&mut ops);
            } else if self.s.session.is_some() {
                self.wave_resident.invalidate();
            }
        }
        let is_unverified_split = staged
            .split
            .as_ref()
            .is_some_and(|split| !split.verify_launched);
        let launched_at = match self.submit_spec_round(&mut staged, false) {
            Ok(at) => at,
            Err(error) => {
                self.wide_stage.clear_c1_resident_tracking();
                self.wave_resident.invalidate();
                return Err(error);
            }
        };
        if is_unverified_split {
            if let Some(split) = staged.split.as_mut() {
                split.round_started_at = launched_at;
            }
            self.complete_staged_split_to_verify(&mut staged, lane, false)?;
        }
        let previous = self.spec_ready_at;
        let post_sync = self.spec_post_sync_start.unwrap_or(staged.stage_began);
        self.spec_idle = idle_window(previous, post_sync, launched_at);
        self.spec_inflight = true;
        self.spec_post_sync_launches = self.spec_post_sync_launches.saturating_add(1);
        self.spec_inflight_round = Some(staged);
        Ok(())
    }

    /// Put `staged` on the serving stream: order it behind its staging pass,
    /// arm its Engram ticket and launch `staged.exec`, and record the consumer
    /// event the next staging pass waits on. The ticket is armed only here,
    /// for a graph this call launches, whether behind the running round or at
    /// the boundary (`stage_spec_round`). Returns the instant the launch call
    /// came back.
    pub(super) fn submit_spec_round(
        &mut self,
        staged: &mut StagedSpecRound,
        queued: bool,
    ) -> Result<std::time::Instant> {
        if let Some(event) = staged.upload_event {
            self.s.cuda.stream_wait_event(self.stream, event)?;
        }
        let is_split_proposal = staged
            .split
            .as_ref()
            .is_some_and(|split| !split.verify_launched);
        self.submission = staged.sequence;
        let graph = staged.graph.clone();
        if is_split_proposal {
            // Phase 1 (`packed-proposal`) runs no target decoder and consumes
            // no Engram rows. Launch it with zero Engram tokens and record
            // `proposal_done_event` (leaving `spec_consumer_event`, timeline
            // events, and round-cost accounting for phase 2 `packed-verify`).
            let t_launch = std::time::Instant::now();
            let _ticket = self.launch_with_engram(staged.exec, &graph, staged.sequence, 0, 0)?;
            staged.launch_us = micros(t_launch);
            if self.s.session.is_some() {
                let done = self.split_proposal_done_event()?;
                self.s.cuda.event_record(done, self.stream)?;
            }
            let launched_at = std::time::Instant::now();
            staged.launched_at = launched_at;
            return Ok(launched_at);
        }
        let (engram_tokens, engram_live) = if self.engram_full() && self.engram_consumes(&graph) {
            if staged.split.is_some() {
                split_stage::verify_engram_extent(&staged.plan)
            } else {
                let packed = staged.plan.named.graph.packed;
                (packed, packed)
            }
        } else {
            (0, 0)
        };
        staged.fence_before = fence_totals();
        self.acct(RoundSpan::EngramArm);
        let events = self.arm_spec_launch_events();
        let t_launch = std::time::Instant::now();
        let launched = self.launch_with_engram(
            staged.exec,
            &graph,
            staged.sequence,
            engram_tokens,
            engram_live,
        );
        self.timeline_launch.set(None);
        staged.launch_us = micros(t_launch);
        staged.gate_ns = self.timeline_gate_ns.get();
        staged.gate_us = staged.gate_ns / 1_000;
        staged.events_ok = self.timeline_events_ok.get();
        staged.events = events;
        let ticket = launched?;
        let ledger_length = staged.lengths.first().copied().flatten().unwrap_or(1);
        let ledger_build = self.graph_builds.saturating_sub(staged.builds_before) > 0;
        let _ = executor_ledger::take_staged_launch_single(
            staged.sequence,
            &staged.plan,
            staged.slots.first().copied().unwrap_or(0) as i64,
            staged.generations.first().copied().unwrap_or(0),
            ledger_length,
            ledger_build,
            staged.build_us,
            staged.stage_us,
            queued,
        );
        self.measured_round_costs.note_launched(&graph);
        // Record the consumer edge the successor's staging stream waits on.
        // It is after this launch on the serving stream, so a copy cannot race
        // this graph's reads of the input planes.
        if self.s.session.is_some() {
            let consumer = match self.spec_consumer_event() {
                Ok(consumer) => consumer,
                Err(error) => {
                    let _ = executor_ledger::fail_attempt(staged.sequence, "launch_tail_failed");
                    return Err(error);
                }
            };
            if let Err(error) = self.s.cuda.event_record(consumer, self.stream) {
                let _ = executor_ledger::fail_attempt(staged.sequence, "launch_tail_failed");
                return Err(error);
            }
        }
        let launched_at = std::time::Instant::now();
        staged.ticket = ticket;
        staged.launched_at = launched_at;
        Ok(launched_at)
    }

    /// Fence a staged round that will never launch.
    ///
    /// The H2D copies were enqueued on the staging stream; the host source
    /// bytes must not be freed before they complete. The serving stream is
    /// ordered behind the staging event and the bytes are retained until
    /// [`Self::reap_fenced_specs`] proves the copies complete, so the host does
    /// not block on the staging stream. The Engram guard is aborted here: that
    /// is the delivery's only legal disposition for an unlaunched frame.
    pub(crate) fn abandon_staged_spec_round(&mut self) -> Result<()> {
        let Some(staged) = self.spec_staged.take() else {
            return Ok(());
        };
        self.fence_staged_round(staged, "abandon_staged")
    }

    /// Prepare the next boundary's plan and the successor round while the
    /// current round is on the device. Returns `None` when the lane is about
    /// to spend its budget and the board and frame would be wasted.
    pub(super) fn prepare_spec_successor(
        &mut self,
        lane: &mut Live,
        catalog: Option<&crate::mtp_serve::SpeculativeCatalog>,
    ) -> Result<Option<StagedSpecRound>> {
        self.spec_queue.prepare_refusal = None;
        if self
            .packed_masks
            .as_ref()
            .is_some_and(|masks| lane.needs_packed_mask() || !masks.is_row_neutral(0))
        {
            self.spec_queue.prepare_refusal = Some(QueueRefusal::OutcomeDependent);
            return Ok(None);
        }
        let Some(step) = self.spec_next_step else {
            self.spec_queue.prepare_refusal = Some(QueueRefusal::NoNextStep);
            return Ok(None);
        };
        let sidecar = lane
            .mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a dense lane reached the successor stager"))?;
        let width = catalog
            .or(self.mtp_catalog.as_ref())
            .ok_or_else(|| {
                anyhow::anyhow!("a speculative lane reached the batch without a catalog")
            })?
            .max_drafts()
            .saturating_add(1);
        if sidecar.lane.generated.saturating_add(width) >= lane.budget as usize {
            self.spec_queue.prepare_refusal = Some(QueueRefusal::BudgetTail);
            return Ok(None);
        }
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(staged) = self.spec_queue.test_successor.take() {
                return Ok(Some(staged));
            }
        }
        let t_plan = std::time::Instant::now();
        // The board is this rank's plan work; its wait is carved from the
        // current span by `note_plan_wait`, so the span here must be `Plan`.
        self.acct(RoundSpan::Plan);
        // The board runs first: it installs rank 0's live table as the world
        // table and carries the round rank 0 chose from it
        // (`StepPlan::spec_round`). Planning the successor before this install
        // let the leader read samples its peers did not have yet, which is the
        // wave-2 launch-gate identity mismatch of #739.
        let plan = self.prepare_step_plan(
            std::slice::from_ref(lane),
            step,
            &self.spec_next_pool.clone(),
        )?;
        let plan_us = micros(t_plan);
        let Some(round) = self.spec_round.take() else {
            self.spec_queue.prepare_refusal = Some(QueueRefusal::NoPlanRound);
            return Ok(None);
        };
        if !self.split_plan_is_outcome_independent(&round, catalog.or(self.mtp_catalog.as_ref())) {
            self.spec_queue.prepare_refusal = Some(QueueRefusal::OutcomeDependent);
            return Ok(None);
        }
        self.fund_window_pages(lane, plan.free_pages)?;
        let mut staged = self.stage_spec_round(&round, lane, catalog, true)?;
        staged.plan_us = plan_us;
        staged.board_wait_us = self.plan_board_wait_us;
        staged.board_wake_us = self.plan_board_wake_us;
        Ok(Some(staged))
    }

    /// Price a successor while the device runs. The full post-commit board
    /// still runs once: only the expensive graph search is projected. A peer
    /// never branches on this cache and no shared device plane is touched.
    pub(crate) fn prepare_wide_successor(&mut self, lanes: &[Live]) {
        if let Some(step) = self.spec_next_step {
            if self.is_leader() && self.spec_next_pool.is_empty() {
                let projected =
                    crate::planner_ledger::wave::with_projection(|| self.wide_cohort_plan(lanes))
                        .map(crate::serve::planner_summary::mark_device_window_plan);
                self.projected_wide =
                    projected.map(|plan| (self.generation, step, std::sync::Arc::new(plan)));
            }
        }
    }

    /// Run one pipelined speculative round for a single live lane.
    ///
    /// The first round of a wave has no predecessor, so its frame is staged on
    /// the serving stream exactly as today. Every later round launches the
    /// frame staged during the previous round's device window. Its own
    /// successor is prepared before the sync, so the board, the plan and the
    /// frame never sit in the post-sync path, and is launched behind it when
    /// every rank can ([`Self::finish_spec_round`]). Its Engram ticket is
    /// armed by that launch, behind the running round or at the boundary.
    fn decode_spec_pipeline(&mut self, live: &mut Vec<Live>, trace_step: i64) -> Result<Vec<Live>> {
        // Keep the sink and KV lease in the wave until the last fallible step.
        let [lane] = live.as_slice() else {
            anyhow::bail!("the speculative pipeline needs one lane");
        };
        {
            if self.spec_inflight {
                anyhow::bail!("exactly one speculative round may be in flight");
            }
            // The boundary runs the round its world plan names. The staged
            // successor is launched when it is that round: either the plan that
            // prepared it is the boundary's plan (`spec_prepared_step_used`), or
            // a fresh plan names the same planned round. Otherwise it is fenced
            // and the round is staged now from the plan.
            let mut staged = self.take_staged_boundary(lane)?;
            // This round's own split: taken from the previous round's device
            // window, or staged synchronously below because the boundary
            // fenced the staged successor or the previous round prepared none.
            let from_window = staged.is_some();
            // A lane with nothing generated yet is this turn's first round, so
            // no previous round could have prepared it, whatever the previous
            // turn's last decision left in `next_serial` (#998).
            let first_of_turn = lane
                .mtp
                .as_ref()
                .is_some_and(|sidecar| sidecar.lane.generated == 0);
            let fenced = self.spec_queue.staged_fence.take();
            let planned = self.spec_round.take();
            if let (Some(staged), Some(planned)) = (staged.as_ref(), planned.as_ref()) {
                debug_assert!(
                    staged.split.is_some()
                        || (planned.named.name == staged.graph
                            && planned.lengths == staged.lengths),
                    "the world plan and the staged successor must name one round: \
                     plan {} / staged {}",
                    planned.named.name,
                    staged.graph
                );
            }
            if staged.is_none() {
                let Some(round) = planned else {
                    // Nothing launched. The lane stays live for the grouped
                    // path, which plans from the installed world table.
                    // The prepared projection priced the round
                    // that is not there, so the next boundary takes a fresh
                    // board round. A successor this boundary fenced keeps its
                    // own reason; the grouped path counts that reason.
                    if let Some(reason) = fenced {
                        self.spec_queue.pipeline_refusal = Some(reason);
                    }
                    self.prepared_step_plan = None;
                    self.spec_round = None;
                    return Err(anyhow::Error::new(SpecRoundMissing));
                };
                staged = Some(self.stage_spec_round(&round, lane, None, false)?);
            }
            let staged = staged.expect("a staged round exists");
            let (queued, reason) = if from_window {
                self.spec_queue.next_serial = None;
                (true, None)
            } else if first_of_turn {
                self.spec_queue.next_serial = None;
                (false, Some(QueueRefusal::First))
            } else if let Some(reason) = fenced {
                (false, Some(reason))
            } else {
                (
                    false,
                    Some(
                        self.spec_queue
                            .next_serial
                            .take()
                            .unwrap_or(QueueRefusal::GroupedSerial),
                    ),
                )
            };
            self.note_round_prepared(queued, reason);
            self.acct_queue(queued, reason.map_or("none", |reason| reason.token()));
            if self.spec_prepared_step_used {
                // This round executes the plan the previous round's device
                // window priced and the boundary reinstalled.
                self.note_planner_summary_device_window();
            }
            self.launch_staged_spec_round(staged, lane)?;
            let result = self.finish_spec_round(live, None, trace_step, false);
            if result.is_err() {
                let sequence = self
                    .spec_inflight_round
                    .as_ref()
                    .map_or(self.submission, |inflight| inflight.sequence);
                let _ = executor_ledger::fail_attempt(sequence, "round_failed");
            }
            result
        }
    }

    /// Wait out the round in flight, read its completion and commit it into
    /// `lane`: the pipeline's post-sync half.
    ///
    /// `behind` says a successor was launched behind this round. The serving
    /// stream then cannot be waited on without waiting for that successor too,
    /// so the round's end is its completion copy on the readback stream
    /// ([`Self::wait_spec_round`]). A lane this round ends is returned, and a
    /// round queued behind it is waited out and never read.
    ///
    /// The round account's cut is this wait. A pipelined cycle therefore holds
    /// the previous round's `EngramFinish`, `WakeProbe`, `Read`, `Commit`,
    /// `Learn`, `Publish` and `Record`, the boundary (`Settle`, `Admission`,
    /// `Pages`, `Plan`, `Retire`, `Prefill`, `Loop`), and the next round's
    /// `Successor` (`Plan`, `Frame`, `H2d`, `Build`, `EngramArm`, `Launch`):
    /// the successor is launched during this round's device run, so `Sync`
    /// here is only the residual after that host work. `Ready` is the ambient
    /// span `decode_step_and_fence` set before the decode call.
    pub(crate) fn settle_spec_round(
        &mut self,
        live: &mut Vec<Live>,
        trace_step: i64,
        behind: bool,
    ) -> Result<Vec<Live>> {
        let [lane] = live.as_mut_slice() else {
            anyhow::bail!("settling a speculative round needs one lane");
        };
        self.spec_boundary_waits.serving_syncs =
            self.spec_boundary_waits.serving_syncs.saturating_add(1);
        let timed = self.step_log.is_some() || self.step_timeline.is_some();
        let t_sync = timed.then(std::time::Instant::now);
        self.acct(RoundSpan::Sync);
        let (waited, table) = match self.wait_spec_round(behind, lane.slot) {
            Ok(table) => (Ok(()), table),
            Err(error) => (Err(error), None),
        };
        self.acct_cut(RoundSpan::EngramFinish);
        let sync_us = t_sync.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        // The wait proves the graph complete (or names the failure), so the
        // sampled window closes before any later `?` can skip it.
        if let Some(mut inflight) = self.spec_inflight_round.take() {
            self.acct(RoundSpan::WakeProbe);
            let ok = inflight.events_ok && waited.is_ok();
            inflight.wake_us = if self.wants_wake_probe() {
                self.wake_after_wait(inflight.events.as_ref(), ok, behind)
            } else {
                None
            };
            self.acct(RoundSpan::EngramFinish);
            if let Some((begin, end)) = inflight.events.take() {
                let graph = inflight.plan.named.graph;
                self.close_spec_timeline(
                    begin,
                    end,
                    inflight.gate_ns,
                    ok,
                    self.round_lanes.max(1),
                    Shape::named(&inflight.plan.named.name, graph),
                );
            }
            self.spec_inflight_round = Some(inflight);
        }
        if let Err(error) = self.finish_engram_after(waited) {
            self.wide_stage.clear_c1_resident_tracking();
            self.wave_resident.invalidate();
            let sequence = self
                .spec_inflight_round
                .as_ref()
                .map_or(self.submission, |inflight| inflight.sequence);
            let _ = executor_ledger::fail_attempt(sequence, "wait_failed");
            return Err(error);
        }
        // The round in flight completed on the device: mark its staging arena
        // reusable, commit its resident shadow updates, and promote any queued
        // successor's pending resident ops into `in_flight`.
        let inflight_seq = self.spec_inflight_round.as_ref().map(|r| r.sequence);
        let matched_active = self.wide_stage.take_c1_active_wave_upload_seq(inflight_seq);
        if !behind || matched_active {
            self.wave_upload.synced();
            if !behind {
                self.wide_stage.clear_c1_active_wave_upload_seq();
            }
        }
        if self.s.session.is_some() {
            self.wide_stage.reap_c1_uploads(&self.s.cuda);
        }
        self.wave_resident.commit_synced();
        if behind {
            let queued_seq = self.spec_queue.round.as_ref().map(|r| r.sequence);
            if let Some(mut ops) = self
                .wide_stage
                .take_c1_pending_resident(queued_seq, self.wave_resident.epoch())
            {
                self.wave_resident.set_in_flight_drain(&mut ops);
            } else if queued_seq.is_some() && self.s.session.is_some() {
                self.wave_resident.invalidate();
            }
        }
        self.spec_inflight = false;
        let post_sync = std::time::Instant::now();
        self.spec_post_sync_start = Some(post_sync);
        self.spec_ready_at = Some(post_sync);
        // The PLE mailbox the round just wrote is readable now. Fetch the
        // successor's rows before its launch; this is the one host-side
        // input that cannot be armed during the device window, and why a
        // package whose rows the host serves never queues a launch.
        let ple_rows = self.spec_staged.as_ref().map(|next| {
            next.split
                .as_ref()
                .and_then(|split| split.verifiers.iter().map(|v| v.graph.packed).max())
                .unwrap_or_else(|| next.plan.ple_rows())
                .max(1)
        });
        if let Some(rows) = ple_rows {
            self.acct(RoundSpan::Ple);
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            if let Err(error) = self.mtp_fetch_ple(rows) {
                let sequence = self
                    .spec_inflight_round
                    .as_ref()
                    .map_or(self.submission, |inflight| inflight.sequence);
                let _ = executor_ledger::fail_attempt(sequence, "read_failed");
                return Err(error);
            }
        }
        let Some(mut inflight) = self.spec_inflight_round.take() else {
            let _ = executor_ledger::fail_attempt(self.submission, "inflight_lost");
            anyhow::bail!("the in-flight round lost its staged record");
        };
        let split_verify_us = u64::try_from(
            post_sync
                .saturating_duration_since(inflight.launched_at)
                .as_micros(),
        )
        .unwrap_or(u64::MAX);
        self.acct(RoundSpan::Read);
        if let Err(error) = self.spec_post_sync_tail.read() {
            let _ = executor_ledger::fail_attempt(inflight.sequence, "read_failed");
            return Err(error);
        }
        self.spec_post_sync_reads = self.spec_post_sync_reads.saturating_add(1);
        let Some(sidecar) = lane.mtp.as_mut() else {
            let _ = executor_ledger::fail_attempt(inflight.sequence, "sidecar_missing");
            anyhow::bail!("the pipelined lane lost its sidecar");
        };
        let read_clock = self.c1_trace_clock(1);
        let mut read = match self.read_spec_round(
            &inflight,
            lane.slot,
            table,
            sidecar.lane.generation,
            sidecar.lane.last_sequence,
        ) {
            Ok(read) => read,
            Err(error) => {
                let _ = executor_ledger::fail_attempt(inflight.sequence, "read_failed");
                return Err(error);
            }
        };
        if read.confidence.is_none() {
            if let Some(conf) = inflight.split.as_mut().and_then(|s| s.confidence.take()) {
                read.confidence = Some(conf);
            }
        }
        let read_host_us = read_clock.map(micros);
        let read_us = read.read_us;
        let record_trace = self.trace_tokens;
        self.acct(RoundSpan::Commit);
        inflight.plan.named.apply_commit_lag(&mut sidecar.limits);
        let records = crate::mtp_batch::WaveRecords::new(read.layout, &read.table);
        let wave = [crate::mtp_batch::WaveLane::submitted(
            inflight.frame,
            usize::try_from(lane.slot).unwrap_or(usize::MAX),
            read.pending,
        )];
        if let Err(error) = self.spec_post_sync_tail.commit() {
            let _ = executor_ledger::fail_attempt(inflight.sequence, "commit_failed");
            return Err(error);
        }
        let t_commit = timed.then(std::time::Instant::now);
        let commit_clock = self.c1_trace_clock(1);
        let commits = crate::mtp_batch::commit_lanes(
            &inflight.plan,
            std::slice::from_mut(sidecar),
            &wave,
            &records,
        );
        // Time the ABI commit attempt even on refusal. Record its phase
        // before either outcome can finish the round and emit the census.
        if let (Some(read_us), Some(clock)) = (read_host_us, commit_clock) {
            self.note_c1_phases(round_trace::C1Phases {
                plan_us: inflight.plan_us,
                stage_us: inflight.stage_us,
                read_us,
                commit_us: micros(clock),
                successor_queued: behind,
            });
        }
        let commits = match commits {
            Ok(commits) => commits,
            Err(refusal) => {
                self.acct_leave();
                if let Some(identity) = executor_ledger::take_launch(inflight.sequence) {
                    let round_us = u64::try_from(inflight.launched_at.elapsed().as_micros())
                        .unwrap_or(u64::MAX);
                    let kind = crate::mtp_serve::RoundKind::from_builds(
                        self.graph_builds.saturating_sub(inflight.builds_before),
                    );
                    let refusal_text = "round_refused";
                    executor_ledger::pipeline_result(
                        &identity,
                        "refused",
                        0,
                        0,
                        0,
                        None,
                        None,
                        None,
                        Some(refusal_text),
                        executor_ledger::staged_wall(&inflight, sync_us, read_us, 0, round_us),
                        self.is_leader().then_some(round_us),
                        Some(executor_ledger::kind_name(kind)),
                    );
                }
                self.end_spec_pipeline()?;
                self.isolate_pipelined_spec_refusal(lane, &inflight, &refusal);
                self.finish_pipeline_lane(&inflight, read_us)?;
                return Ok(std::mem::take(live));
            }
        };
        let Some(commit) = commits.into_iter().next() else {
            let _ = executor_ledger::fail_attempt(inflight.sequence, "empty_commit");
            anyhow::bail!("the one-lane pipeline committed no row");
        };
        // The pipeline advances the lane now and publishes after the
        // successor launch; the round's counters are known here either
        // way, so the line does not depend on which tail runs when.
        self.note_planner_summary_probe_plan(inflight.plan.probe);
        if let crate::mtp_batch::LaneCommit::Committed(outcome) = &commit {
            self.note_round_graph(&inflight.graph, RoundArm::Spec);
            self.note_round_lane(
                lane,
                RoundArm::Spec,
                outcome.publish.offered,
                outcome.publish.accepted,
                outcome.round_tokens,
                round_trace::frame_confidence_matrix_row(read.confidence.as_ref(), Some(0)),
            );
            // The pipeline runs one lane at a time, but the census names the
            // carried signed graph, not the submitted row count. Its yield is
            // the committed round's own token count.
            let graph = inflight.plan.named.graph;
            self.note_census_spec(
                graph.batch,
                graph.width,
                graph.packed,
                outcome.round_tokens,
                inflight.plan.probe,
                ShapeFamily::of_graph(&inflight.plan.named.name),
            );
        }
        // The pipeline's served span starts at this round's launch (or phase-1
        // start for a two-phase split round), not at the successor's staging,
        // which belongs to the previous round.
        let perf_started = inflight
            .split
            .as_ref()
            .map_or(inflight.launched_at, |split| split.round_started_at);
        let perf_wall_us = u64::try_from(perf_started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.record_pending_perf(perf_wall_us);
        match commit {
            crate::mtp_batch::LaneCommit::Committed(outcome) => {
                self.acct(RoundSpan::Learn);
                // Reborrow after recording the round: the journal reads the
                // sidecar's generation from `lane` before publication.
                let sidecar = lane.mtp.as_mut().expect("committed sidecar");
                let generated_after = u32::try_from(sidecar.lane.generated).unwrap_or(u32::MAX);
                let generated_before = generated_after
                    .saturating_sub(u32::try_from(outcome.round_tokens).unwrap_or(u32::MAX));
                // Use the device record's emitted count (not published content
                // length) so an EOS-terminating correction/bonus token keeps
                // `rejected = true` and matches the GPU's survival extent.
                let rejected = outcome.publish.device_emitted > outcome.publish.accepted;
                let extent = crate::mtp_serve::survival_extent(
                    outcome.publish.offered,
                    outcome.publish.accepted,
                    rejected,
                );
                // `completion_speculative_survival` is indexed by physical
                // request slot (`lane.slot`), not compact submission row 0.
                let survival = read
                    .survival
                    .as_ref()
                    .and_then(|matrix| {
                        usize::try_from(lane.slot)
                            .ok()
                            .and_then(|slot| matrix.row(slot))
                    })
                    .filter(|row| !row.is_empty())
                    .and_then(
                        |row| match crate::mtp_serve::validate_survival(row, extent) {
                            Ok(()) => Some(row),
                            Err(error) => {
                                if record_trace {
                                    serve_out!(
                                        "[mtp] survival invalid graph={} error={error}; \
                                         learning offered/accepted",
                                        inflight.graph
                                    );
                                }
                                None
                            }
                        },
                    );
                sidecar.observe_round(
                    outcome.publish.offered,
                    outcome.publish.accepted,
                    rejected,
                    generated_after,
                    survival,
                );
                if let Some(values) = read.confidence.as_ref().and_then(|matrix| matrix.row(0)) {
                    if let Some(pricing) = &mut self.crowded_pricing {
                        let mut round = Default::default();
                        let depth = inflight.plan.lengths[0].unwrap_or(0).saturating_sub(1);
                        pricing.observe(
                            &mut round,
                            lane.slot as usize,
                            sidecar.lane.generation,
                            &sidecar.forecast,
                            crate::mtp_serve::crowded::Feedback {
                                confidence: &values[..values.len().min(depth)],
                                observed: extent,
                                accepted: outcome.publish.accepted,
                                survival,
                                generated_before,
                            },
                        );
                        pricing.finish(round);
                    }
                    sidecar.observe_confidence(
                        values,
                        inflight.plan.lengths[0].unwrap_or(0),
                        generated_before,
                    );
                    crate::mtp_serve::AcceptanceProfile::observe_population(
                        &mut self.mtp_forecast_prior,
                        values,
                        inflight.plan.lengths[0].unwrap_or(0),
                    );
                    self.mtp_forecast_observed = true;
                }
                if inflight.split.is_some() {
                    self.observe_pipelined_split_commit(
                        &inflight,
                        lane,
                        &outcome,
                        read.confidence.as_ref(),
                        survival,
                        split_verify_us,
                    );
                }
                let previous = self.acct(RoundSpan::Publish);
                let applied =
                    self.apply_mtp_commit(lane, &outcome, trace_step, &inflight.graph, false);
                self.acct(previous);
                if let Err(error) = applied {
                    let _ = executor_ledger::fail_attempt(inflight.sequence, "commit_tail_failed");
                    return Err(error);
                }
                let commit_us = t_commit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
                self.acct(RoundSpan::Record);
                // Build the row only when the step timeline is on; the shipped
                // path allocates nothing and copies no round facts.
                let ledger = self.step_log.is_some().then_some(()).and_then(|()| {
                    let sidecar = lane.mtp.as_ref()?;
                    let planned = inflight
                        .plan
                        .lengths
                        .first()
                        .copied()
                        .flatten()
                        .unwrap_or(0);
                    let mut ledger = crate::profile::RoundLedgerRow::from_commit(
                        lane.slot,
                        inflight.plan.named.graph.packed,
                        inflight.plan.named.graph.drafts,
                        planned,
                        &outcome.publish,
                        &sidecar.limits,
                        &sidecar.lane,
                    );
                    ledger.observe_live(lane);
                    Some(ledger)
                });
                if let Err(error) = self.record_pipeline_round(
                    &inflight,
                    outcome.publish.offered,
                    outcome.publish.accepted,
                    outcome.round_tokens,
                    read_us,
                    sync_us,
                    commit_us,
                    ledger,
                ) {
                    let _ =
                        executor_ledger::fail_attempt(inflight.sequence, "cost_recording_failed");
                    return Err(error);
                }
                if let Some(identity) = executor_ledger::take_launch(inflight.sequence) {
                    let round_us = u64::try_from(inflight.launched_at.elapsed().as_micros())
                        .unwrap_or(u64::MAX);
                    let kind = crate::mtp_serve::RoundKind::from_builds(
                        self.graph_builds.saturating_sub(inflight.builds_before),
                    );
                    let confidence = read.confidence.as_ref().and_then(|matrix| matrix.row(0));
                    executor_ledger::pipeline_result(
                        &identity,
                        "success",
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        outcome.round_tokens,
                        confidence,
                        survival,
                        read.survival.as_ref().map(|_| survival.is_some()),
                        None,
                        executor_ledger::staged_wall(
                            &inflight, sync_us, read_us, commit_us, round_us,
                        ),
                        self.is_leader().then_some(round_us),
                        Some(executor_ledger::kind_name(kind)),
                    );
                }
                self.wave_ahead
                    .restore_matrices(read.confidence, read.survival);
                // Same receipt rule as the grouped path, read after the
                // cost sample so the diagnostic's host time is not priced
                // into the width controller.
                if self.repeat_logits_candidate(&inflight.graph, 1, &inflight.plan.submitted) {
                    self.trace_repeat_lane(lane, &outcome, &inflight.graph, "staged");
                }
                if lane.done || lane.stopped {
                    self.acct_leave();
                    self.end_spec_pipeline()?;
                    return Ok(std::mem::take(live));
                }
            }
            crate::mtp_batch::LaneCommit::Idle => {
                self.acct_leave();
                if let Some(identity) = executor_ledger::take_launch(inflight.sequence) {
                    let round_us = u64::try_from(inflight.launched_at.elapsed().as_micros())
                        .unwrap_or(u64::MAX);
                    executor_ledger::pipeline_result(
                        &identity,
                        "idle",
                        0,
                        0,
                        0,
                        None,
                        None,
                        None,
                        None,
                        executor_ledger::staged_wall(&inflight, sync_us, read_us, 0, round_us),
                        self.is_leader().then_some(round_us),
                        Some("steady"),
                    );
                }
                self.end_spec_pipeline()?;
                return Ok(std::mem::take(live));
            }
            crate::mtp_batch::LaneCommit::Refused(refusal) => {
                self.acct_leave();
                if let Some(identity) = executor_ledger::take_launch(inflight.sequence) {
                    let round_us = u64::try_from(inflight.launched_at.elapsed().as_micros())
                        .unwrap_or(u64::MAX);
                    let kind = crate::mtp_serve::RoundKind::from_builds(
                        self.graph_builds.saturating_sub(inflight.builds_before),
                    );
                    let refusal_text = "round_refused";
                    executor_ledger::pipeline_result(
                        &identity,
                        "refused",
                        0,
                        0,
                        0,
                        None,
                        None,
                        None,
                        Some(refusal_text),
                        executor_ledger::staged_wall(&inflight, sync_us, read_us, 0, round_us),
                        self.is_leader().then_some(round_us),
                        Some(executor_ledger::kind_name(kind)),
                    );
                }
                self.end_spec_pipeline()?;
                self.isolate_pipelined_spec_refusal(lane, &inflight, &refusal);
                self.finish_pipeline_lane(&inflight, read_us)?;
                return Ok(std::mem::take(live));
            }
        }
        if lane.mtp.is_none() || lane.done {
            self.acct_leave();
            return Ok(std::mem::take(live));
        }
        // The next round is launched at the next call, not here: the batch
        // loop owns the boundary step, and the plan it installs must be the
        // prepared one. The lane stays live.
        self.acct_leave();
        Ok(Vec::new())
    }

    /// Enqueue the serving-stream wait that makes a staged round's copies
    /// harmless. Counted here, before the driver call, so the wait ledger also
    /// covers a CPU replay (which has no session and issues no driver call).
    fn enqueue_staging_fence(&mut self, event: u64) -> Result<()> {
        self.spec_boundary_waits.staging_stream_waits = self
            .spec_boundary_waits
            .staging_stream_waits
            .saturating_add(1);
        if self.s.session.is_none() {
            return Ok(());
        }
        self.s.cuda.stream_wait_event(self.stream, event)
    }

    /// Make a staged round's copies harmless without blocking the host.
    ///
    /// The copies are already queued on the staging stream behind the previous
    /// round's consumer event. The serving stream waits for their upload event,
    /// so the next dense or grouped launch cannot read the input planes until
    /// they complete. The host source bytes stay in `spec_fenced` until
    /// `event_query` proves the copies consumed them. An unlaunched round
    /// armed no Engram ticket (`stage_spec_round`), so the delivery FIFO has
    /// nothing of it to retire.
    pub(super) fn fence_staged_round(
        &mut self,
        mut staged: StagedSpecRound,
        reason: &'static str,
    ) -> Result<()> {
        if let Some(note) = executor_ledger::take_stage(staged.sequence) {
            let planned_round = self
                .spec_round
                .as_ref()
                .map(|round| round.named.name.clone());
            executor_ledger::fence(
                note,
                &staged.plan,
                reason,
                planned_round.as_deref(),
                self.spec_prepared_step_used,
                None,
                None,
                None,
                None,
            );
        }
        drop(staged.ticket.take());
        self.wide_stage.clear_c1_resident_tracking();
        self.wave_resident.invalidate();
        let Some(event) = staged.upload_event else {
            // A round staged on the serving stream has no queued copies.
            return Ok(());
        };
        // Keep the host bytes before the enqueue: if the driver refuses the
        // wait, the copies may still be queued and the bytes must not be freed.
        self.spec_fenced.push(staged);
        let waited = self.enqueue_staging_fence(event);
        if waited.is_ok() {
            self.reap_fenced_specs();
        }
        waited
    }

    /// Drop the fenced host bytes whose staging event has fired.
    ///
    /// `cuEventQuery` is non-blocking: a copy still queued keeps its round in
    /// `spec_fenced` for a later boundary, and a query the driver refuses (or a
    /// CPU replay with no session) also keeps the bytes, the conservative
    /// disposition.
    pub(crate) fn reap_fenced_specs(&mut self) {
        if self.s.session.is_some() {
            self.wide_stage.reap_c1_uploads(&self.s.cuda);
        }
        if self.spec_fenced.is_empty() {
            return;
        }
        let mut keep = Vec::with_capacity(self.spec_fenced.len());
        for staged in std::mem::take(&mut self.spec_fenced) {
            let consumed = match staged.upload_event {
                Some(event) if self.s.session.is_some() => {
                    self.s.cuda.event_query(event).unwrap_or(false)
                }
                Some(_) => false,
                None => true,
            };
            if consumed {
                drop(staged);
            } else {
                keep.push(staged);
            }
        }
        self.spec_fenced = keep;
    }

    fn abandon_moved_staged(&mut self, staged: StagedSpecRound) -> Result<()> {
        self.fence_staged_round(staged, "moved")
    }

    pub(crate) fn abandon_prepared_successor(&mut self) {
        if let Some(staged) = self.spec_staged.take() {
            let _ = self.fence_staged_round(staged, "prepared_unused");
        }
    }

    fn finish_pipeline_lane(&mut self, inflight: &StagedSpecRound, read_us: u64) -> Result<()> {
        let round_micros = inflight.launched_at.elapsed().as_micros();
        if self.trace_tokens {
            serve_out!(
                "[ batch ] spec round graph {} lanes 1 rolled_back=1 read_us={} us={}",
                inflight.graph,
                read_us,
                u64::try_from(round_micros).unwrap_or(u64::MAX)
            );
        }
        Ok(())
    }
}

mod spec_frame_count;

pub(super) fn micros(at: std::time::Instant) -> u64 {
    u64::try_from(at.elapsed().as_micros()).unwrap_or(u64::MAX)
}
