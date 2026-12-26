//! Two-phase full-width [`DpEpStepKind::HeteroSplit`] wave execution on one
//! DP-EP rank.
//!
//! Eliminates `SpecWidthOne` (`speculative{B}x1`) decode downgrades during
//! cold ramp and continuous cold-arrival churn by splitting a `FullMainOnly`
//! heterogeneous wave into two lockstep collectives:
//! 1. **Phase 1 (homogeneous `packed-proposal`)**: `SplitVerify` ranks draft
//!    all `D` speculative tokens live while sibling prefill / decode / idle
//!    ranks enter the exact same `packed-proposal` graph as zero-live
//!    participants.
//! 2. **Midpoint (rank-local, zero barrier)**: each `SplitVerify` rank reads
//!    its own `proposal_confidence` and runs
//!    [`crate::mtp_serve::split_depth::SplitDepthController::choose_hetero_verify_graph_causal`]
//!    against the sibling prefill makespan floor (`prefill_floor_us + draft_us`)
//!    and its assigned `verify_budget` (`<= ep_hetero_recv_tokens`).
//! 3. **Phase 2 (heterogeneous `FullMainOnly`, single-strip)**: every rank
//!    switches to the world-agreed `hetero-split:...` `LaunchGate` label and
//!    fingerprint; `SplitVerify` ranks launch their causally chosen
//!    `packed-verify` while sibling ranks execute `Prefill`, `PackedPrefill`,
//!    `Decode`, `SpecWidthOne`, or `ZeroLive`.

use std::cell::RefCell;
use std::collections::BTreeSet;

thread_local! {
    static HETERO_SPLIT_SNAPSHOT_SCRATCH: RefCell<Vec<SpecStepSnapshot>> =
        const { RefCell::new(Vec::new()) };
}

/// RAII thread-local recycled buffer replacing a 20 KiB stack-zeroed
/// `[SpecStepSnapshot; 512]` array on each `HeteroSplit` speculative step.
struct HeteroSplitSnapshotScratch(Vec<SpecStepSnapshot>);

impl HeteroSplitSnapshotScratch {
    fn take(expected_len: usize) -> Self {
        let mut buf = HETERO_SPLIT_SNAPSHOT_SCRATCH
            .try_with(|cell| std::mem::take(&mut *cell.borrow_mut()))
            .unwrap_or_default();
        buf.clear();
        if buf.capacity() < expected_len {
            buf.reserve(expected_len - buf.len());
        }
        Self(buf)
    }
}

impl Drop for HeteroSplitSnapshotScratch {
    fn drop(&mut self) {
        const MAX_RETAIN: usize = crate::dp_ep_spec_policy::MAX_INLINE_SPEC_LANES * 4;
        if self.0.capacity() == 0 || self.0.capacity() > MAX_RETAIN {
            return;
        }
        self.0.clear();
        let buf = std::mem::take(&mut self.0);
        let _ = HETERO_SPLIT_SNAPSHOT_SCRATCH.try_with(|cell| {
            let mut slot = cell.borrow_mut();
            if buf.capacity() > slot.capacity() {
                *slot = buf;
            }
        });
    }
}

use super::super::mtp::split_stage::HeteroSplitPhase2Context;
use super::prefill_select::PrefillSelectContext;
use super::{
    dense_wait_after_step, lane_is_spec_ready, spec_step_snapshot_cursor, DenseWaitStep, Live,
    PackedPrefillOffers, Serving, SpecStepSnapshot,
};
use crate::dp_ep_spec_policy::DpEpRankSpecLanes;
use crate::mtp_serve::AcceptanceEstimate;
use crate::rank_group::{DpEpRankAction, DpEpStepDecision, RankWorld};
#[cfg(test)]
use anyhow::Context;
use anyhow::Result;

impl Serving {
    /// Cached signed split `(verifiers, proposals)` catalog rows eligible for
    /// DP-EP [`crate::rank_group::DpEpStepKind::HeteroSplit`] overlap.
    pub(super) fn dp_ep_hetero_split_catalog(
        &self,
    ) -> Option<(
        std::sync::Arc<[crate::mtp_serve::NamedSpecGraph]>,
        std::sync::Arc<[crate::mtp_serve::NamedSpecGraph]>,
    )> {
        self.mtp_catalog
            .as_ref()
            .filter(|cat| {
                self.packed_masks.is_some()
                    && !cat.split_verifiers().is_empty()
                    && !cat.split_proposals().is_empty()
            })
            .map(|cat| (cat.dp_ep_verifier_rows(), cat.dp_ep_proposal_rows()))
    }

    /// Record a homogeneous prefill or dense decode without graph-build time.
    pub(super) fn dp_ep_record_homogeneous_duration(
        &self,
        world: &RankWorld,
        graph: &str,
        builds_before: u64,
        began: std::time::Instant,
    ) {
        if self.graph_builds == builds_before {
            let us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
            world.record_dp_ep_graph_duration_us_for_rank(self.rank, graph, us, true);
        }
    }

    /// Record a heterogeneous DP-EP prefill duration, routing wide
    /// `coexec_prefill{T}` observations into the KV-context-bucketed EMA
    /// tracker guarded against sibling `Decode`, `SpecWidthOne`, and
    /// `SplitVerify` (Phase-2 verify = homogeneous total minus Phase-1 proposal)
    /// latency.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dp_ep_record_hetero_prefill_duration(
        &self,
        world: &RankWorld,
        step_key: (u64, u64),
        per_rank_actions: &[DpEpRankAction],
        graph: &str,
        coexec_meta: Option<(usize, usize)>,
        phase1_us: Option<u64>,
        builds_before: u64,
        began: std::time::Instant,
    ) {
        if self.graph_builds != builds_before {
            return;
        }
        let us = u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX);
        if crate::prefill_policy::is_coexec_prefill(graph) {
            if let Some((kv_context_tokens, run_tokens)) = coexec_meta {
                let sibling_decode_us = per_rank_actions
                    .iter()
                    .enumerate()
                    .filter(|&(rank, _)| rank != self.rank)
                    .filter_map(|(_, action)| match action {
                        DpEpRankAction::Decode(g) | DpEpRankAction::SpecWidthOne(g) => {
                            world.dp_ep_homog_graph_duration_us(g)
                        }
                        DpEpRankAction::SplitVerify { verify_graph, .. } => world
                            .dp_ep_homog_graph_duration_us(verify_graph)
                            .map(|total_us| total_us.saturating_sub(phase1_us.unwrap_or(0)))
                            .filter(|&v| v > 0),
                        _ => None,
                    })
                    .max();
                world.record_dp_ep_coexec_duration_us(
                    graph,
                    kv_context_tokens,
                    run_tokens,
                    us,
                    sibling_decode_us,
                );
                world.record_dp_ep_stall_step_us_for_rank(self.rank, step_key.0, step_key.1, us);
                return;
            }
        }
        world.record_dp_ep_graph_duration_us_for_rank(self.rank, graph, us, false);
    }

    /// Record a measured homogeneous DP-EP speculative duration when no graph
    /// build occurred.
    pub(super) fn dp_ep_record_spec_duration(
        &self,
        world: &RankWorld,
        exec_graph: &str,
        midpoint: Option<(usize, usize)>,
        builds_before: u64,
        wall_us: u64,
    ) {
        if self.graph_builds != builds_before {
            return;
        }
        let executed_verify = midpoint
            .and_then(|(b, p)| {
                self.mtp_catalog.as_ref().and_then(|cat| {
                    cat.split_verifiers()
                        .iter()
                        .find(|v| v.graph.batch == b && v.graph.packed == p)
                        .map(|v| v.name.as_str())
                })
            })
            .unwrap_or(exec_graph);
        world.record_dp_ep_graph_duration_us_for_rank(self.rank, executed_verify, wall_us, true);
    }

    /// Eligible `device_prefix` Phase-2 verifiers (`packed <= max_packed`) for
    /// multi-rank DP-EP midpoint confidence-driven depth selection.
    ///
    /// Depends exclusively on process-wide boot flags and the signed catalog +
    /// world-agreed `max_packed` so every DP-EP rank agrees identically on
    /// whether to enter the midpoint barrier.
    pub(in crate::serve) fn dp_ep_split_midpoint_verifiers(
        &self,
        catalog: &crate::mtp_serve::SpeculativeCatalog,
        proposal: &crate::mtp_serve::NamedSpecGraph,
        max_packed: usize,
    ) -> Option<Vec<crate::mtp_serve::NamedSpecGraph>> {
        if !self.is_dp_ep_world()
            || !self.mtp_policy.adaptive
            || self.deterministic
            || !self.mtp_confidence
        {
            return None;
        }
        let verifiers = catalog.split_verifiers_for(proposal, 0, max_packed);
        if verifiers.len() <= 1
            || verifiers.len() > crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS
            || !verifiers.iter().all(|v| v.device_prefix)
        {
            return None;
        }
        Some(verifiers.into_iter().cloned().collect())
    }

    pub(in crate::serve) fn dp_ep_zero_live_midpoint_verify(
        &self,
        proposal: &crate::mtp_serve::NamedSpecGraph,
        fallback_graph: &str,
    ) -> Result<String> {
        let Some(cat) = self.mtp_catalog.as_ref() else {
            return Ok(fallback_graph.to_string());
        };
        let Some(fallback) = cat
            .split_verifiers()
            .iter()
            .find(|v| v.name == fallback_graph)
        else {
            return Ok(fallback_graph.to_string());
        };
        let Some(verifiers) =
            self.dp_ep_split_midpoint_verifiers(cat, proposal, fallback.graph.packed)
        else {
            return Ok(fallback_graph.to_string());
        };
        let Some(world) = self.rank_world() else {
            return Ok(fallback_graph.to_string());
        };
        let bid = crate::mtp_serve::dp_ep_split_depth::DpEpSplitMidpointBid::idle(
            proposal.graph.batch,
            fallback.graph.packed,
            true,
        );
        let decision = world.dp_ep_split.agree(self.rank, bid)?;
        let chosen = verifiers
            .iter()
            .find(|v| v.graph.packed == decision.packed)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "DP-EP zero-live split midpoint named packed={} absent from {}'s verifiers",
                    decision.packed,
                    proposal.name
                )
            })?;
        Ok(chosen.name.clone())
    }

    /// Execute one agreed [`crate::rank_group::DpEpStepKind::HeteroSplit`]
    /// two-phase wave on this rank.
    ///
    /// Any error aborts peers via [`RankWorld::abort_in_wave`] so no sibling
    /// rank can stall indefinitely at the Phase-1 or Phase-2 `LaunchGate`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dp_ep_execute_hetero_split_step(
        &mut self,
        world: &RankWorld,
        decision: &DpEpStepDecision,
        rank_plan: &crate::dp_ep_router::RankStepPlan,
        lives: &mut Vec<Live>,
        packed_offers: &PackedPrefillOffers,
        prefill_select: PrefillSelectContext<'_>,
        packed_refused_graphs: &mut BTreeSet<String>,
        upcast_refused_graphs: &mut BTreeSet<String>,
        dp_ep_split_lanes: &mut DpEpRankSpecLanes,
        decode_lanes: usize,
        decode_waited: &mut usize,
        trace_step: &mut i64,
        credited_decode_round: &mut Option<i64>,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        let Some(action) = decision.per_rank_actions.get(self.rank).cloned() else {
            let err = anyhow::anyhow!(
                "DP-EP hetero-split step {} missing per-rank action for rank {}",
                decision.world_step,
                self.rank
            );
            world.abort_in_wave(self.rank, self.generation, format!("{err:#}"));
            return Err(err);
        };
        let Some(phase_plan) = decision.hetero_split.as_deref() else {
            let err = anyhow::anyhow!(
                "DP-EP hetero-split step {} missing phase-1 plan on rank {}",
                decision.world_step,
                self.rank
            );
            world.abort_in_wave(self.rank, self.generation, format!("{err:#}"));
            return Err(err);
        };

        let res = match action {
            DpEpRankAction::SplitVerify {
                verify_graph,
                verify_budget,
            } => {
                *decode_waited =
                    dense_wait_after_step(DenseWaitStep::Speculative, decode_lanes, *decode_waited);
                self.launch_gate_graph = None;
                self.launch_fingerprint = Some(phase_plan.phase1_fingerprint);
                let ctx = HeteroSplitPhase2Context {
                    gate_label: decision.graph.clone(),
                    fingerprint: decision.fingerprint,
                    verify_budget,
                    prefill_floor_us: phase_plan.prefill_floor_us,
                };
                let step_res = self.dp_ep_run_active_spec_step_hetero_split(
                    lives,
                    &verify_graph,
                    &phase_plan.proposal_graph,
                    &ctx,
                    *trace_step,
                    first_error,
                    Some(dp_ep_split_lanes),
                );
                self.launch_gate_graph = None;
                if step_res.is_ok() {
                    *trace_step = trace_step.saturating_add(1);
                    *credited_decode_round = Some(*trace_step);
                }
                step_res.map(|_| ())
            }
            other => {
                // Phase 1: enter homogeneous `packed-proposal` as a zero-live
                // participant so all `W` ranks stay strictly lockstep across
                // the Phase-1 EP collectives and LaunchGate. While Phase 1 runs
                // on the GPU, overlap best-effort host-only deferred Engram
                // gather for our upcoming Phase-2 prefill before blocking in
                // `stream_sync`.
                self.launch_gate_graph = None;
                self.launch_fingerprint = Some(phase_plan.phase1_fingerprint);
                let phase1_began = std::time::Instant::now();
                if let Err(err) =
                    self.stage_dp_ep_zero_live_with_shadow(&phase_plan.proposal_graph, |serving| {
                        serving.prearm_hetero_phase2_engram(
                            &other,
                            lives,
                            packed_offers,
                            upcast_refused_graphs,
                            prefill_select,
                        );
                    })
                {
                    world.abort_in_wave(self.rank, self.generation, format!("{err:#}"));
                    return Err(err);
                }
                let phase1_us =
                    u64::try_from(phase1_began.elapsed().as_micros()).unwrap_or(u64::MAX);

                // Phase 2: switch to the heterogeneous `FullMainOnly` collective.
                self.launch_gate_graph = Some(decision.graph.clone());
                self.launch_fingerprint = Some(decision.fingerprint);
                let swept_prefill = matches!(
                    other,
                    DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
                );
                let phase2_graph = other.graph().to_owned();
                let builds_before = self.graph_builds;
                let phase2_began = std::time::Instant::now();
                let mut coexec_meta: Option<(usize, usize)> = None;
                let step_res = match other {
                    DpEpRankAction::Prefill(g) => self
                        .dp_ep_run_active_prefill_rung_with_meta(
                            lives,
                            &g,
                            upcast_refused_graphs,
                            prefill_select,
                        )
                        .map(|meta| {
                            coexec_meta = meta;
                        }),
                    DpEpRankAction::PackedPrefill(g) => self.dp_ep_run_packed_prefill(
                        lives,
                        &g,
                        rank_plan.live_tokens,
                        packed_offers,
                        packed_refused_graphs,
                        prefill_select.next_epoch(),
                    ),
                    DpEpRankAction::Decode(g) => {
                        *decode_waited = dense_wait_after_step(
                            DenseWaitStep::Decode,
                            decode_lanes,
                            *decode_waited,
                        );
                        let res = self.dp_ep_run_active_decode_step(
                            lives,
                            &g,
                            *trace_step,
                            first_error,
                            None,
                        );
                        if res.is_ok() {
                            *trace_step = trace_step.saturating_add(1);
                            *credited_decode_round = Some(*trace_step);
                        }
                        res
                    }
                    DpEpRankAction::SpecWidthOne(g) => {
                        *decode_waited = dense_wait_after_step(
                            DenseWaitStep::SpecWidthOne,
                            decode_lanes,
                            *decode_waited,
                        );
                        let res = self
                            .dp_ep_run_active_spec_step(lives, &g, *trace_step, first_error, None)
                            .map(|_| ());
                        if res.is_ok() {
                            *trace_step = trace_step.saturating_add(1);
                            *credited_decode_round = Some(*trace_step);
                        }
                        res
                    }
                    DpEpRankAction::ZeroLive(g) => self.launch_dp_ep_zero_live(&g),
                    DpEpRankAction::SplitVerify { .. } => unreachable!(),
                };
                self.launch_gate_graph = None;
                if step_res.is_ok() && swept_prefill {
                    self.dp_ep_record_hetero_prefill_duration(
                        world,
                        (decision.generation, decision.world_step),
                        &decision.per_rank_actions,
                        &phase2_graph,
                        coexec_meta,
                        Some(phase1_us),
                        builds_before,
                        phase2_began,
                    );
                    self.sweep_done_lanes(lives, first_error);
                }
                step_res
            }
        };

        if let Err(err) = res {
            world.abort_in_wave(self.rank, self.generation, format!("{err:#}"));
            return Err(err);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dp_ep_run_active_spec_step_hetero_split(
        &mut self,
        lives: &mut Vec<Live>,
        verify_graph: &str,
        proposal_graph: &str,
        ctx: &HeteroSplitPhase2Context,
        trace_step: i64,
        first_error: &mut Option<anyhow::Error>,
        split_lanes: Option<&mut DpEpRankSpecLanes>,
    ) -> Result<(usize, usize, u32, u32)> {
        self.begin_dp_ep_decode_round(lives.len(), true);
        let mut ready = std::mem::take(lives);
        let waiting: Vec<_> = ready
            .extract_if(.., |lane| !lane_is_spec_ready(lane))
            .collect();
        if ready.is_empty() {
            *lives = waiting;
            let launched = self.launch_hetero_split_zero_live(proposal_graph, verify_graph, ctx);
            self.finish_dp_ep_decode_round(launched.is_ok());
            launched?;
            return Ok((0, 0, 0, 0));
        }
        ready.sort_by_key(|lane| lane.slot);

        let plan = match self.build_dp_ep_spec_plan(&ready, verify_graph) {
            Ok(plan) => plan,
            Err(err) => {
                self.finish_dp_ep_decode_round(false);
                ready.extend(waiting);
                *lives = ready;
                return Err(err);
            }
        };
        if plan.submitted.is_empty() {
            super::recycle_dp_ep_spec_plan(plan);
            ready.extend(waiting);
            *lives = ready;
            let launched = self.launch_hetero_split_zero_live(proposal_graph, verify_graph, ctx);
            self.finish_dp_ep_decode_round(launched.is_ok());
            launched?;
            return Ok((0, 0, 0, 0));
        }

        let submitted_count = plan.submitted.len();
        let price_counter = |s: &crate::mtp_serve::ServingLane, reply: &super::LaneReply, eos| {
            if matches!(reply, super::LaneReply::Chat) {
                super::super::chat::chat_completion_tokens(eos, s.lane.text.len(), s.lane.usage)
            } else {
                s.lane.text.len()
            }
        };
        let mut active_lanes = split_lanes;
        let track_drafts = active_lanes.is_some() && plan.named.graph.width > 1;
        let prev_mtp_acceptance = self.mtp_acceptance;
        let mut pre_snapshots = HeteroSplitSnapshotScratch::take(submitted_count);
        for &idx in &plan.submitted {
            let lane = &mut ready[idx];
            if let Some(sidecar) = lane.mtp.as_mut() {
                let prev_acc = sidecar.acceptance;
                if track_drafts {
                    sidecar.acceptance = AcceptanceEstimate::default();
                }
                pre_snapshots.0.push((
                    lane.slot,
                    sidecar.lane.generation,
                    price_counter(sidecar, &lane.reply, lane.eos),
                    prev_acc,
                ));
            }
        }
        let snapshots = || spec_step_snapshot_cursor(pre_snapshots.0.iter());

        let commit =
            self.dp_ep_commit_spec_round_with(&mut ready, trace_step, &plan, false, Some(ctx));
        super::recycle_dp_ep_spec_plan(plan);
        let mut finished = match commit {
            Ok(done) => done,
            Err(err) => {
                if track_drafts {
                    self.mtp_acceptance = prev_mtp_acceptance;
                    let mut prior = snapshots();
                    for lane in &mut ready {
                        let Some(sidecar) = lane.mtp.as_mut() else {
                            continue;
                        };
                        if let Some((_, prev_acc)) = prior(lane.slot, sidecar.lane.generation) {
                            sidecar.acceptance = prev_acc;
                        }
                    }
                }
                ready.extend(waiting);
                *lives = ready;
                self.finish_dp_ep_decode_round(false);
                return Err(err);
            }
        };

        let mut emitted_tokens = 0usize;
        let mut offered_trials = 0u32;
        let mut accepted_drafts = 0u32;
        let mut last_observed_acc = None;
        for partition in [&mut ready, &mut finished] {
            let mut prior = snapshots();
            for lane in partition {
                let Some(sidecar) = lane.mtp.as_mut() else {
                    continue;
                };
                let Some((before_gen, prev_acc)) = prior(lane.slot, sidecar.lane.generation) else {
                    continue;
                };
                let after = price_counter(sidecar, &lane.reply, lane.eos);
                emitted_tokens = emitted_tokens.saturating_add(after.saturating_sub(before_gen));
                if track_drafts {
                    if !sidecar.acceptance.prior && sidecar.acceptance.offered > 0 {
                        last_observed_acc = Some(sidecar.acceptance);
                        let offered = sidecar.acceptance.offered as usize;
                        let accepted = sidecar.acceptance.accepted as usize;
                        if let Some(tracker) = active_lanes.as_deref_mut() {
                            let (acc, tr) = tracker.observe(
                                lane.slot,
                                sidecar.lane.generation,
                                offered,
                                accepted,
                            );
                            accepted_drafts = accepted_drafts.saturating_add(acc);
                            offered_trials = offered_trials.saturating_add(tr);
                        }
                    } else {
                        sidecar.acceptance = prev_acc;
                    }
                }
            }
        }
        if track_drafts && self.is_leader() {
            self.mtp_acceptance = last_observed_acc.unwrap_or(prev_mtp_acceptance);
        }

        self.settle_finished_lanes(finished, &mut ready, first_error);
        ready.extend(waiting);
        *lives = ready;
        self.finish_dp_ep_decode_round(true);
        Ok((
            submitted_count,
            emitted_tokens,
            offered_trials,
            accepted_drafts,
        ))
    }

    /// Defensive zero-live fallback for a `SplitVerify` rank whose lanes all
    /// unexpectedly retired before staging: still enters Phase 1 (`proposal`)
    /// and Phase 2 (`hetero-split:...`) in strict lockstep.
    fn launch_hetero_split_zero_live(
        &mut self,
        proposal_graph: &str,
        verify_graph: &str,
        ctx: &HeteroSplitPhase2Context,
    ) -> Result<()> {
        self.stage_dp_ep_zero_live(proposal_graph)?;
        if self.s.session.is_some() {
            if let (Some(cat), Some(masks)) =
                (self.mtp_catalog.as_ref(), self.packed_masks.as_mut())
            {
                if let Some(p) = cat
                    .split_proposals()
                    .iter()
                    .find(|p| p.name == proposal_graph)
                {
                    masks.neutralize_rows(&self.s, self.stream, p.graph.batch)?;
                }
            }
        }
        self.launch_gate_graph = Some(ctx.gate_label.clone());
        self.launch_fingerprint = Some(ctx.fingerprint);
        let res = self.stage_dp_ep_zero_live(verify_graph);
        self.launch_gate_graph = None;
        res
    }

    /// Local causal Phase-2 verifier choice used by the `#[cfg(test)]` SIM4
    /// mock path (`self.s.session.is_none()`) inside [`DpEpStepKind::HeteroSplit`].
    #[cfg(test)]
    pub(super) fn sim_choose_hetero_split_plan(
        &self,
        ready: &[Live],
        plan: &crate::mtp_serve::RoundPlan,
        proposal: &crate::mtp_serve::NamedSpecGraph,
        ctx: &HeteroSplitPhase2Context,
    ) -> Result<crate::mtp_serve::RoundPlan> {
        let Some(cat) = self.mtp_catalog.as_ref() else {
            return Ok(plan.clone());
        };
        if !self.mtp_policy.adaptive || self.deterministic || !self.mtp_confidence {
            return Ok(plan.clone());
        }
        let verifiers: Vec<&crate::mtp_serve::NamedSpecGraph> = cat
            .split_verifiers_for(proposal, plan.submitted.len(), ctx.verify_budget)
            .into_iter()
            .filter(|v| v.device_prefix)
            .collect();
        if verifiers.len() <= 1 {
            return Ok(plan.clone());
        }
        let conf_matrix = self.wave_ahead.confidence_buf_ref();
        let inputs: Vec<crate::mtp_serve::split_depth::SplitLaneInput<'_>> = plan
            .submitted
            .iter()
            .enumerate()
            .map(|(sub_row, &idx)| {
                let lane = &ready[idx];
                let generation = lane.mtp.as_ref().map_or(0, |s| s.lane.generation);
                let ceiling = plan.lengths[idx].unwrap_or(1);
                let confidence = conf_matrix.row(sub_row).unwrap_or(&[]);
                crate::mtp_serve::split_depth::SplitLaneInput {
                    slot: usize::try_from(lane.slot).unwrap_or(0),
                    generation,
                    ceiling,
                    confidence,
                }
            })
            .collect();
        let have_conf = !inputs.is_empty() && inputs.iter().all(|l| !l.confidence.is_empty());
        if !have_conf {
            return Ok(plan.clone());
        }
        let world = self.rank_world();
        let choice = self.mtp_split_depth.choose_hetero_verify_graph_causal(
            proposal.graph.batch,
            &inputs,
            &verifiers,
            ctx.prefill_floor_us.map(|us| us as f64),
            |cand| {
                self.mtp_split_depth
                    .measured_total_us(proposal.graph.batch, cand.graph.packed)
                    .or_else(|| {
                        world
                            .as_deref()
                            .and_then(|w| w.dp_ep_graph_duration_us(&cand.name))
                            .map(|us| us as f64)
                    })
            },
        );
        let chosen = verifiers
            .get(choice.index)
            .copied()
            .with_context(|| format!("hetero-split choice index {} out of range", choice.index))?;
        let mut agreed_plan = plan.clone();
        agreed_plan.named = chosen.clone();
        Ok(agreed_plan)
    }
}

#[cfg(test)]
mod snapshot_scratch_tests {
    use super::*;

    #[test]
    fn hetero_split_snapshot_scratch_recycles_and_preserves_cursor_order() {
        let first_ptr = {
            let mut guard = HeteroSplitSnapshotScratch::take(16);
            guard.0.push((1, 10, 42, AcceptanceEstimate::default()));
            guard.0.push((2, 20, 84, AcceptanceEstimate::default()));
            let mut cursor = spec_step_snapshot_cursor(guard.0.iter());
            assert_eq!(cursor(1, 10).map(|(c, _)| c), Some(42));
            assert_eq!(cursor(2, 20).map(|(c, _)| c), Some(84));
            guard.0.as_ptr() as usize
        };
        let second = HeteroSplitSnapshotScratch::take(8);
        assert!(second.0.is_empty());
        assert_eq!(
            second.0.as_ptr() as usize,
            first_ptr,
            "thread-local snapshot scratch must reuse backing storage across steps"
        );
    }
}
