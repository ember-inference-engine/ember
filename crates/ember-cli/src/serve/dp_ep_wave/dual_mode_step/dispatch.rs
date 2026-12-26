//! Dispatch of world-agreed [`DualModeStepDecision`] turns inside
//! `handle_dp_ep_wave`.

use std::sync::Arc;

use anyhow::Result;

use super::{DualModeEpochState, DualModeLoopControl};
use crate::dual_mode::live::{dual_mode_lane_id, DualModeStepDecision};
use crate::dual_mode::ExecutionMode;
use crate::rank_group::{DpEpStepKind, RankWorld};
use crate::serve::dp_ep_wave::DP_EP_JOIN_WAIT_SLICE;
use crate::serve::lanes::Live;
use crate::serve::{ingest_job, Job, Serving};
use std::sync::mpsc::Receiver;

/// When deferred streaming publications must be settled relative to
/// [`Serving::apply_dual_mode_step_decision`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OwedPublicationTiming {
    /// Handed off inside `run_narrow_spec_step`'s Phase-1 GPU launch shadow
    /// after cohort staging (`collect_narrow_cohort_stage_data`).
    DeferToSpecShadow,
    /// Settle before applying the decision so decoding clients never wait
    /// behind prefills/joins/idles and direct writes (`NarrowDecode`,
    /// `RetireShardedKvOom`, `RunWideStep`) stay strictly ordered.
    BeforeDecision,
    /// Lockstep state transitions that write nothing to client sockets and
    /// expect every world-agreed lane from `build_dual_mode_report` to remain
    /// live in `lives`. Settling *after* `apply_dual_mode_step_decision`
    /// prevents a post-`agree_step` client `BrokenPipe` (`cancel_gone_lane` ->
    /// `lane.done = true`) from aborting the world before the transition commits.
    AfterDecision,
}

/// Exhaustive classification of every [`DualModeStepDecision`] variant so new
/// decisions cannot accidentally settle owed publications between `agree_step`
/// and a lockstep state-transition handler.
#[inline]
pub(super) fn owed_publication_timing(decision: &DualModeStepDecision) -> OwedPublicationTiming {
    match decision {
        DualModeStepDecision::NarrowSpeculative { .. } => OwedPublicationTiming::DeferToSpecShadow,
        DualModeStepDecision::EnterShardedKvDecode { .. }
        | DualModeStepDecision::ReassembleShardedKv { .. }
        | DualModeStepDecision::CommitWideToNarrow { .. }
        | DualModeStepDecision::NarrowMirrorSingleLane { .. } => {
            OwedPublicationTiming::AfterDecision
        }
        DualModeStepDecision::Done { .. }
        | DualModeStepDecision::WaitJoin { .. }
        | DualModeStepDecision::RunWideStep { .. }
        | DualModeStepDecision::BeginPhase1Mirror { .. }
        | DualModeStepDecision::AbortPhase1Mirror { .. }
        | DualModeStepDecision::WidenImmediate { .. }
        | DualModeStepDecision::NarrowJoin { .. }
        | DualModeStepDecision::NarrowResume { .. }
        | DualModeStepDecision::NarrowPackedPrefill { .. }
        | DualModeStepDecision::NarrowPrefill { .. }
        | DualModeStepDecision::NarrowWidePrefill { .. }
        | DualModeStepDecision::NarrowDecode { .. }
        | DualModeStepDecision::RetireShardedKvOom { .. } => OwedPublicationTiming::BeforeDecision,
    }
}

impl Serving {
    /// Apply one world-agreed [`DualModeStepDecision`] after `agree_step` and
    /// owed-publication settlement.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_dual_mode_step_decision(
        &mut self,
        world: &RankWorld,
        epoch: &mut DualModeEpochState,
        decision: &DualModeStepDecision,
        lives: &mut Vec<Live>,
        trace_step: &mut i64,
        first_error: &mut Option<anyhow::Error>,
        work: &Receiver<Job>,
        queue: &mut crate::admission::Queue<Job>,
    ) -> Result<DualModeLoopControl> {
        match decision {
            DualModeStepDecision::Done { .. } => {
                self.wave_resident.invalidate();
                if let Some(p1) = epoch.phase1.take() {
                    self.abort_rank_phase1_world(epoch, p1, false)?;
                } else {
                    self.release_phase1_source_hold();
                }
                self.clear_all_mirrors(epoch, false);
                epoch.sharded_kv_lanes.clear();
                epoch.pending_seed_by_lane.clear();
                epoch.narrow_mask_cache.clear();
                epoch.seen_retired_seq = epoch.dual_mode.retired_mirror_seq();
                epoch.deferred_retired_lanes.clear();
                Ok(DualModeLoopControl::BreakDone)
            }
            DualModeStepDecision::WaitJoin { .. } => {
                if world.dp_ep_pending_joins_for(self.rank) > 0 {
                    if let Ok(job) = work.recv_timeout(DP_EP_JOIN_WAIT_SLICE) {
                        ingest_job(queue, &mut self.metrics, job);
                    }
                } else {
                    world.dp_ep_wait_for_join_or_abort(DP_EP_JOIN_WAIT_SLICE);
                }
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::RunWideStep { .. } => Ok(DualModeLoopControl::RunWideStep),
            DualModeStepDecision::BeginPhase1Mirror { plan, .. } => {
                if let Some(prev) = epoch.phase1.take() {
                    self.abort_rank_phase1_world(epoch, prev, false)?;
                }
                let p1 = self.begin_rank_phase1(epoch, Arc::clone(plan))?;
                epoch.phase1 = Some(p1);
                // Overlap Phase-1 background DMA behind live Wide DP4-EP4 decode!
                Ok(DualModeLoopControl::RunWideStep)
            }
            DualModeStepDecision::AbortPhase1Mirror { .. } => {
                if let Some(p1) = epoch.phase1.take() {
                    self.abort_rank_phase1_world(epoch, p1, true)?;
                } else {
                    self.release_phase1_source_hold();
                }
                Ok(DualModeLoopControl::RunWideStep)
            }
            DualModeStepDecision::WidenImmediate { .. } => self.apply_widen_immediate(epoch, lives),
            DualModeStepDecision::CommitWideToNarrow {
                plan,
                live_lanes,
                sampler_meta,
                ..
            } => {
                self.wave_resident.invalidate();
                let p1 = epoch.phase1.take();
                self.commit_rank_phase2(epoch, p1, plan, live_lanes, sampler_meta, lives)?;
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::NarrowJoin { assignments, .. } => {
                // `narrow_pipeline` and `enqueue_local_stage_writes` perform
                // span-exact `wave_resident.invalidate_spans` plus slot-scoped
                // `sampling_grammar_mask[slot]` eviction on `init*`/`restore*`,
                // keeping untouched slots' 4.14 MiB grammar masks and page
                // tables resident across joins.
                self.apply_narrow_joins(epoch, assignments, lives)?;
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::NarrowResume {
                graph,
                lanes,
                fingerprint,
                ..
            } => {
                // `enqueue_staged_prefill_or_direct` invalidates exact written spans.
                self.run_narrow_resume_step(epoch, lives, graph, lanes, *fingerprint, first_error)?;
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::NarrowPackedPrefill {
                graph,
                sample,
                is_mtp,
                lanes,
                next_engram,
                fingerprint,
                ..
            } => {
                // `enqueue_staged_prefill_or_direct` invalidates exact written spans.
                self.run_narrow_packed_prefill_step(
                    epoch,
                    lives,
                    graph,
                    *sample,
                    *is_mtp,
                    lanes,
                    next_engram.as_ref(),
                    *fingerprint,
                    first_error,
                )?;
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::NarrowPrefill {
                world_step,
                lane_id,
                owner_rank,
                narrow_slot,
                rung,
                chain,
                next_after_chain,
                fingerprint,
                ..
            } => {
                // `enqueue_staged_prefill_or_direct` / `enqueue_prefill_writes`
                // invalidate exact written spans on every chain rung.
                self.run_narrow_prefill_step(
                    epoch,
                    lives,
                    *world_step,
                    *lane_id,
                    *owner_rank,
                    *narrow_slot,
                    rung,
                    chain,
                    next_after_chain.as_ref(),
                    *fingerprint,
                    first_error,
                )?;
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::NarrowWidePrefill {
                owner_rank,
                lane_id,
                graph,
                fingerprint,
                ..
            } => {
                // `prefill_step` invalidates exact written spans (and evicts
                // `sampling_grammar_mask[slot]` on `init*`/`restore*`).
                self.launch_gate_graph = None;
                self.launch_fingerprint = Some(*fingerprint);
                if *owner_rank == self.rank {
                    if let Some(lane) = lives
                        .iter_mut()
                        .find(|l| !l.done && dual_mode_lane_id(self.rank, l.lane_uid) == *lane_id)
                    {
                        self.prefill_step(lane)?;
                    } else {
                        self.launch_dp_ep_zero_live(graph)?;
                    }
                    self.sweep_done_lanes(lives, first_error);
                } else {
                    self.launch_dp_ep_zero_live(graph)?;
                }
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::NarrowMirrorSingleLane {
                plan,
                live_lane,
                sampler_meta,
                ..
            } => {
                self.wave_resident.invalidate();
                let p1 = self.begin_rank_phase1(epoch, Arc::clone(plan))?;
                self.commit_rank_phase2(
                    epoch,
                    Some(p1),
                    plan,
                    std::slice::from_ref(live_lane),
                    std::slice::from_ref(sampler_meta),
                    lives,
                )?;
                if live_lane.owner_rank == self.rank {
                    epoch.mirrored_lanes.insert(live_lane.lane_id);
                }
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::NarrowSpeculative {
                proposal_graph,
                verify_graph,
                cohort,
                bypass_midpoint,
                fingerprint,
                ..
            } => {
                self.run_narrow_spec_step(
                    epoch,
                    lives,
                    proposal_graph.as_deref(),
                    verify_graph,
                    cohort,
                    *bypass_midpoint,
                    *fingerprint,
                    *trace_step,
                    first_error,
                )
                .inspect_err(|e| {
                    world.abort_in_wave(
                        self.rank,
                        self.generation,
                        format!("narrow speculative step: {e:#}"),
                    );
                })?;
                if self.rank == 0 && ember_core::is_cp_decode_graph_name(verify_graph) {
                    epoch.dual_mode.cp_sharded_kv().record_step(true);
                }
                *trace_step = trace_step.saturating_add(1);
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::NarrowDecode {
                graph,
                cohort,
                fingerprint,
                ..
            } => {
                // `run_narrow_decode_step` uploads through `enqueue_prefill_writes`,
                // which invalidates the exact copied row/page-table/mask spans
                // (`wave_resident.invalidate_spans`) after every batch.  Do not
                // blanket-invalidate here: that wiped `AdmissionResident` (533 KiB),
                // every idle slot's `sampling_grammar_mask[slot]`/page table, and
                // forced full H2D re-uploads on the next prefill/local-state turn.
                self.run_narrow_decode_step(
                    epoch,
                    lives,
                    graph,
                    cohort,
                    *fingerprint,
                    *trace_step,
                    first_error,
                )?;
                if self.rank == 0 && ember_core::is_cp_decode_graph_name(graph) {
                    epoch.dual_mode.cp_sharded_kv().record_step(false);
                }
                *trace_step = trace_step.saturating_add(1);
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::EnterShardedKvDecode {
                group_size,
                entries,
                ..
            } => {
                self.apply_enter_sharded_kv_decode(epoch, lives, *group_size, entries)
                    .inspect_err(|e| {
                        world.abort_in_wave(
                            self.rank,
                            self.generation,
                            format!("enter CP sharded-KV decode: {e:#}"),
                        );
                    })?;
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::RetireShardedKvOom { lane_ids, .. } => {
                self.apply_retire_sharded_kv_oom(epoch, lives, lane_ids, first_error);
                Ok(DualModeLoopControl::ContinueLoop)
            }
            DualModeStepDecision::ReassembleShardedKv {
                lane_ids,
                widen_only,
                then_widen_reason,
                ..
            } => {
                self.apply_reassemble_sharded_kv(epoch, lives, lane_ids, *widen_only)
                    .inspect_err(|e| {
                        world.abort_in_wave(
                            self.rank,
                            self.generation,
                            format!("reassemble CP sharded-KV: {e:#}"),
                        );
                    })?;
                if then_widen_reason.is_some() {
                    self.apply_widen_immediate(epoch, lives)
                } else {
                    Ok(DualModeLoopControl::ContinueLoop)
                }
            }
        }
    }
}

/// Conservative, world-identical lower bound on fleet-wide live decode/spec
/// lanes from the just-agreed [`DpEpStepDecision`].
pub(in crate::serve) fn wide_decision_fleet_lane_lower_bound(
    decision: &crate::rank_group::DpEpStepDecision,
    max_spec_width: usize,
) -> usize {
    match decision.kind {
        DpEpStepKind::Speculative if decision.fleet_live_lanes > 0 => decision.fleet_live_lanes,
        DpEpStepKind::Speculative => {
            let width = max_spec_width.max(1);
            decision
                .local_live_tokens
                .iter()
                .map(|&toks| toks / width)
                .sum()
        }
        DpEpStepKind::Decode if decision.fleet_live_lanes > 0 => decision.fleet_live_lanes,
        DpEpStepKind::Decode => decision.local_live_tokens.iter().sum(),
        DpEpStepKind::Prefill
        | DpEpStepKind::PackedPrefill
        | DpEpStepKind::HeteroMain
        | DpEpStepKind::HeteroSplit => decision.fleet_live_lanes,
        _ => 0,
    }
}

/// Shared steady-wide dual-mode turn skip predicate used by both live
/// [`can_skip_steady_wide_dual_mode_turn`] and `serve::trace_sim`.
#[inline]
pub(in crate::serve) fn can_skip_steady_wide_dual_mode(
    active_mode: ExecutionMode,
    mirror_in_flight: bool,
    enter_max_lanes: usize,
    prev_wide_fleet_lanes: usize,
) -> bool {
    active_mode == ExecutionMode::Wide
        && !mirror_in_flight
        && prev_wide_fleet_lanes > enter_max_lanes.saturating_add(enter_max_lanes / 2)
}

/// Whether all `W` ranks in a steady Wide DP-EP epoch may skip the dual-mode
/// `agree_step` barrier and per-round parked-checkpoint sync on this step.
#[inline]
pub(in crate::serve) fn can_skip_steady_wide_dual_mode_turn(
    epoch: &DualModeEpochState,
    prev_wide_fleet_lanes: usize,
) -> bool {
    can_skip_steady_wide_dual_mode(
        epoch.dual_mode.active_mode(),
        epoch.dual_mode.mirror_in_flight(),
        epoch.dual_mode.enter_max_lanes(),
        prev_wide_fleet_lanes,
    )
}
