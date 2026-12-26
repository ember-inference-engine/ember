//! Coordinator-side live wiring connecting [`StallBoundedPrefillSlicer`] (`#2758`)
//! into DP4-EP4 lockstep wave election (`decide_dp_ep_step` / `CoexecItlPacer`)
//! and live wave-duration feedback (`dp_ep_wave`).
//!
//! **Invariants:**
//! - **Lockstep safety:** `evaluate_fleet_stall_slice`, `note_stall_yield`, and
//!   `note_wave_decision` execute exclusively on the Rank-0 coordinator inside
//!   `decide_dp_ep_step`, broadcasting one shared `DpEpStepDecision` to all ranks.
//! - **Zero pure-prefill / pure-swarm regression:** when `fleet_decode_lanes == 0`
//!   or when no interactive QoS decode lane (`DP_EP_QOS_INTERACTIVE_DECODE`) and
//!   no explicit `Background`-only prefill (`DP_EP_QOS_BACKGROUND_ONLY_PREFILL`)
//!   is active, `evaluate_fleet_stall_slice` returns `None` while
//!   `record_stall_step_us` continuously warms `(C_bucket, KV_bucket)` EMAs.
//! - **Zero starvation:** consecutive preemptive yields are counted strictly by
//!   `stall_yield_streak` and reset whenever any prefill wave executes, so
//!   multi-chunk background prompts always make bounded forward progress via
//!   `StarvationOverrideFloor` without losing interactive bursts between chunks.
//! - **Zero `unsafe` blocks**, zero steady-state heap allocations for `world <= 8`.

use crate::dp_ep_schedule::{
    all_ready_prefill_background_only, any_interactive_decode, any_interactive_prefill,
    DP_EP_QOS_INTERACTIVE_DECODE,
};
#[cfg(test)]
use crate::prefill_policy::stall_slicer::StallSlicerSnapshot;
use crate::prefill_policy::stall_slicer::{
    StallSliceDecision, StallSliceReason, StallSliceRequest,
};

use super::dp_ep_prefill::{CoexecContextTable, EpStripPolicy};
use super::{
    DpEpGraphDurationTracker, DpEpRankAction, DpEpRankStepReport, DpEpStepDecision, DpEpStepKind,
    RankWorld,
};

/// Inline stack capacity for per-rank stall requests and sorted signed co-exec
/// rung lists (`4`–`8` GPUs cover every single-box DP-EP topology without heap).
const INLINE_STALL_SLOTS: usize = 8;

/// Coordinator-stamped metadata for the most recent lockstep wave decision so
/// post-wave wall durations calibrate [`StallBoundedPrefillSlicer`] with exact
/// fleet-wide `(fleet_decode_lanes, interactive_decode, coexec_tokens, kv_ctx)`
/// and strictly once per `(generation, world_step)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WaveStallMeta {
    pub(super) generation: u64,
    pub(super) world_step: u64,
    pub(super) fleet_decode_lanes: usize,
    pub(super) interactive_decode: bool,
    pub(super) coexec_tokens: usize,
    pub(super) coexec_kv_ctx: usize,
    pub(super) is_pure_decode: bool,
}

impl DpEpGraphDurationTracker {
    pub(crate) fn record_coexec_context(
        &mut self,
        graph: &str,
        kv_context_tokens: usize,
        run_tokens: usize,
        us: u64,
        sibling_decode_us: Option<u64>,
    ) {
        self.record(graph, us, false);
        self.coexec_ctx_ema
            .record(graph, kv_context_tokens, run_tokens, us, sibling_decode_us);
    }

    pub(crate) fn coexec_duration_us(&self, graph: &str, kv_context_tokens: usize) -> Option<u64> {
        self.coexec_ctx_ema
            .lookup_us_or_lower(graph, kv_context_tokens)
            .or_else(|| self.duration_us(graph))
    }

    pub(super) fn coexec_ctx_snapshot(&self) -> CoexecContextTable<u64> {
        self.coexec_ctx_ema.snapshot()
    }

    /// Record one completed lockstep wave wall duration into the coordinator's
    /// closed-loop [`StallBoundedPrefillSlicer`], deduplicated strictly once per
    /// `(generation, world_step)` across all ranks.
    pub(crate) fn record_stall_step_us(&mut self, generation: u64, world_step: u64, wall_us: u64) {
        if wall_us == 0 {
            return;
        }
        let key = (generation, world_step);
        if self.last_observed_stall_step == Some(key) {
            return;
        }
        let Some(meta) = self.last_wave_stall_meta else {
            return;
        };
        if (meta.generation, meta.world_step) != key {
            return;
        }
        self.last_observed_stall_step = Some(key);
        if meta.is_pure_decode && meta.fleet_decode_lanes > 0 {
            self.stall_slicer.observe_fleet_step_us(
                meta.fleet_decode_lanes,
                0,
                0,
                &[wall_us],
                meta.interactive_decode,
            );
        } else if meta.coexec_tokens > 0 && meta.fleet_decode_lanes > 0 {
            self.stall_slicer.observe_fleet_step_us(
                meta.fleet_decode_lanes,
                meta.coexec_tokens,
                meta.coexec_kv_ctx,
                &[wall_us],
                meta.interactive_decode,
            );
        }
    }

    #[cfg(test)]
    pub(crate) fn stall_slicer_snapshot(&self) -> StallSlicerSnapshot {
        self.stall_slicer.snapshot()
    }

    #[cfg(test)]
    pub(crate) fn stall_slicer_mut(
        &mut self,
    ) -> &mut crate::prefill_policy::stall_slicer::StallBoundedPrefillSlicer {
        &mut self.stall_slicer
    }
}

impl RankWorld {
    /// Record a context-bucketed `coexec_prefill` execution duration (`Refs #2516`).
    pub(crate) fn record_dp_ep_coexec_duration_us(
        &self,
        graph: &str,
        kv_context_tokens: usize,
        run_tokens: usize,
        us: u64,
        sibling_decode_us: Option<u64>,
    ) {
        if us == 0 || graph.is_empty() {
            return;
        }
        let mut tracker = self
            .dp_ep_graph_durations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        tracker.drain_staged();
        tracker.record_coexec_context(graph, kv_context_tokens, run_tokens, us, sibling_decode_us);
    }

    /// Lock-free per-rank publication of one completed DP-EP wave's barrier
    /// wall duration (`0` hot-path mutex acquisitions on all ranks). Coordinator
    /// Rank 0 folds `max(wall_us)` across all ranks inside `drain_staged_stall()`
    /// strictly at the lockstep `decide_dp_ep_step` barrier.
    pub(crate) fn record_dp_ep_stall_step_us_for_rank(
        &self,
        rank: usize,
        generation: u64,
        world_step: u64,
        wall_us: u64,
    ) {
        if wall_us == 0 {
            return;
        }
        if let Some(slot) = self.dp_ep_staged_durations.get(rank) {
            slot.push_stall(generation, world_step, wall_us);
        }
    }
}

/// True when `reports` has at least one active interactive decode lane and no
/// interactive prefill waiting (so non-interactive prefills must obey the
/// closed-loop interactive ITL envelope).
#[inline]
pub(super) fn interactive_decode_protect_active(reports: &[DpEpRankStepReport]) -> bool {
    any_interactive_decode(reports) && !any_interactive_prefill(reports)
}

#[inline]
fn rank_pending_prefill_and_ctx(r: &DpEpRankStepReport) -> (usize, usize) {
    let mut best_tokens = 0usize;
    let mut best_kv_ctx = 0usize;
    for (idx, c) in r.coexec_prefill_candidates.iter().enumerate() {
        let toks = c.tokens.max(1);
        let ctx = r
            .coexec_prefill_candidate_kv_contexts
            .get(idx)
            .copied()
            .unwrap_or(0);
        if toks > best_tokens || (toks == best_tokens && ctx > best_kv_ctx) {
            best_tokens = toks;
            best_kv_ctx = ctx;
        }
    }
    for c in &r.prefill_candidates {
        let toks = c.tokens.max(1);
        if toks > best_tokens {
            best_tokens = toks;
        }
    }
    if let Some(ref packed) = r.packed_prefill {
        let toks = packed.tokens.max(1);
        if toks > best_tokens {
            best_tokens = toks;
        }
    }
    (best_tokens, best_kv_ctx)
}

fn collect_signed_coexec_rungs(
    reports: &[DpEpRankStepReport],
    strip_policy: EpStripPolicy,
    out: &mut [usize; INLINE_STALL_SLOTS],
) -> usize {
    let mut len = 0usize;
    for r in reports {
        for c in &r.coexec_prefill_candidates {
            if !c.complete
                || !crate::prefill_policy::is_coexec_prefill(&c.graph)
                || strip_policy.prefill_strips_for_graph(&c.graph, c.capacity) != Some(1)
            {
                continue;
            }
            let cap = c.capacity;
            if cap == 0 || out[..len].contains(&cap) {
                continue;
            }
            if len < INLINE_STALL_SLOTS {
                out[len] = cap;
                len += 1;
            }
        }
    }
    out[..len].sort_unstable();
    len
}

/// Evaluate the coordinator's closed-loop [`StallBoundedPrefillSlicer`] for the
/// current wave when interactive decode protection or explicit background-only
/// prefill pacing is active alongside running decoders.
///
/// Returns `None` on non-continuous epochs, pure cold prefill
/// (`fleet_decode_lanes == 0`), pure `Normal`-priority traffic, or minimal unit
/// test fixtures without a shared `DpEpGraphDurationTracker`.
pub(super) fn evaluate_fleet_stall_slice(
    reports: &[DpEpRankStepReport],
    strip_policy: EpStripPolicy,
) -> Option<StallSliceDecision> {
    if !reports.iter().any(|r| r.continuous) {
        return None;
    }
    let fleet_decode_lanes: usize = reports
        .iter()
        .map(|r| r.spec_lanes.saturating_add(r.decode_lanes))
        .sum();
    if fleet_decode_lanes == 0 {
        return None;
    }
    let interactive_protect = interactive_decode_protect_active(reports);
    let background_only = !interactive_protect && all_ready_prefill_background_only(reports);
    if !interactive_protect && !background_only {
        return None;
    }
    let tracker = reports
        .iter()
        .find_map(|r| r.dp_ep_graph_durations.as_ref())?;
    let mut guard = tracker
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let yield_streak = guard.stall_yield_streak;

    let mut rungs = [0usize; INLINE_STALL_SLOTS];
    let rung_len = collect_signed_coexec_rungs(reports, strip_policy, &mut rungs);
    let rung_slice = &rungs[..rung_len];

    let build_req = |r: &DpEpRankStepReport| -> StallSliceRequest {
        let (pending_prefill_tokens, kv_context_tokens) = rank_pending_prefill_and_ctx(r);
        StallSliceRequest {
            active_decode_lanes: r.spec_lanes.saturating_add(r.decode_lanes),
            interactive_active: interactive_protect
                && (r.qos_flags & DP_EP_QOS_INTERACTIVE_DECODE) != 0,
            pending_prefill_tokens,
            kv_context_tokens,
            prefill_wait_steps: yield_streak,
        }
    };

    let decision = if reports.len() <= INLINE_STALL_SLOTS {
        let mut stack_reqs = [StallSliceRequest {
            active_decode_lanes: 0,
            interactive_active: false,
            pending_prefill_tokens: 0,
            kv_context_tokens: 0,
            prefill_wait_steps: 0,
        }; INLINE_STALL_SLOTS];
        for (dst, r) in stack_reqs.iter_mut().zip(reports.iter()) {
            *dst = build_req(r);
        }
        guard
            .stall_slicer
            .plan_fleet_lockstep_slice(&stack_reqs[..reports.len()], rung_slice)
    } else {
        let heap_reqs: Vec<StallSliceRequest> = reports.iter().map(build_req).collect();
        guard
            .stall_slicer
            .plan_fleet_lockstep_slice(&heap_reqs, rung_slice)
    };

    Some(decision)
}

/// True iff `stall_decision` actively clamped or floored a single-lane
/// co-execution wave (`ClampedToEnvelope | StarvationOverrideFloor`) AND the
/// resulting `coexec_decision` actually satisfies the stall token cap, so
/// `should_accept_coexec_prefill` should preserve the sliced co-exec wave
/// instead of falling back to an oversized un-sliced `EncoderOnly` chunk.
pub(super) fn should_force_accept_stall_coexec(
    elected: &crate::dp_ep_schedule::ElectedDpEpPrefill,
    coexec_decision: &DpEpStepDecision,
    stall_decision: Option<StallSliceDecision>,
) -> bool {
    if !matches!(
        elected,
        crate::dp_ep_schedule::ElectedDpEpPrefill::Single { .. }
    ) {
        return false;
    }
    let Some(stall) = stall_decision else {
        return false;
    };
    if !matches!(
        stall.reason,
        StallSliceReason::ClampedToEnvelope | StallSliceReason::StarvationOverrideFloor
    ) {
        return false;
    }
    let cap = stall.chosen_rung.unwrap_or(stall.allowed_tokens);
    let max_prefill_toks = decision_max_prefill_tokens(coexec_decision);
    max_prefill_toks > 0 && max_prefill_toks <= cap
}

/// True when a post-election prefill wave STILL exceeds an active interactive
/// `ClampedToEnvelope` token budget (for example, an un-sliced `EncoderOnly`
/// `prefill4096` where no `coexec_prefill` partner could absorb the slice) and
/// has not yet exhausted `starvation_override_steps`, so it should yield to
/// interactive decode rather than blowing the interactive ITL envelope.
pub(super) fn should_yield_oversized_prefill_for_interactive(
    reports: &[DpEpRankStepReport],
    decision: &DpEpStepDecision,
    stall_decision: Option<StallSliceDecision>,
) -> bool {
    let Some(stall) = stall_decision else {
        return false;
    };
    if stall.reason != StallSliceReason::ClampedToEnvelope
        || !interactive_decode_protect_active(reports)
    {
        return false;
    }
    let Some(tracker) = reports
        .iter()
        .find_map(|r| r.dp_ep_graph_durations.as_ref())
    else {
        return false;
    };
    let guard = tracker
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let max_yields = guard.stall_slicer.config().starvation_override_steps;
    if max_yields == 0 || guard.stall_yield_streak >= max_yields {
        return false;
    }
    let budget = stall.chosen_rung.unwrap_or(stall.allowed_tokens);
    let max_prefill_toks = decision_max_prefill_tokens(decision);
    max_prefill_toks > budget
}

#[inline]
fn decision_max_prefill_tokens(decision: &DpEpStepDecision) -> usize {
    match decision.kind {
        DpEpStepKind::Prefill | DpEpStepKind::PackedPrefill => decision
            .local_live_tokens
            .iter()
            .copied()
            .max()
            .unwrap_or(0),
        DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit => decision
            .per_rank_actions
            .iter()
            .zip(decision.local_live_tokens.iter().copied())
            .filter_map(|(action, toks)| {
                matches!(
                    action,
                    DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
                )
                .then_some(toks)
            })
            .max()
            .unwrap_or(0),
        _ => 0,
    }
}

#[inline]
pub(super) fn decision_executes_prefill(decision: &DpEpStepDecision) -> bool {
    match decision.kind {
        DpEpStepKind::Prefill | DpEpStepKind::PackedPrefill => true,
        DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit => {
            decision.per_rank_actions.iter().any(|action| {
                matches!(
                    action,
                    DpEpRankAction::Prefill(_) | DpEpRankAction::PackedPrefill(_)
                )
            })
        }
        _ => false,
    }
}

/// Increment the coordinator's consecutive interactive stall-yield counter
/// whenever a non-interactive prefill wave actually yields to decode.
pub(super) fn note_stall_yield(reports: &[DpEpRankStepReport]) {
    let Some(tracker) = reports
        .iter()
        .find_map(|r| r.dp_ep_graph_durations.as_ref())
    else {
        return;
    };
    let mut guard = tracker
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.stall_yield_streak = guard.stall_yield_streak.saturating_add(1);
}

/// Record wave metadata for post-wave closed-loop stall-slicer calibration and
/// reset `stall_yield_streak` whenever prefill makes forward progress or
/// interactive protection is inactive.
pub(super) fn note_wave_decision(reports: &[DpEpRankStepReport], decision: &DpEpStepDecision) {
    let Some(tracker) = reports
        .iter()
        .find_map(|r| r.dp_ep_graph_durations.as_ref())
    else {
        return;
    };
    let fleet_decode_lanes: usize = reports
        .iter()
        .map(|r| r.spec_lanes.saturating_add(r.decode_lanes))
        .sum();
    let interactive_decode = any_interactive_decode(reports);
    let any_prefill_ready = reports
        .iter()
        .any(|r| r.packed_prefill.is_some() || !r.prefill_candidates.is_empty());

    let mut max_coexec_tokens = 0usize;
    let mut max_coexec_kv_ctx = 0usize;
    if matches!(
        decision.kind,
        DpEpStepKind::HeteroMain | DpEpStepKind::HeteroSplit
    ) {
        for (rank, action) in decision.per_rank_actions.iter().enumerate() {
            if let DpEpRankAction::Prefill(g) = action {
                if crate::prefill_policy::is_coexec_prefill(g) {
                    let toks = decision.local_live_tokens.get(rank).copied().unwrap_or(0);
                    let kv_ctx = reports
                        .get(rank)
                        .and_then(|r| {
                            r.coexec_prefill_candidates
                                .iter()
                                .position(|c| c.graph == *g)
                                .and_then(|idx| {
                                    r.coexec_prefill_candidate_kv_contexts.get(idx).copied()
                                })
                        })
                        .unwrap_or(0);
                    if toks > max_coexec_tokens
                        || (toks == max_coexec_tokens && kv_ctx > max_coexec_kv_ctx)
                    {
                        max_coexec_tokens = toks;
                        max_coexec_kv_ctx = kv_ctx;
                    }
                }
            }
        }
    }

    let is_pure_decode = matches!(
        decision.kind,
        DpEpStepKind::Decode | DpEpStepKind::Speculative
    ) || (decision.kind == DpEpStepKind::HeteroMain
        && !decision_executes_prefill(decision)
        && decision.per_rank_actions.iter().any(|action| {
            matches!(
                action,
                DpEpRankAction::Decode(_) | DpEpRankAction::SpecWidthOne(_)
            )
        }));
    let mut guard = tracker
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if decision_executes_prefill(decision)
        || !any_prefill_ready
        || !interactive_decode_protect_active(reports)
    {
        guard.stall_yield_streak = 0;
    }
    guard.last_wave_stall_meta = Some(WaveStallMeta {
        generation: decision.generation,
        world_step: decision.world_step,
        fleet_decode_lanes,
        interactive_decode,
        coexec_tokens: max_coexec_tokens,
        coexec_kv_ctx: max_coexec_kv_ctx,
        is_pure_decode,
    });
}

#[cfg(test)]
#[path = "stall_slicer_wiring_tests.rs"]
mod tests;
