//! Two-phase split speculative staging and execution (`packed-proposal` ->
//! `proposal_confidence` -> `SplitDepthController` -> `packed-verify`).
//!
//! Keeps fused-only packages on the untouched `stage_spec_wave` / `run_mtp`
//! paths while allowing packages exported with `--split-speculative` to choose
//! each round's `packed-verify` width `P_t` from round `t`'s own draft
//! confidence.
use super::*;
use crate::mtp_serve::split_depth::{
    SplitLaneInput, SplitLaneOutcome, SplitVerifyChoice, SplitVerifyReason,
};
use crate::mtp_serve::{NamedSpecGraph, RoundPlan, SpeculativeCatalog};

pub(crate) mod sa_pinned_upload;
mod shadow_masks;

/// Phase-2 execution context for a [`DpEpStepKind::HeteroSplit`] wave on a
/// `SplitVerify` rank: Phase 1 launches `packed-proposal` homogeneously across
/// all `W` ranks, then Phase 2 switches the world `LaunchGate` label and
/// fingerprint to the heterogeneous collective and selects this rank's
/// `packed-verify` width (`<= verify_budget`) locally via
/// [`SplitDepthController::choose_hetero_verify_graph_causal`].
#[derive(Clone, Debug)]
pub(crate) struct HeteroSplitPhase2Context {
    pub(crate) gate_label: String,
    pub(crate) fingerprint: ember_cuda::BatchFingerprint,
    pub(crate) verify_budget: usize,
    pub(crate) prefill_floor_us: Option<u64>,
}

/// Per-round timing and selection record captured by [`Serving::stage_split_spec_wave`]
/// and consumed by [`Serving::observe_split_round_commit`] once completion records commit.
#[derive(Clone, Debug)]
pub(crate) struct SplitRoundTelemetry {
    pub(crate) batch: usize,
    pub(crate) packed: usize,
    pub(crate) draft_us: u64,
    pub(crate) mid_us: u64,
    pub(crate) verify_us: u64,
    pub(crate) steady: bool,
    /// True when Phase 1 (`packed-proposal`) and Phase 2 (`packed-verify`)
    /// chained back-to-back on `self.stream` without a midpoint sync, so
    /// `verify_us` carries the combined `(proposal + verify)` GPU window and
    /// must not skew separate `draft_us` / `verify_us` controller buckets.
    pub(crate) chained: bool,
    pub(crate) confidence_ready: bool,
    pub(crate) proposal_name: String,
    pub(crate) verify_name: String,
    pub(crate) reason: SplitVerifyReason,
}

/// Decision for whether a split speculative round can chain Phase 1
/// (`packed-proposal`) and Phase 2 (`packed-verify`) back-to-back on
/// `self.stream` without a midpoint `cuStreamSynchronize` or host round-trip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SplitChainDecision {
    /// Phase 2's verifier is uniquely determined before Phase 1 launches and
    /// no midpoint host read or active DSML mask depends on Phase 1's output.
    /// `verify_index == None` selects the world-elected `&plan.named`;
    /// `Some(0)` selects the sole verifier `&verifiers[0]`.
    Chain {
        verify_index: Option<usize>,
        reason: SplitVerifyReason,
    },
    /// Keep the full midpoint sync (multi-verifier confidence selection,
    /// active DSML mask needing device drafts, capture active, or both phases
    /// consuming Engram frames simultaneously).
    MidpointSync,
}

/// Fail-closed gate deciding when Phase 1 (`packed-proposal`) and Phase 2
/// (`packed-verify`) may launch back-to-back on `self.stream` with one
/// trailing end-of-round sync instead of a midpoint `cuStreamSynchronize`.
///
/// - On DP-EP world-elected rounds (`confidence_verifiers == None`), Phase 2
///   was already elected before Phase 1 launched; each rank may chain locally
///   whenever it has no active DSML mask, capture is off, and at most one
///   phase consumes an Engram mailbox frame. Both chained and midpoint-synced
///   ranks still enter `LaunchGate` for `proposal` then `verify` in identical
///   lockstep order.
/// - On non-DP-EP single-verifier rounds (`verifiers.len() == 1`), all TP
///   ranks observe the exact same single verifier and mask activity, so all
///   ranks take the chained path together without calling `agree_split_verify`.
pub(super) fn split_chain_decision(
    dp_ep_world: bool,
    confidence_verifiers: Option<&[NamedSpecGraph]>,
    has_active_mask: bool,
    capture_active: bool,
    both_consume_engram: bool,
) -> SplitChainDecision {
    if has_active_mask || capture_active || both_consume_engram {
        return SplitChainDecision::MidpointSync;
    }
    match confidence_verifiers {
        None => SplitChainDecision::Chain {
            verify_index: None,
            reason: SplitVerifyReason::WorldElected,
        },
        Some(verifiers) if !dp_ep_world && verifiers.len() == 1 => SplitChainDecision::Chain {
            verify_index: Some(0),
            reason: SplitVerifyReason::SingleCandidate,
        },
        Some(_) => SplitChainDecision::MidpointSync,
    }
}

/// Resolved midpoint-vs-post-verify `proposal_confidence` plan for a non-chained
/// (masked or un-settled) split speculative wave.
///
/// On settled masked waves (`DP-EP` world-elected or settled `HeteroSplit`),
/// Phase 2's verifier is already known before Phase 1 launches while only DSML
/// mask publication requires Phase-1 `packed_drafts`. Because `packed-verify`
/// never overwrites `proposal_confidence`, both the `proposal_confidence` D2H
/// readback and retrospective causal-matrix auditing defer cleanly to Phase 2's
/// post-verify readback whenever `device_prefix && mtp_confidence` holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MaskedMidpointConfidencePlan {
    pub(super) settled_verify: Option<(Option<usize>, SplitVerifyReason)>,
    pub(super) masked_hetero_retro: bool,
    pub(super) defer_conf_to_verify: bool,
    pub(super) read_conf_midpoint: bool,
    pub(super) read_conf_post_verify: bool,
}

impl MaskedMidpointConfidencePlan {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve(
        capture: bool,
        dp_ep_world: bool,
        dp_ep_midpoint: bool,
        hetero_phase2: bool,
        hetero_predicted: Option<(usize, SplitVerifyReason)>,
        plan_verify: &NamedSpecGraph,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        dp_ep_retro_rungs_present: bool,
        want_feedback: bool,
        mtp_confidence: bool,
        is_leader_or_standalone: bool,
        sa_active: bool,
    ) -> Self {
        let settled_verify: Option<(Option<usize>, SplitVerifyReason)> = if !capture {
            if let Some((idx, reason)) = hetero_predicted
                .filter(|_| !(sa_active && confidence_verifiers.is_some_and(|v| v.len() > 1)))
            {
                Some((Some(idx), reason))
            } else if confidence_verifiers.is_none() {
                Some((None, SplitVerifyReason::WorldElected))
            } else if !dp_ep_world && confidence_verifiers.is_some_and(|v| v.len() == 1) {
                Some((Some(0), SplitVerifyReason::SingleCandidate))
            } else {
                None
            }
        } else {
            None
        };
        let settled_verify_ref = settled_verify.map(|(v_idx, _)| match v_idx {
            None => plan_verify,
            Some(idx) => &confidence_verifiers.expect("Some(idx) implies verifiers")[idx],
        });
        let masked_hetero_retro = settled_verify.is_some()
            && hetero_phase2
            && confidence_verifiers.is_some_and(|v| v.len() > 1);
        // When SA tail extension is active, Phase-1 -> Phase-2 already syncs at
        // the midpoint to read `packed_grammar_drafts`; keep `proposal_confidence`
        // at the midpoint too so `SaTailRuntime::build_midpoint_preview` gets
        // live per-lane DSpark hazards instead of falling back to `0.70`.
        let defer_conf_to_verify =
            !sa_active && settled_verify_ref.is_some_and(|v| v.device_prefix && mtp_confidence);
        let read_conf_post_verify = defer_conf_to_verify
            && (want_feedback || dp_ep_retro_rungs_present || masked_hetero_retro);
        let read_conf_midpoint = !defer_conf_to_verify
            && (want_feedback
                || dp_ep_retro_rungs_present
                || (sa_active && mtp_confidence)
                || (confidence_verifiers.is_some() && (dp_ep_midpoint || is_leader_or_standalone)));
        Self {
            settled_verify,
            masked_hetero_retro,
            defer_conf_to_verify,
            read_conf_midpoint,
            read_conf_post_verify,
        }
    }
}

/// Outcome of the pre-launch DSML mask classification pass used to avoid
/// redundant `prepare_split_masks_in_shadow` rescans across pre-launch, chained
/// neutral publish, and Phase-1 GPU shadow.
#[derive(Debug)]
pub(super) enum PreLaunchMaskPrepare {
    /// Pre-launch catch-up did not run (unmasked or un-settled midpoint wave).
    NotRun,
    /// Stopped early at the first draft-dependent lane so remaining lanes catch
    /// up overlapped with Phase-1 GPU compute instead of stalling launch.
    Partial,
    /// Every submitted active lane is already caught up (`committed == text.len()`)
    /// and provably unconstrained for the predicted verify cap.
    AllCaughtUp,
    /// Pre-launch catch-up returned an error; deferred past Phase-1 sync and
    /// rank agreement without re-running `prepare_split_masks_in_shadow`.
    Failed(anyhow::Error),
}

/// Owns every host allocation an asynchronous `enqueue_wave_frame` call may
/// read from: both the staged `Frame` (whose isolated `Some(data)` writes are
/// submitted directly on the pageable fallback path even when `zeros` is
/// empty) and any packed/zero fallback buffers.
///
/// Mirrors [`super::wave_upload::PageableUploadOwner`]: dropping an armed
/// upload before [`Self::mark_drained`] proves the stream synced leaks both
/// the frame and any fallback buffers via `std::mem::forget` instead of
/// freeing host memory DMA may still be reading (`#563`).
pub(in crate::serve) struct StagedWaveUpload<F> {
    frame: Option<F>,
    zeros: Vec<Vec<u8>>,
    enqueued: bool,
}

impl<F> StagedWaveUpload<F> {
    pub(in crate::serve) fn armed(frame: F, zeros: Vec<Vec<u8>>) -> Self {
        Self {
            frame: Some(frame),
            zeros,
            enqueued: true,
        }
    }

    pub(in crate::serve) fn has_enqueued_copies(&self) -> bool {
        self.enqueued
    }

    /// Stream sync proved every asynchronous copy out of `frame` and `zeros`
    /// finished; releasing both on drop is now safe.
    pub(in crate::serve) fn mark_drained(&mut self) {
        self.enqueued = false;
        self.frame = None;
        self.zeros.clear();
    }
}

impl<F> Drop for StagedWaveUpload<F> {
    fn drop(&mut self) {
        if self.enqueued {
            std::mem::forget(self.frame.take());
            std::mem::forget(std::mem::take(&mut self.zeros));
        }
    }
}

/// Settle an armed [`StagedWaveUpload`]: release both the frame and fallback
/// buffers when `drained` proves the stream synced, or retain both when
/// unproven (`#563`).
pub(in crate::serve) fn settle_staged_wave_upload<F>(
    mut upload: StagedWaveUpload<F>,
    drained: bool,
) -> bool {
    if drained {
        upload.mark_drained();
    }
    drained
}

/// Drain an armed [`StagedWaveUpload`] unconditionally (never skipping when
/// `zeros` is empty, since pageable direct copies read `frame` directly), or
/// leak both `frame` and `zeros` when shutdown skips or the drain fails.
pub(in crate::serve) fn drain_or_leak_staged_wave_upload<F>(
    upload: StagedWaveUpload<F>,
    shutdown_requested: bool,
    sync_stream: impl FnOnce() -> bool,
) -> bool {
    if !upload.has_enqueued_copies() {
        return true;
    }
    let drained = !shutdown_requested && sync_stream();
    settle_staged_wave_upload(upload, drained)
}

/// Driver seam for [`run_chained_split_phases`], implemented by production
/// [`Serving::stage_split_spec_wave`] and by deterministic CPU driver-call and
/// `#563` fault-injection tests.
pub(super) trait SplitPhaseChainOps {
    type StagedUpload;
    type EngramTicket;
    type LaunchEvents;

    fn publish_neutral_masks(&mut self) -> Result<()>;
    fn enqueue_wave_frame(&mut self) -> Result<Self::StagedUpload>;
    fn ensure_built(&mut self, name: &str) -> Result<u64>;
    fn invalidate_resident(&mut self);
    fn drain_or_leak_staged_upload(&mut self, upload: Self::StagedUpload);
    fn launch_proposal(&mut self, exec: u64) -> Result<Self::EngramTicket>;
    fn arm_and_launch_verify(
        &mut self,
        exec: u64,
    ) -> (Option<Self::LaunchEvents>, Result<Self::EngramTicket>);
    fn drain_failed_proposal(&mut self, upload: Self::StagedUpload, prop_engram_armed: bool);
    fn post_launch_overlap_and_reads(&mut self) -> (Result<()>, Result<()>, Result<()>, bool);
    fn sync_verify_and_settle(
        &mut self,
        upload: Self::StagedUpload,
        verify_ahead_ok: bool,
        host_return_shadow: bool,
    ) -> Result<()>;
}

/// Execute Phase 1 (`packed-proposal`) and Phase 2 (`packed-verify`)
/// back-to-back on `self.stream` with a single trailing end-of-round sync.
pub(super) fn run_chained_split_phases<O: SplitPhaseChainOps>(
    ops: &mut O,
    proposal_name: &str,
    verify_name: &str,
    prop_engram_armed: bool,
) -> Result<Option<O::LaunchEvents>> {
    ops.publish_neutral_masks()?;
    let upload = ops.enqueue_wave_frame()?;
    let proposal_exec = match ops.ensure_built(proposal_name) {
        Ok(exec) => exec,
        Err(err) => {
            ops.invalidate_resident();
            ops.drain_or_leak_staged_upload(upload);
            return Err(err);
        }
    };
    let verify_exec = match ops.ensure_built(verify_name) {
        Ok(exec) => exec,
        Err(err) => {
            ops.invalidate_resident();
            ops.drain_or_leak_staged_upload(upload);
            return Err(err);
        }
    };
    let _prop_ticket = match ops.launch_proposal(proposal_exec) {
        Ok(ticket) => ticket,
        Err(err) => {
            ops.invalidate_resident();
            ops.drain_or_leak_staged_upload(upload);
            return Err(err);
        }
    };
    let (launch_events, verify_launched) = ops.arm_and_launch_verify(verify_exec);
    let _verify_ticket = match verify_launched {
        Ok(ticket) => ticket,
        Err(err) => {
            ops.invalidate_resident();
            ops.drain_failed_proposal(upload, prop_engram_armed);
            return Err(err);
        }
    };
    let (handoff, successor, verify_ahead, host_return_shadow) =
        ops.post_launch_overlap_and_reads();
    ops.sync_verify_and_settle(upload, verify_ahead.is_ok(), host_return_shadow)?;
    verify_ahead?;
    handoff?;
    successor?;
    Ok(launch_events)
}

const INLINE_SPLIT_VERIFIERS: usize = 16;
const INLINE_SPLIT_LANES: usize = 512;

/// Each other submitted lane needs its pending target row. Padding does not.
/// This bounds the bonus position without predicting which drafts will win.
///
/// Constrained DSML grammar lanes never extend past Phase-1's DSpark draft
/// chain (`verify.graph.lane_limit() == D + 1`, matching `packed_grammar_drafts`
/// `[B, D]`), while unconstrained lanes still neutralize the full `layout.width`
/// stride inside `PackedMasks`.
fn mask_positions(verify: &NamedSpecGraph, submitted: usize) -> usize {
    let graph = verify.graph;
    debug_assert!(submitted <= graph.packed);
    graph
        .lane_limit()
        .min(graph.packed - submitted.saturating_sub(1))
}

/// Paired verifiers share (B, W, D) and are ordered by increasing P.
/// If both ends have the same reachable depth, publish before TP/DP agreement.
fn common_mask_positions(
    verifiers: &[NamedSpecGraph],
    submitted: usize,
    ceiling: usize,
) -> Option<usize> {
    common_mask_positions_from(verifiers, 0, submitted, ceiling)
}

/// [`common_mask_positions`] restricted to verifiers reachable under a known
/// rank-local packed-token floor (`packed >= min_packed || packed == max_packed`).
///
/// On DP4-EP4 midpoint waves, `DpEpSplitWorldController::elect` skips every
/// non-final verifier below `max_r(first_draft_floor_r) >= local_floor` (and
/// fallback elects `max_packed`). Filtering out unreachable degenerate `B + 1`
/// rungs (e.g. `P = 5, 7, 9, 13, 17, 25, 33, 65` on `c64split`) lets ranks on
/// steady C16–C256 waves publish DSML masks and enqueue their H2D copies before
/// `world.dp_ep_split.agree` instead of serializing behind the 4-rank midpoint
/// barrier, while keeping post-agreement clamping whenever any reachable rung
/// (such as C1 `P = 2, 4`, C8 `P = 7`, or mixed-ceiling `P = 9`) clamps depth.
fn common_mask_positions_from(
    verifiers: &[NamedSpecGraph],
    min_packed: usize,
    submitted: usize,
    ceiling: usize,
) -> Option<usize> {
    let last = verifiers.last()?;
    let max_packed = last.graph.packed;
    let first = verifiers
        .iter()
        .find(|v| v.graph.packed >= min_packed || v.graph.packed == max_packed)?;
    let first_pos = mask_positions(first, submitted).min(ceiling);
    let last_pos = mask_positions(last, submitted).min(ceiling);
    (first_pos == last_pos).then_some(first_pos)
}

/// Borrow `verifiers` as `&[&NamedSpecGraph]` on the stack for typical ladders
/// (`<= 16` verifiers), falling back to a heap `Vec` only for wider ladders.
fn with_verifier_refs<'a, R>(
    verifiers: &'a [NamedSpecGraph],
    f: impl FnOnce(&[&'a NamedSpecGraph]) -> R,
) -> R {
    let Some(first) = verifiers.first() else {
        return f(&[]);
    };
    if verifiers.len() <= INLINE_SPLIT_VERIFIERS {
        let mut stack = [first; INLINE_SPLIT_VERIFIERS];
        for (dst, src) in stack.iter_mut().zip(verifiers.iter()) {
            *dst = src;
        }
        f(&stack[..verifiers.len()])
    } else {
        let heap: Vec<&'a NamedSpecGraph> = verifiers.iter().collect();
        f(&heap)
    }
}

/// Phase two hashes P positions, but its target input is compacted by the
/// prefix sum of device query lengths. Those lengths cannot exceed the
/// proposal frame's staged lane ceilings, regardless of physical slot IDs.
pub(super) fn verify_engram_extent(verify_plan: &RoundPlan) -> (usize, usize) {
    let packed = verify_plan.named.graph.packed;
    (packed, packed.min(verify_plan.total_rows))
}

impl Serving {
    /// Borrowed counterpart to [`Self::split_round_graphs`]: resolves the
    /// paired `(packed-proposal, [packed-verify...])` references directly from
    /// `catalog` without cloning any `NamedSpecGraph` or graph name `String`.
    pub(crate) fn split_round_graph_refs<'a>(
        &self,
        catalog: &'a SpeculativeCatalog,
        plan: &RoundPlan,
    ) -> Option<(&'a NamedSpecGraph, Vec<&'a NamedSpecGraph>)> {
        if !self.mtp_split_enabled || !self.mtp_confidence {
            return None;
        }
        if !plan.named.device_prefix
            || plan.named.graph.width <= 1
            || plan.named.graph.drafts == 0
            || plan.submitted.is_empty()
        {
            return None;
        }
        let proposal = catalog.split_proposal_for(
            plan.named.graph.batch,
            plan.named.graph.width,
            plan.named.graph.drafts,
        )?;
        let verifiers = catalog.split_verifiers_for(
            proposal,
            plan.submitted.len(),
            self.mtp_policy.max_verification_tokens,
        );
        if verifiers.is_empty() {
            return None;
        }
        Some((proposal, verifiers))
    }

    /// Resolve the paired `(packed-proposal, [packed-verify...])` graphs for a
    /// planned speculative wave when split depth-by-confidence is active.
    ///
    /// Returns `None` on fused-only packages, when `EMBER_MTP_SPLIT=0`, on
    /// width-one continuations, or when `proposal_confidence` is absent.
    pub(crate) fn split_round_graphs(
        &self,
        catalog: &SpeculativeCatalog,
        plan: &RoundPlan,
    ) -> Option<(NamedSpecGraph, Vec<NamedSpecGraph>)> {
        let (proposal, verifiers) = self.split_round_graph_refs(catalog, plan)?;
        Some((proposal.clone(), verifiers.into_iter().cloned().collect()))
    }

    /// A width-one continuation still needs the target row after the committed
    /// prefix. Run the signed split pair at a one-position ceiling so neither
    /// a fused fallback nor an independently staged successor can bypass it.
    pub(super) fn masked_round_graphs(
        &self,
        catalog: &SpeculativeCatalog,
        plan: &RoundPlan,
        masked: bool,
    ) -> Option<(NamedSpecGraph, Vec<NamedSpecGraph>)> {
        if !masked || plan.named.graph.width != 1 {
            return self.split_round_graphs(catalog, plan);
        }
        if !self.mtp_split_enabled || !self.mtp_confidence || plan.submitted.is_empty() {
            return None;
        }
        let proposal = catalog
            .split_proposals()
            .iter()
            .filter(|p| p.graph.batch >= plan.submitted.len())
            .min_by_key(|p| (p.graph.batch, p.graph.drafts))?;
        let verifiers: Vec<_> = catalog
            .split_verifiers_for(
                proposal,
                plan.submitted.len(),
                self.mtp_policy.max_verification_tokens,
            )
            .into_iter()
            .cloned()
            .collect();
        (!verifiers.is_empty()).then(|| (proposal.clone(), verifiers))
    }

    /// Build the phase-1 `packed-proposal` plan with each submitted lane's
    /// full legal prefix ceiling so phase 1 always drafts the complete
    /// `D`-token block (preventing narrow-graph draft truncation).
    pub(crate) fn split_proposal_plan(
        proposal: &NamedSpecGraph,
        plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
    ) -> RoundPlan {
        let mut lengths = Vec::with_capacity(plan.lengths.len());
        let mut total_rows = 0usize;
        for (idx, planned) in plan.lengths.iter().enumerate() {
            if planned.is_none() {
                lengths.push(None);
                continue;
            }
            let lane = &lanes[idx];
            let len = if lane.width_one() || plan.named.graph.width == 1 {
                1
            } else {
                ember_core::mtp::lane_ceiling(&lane.lane, &lane.limits, &proposal.graph).max(1)
            };
            lengths.push(Some(len));
            total_rows = total_rows.saturating_add(len);
        }
        RoundPlan {
            named: proposal.clone(),
            lengths,
            submitted: plan.submitted.clone(),
            total_rows,
            width_reason: plan.width_reason,
            probe: false,
            ledger_decision: plan.ledger_decision,
        }
    }
}

/// Conservative pre-launch check whether a lane's DSML mask may permit SA tail
/// extension after Phase-1 shadow `catch_up`.
#[inline]
fn lane_mask_may_allow_sa(live: &Live, committed_len: usize) -> bool {
    let Some(mask) = live.packed_mask() else {
        return true;
    };
    mask.may_allow_sa(committed_len)
}

/// Midpoint DSML SA policy after Phase-1 shadow `catch_up`: active DSML lanes
/// outside an open frame (`AllOnesPlain`) or inside `Mode::DsmlValue`
/// (`DsmlValueStopsOnly`) can extend via SA iff Phase-1 drafts and candidate SA
/// tokens satisfy their mask invariants; uncaught-up or header/marker states
/// fail closed (`Forbidden`).
#[inline]
fn lane_mask_sa_policy(
    live: &Live,
    committed_len: usize,
) -> crate::mtp_serve::sa_tail::SaMaskPolicy<'_> {
    let Some(mask) = live.packed_mask() else {
        return crate::mtp_serve::sa_tail::SaMaskPolicy::Unmasked;
    };
    mask.sa_midpoint_policy(committed_len)
}

impl Serving {
    /// Resolve active Prompt+Self SA tail extension context for this split wave:
    /// returns `Some((buffers, verify_width, sa_ext_d))` iff the target verify
    /// family declares `sa_extension_depth_for(proposal) > 0`, the session maps
    /// all four SA buffers, the wave's maximum verify rung has packed-budget
    /// headroom above the Phase-1 proposal tokens (`proposal_base_tokens <
    /// rep.graph.packed`), and at least one submitted lane can legally extend
    /// beyond `proposal.graph.width`.
    ///
    /// Returning `None` when SA headroom is zero (e.g. steady `C=1024`
    /// `B=256, P=1536` where `256 * 6 == 1536`) or no lane is SA-eligible
    /// preserves Phase-1 -> Phase-2 stream chaining (`SplitChainDecision::Chain`),
    /// which already zeroes dirty device `sa_extension_lengths` while
    /// `sa_tail::sync_lane` catches up lazily whenever a lane later enters SA.
    fn sa_tail_context(
        &self,
        proposal: &NamedSpecGraph,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        fallback: &NamedSpecGraph,
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
    ) -> Option<(
        crate::session::sa_extension::SaExtensionBuffers,
        usize,
        usize,
    )> {
        self.sa_tail_context_with_buffers(
            self.s.staging.sa_extension,
            proposal,
            confidence_verifiers,
            fallback,
            proposal_plan,
            lanes,
            group,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sa_tail_context_with_buffers(
        &self,
        buffers: Option<crate::session::sa_extension::SaExtensionBuffers>,
        proposal: &NamedSpecGraph,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        fallback: &NamedSpecGraph,
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
    ) -> Option<(
        crate::session::sa_extension::SaExtensionBuffers,
        usize,
        usize,
    )> {
        let rep = confidence_verifiers
            .and_then(|v| v.last())
            .unwrap_or(fallback);
        let sa_ext_d = rep.sa_extension_depth_for(proposal);
        if sa_ext_d == 0 {
            return None;
        }
        let buffers = buffers?;
        if !self
            .mtp_split_depth
            .sa_tail
            .is_active_for(sa_ext_d, Some(buffers))
        {
            return None;
        }
        let prop_width = proposal.graph.width;
        let verify_width = rep.graph.width;
        let page_tokens = self.page_tokens.max(1);
        let mut proposal_base_tokens = 0usize;
        let mut any_eligible = false;
        for &lane_idx in &proposal_plan.submitted {
            let base_lim = proposal_plan
                .lengths
                .get(lane_idx)
                .copied()
                .flatten()
                .unwrap_or(1)
                .max(1);
            proposal_base_tokens = proposal_base_tokens.saturating_add(base_lim);
            if !any_eligible && base_lim == prop_width {
                let live = &group[lane_idx];
                if lane_mask_may_allow_sa(live, lanes[lane_idx].lane.text.len()) {
                    let legal = crate::mtp_serve::sa_tail::SaTailRuntime::legal_phase2_ceiling(
                        &lanes[lane_idx],
                        live.pages.len(),
                        page_tokens,
                        verify_width,
                    );
                    if legal > prop_width {
                        any_eligible = true;
                    }
                }
            }
        }
        let has_headroom = if self.mtp_confidence && !self.deterministic {
            proposal_plan.submitted.len().saturating_add(prop_width) <= rep.graph.packed
        } else {
            proposal_base_tokens < rep.graph.packed
        };
        if !any_eligible || !has_headroom {
            return None;
        }
        Some((buffers, verify_width, sa_ext_d))
    }

    /// Pre-seed / catch up each SA-eligible Wide lane's
    /// `PromptSelfSuffixAutomaton` inside Phase-1 `packed-proposal`'s GPU
    /// compute shadow so midpoint `build_midpoint_preview` hits O(1)
    /// already-synced automatons instead of stalling all 4 GPUs on
    /// `seed_prompt` after `stream_sync`. Pure CPU and infallible.
    pub(super) fn pre_sync_wide_sa_lanes(
        &mut self,
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        prop_width: usize,
        max_batch: usize,
        verify_width: usize,
    ) {
        let submitted_len = proposal_plan.submitted.len();
        if submitted_len == 0 || submitted_len > max_batch {
            return;
        }
        let page_tokens = self.page_tokens;
        for &lane_idx in &proposal_plan.submitted {
            let base_ceiling = proposal_plan
                .lengths
                .get(lane_idx)
                .copied()
                .flatten()
                .unwrap_or(1)
                .max(1);
            if base_ceiling != prop_width {
                continue;
            }
            let live = &group[lane_idx];
            let lane = &lanes[lane_idx];
            if !lane_mask_sa_policy(live, lane.lane.text.len()).allows_sa() {
                continue;
            }
            let legal_ceil = crate::mtp_serve::sa_tail::SaTailRuntime::legal_phase2_ceiling(
                lane,
                live.pages.len(),
                page_tokens,
                verify_width,
            )
            .min(verify_width);
            if legal_ceil <= prop_width {
                continue;
            }
            self.mtp_split_depth.sa_tail.sync_lane(
                usize::try_from(live.slot).unwrap_or(0),
                u64::try_from(lane.lane.generation).unwrap_or(0),
                live.ids.as_ref(),
                live.out.as_slice(),
            );
        }
    }

    /// Build compact per-lane [`SplitLaneInput`] slices for midpoint selection
    /// and retrospective auditing, omitting confidence rows whenever
    /// `!have_confidence || ceiling <= 1` without heap allocation up to
    /// [`INLINE_SPLIT_LANES`].
    pub(super) fn with_split_lane_inputs<R>(
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        conf_matrix: &crate::session::FeedbackMatrix,
        have_confidence: bool,
        f: impl FnOnce(&[SplitLaneInput<'_>]) -> R,
    ) -> R {
        Self::with_split_lane_inputs_and_sa(
            proposal_plan,
            lanes,
            group,
            conf_matrix,
            have_confidence,
            None,
            f,
        )
    }

    fn with_split_lane_inputs_and_sa<R>(
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        conf_matrix: &crate::session::FeedbackMatrix,
        have_confidence: bool,
        sa_preview: Option<&crate::mtp_serve::sa_tail::SaMidpointPreview>,
        f: impl FnOnce(&[SplitLaneInput<'_>]) -> R,
    ) -> R {
        let build_input = |sub_row: usize, lane_idx: usize| -> SplitLaneInput<'_> {
            let slot = usize::try_from(group[lane_idx].slot).unwrap_or(0);
            let generation = lanes[lane_idx].lane.generation;
            let ceiling = proposal_plan
                .lengths
                .get(lane_idx)
                .copied()
                .flatten()
                .unwrap_or(1);
            let confidence = if have_confidence && ceiling > 1 {
                conf_matrix.row(sub_row).unwrap_or(&[])
            } else {
                &[]
            };
            SplitLaneInput {
                slot,
                generation,
                ceiling,
                confidence,
            }
        };
        let n = proposal_plan.submitted.len();
        if n <= INLINE_SPLIT_LANES {
            let mut inputs_stack = [SplitLaneInput {
                slot: 0,
                generation: 0,
                ceiling: 1,
                confidence: &[],
            }; INLINE_SPLIT_LANES];
            for (sub_row, &lane_idx) in proposal_plan.submitted.iter().enumerate() {
                inputs_stack[sub_row] = build_input(sub_row, lane_idx);
            }
            if let Some(preview) = sa_preview {
                crate::mtp_serve::sa_tail::SaTailRuntime::apply_preview_to_split_inputs(
                    preview,
                    &mut inputs_stack[..n],
                );
            }
            f(&inputs_stack[..n])
        } else {
            let mut inputs_heap: Vec<SplitLaneInput<'_>> = proposal_plan
                .submitted
                .iter()
                .enumerate()
                .map(|(sub_row, &lane_idx)| build_input(sub_row, lane_idx))
                .collect();
            if let Some(preview) = sa_preview {
                crate::mtp_serve::sa_tail::SaTailRuntime::apply_preview_to_split_inputs(
                    preview,
                    &mut inputs_heap,
                );
            }
            f(&inputs_heap)
        }
    }

    /// Select phase 2's `packed-verify` graph from round `t`'s freshly decoded
    /// `proposal_confidence` on rank 0 and agree on that exact capacity across
    /// all TP ranks in lockstep. Returns the index into `verifiers` together
    /// with the selection decision so callers avoid cloning `NamedSpecGraph`
    /// twice.
    #[allow(clippy::too_many_arguments)]
    fn choose_split_verifier(
        &mut self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
        sa_preview: Option<&crate::mtp_serve::sa_tail::SaMidpointPreview>,
    ) -> Result<(usize, SplitVerifyChoice)> {
        if self.is_dp_ep_world() {
            return self.choose_dp_ep_split_verifier(
                proposal,
                verifiers,
                proposal_plan,
                lanes,
                group,
                have_confidence,
                sa_preview,
            );
        }
        let conf_matrix = self.wave_ahead.confidence_buf_ref();
        let leader_choice = if self.is_leader() || crate::rank_group::installed_ref().is_none() {
            Some(Self::with_split_lane_inputs_and_sa(
                proposal_plan,
                lanes,
                group,
                conf_matrix,
                have_confidence,
                sa_preview,
                |inputs| {
                    with_verifier_refs(verifiers, |verifier_refs| {
                        self.mtp_split_depth.choose_verify_graph_scheduled(
                            proposal.graph.batch,
                            inputs,
                            verifier_refs,
                        )
                    })
                },
            ))
        } else {
            None
        };

        let agreed_packed = if let Some(world) = crate::rank_group::installed_ref() {
            let report = leader_choice.map(|c| c.packed);
            world.agree_split_verify(self.rank, report)?
        } else {
            leader_choice
                .map(|c| c.packed)
                .unwrap_or_else(|| verifiers[0].graph.packed)
        };

        let (chosen_idx, chosen) = verifiers
            .iter()
            .enumerate()
            .find(|(_, v)| v.graph.packed == agreed_packed)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "split verify agreement named packed={agreed_packed} which is not in {}'s verifiers",
                    proposal.name
                )
            })?;

        let choice = leader_choice.unwrap_or(SplitVerifyChoice {
            index: chosen_idx,
            packed: chosen.graph.packed,
            expected_emitted: 0.0,
            estimated_us: self
                .mtp_split_depth
                .estimated_total_us(proposal.graph.batch, chosen.graph.packed),
            reason: SplitVerifyReason::Dinkelbach,
        });
        Ok((chosen_idx, choice))
    }

    /// Build this rank's causal midpoint bid across `packeds` using the most
    /// recently downloaded `proposal_confidence` matrix. Shared by midpoint
    /// agreement and post-verify retrospective audits of chained DP-EP waves.
    #[allow(clippy::too_many_arguments)]
    fn build_dp_ep_split_bid_for_packeds(
        &self,
        batch: usize,
        max_packed: usize,
        packeds: &[usize],
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
    ) -> crate::mtp_serve::dp_ep_split_depth::DpEpSplitMidpointBid {
        self.build_dp_ep_split_bid_for_packeds_with_sa(
            batch,
            max_packed,
            packeds,
            proposal_plan,
            lanes,
            group,
            have_confidence,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_dp_ep_split_bid_for_packeds_with_sa(
        &self,
        batch: usize,
        max_packed: usize,
        packeds: &[usize],
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
        sa_preview: Option<&crate::mtp_serve::sa_tail::SaMidpointPreview>,
    ) -> crate::mtp_serve::dp_ep_split_depth::DpEpSplitMidpointBid {
        use crate::mtp_serve::dp_ep_split_depth::{DpEpSplitMidpointBid, MAX_DP_EP_SPLIT_RUNGS};
        let use_confidence = have_confidence
            && self.mtp_confidence
            && !packeds.is_empty()
            && packeds.len() <= MAX_DP_EP_SPLIT_RUNGS;
        if !use_confidence {
            return DpEpSplitMidpointBid::fallback(batch, max_packed);
        }
        let conf_matrix = self.wave_ahead.confidence_buf_ref();
        let sa_tail_start = sa_preview
            .filter(|p| p.any_sa_candidate && p.prop_depth > 0)
            .map_or(usize::MAX, |p| p.prop_depth);
        Self::with_split_lane_inputs_and_sa(
            proposal_plan,
            lanes,
            group,
            conf_matrix,
            true,
            sa_preview,
            |inputs| {
                let (expected_at, delta_e) = self.mtp_split_depth.causal_rung_matrix_with_sa_tail(
                    inputs,
                    packeds,
                    None,
                    sa_tail_start,
                );
                DpEpSplitMidpointBid::active(
                    batch,
                    max_packed,
                    inputs,
                    packeds,
                    expected_at,
                    delta_e,
                )
            },
        )
    }

    /// Multi-rank DP-EP midpoint verifier selection: build this rank's causal
    /// marginal gain matrix from its local `proposal_confidence` and agree on
    /// one lockstep `packed-verify` capacity `P_t` across all `W` DP-EP ranks.
    #[allow(clippy::too_many_arguments)]
    fn choose_dp_ep_split_verifier(
        &self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
        sa_preview: Option<&crate::mtp_serve::sa_tail::SaMidpointPreview>,
    ) -> Result<(usize, SplitVerifyChoice)> {
        use crate::mtp_serve::dp_ep_split_depth::{
            DpEpSplitMidpointBid, DpEpSplitVerifyDecision, MAX_DP_EP_SPLIT_RUNGS,
        };
        let max_packed = verifiers
            .last()
            .map_or(proposal.graph.packed, |v| v.graph.packed);
        let bid = if verifiers.len() <= MAX_DP_EP_SPLIT_RUNGS {
            let mut packeds = [0usize; MAX_DP_EP_SPLIT_RUNGS];
            for (dst, v) in packeds.iter_mut().zip(verifiers.iter()) {
                *dst = v.graph.packed;
            }
            self.build_dp_ep_split_bid_for_packeds_with_sa(
                proposal.graph.batch,
                max_packed,
                &packeds[..verifiers.len()],
                proposal_plan,
                lanes,
                group,
                have_confidence,
                sa_preview,
            )
        } else {
            DpEpSplitMidpointBid::fallback(proposal.graph.batch, max_packed)
        };
        let decision = if let Some(world) = self.rank_world() {
            world.dp_ep_split.agree(self.rank, bid)?
        } else {
            DpEpSplitVerifyDecision {
                packed: max_packed,
                expected_emitted: 0.0,
                estimated_us: 1.0,
                reason: SplitVerifyReason::WorldElected,
            }
        };
        let (chosen_idx, chosen) = verifiers
            .iter()
            .enumerate()
            .find(|(_, v)| v.graph.packed == decision.packed)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "DP-EP split midpoint named packed={} which is not in {}'s verifiers",
                    decision.packed,
                    proposal.name
                )
            })?;
        Ok((
            chosen_idx,
            SplitVerifyChoice {
                index: chosen_idx,
                packed: chosen.graph.packed,
                expected_emitted: decision.expected_emitted,
                estimated_us: decision.estimated_us,
                reason: decision.reason,
            },
        ))
    }

    /// Local causal, makespan-aware Phase-2 verifier selection for a
    /// [`DpEpStepKind::HeteroSplit`] wave. Never calls `world.dp_ep_split.agree`
    /// because Phase 2 runs heterogeneously alongside sibling prefills.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn choose_hetero_split_verifier(
        &self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
        draft_us: u64,
        ctx: &HeteroSplitPhase2Context,
    ) -> Result<(usize, SplitVerifyChoice)> {
        self.choose_hetero_split_verifier_with_sa(
            proposal,
            verifiers,
            proposal_plan,
            lanes,
            group,
            have_confidence,
            None,
            draft_us,
            ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn choose_hetero_split_verifier_with_sa(
        &self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
        sa_preview: Option<&crate::mtp_serve::sa_tail::SaMidpointPreview>,
        draft_us: u64,
        ctx: &HeteroSplitPhase2Context,
    ) -> Result<(usize, SplitVerifyChoice)> {
        // Both `prefill_wave_us` and `verify_wave_us_for` live on the unified
        // `T_prop + T_phase2` basis (using smoothed `draft_us.mean_us` once
        // sampled, falling back to `draft_us` while cold) so live midpoint
        // selection and post-verify retrospective auditing stay consistent.
        let prefill_wave_us = self.mtp_split_depth.hetero_prefill_wave_us(
            proposal.graph.batch,
            ctx.prefill_floor_us,
            Some(draft_us),
        );
        let world = self.rank_world();
        if !have_confidence || verifiers.len() <= 1 {
            let choice = with_verifier_refs(verifiers, |verifier_refs| {
                self.mtp_split_depth
                    .choose_hetero_verify_graph_no_confidence(
                        proposal.graph.batch,
                        verifier_refs,
                        prefill_wave_us,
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
                    )
            });
            let idx = choice.index.min(verifiers.len().saturating_sub(1));
            return Ok((idx, choice));
        }
        let conf_matrix = self.wave_ahead.confidence_buf_ref();
        let choice = Self::with_split_lane_inputs_and_sa(
            proposal_plan,
            lanes,
            group,
            conf_matrix,
            true,
            sa_preview,
            |inputs| {
                with_verifier_refs(verifiers, |verifier_refs| {
                    self.mtp_split_depth.choose_hetero_verify_graph_causal(
                        proposal.graph.batch,
                        inputs,
                        verifier_refs,
                        prefill_wave_us,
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
                    )
                })
            },
        );
        let idx = choice.index.min(verifiers.len().saturating_sub(1));
        Ok((idx, choice))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_hetero_chained_retrospective(
        &mut self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        chosen_packed: usize,
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
        observed_draft_us: Option<u64>,
        ctx: &HeteroSplitPhase2Context,
    ) {
        let world = self.rank_world();
        let conf_matrix = self.wave_ahead.confidence_buf_ref();
        Self::with_split_lane_inputs(
            proposal_plan,
            lanes,
            group,
            conf_matrix,
            have_confidence,
            |inputs| {
                with_verifier_refs(verifiers, |verifier_refs| {
                    let _ = self
                        .mtp_split_depth
                        .observe_hetero_chained_retrospective_with_draft(
                            proposal.graph.batch,
                            ctx.verify_budget,
                            ctx.prefill_floor_us,
                            observed_draft_us,
                            verifier_refs,
                            inputs,
                            chosen_packed,
                            have_confidence,
                            |cand| {
                                world
                                    .as_deref()
                                    .and_then(|w| w.dp_ep_graph_duration_us(&cand.name))
                                    .map(|us| us as f64)
                            },
                        );
                });
            },
        );
    }

    /// Record the post-proposal/post-verify retrospective audit for a settled
    /// DP-EP or multi-rung `HeteroSplit` wave into the live controller state.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_split_retrospective_audit(
        &mut self,
        dp_ep_retro_rungs: Option<(
            usize,
            usize,
            [usize; crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
        )>,
        hetero_retro_audit: bool,
        proposal: &NamedSpecGraph,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        chosen_packed: usize,
        audit_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        have_confidence: bool,
        observed_draft_us: Option<u64>,
        hetero_phase2: Option<&HeteroSplitPhase2Context>,
    ) {
        if let Some((rung_count, max_packed, packeds)) = dp_ep_retro_rungs {
            let bid = self.build_dp_ep_split_bid_for_packeds(
                proposal.graph.batch,
                max_packed,
                &packeds[..rung_count],
                audit_plan,
                lanes,
                group,
                have_confidence,
            );
            if let Some(world) = self.rank_world() {
                world.dp_ep_split.record_chained_bid(self.rank, bid);
            }
        } else if hetero_retro_audit {
            if let (Some(ctx), Some(verifiers)) = (hetero_phase2, confidence_verifiers) {
                self.record_hetero_chained_retrospective(
                    proposal,
                    verifiers,
                    chosen_packed,
                    audit_plan,
                    lanes,
                    group,
                    have_confidence,
                    observed_draft_us,
                    ctx,
                );
            }
        }
    }

    /// Complete the deferred post-verify `proposal_confidence` readback and
    /// retrospective audit when `conf_plan.read_conf_post_verify` is armed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_deferred_split_confidence_audit(
        &mut self,
        conf_plan: MaskedMidpointConfidencePlan,
        dp_ep_retro_rungs: Option<(
            usize,
            usize,
            [usize; crate::mtp_serve::dp_ep_split_depth::MAX_DP_EP_SPLIT_RUNGS],
        )>,
        proposal: &NamedSpecGraph,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        chosen_packed: usize,
        verify_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &[Live],
        draft_us: u64,
        hetero_phase2: Option<&HeteroSplitPhase2Context>,
        read_confidence: impl FnOnce(&mut Self) -> Result<bool>,
    ) -> Option<bool> {
        if !conf_plan.read_conf_post_verify {
            return None;
        }
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        let have_confidence = match read_confidence(self) {
            Ok(present) => present,
            Err(error) => {
                if self.trace_tokens {
                    serve_out!(
                        "[mtp] split post-verify confidence unavailable graph={} error={error:#}",
                        proposal.name
                    );
                }
                false
            }
        };
        self.record_split_retrospective_audit(
            dp_ep_retro_rungs,
            conf_plan.masked_hetero_retro,
            proposal,
            confidence_verifiers,
            chosen_packed,
            verify_plan,
            lanes,
            group,
            have_confidence,
            Some(draft_us),
            hetero_phase2,
        );
        Some(have_confidence)
    }

    fn prepare_split_masks_in_shadow(
        &mut self,
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &mut [Live],
    ) -> Result<()> {
        let Some(masks) = &mut self.packed_masks else {
            return Ok(());
        };
        masks.warm_staging(self.stream);
        for &idx in &proposal_plan.submitted {
            let live = group
                .get_mut(idx)
                .context("out-of-range submitted mask lane")?;
            let lane = &lanes
                .get(idx)
                .context("out-of-range submitted mask lane")?
                .lane;
            let live_slot = live.slot;
            if let Some(mask) = live.packed_mask_mut() {
                masks.catch_up_lane((live_slot, lane.generation), &lane.text, mask)?;
            }
        }
        Ok(())
    }

    fn has_active_split_mask(&self, proposal_plan: &RoundPlan, group: &[Live]) -> bool {
        self.packed_masks.is_some()
            && proposal_plan.submitted.iter().any(|&idx| {
                group
                    .get(idx)
                    .and_then(Live::packed_mask)
                    .is_some_and(super::packed_mask::MaskLane::is_active)
            })
    }

    /// Classify whether at least one submitted lane's DSML mask genuinely
    /// depends on Phase-1 `packed_drafts` for `max_width` without warming
    /// pinned CUDA staging or allocating batch buffers on the pre-launch
    /// critical path.
    ///
    /// Stops immediately on the first draft-dependent lane (`Partial`) so any
    /// remaining lanes catch up inside Phase 1's GPU compute shadow rather
    /// than delaying Phase-1 launch. When every submitted active lane is
    /// provably `AllOnes`, returns `(false, AllCaughtUp)` so neither chained
    /// `publish_neutral_masks` nor Phase-1 shadow rescans them. Any `catch_up`
    /// error is returned in `Failed(err)` so the caller defers it past Phase-1
    /// sync and rank agreement without re-running `prepare_split_masks_in_shadow`.
    pub(super) fn classify_pre_launch_split_masks(
        &mut self,
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &mut [Live],
        max_width: usize,
    ) -> (bool, PreLaunchMaskPrepare) {
        if !self.has_active_split_mask(proposal_plan, group) {
            return (false, PreLaunchMaskPrepare::NotRun);
        }
        let masks = self
            .packed_masks
            .as_ref()
            .expect("has_active_split_mask implies packed_masks is Some");
        let cap = max_width.max(1);
        for &idx in &proposal_plan.submitted {
            let Some(live) = group.get_mut(idx) else {
                return (
                    true,
                    PreLaunchMaskPrepare::Failed(anyhow::anyhow!(
                        "out-of-range submitted mask lane {idx}"
                    )),
                );
            };
            let Some(serving_lane) = lanes.get(idx) else {
                return (
                    true,
                    PreLaunchMaskPrepare::Failed(anyhow::anyhow!(
                        "out-of-range submitted mask lane {idx}"
                    )),
                );
            };
            let live_slot = live.slot;
            let Some(mask) = live.packed_mask_mut().filter(|lane| lane.is_active()) else {
                continue;
            };
            let lane = &serving_lane.lane;
            if let Err(err) = masks.catch_up_lane((live_slot, lane.generation), &lane.text, mask) {
                return (true, PreLaunchMaskPrepare::Failed(err));
            }
            let limit = proposal_plan
                .lengths
                .get(idx)
                .copied()
                .flatten()
                .unwrap_or(1)
                .min(cap);
            if !mask.is_unconditionally_unconstrained(limit) {
                return (true, PreLaunchMaskPrepare::Partial);
            }
        }
        (false, PreLaunchMaskPrepare::AllCaughtUp)
    }

    fn publish_split_masks(
        &mut self,
        proposal_plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        group: &mut [Live],
        max_width: usize,
    ) -> Result<()> {
        let Some(masks) = &mut self.packed_masks else {
            return Ok(());
        };
        Self::with_split_mask_rows(
            &proposal_plan.submitted,
            &proposal_plan.lengths,
            lanes,
            group,
            max_width,
            |rows| masks.publish_batch(&self.s, self.stream, rows),
        )
    }

    /// Resolve request indices to compact proposal rows. Only the backing
    /// transport differs between the device publisher and the CPU mask test.
    pub(super) fn with_split_mask_rows(
        submitted: &[usize],
        lengths: &[Option<usize>],
        lanes: &[crate::mtp_serve::ServingLane],
        group: &mut [Live],
        max_width: usize,
        publish: impl FnOnce(&mut [super::packed_mask::PublishRow<'_>]) -> Result<()>,
    ) -> Result<()> {
        let cap = max_width.max(1);
        match submitted {
            [] => Ok(()),
            &[idx] => {
                let live = &mut group[idx];
                let lane = &lanes[idx].lane;
                let limit = lengths[idx]
                    .context("submitted mask row has no prefix limit")?
                    .min(cap);
                publish(&mut [super::packed_mask::PublishRow {
                    row: 0,
                    limit,
                    identity: (live.slot, lane.generation),
                    text: &lane.text,
                    lane: live.packed_mask_mut(),
                }])
            }
            submitted => {
                let contiguous = submitted.iter().enumerate().all(|(row, &idx)| row == idx);
                if submitted.len() <= INLINE_SPLIT_LANES
                    && (contiguous || group.len() <= INLINE_SPLIT_LANES)
                {
                    let mut rows: [super::packed_mask::PublishRow<'_>; INLINE_SPLIT_LANES] = [const {
                        super::packed_mask::PublishRow {
                            row: 0,
                            limit: 1,
                            identity: (0, 0),
                            text: &[],
                            lane: None,
                        }
                    };
                        INLINE_SPLIT_LANES];
                    if contiguous {
                        for (row, live) in group[..submitted.len()].iter_mut().enumerate() {
                            let lane = &lanes[row].lane;
                            rows[row] = super::packed_mask::PublishRow {
                                row,
                                limit: lengths[row]
                                    .context("submitted mask row has no prefix limit")?
                                    .min(cap),
                                identity: (live.slot, lane.generation),
                                text: &lane.text,
                                lane: live.packed_mask_mut(),
                            };
                        }
                    } else {
                        let mut live_slots: [Option<(
                            i64,
                            Option<&mut super::packed_mask::MaskLane>,
                        )>; INLINE_SPLIT_LANES] = [const { None }; INLINE_SPLIT_LANES];
                        for (dst, live) in live_slots.iter_mut().zip(group.iter_mut()) {
                            *dst = Some((live.slot, live.packed_mask_mut()));
                        }
                        for (row, &idx) in submitted.iter().enumerate() {
                            let (slot, mask) = live_slots
                                .get_mut(idx)
                                .and_then(Option::take)
                                .context("duplicate or out-of-range submitted mask lane")?;
                            let lane = &lanes[idx].lane;
                            rows[row] = super::packed_mask::PublishRow {
                                row,
                                limit: lengths[idx]
                                    .context("submitted mask row has no prefix limit")?
                                    .min(cap),
                                identity: (slot, lane.generation),
                                text: &lane.text,
                                lane: mask,
                            };
                        }
                    }
                    publish(&mut rows[..submitted.len()])
                } else {
                    let mut rows = Vec::with_capacity(submitted.len());
                    if contiguous {
                        for (row, live) in group[..submitted.len()].iter_mut().enumerate() {
                            let lane = &lanes[row].lane;
                            rows.push(super::packed_mask::PublishRow {
                                row,
                                limit: lengths[row]
                                    .context("submitted mask row has no prefix limit")?
                                    .min(cap),
                                identity: (live.slot, lane.generation),
                                text: &lane.text,
                                lane: live.packed_mask_mut(),
                            });
                        }
                    } else {
                        let mut live_slots: Vec<
                            Option<(i64, Option<&mut super::packed_mask::MaskLane>)>,
                        > = group
                            .iter_mut()
                            .map(|live| Some((live.slot, live.packed_mask_mut())))
                            .collect();
                        for (row, &idx) in submitted.iter().enumerate() {
                            let (slot, mask) = live_slots
                                .get_mut(idx)
                                .and_then(Option::take)
                                .context("duplicate or out-of-range submitted mask lane")?;
                            let lane = &lanes[idx].lane;
                            rows.push(super::packed_mask::PublishRow {
                                row,
                                limit: lengths[idx]
                                    .context("submitted mask row has no prefix limit")?
                                    .min(cap),
                                identity: (slot, lane.generation),
                                text: &lane.text,
                                lane: mask,
                            });
                        }
                    }
                    publish(&mut rows)
                }
            }
        }
    }

    /// Execute one two-phase split speculative wave:
    /// 1. Stage inputs once with full legal per-lane ceilings.
    /// 2. Launch phase 1 (`packed-proposal`), read `proposal_confidence`.
    /// 3. Select `P_t` on rank 0 via [`SplitDepthController`] and agree on TP.
    /// 4. Launch phase 2 (`packed-verify` at `P_t`) reusing the staged inputs.
    /// 5. Read completion table and pending words, returning the executed
    ///    verify [`RoundPlan`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_split_spec_wave(
        &mut self,
        proposal: &NamedSpecGraph,
        confidence_verifiers: Option<&[NamedSpecGraph]>,
        plan: &RoundPlan,
        lanes: &[crate::mtp_serve::ServingLane],
        slots: &[usize],
        group: &mut [Live],
        trace_step: i64,
        execution_rows: u64,
        prepare_next: bool,
        want_feedback: bool,
        hetero_phase2: Option<&HeteroSplitPhase2Context>,
        table: &mut Vec<u8>,
        pending: &mut Vec<i64>,
    ) -> Result<(ember_core::completion::RecordLayout, usize, RoundPlan)> {
        if lanes.len() != group.len() {
            anyhow::bail!(
                "{} speculative lane(s) for {} serving lane(s)",
                lanes.len(),
                group.len()
            );
        }
        self.last_split_round = None;
        let feedback_confidence_rows = proposal.graph.batch.max(1);
        let feedback_survival_rows = crate::session::feedback_row_bound_for_slots(slots);
        let t_round = std::time::Instant::now();
        // The world-elected seed already contains this owner's compact
        // submission and its legal ceilings. Do not widen it at the midpoint.
        let dp_ep_midpoint = self.is_dp_ep_world() && confidence_verifiers.is_some();
        let proposal_plan = match confidence_verifiers {
            Some(_) if !dp_ep_midpoint => Self::split_proposal_plan(proposal, plan, lanes),
            _ => RoundPlan {
                named: proposal.clone(),
                lengths: plan.lengths.clone(),
                submitted: plan.submitted.clone(),
                total_rows: plan.total_rows,
                width_reason: plan.width_reason,
                probe: plan.probe,
                ledger_decision: plan.ledger_decision,
            },
        };
        let max_verify_packed = confidence_verifiers.map_or(plan.named.graph.packed, |verifiers| {
            verifiers
                .iter()
                .map(|v| v.graph.packed)
                .max()
                .unwrap_or(proposal.graph.packed)
        });

        self.acct(RoundSpan::Ple);
        self.mtp_fetch_ple(max_verify_packed.max(1))?;

        self.acct(RoundSpan::Frame);
        let seq = self.wave_sequence(lanes);
        let (staged, report, packed, packed_epoch) =
            self.wave_frame(&proposal_plan, lanes, group, execution_rows, seq)?;

        let prop_engram = if self.engram_full() && self.engram_consumes(&proposal.name) {
            proposal.graph.packed
        } else {
            0
        };
        let prelim_verify = match confidence_verifiers {
            None => Some(&plan.named),
            Some(v) if !self.is_dp_ep_world() && v.len() == 1 => Some(&v[0]),
            Some(_) => None,
        };
        let prelim_verify_engram = prelim_verify.map_or(0, |v| {
            if self.engram_full() && self.engram_consumes(&v.name) {
                v.graph.packed
            } else {
                0
            }
        });
        let dp_ep_retro_rungs =
            if self.is_dp_ep_world() && hetero_phase2.is_none() && confidence_verifiers.is_none() {
                self.rank_world().and_then(|w| {
                    w.dp_ep_split
                        .in_flight_chain_rungs(proposal.graph.batch, plan.named.graph.packed)
                })
            } else {
                None
            };
        let capture = self.s.capture.is_some();
        let sa_ctx = self.sa_tail_context(
            proposal,
            confidence_verifiers,
            &plan.named,
            &proposal_plan,
            lanes,
            group,
        );
        let hetero_predicted = if !capture && sa_ctx.is_none() {
            if let (Some(ctx), Some(verifiers)) = (hetero_phase2, confidence_verifiers) {
                let total_ceiling: usize = proposal_plan
                    .submitted
                    .iter()
                    .map(|&idx| {
                        proposal_plan
                            .lengths
                            .get(idx)
                            .copied()
                            .flatten()
                            .unwrap_or(1)
                            .max(1)
                    })
                    .sum();
                self.mtp_split_depth.predict_hetero_chained_index(
                    proposal.graph.batch,
                    ctx.verify_budget,
                    ctx.prefill_floor_us,
                    verifiers,
                    total_ceiling,
                )
            } else {
                None
            }
        } else {
            None
        };
        let pre_verify_for_mask = match (hetero_predicted, confidence_verifiers) {
            (Some((idx, _)), Some(verifiers)) => Some(&verifiers[idx]),
            (None, None) => Some(&plan.named),
            (None, Some(verifiers)) if !self.is_dp_ep_world() && verifiers.len() == 1 => {
                Some(&verifiers[0])
            }
            _ => None,
        };
        let (active_mask, pre_launch_mask_prep) = match pre_verify_for_mask {
            Some(v) => self.classify_pre_launch_split_masks(
                &proposal_plan,
                lanes,
                group,
                mask_positions(v, proposal_plan.submitted.len()),
            ),
            None => (
                self.has_active_split_mask(&proposal_plan, group),
                PreLaunchMaskPrepare::NotRun,
            ),
        };
        let chain_decision = if sa_ctx.is_some() {
            // SA tail staging reads Phase-1 mapped-host `packed_grammar_drafts`
            // and uploads `sa_extension_drafts`/`sa_extension_lengths` at the
            // midpoint before Phase-2 verify launches.
            SplitChainDecision::MidpointSync
        } else if hetero_phase2.is_some() {
            // `HeteroSplit` switches LaunchGate label/fingerprint right before
            // Phase 2 (`arm_and_launch_verify`), so when draft-independent and
            // not capturing we can chain Phase 1 -> Phase 2 back-to-back once
            // the local causal verifier is uniquely determined or settled.
            if active_mask || capture {
                SplitChainDecision::MidpointSync
            } else if let Some(verifiers) = confidence_verifiers {
                match hetero_predicted {
                    Some((idx, reason))
                        if !(prop_engram > 0
                            && self.engram_full()
                            && self.engram_consumes(&verifiers[idx].name)) =>
                    {
                        SplitChainDecision::Chain {
                            verify_index: Some(idx),
                            reason,
                        }
                    }
                    _ => SplitChainDecision::MidpointSync,
                }
            } else if prop_engram > 0 && prelim_verify_engram > 0 {
                SplitChainDecision::MidpointSync
            } else {
                SplitChainDecision::Chain {
                    verify_index: None,
                    reason: SplitVerifyReason::WorldElected,
                }
            }
        } else {
            split_chain_decision(
                self.is_dp_ep_world(),
                confidence_verifiers,
                active_mask,
                capture,
                prop_engram > 0 && prelim_verify_engram > 0,
            )
        };

        // Chained unmasked path: when Phase 2's verifier is already uniquely
        // determined and no active DSML mask reads Phase 1's device drafts,
        // neutral mask staging (AllOnes / no-op) has zero dependency on
        // `packed-proposal` and runs before `enqueue_wave_frame`.
        if let SplitChainDecision::Chain {
            verify_index,
            reason,
        } = chain_decision
        {
            if let Some(sa_buffers) = self.s.staging.sa_extension {
                let cuda = &self.s.cuda;
                let stream = self.stream;
                let sa_upload = &mut self.sa_upload;
                self.mtp_split_depth
                    .sa_tail
                    .zero_dirty_sa_lengths_with(sa_buffers, |src, copies| {
                        sa_upload.upload(cuda, stream, src, copies)
                    })?;
            }
            let chosen_verify = match verify_index {
                None => &plan.named,
                Some(idx) => &confidence_verifiers.expect("Some(idx) implies verifiers")[idx],
            };
            let builds_before = self.graph_builds;
            let timed = self.step_timeline.is_some() || self.step_log.is_some();
            let verify_plan = RoundPlan {
                named: chosen_verify.clone(),
                lengths: proposal_plan.lengths.clone(),
                submitted: proposal_plan.submitted.clone(),
                total_rows: proposal_plan.total_rows,
                width_reason: proposal_plan.width_reason,
                probe: false,
                ledger_decision: proposal_plan.ledger_decision,
            };
            let (verify_engram, verify_live) =
                if self.engram_full() && self.engram_consumes(&chosen_verify.name) {
                    verify_engram_extent(&verify_plan)
                } else {
                    (0, 0)
                };
            let completion_rows =
                crate::session::CompletionRows::submitted(&verify_plan.submitted, slots);
            let hetero_retro_audit =
                hetero_phase2.is_some() && confidence_verifiers.is_some_and(|v| v.len() > 1);
            let read_conf_after =
                (want_feedback || dp_ep_retro_rungs.is_some() || hetero_retro_audit)
                    && chosen_verify.device_prefix
                    && self.mtp_confidence;
            let want_survival = want_feedback && chosen_verify.graph.width > 1;

            struct LiveSplitChainOps<'a> {
                serving: &'a mut Serving,
                proposal: &'a NamedSpecGraph,
                chosen_verify: &'a NamedSpecGraph,
                hetero_phase2: Option<&'a HeteroSplitPhase2Context>,
                proposal_plan: &'a RoundPlan,
                verify_plan: &'a RoundPlan,
                lanes: &'a [crate::mtp_serve::ServingLane],
                group: &'a mut [Live],
                staged: Option<ember_core::Frame>,
                packed: super::wave_upload::PackedSlot,
                packed_epoch: u64,
                report_frame: usize,
                completion_rows: crate::session::CompletionRows,
                feedback_confidence_rows: usize,
                feedback_survival_rows: usize,
                seq: i64,
                trace_step: i64,
                prepare_next: bool,
                read_conf_after: bool,
                want_survival: bool,
                prop_engram: usize,
                verify_engram: usize,
                verify_live: usize,
                builds_before: u64,
                timed: bool,
                verify_index_some: bool,
                reason: SplitVerifyReason,
                t_round: std::time::Instant,
                t_chained: Option<std::time::Instant>,
                build_us: u64,
                stage_us: u64,
                launch_us: u64,
                gate_ns: u64,
                events_ok: bool,
                verify_us: u64,
                built_count: usize,
            }

            impl SplitPhaseChainOps for LiveSplitChainOps<'_> {
                type StagedUpload = StagedWaveUpload<ember_core::Frame>;
                type EngramTicket = Option<crate::engram_delivery::EngramTicketGuard>;
                type LaunchEvents = (DenseEvent, DenseEvent);

                fn publish_neutral_masks(&mut self) -> Result<()> {
                    if self.serving.packed_masks.is_some() {
                        // Active lanes were already caught up by
                        // `classify_pre_launch_split_masks` (`AllCaughtUp`), or
                        // no active mask lane exists (`NotRun`), so skip a
                        // redundant shadow pass and publish neutral rows directly.
                        let submitted = self.proposal_plan.submitted.len();
                        self.serving.publish_split_masks(
                            self.proposal_plan,
                            self.lanes,
                            self.group,
                            mask_positions(self.chosen_verify, submitted),
                        )?;
                    }
                    Ok(())
                }

                fn enqueue_wave_frame(&mut self) -> Result<Self::StagedUpload> {
                    self.serving.acct(RoundSpan::H2d);
                    let frame = self
                        .staged
                        .take()
                        .context("chained split frame already consumed")?;
                    match self
                        .serving
                        .enqueue_wave_frame(&frame, self.packed, self.packed_epoch)
                    {
                        Ok(zeros) => Ok(StagedWaveUpload::armed(frame, zeros)),
                        Err(err) => {
                            let mut sync_called = false;
                            let mut sync_ok = false;
                            if drain_or_leak_staged_wave_upload(
                                StagedWaveUpload::armed(frame, Vec::new()),
                                shutdown::requested(),
                                || {
                                    sync_called = true;
                                    sync_ok = self
                                        .serving
                                        .s
                                        .cuda
                                        .stream_sync(self.serving.stream)
                                        .is_ok();
                                    sync_ok
                                },
                            ) {
                                self.serving.wave_upload.synced();
                            }
                            if sync_ok {
                                self.serving.sa_upload.mark_synced();
                            } else {
                                self.serving
                                    .sa_upload
                                    .drain_or_leak_inflight(sync_called || shutdown::requested());
                            }
                            Err(err)
                        }
                    }
                }

                fn ensure_built(&mut self, name: &str) -> Result<u64> {
                    if self.built_count == 0 {
                        self.serving.acct(RoundSpan::Build);
                    }
                    let t_build = self.timed.then(std::time::Instant::now);
                    let exec = self.serving.ensure_built(name, false, None, None)?;
                    self.build_us = self
                        .build_us
                        .saturating_add(t_build.map_or(0u64, |t| t.elapsed().as_micros() as u64));
                    self.built_count += 1;
                    if self.built_count == 2 {
                        self.serving.submission = self.seq;
                        self.stage_us =
                            u64::try_from(self.t_round.elapsed().as_micros()).unwrap_or(u64::MAX);
                        if self.serving.trace_batch && self.verify_index_some {
                            serve_out!(
                                "[ batch ] split step {} proposal={} verify={} reason={} \
                                 expected=0.00 est_us={:.0} draft_us=0 mid_us=0 lanes={} chained=1",
                                self.trace_step,
                                self.proposal.name,
                                self.chosen_verify.name,
                                self.reason.as_str(),
                                self.serving.mtp_split_depth.estimated_total_us(
                                    self.proposal.graph.batch,
                                    self.chosen_verify.graph.packed,
                                ),
                                self.verify_plan.submitted.len()
                            );
                        }
                    }
                    Ok(exec)
                }

                fn invalidate_resident(&mut self) {
                    self.serving.wave_resident.invalidate();
                }

                fn drain_or_leak_staged_upload(&mut self, upload: Self::StagedUpload) {
                    let mut sync_called = false;
                    let mut sync_ok = false;
                    if drain_or_leak_staged_wave_upload(upload, shutdown::requested(), || {
                        sync_called = true;
                        sync_ok = self.serving.s.cuda.stream_sync(self.serving.stream).is_ok();
                        sync_ok
                    }) {
                        self.serving.wave_upload.synced();
                    }
                    if sync_ok {
                        self.serving.sa_upload.mark_synced();
                    } else {
                        self.serving
                            .sa_upload
                            .drain_or_leak_inflight(sync_called || shutdown::requested());
                    }
                }

                fn launch_proposal(&mut self, exec: u64) -> Result<Self::EngramTicket> {
                    self.t_chained = Some(std::time::Instant::now());
                    self.serving.acct(RoundSpan::EngramArm);
                    let t_submit = self.timed.then(std::time::Instant::now);
                    let ticket = self.serving.launch_with_engram(
                        exec,
                        &self.proposal.name,
                        self.seq,
                        self.prop_engram,
                        self.prop_engram,
                    )?;
                    self.launch_us = t_submit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
                    let launched_at = std::time::Instant::now();
                    self.serving.spec_idle =
                        idle_window(self.serving.spec_ready_at, self.t_round, launched_at);
                    Ok(ticket)
                }

                fn arm_and_launch_verify(
                    &mut self,
                    exec: u64,
                ) -> (Option<Self::LaunchEvents>, Result<Self::EngramTicket>) {
                    let launch_events = self.serving.arm_spec_launch_events();
                    let saved_phase2_gate = self.hetero_phase2.map(|ctx| {
                        (
                            self.serving
                                .launch_gate_graph
                                .replace(ctx.gate_label.clone()),
                            self.serving.launch_fingerprint.replace(ctx.fingerprint),
                        )
                    });
                    // When Phase 2 consumes no Engram rows (`verify_engram == 0`),
                    // bypass `launch_with_engram` so a Phase-2 launch failure cannot
                    // call `delivery.abort()` while Phase 1's armed Engram proposal
                    // is still running on `self.stream` (`drain_failed_proposal`
                    // syncs Phase 1 first and settles its ticket safely).
                    let verify_launched = if self.verify_engram == 0 {
                        let span = self.serving.acct(RoundSpan::Launch);
                        let launched = self.serving.launch(exec, &self.chosen_verify.name);
                        self.serving.acct(span);
                        launched.map(|()| None)
                    } else {
                        self.serving.launch_with_engram(
                            exec,
                            &self.chosen_verify.name,
                            self.seq,
                            self.verify_engram,
                            self.verify_live,
                        )
                    };
                    if let Some((prev_gate, prev_fp)) = saved_phase2_gate {
                        self.serving.launch_gate_graph = prev_gate;
                        self.serving.launch_fingerprint = prev_fp;
                    }
                    self.serving.timeline_launch.set(None);
                    self.gate_ns = self.serving.timeline_gate_ns.get();
                    self.events_ok = self.serving.timeline_events_ok.get();
                    (launch_events, verify_launched)
                }

                fn drain_failed_proposal(
                    &mut self,
                    upload: Self::StagedUpload,
                    prop_engram_armed: bool,
                ) {
                    let mut sync_called = false;
                    let mut sync_ok = false;
                    let drained =
                        drain_or_leak_staged_wave_upload(upload, shutdown::requested(), || {
                            sync_called = true;
                            sync_ok = self
                                .serving
                                .sync_stream_watched(
                                    "mtp split proposal error drain",
                                    super::stall::RoundShape::default(),
                                )
                                .is_ok();
                            sync_ok
                        });
                    if drained {
                        self.serving.wave_upload.synced();
                        if prop_engram_armed {
                            let _ = self.serving.finish_engram_after(Ok(()));
                        }
                    }
                    if sync_ok {
                        self.serving.sa_upload.mark_synced();
                    } else {
                        self.serving
                            .sa_upload
                            .drain_or_leak_inflight(sync_called || shutdown::requested());
                    }
                }

                fn post_launch_overlap_and_reads(
                    &mut self,
                ) -> (Result<()>, Result<()>, Result<()>, bool) {
                    if crate::planner_ledger::enabled() {
                        let group_refs: Vec<&Live> = self.group.iter().collect();
                        let ledger_decision = executor_ledger::decision_for(Some(self.verify_plan));
                        let _ = executor_ledger::launch(
                            "spec",
                            self.verify_plan,
                            &self.chosen_verify.name,
                            self.seq,
                            None,
                            ledger_decision,
                            ledger_decision.map(|_| "primary"),
                            executor_ledger::group(),
                            u64::try_from(self.trace_step).ok(),
                            executor_ledger::next_round(),
                            &group_refs,
                            self.serving.graph_builds > self.builds_before,
                            self.build_us,
                            self.stage_us,
                            false,
                        );
                    }
                    let handoff = self.serving.hand_off_publications(self.group);
                    self.serving.acct(RoundSpan::Successor);
                    let successor = self.serving.prepare_wave_successor(
                        self.prepare_next,
                        self.group,
                        self.lanes,
                        self.proposal_plan,
                        self.proposal,
                    );
                    self.serving.acct(RoundSpan::ReadEnqueue);
                    let verify_ahead = self
                        .serving
                        .enqueue_split_verify_reads_with_confidence_bounded(
                            self.report_frame,
                            self.completion_rows,
                            self.read_conf_after,
                            self.want_survival,
                            self.feedback_confidence_rows,
                            self.feedback_survival_rows,
                        );
                    let host_return_shadow = self.serving.enqueue_host_return_shadow(
                        u64::try_from(self.trace_step.saturating_add(1)).unwrap_or(0),
                    );
                    (handoff, successor, verify_ahead, host_return_shadow)
                }

                fn sync_verify_and_settle(
                    &mut self,
                    upload: Self::StagedUpload,
                    verify_ahead_ok: bool,
                    host_return_shadow: bool,
                ) -> Result<()> {
                    self.serving.acct(RoundSpan::Sync);
                    let verify_single_stream = verify_ahead_ok
                        && self.serving.readback_stream != self.serving.stream
                        && self.serving.s.capture.is_none();
                    let t_sync = crate::serve::host_trace::armed().then(std::time::Instant::now);
                    let verify_waited = self.serving.wave_ahead.wait_behind(
                        verify_single_stream,
                        || {
                            self.serving.sync_stream_watched(
                                "mtp split verify",
                                super::stall::RoundShape::default(),
                            )
                        },
                        || {
                            self.serving.sync_stream_watched_on(
                                if verify_single_stream {
                                    "mtp split verify"
                                } else {
                                    "mtp split verify readback"
                                },
                                self.serving.readback_stream,
                                super::stall::RoundShape::default(),
                            )
                        },
                    );
                    if let Some(t) = t_sync {
                        crate::serve::host_trace::note_sync(
                            u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                        );
                    }
                    self.serving.acct_cut(RoundSpan::EngramFinish);
                    self.serving.wave_ahead.passed(verify_waited.is_ok());
                    self.serving.spec_boundary_waits.serving_syncs = self
                        .serving
                        .spec_boundary_waits
                        .serving_syncs
                        .saturating_add(1);
                    self.serving.spec_ready_at = Some(std::time::Instant::now());
                    if verify_waited.is_err() {
                        self.serving.wave_resident.invalidate();
                        self.serving.wave_ahead.leak_if_inflight();
                        settle_staged_wave_upload(upload, false);
                        self.serving.sa_upload.drain_or_leak_inflight(true);
                    } else {
                        settle_staged_wave_upload(upload, true);
                        self.serving.wave_upload.synced();
                        self.serving.sa_upload.mark_synced();
                        self.serving.wave_resident.commit_synced();
                    }
                    if host_return_shadow {
                        self.serving.finish_host_return_shadow();
                    }
                    self.serving.finish_engram_after(verify_waited)?;
                    self.verify_us = self.t_chained.map_or(0, |t| {
                        u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX)
                    });
                    Ok(())
                }
            }

            let mut ops = LiveSplitChainOps {
                serving: self,
                proposal,
                chosen_verify,
                hetero_phase2,
                proposal_plan: &proposal_plan,
                verify_plan: &verify_plan,
                lanes,
                group,
                staged: Some(staged),
                packed,
                packed_epoch,
                report_frame: report.frame,
                completion_rows,
                feedback_confidence_rows,
                feedback_survival_rows,
                seq,
                trace_step,
                prepare_next,
                read_conf_after,
                want_survival,
                prop_engram,
                verify_engram,
                verify_live,
                builds_before,
                timed,
                verify_index_some: verify_index.is_some(),
                reason,
                t_round,
                t_chained: None,
                build_us: 0,
                stage_us: 0,
                launch_us: 0,
                gate_ns: 0,
                events_ok: false,
                verify_us: 0,
                built_count: 0,
            };
            let launch_events = match run_chained_split_phases(
                &mut ops,
                &proposal.name,
                &chosen_verify.name,
                prop_engram > 0,
            ) {
                Ok(ev) => {
                    ops.serving.sa_upload.mark_synced();
                    ev
                }
                Err(err) => {
                    ops.serving
                        .sa_upload
                        .drain_or_leak_inflight(shutdown::requested());
                    return Err(err);
                }
            };
            let build_us = ops.build_us;
            let stage_us = ops.stage_us;
            let launch_us = ops.launch_us;
            let gate_ns = ops.gate_ns;
            let events_ok = ops.events_ok;
            let verify_us = ops.verify_us;

            self.acct(RoundSpan::WakeProbe);
            self.spec_wake_us = if self.wants_wake_probe() {
                self.wake_after_wait(launch_events.as_ref(), events_ok, false)
            } else {
                None
            };
            if let Some((begin, end)) = launch_events {
                let graph = chosen_verify.graph;
                self.close_spec_timeline(
                    begin,
                    end,
                    gate_ns,
                    events_ok,
                    self.round_lanes.max(1),
                    Shape::named(&chosen_verify.name, graph),
                );
            }
            self.spec_build_us = build_us;
            self.spec_launch_us = launch_us;
            self.spec_gate_us = gate_ns / 1_000;
            self.acct(RoundSpan::Read);
            if self.logits_dump.is_some() {
                self.dump_logits()?;
            }

            let t_read = std::time::Instant::now();
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            let frame = report.frame;
            let (layout, frame) = self.read_staged_spec_wave(
                frame,
                completion_rows,
                &verify_plan,
                lanes,
                slots,
                table,
                pending,
            )?;
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            let have_retro_conf = if read_conf_after
                && (dp_ep_retro_rungs.is_some() || hetero_retro_audit)
            {
                self.spec_boundary_waits.readbacks =
                    self.spec_boundary_waits.readbacks.saturating_add(1);
                match self.wave_ahead.read_confidence_into_buf_rows(
                    &self.s,
                    report.frame,
                    proposal.graph.drafts,
                    feedback_confidence_rows,
                ) {
                    Ok(present) => present,
                    Err(error) => {
                        if self.trace_tokens {
                            serve_out!(
                                "[mtp] split retrospective confidence unavailable graph={} error={error:#}",
                                proposal.name
                            );
                        }
                        false
                    }
                }
            } else {
                false
            };
            self.record_split_retrospective_audit(
                dp_ep_retro_rungs,
                hetero_retro_audit,
                proposal,
                confidence_verifiers,
                chosen_verify.graph.packed,
                &proposal_plan,
                lanes,
                group,
                have_retro_conf,
                None,
                hetero_phase2,
            );
            self.spec_stage_us = stage_us;
            self.spec_sync_us = verify_us;
            self.spec_read_us = u64::try_from(t_read.elapsed().as_micros()).unwrap_or(u64::MAX);
            self.last_split_round = Some(SplitRoundTelemetry {
                batch: chosen_verify.graph.batch,
                packed: chosen_verify.graph.packed,
                draft_us: 0,
                mid_us: 0,
                verify_us,
                steady: hetero_phase2.is_none() && self.graph_builds == builds_before,
                chained: true,
                confidence_ready: have_retro_conf,
                proposal_name: if self.trace_tokens {
                    proposal.name.clone()
                } else {
                    String::new()
                },
                verify_name: if self.trace_tokens {
                    chosen_verify.name.clone()
                } else {
                    String::new()
                },
                reason,
            });
            return Ok((layout, frame, verify_plan));
        }

        self.acct(RoundSpan::H2d);
        let staged_upload = match self.enqueue_wave_frame(&staged, packed, packed_epoch) {
            Ok(zeros) => StagedWaveUpload::armed(staged, zeros),
            Err(err) => {
                if drain_or_leak_staged_wave_upload(
                    StagedWaveUpload::armed(staged, Vec::new()),
                    shutdown::requested(),
                    || self.s.cuda.stream_sync(self.stream).is_ok(),
                ) {
                    self.wave_upload.synced();
                }
                return Err(err);
            }
        };

        self.acct(RoundSpan::Build);
        let builds_before = self.graph_builds;
        let timed = self.step_timeline.is_some() || self.step_log.is_some();
        let t_build = timed.then(std::time::Instant::now);
        let proposal_exec = match self.ensure_built(&proposal.name, false, None, None) {
            Ok(exec) => exec,
            Err(err) => {
                self.wave_resident.invalidate();
                if drain_or_leak_staged_wave_upload(staged_upload, shutdown::requested(), || {
                    self.s.cuda.stream_sync(self.stream).is_ok()
                }) {
                    self.wave_upload.synced();
                }
                return Err(err);
            }
        };
        let mut build_us = t_build.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        self.submission = seq;
        let stage_us = u64::try_from(t_round.elapsed().as_micros()).unwrap_or(u64::MAX);

        // --- Phase 1: packed-proposal ---
        let t_phase1 = std::time::Instant::now();
        self.acct(RoundSpan::EngramArm);
        let t_submit = timed.then(std::time::Instant::now);
        let prop_launched =
            self.launch_with_engram(proposal_exec, &proposal.name, seq, prop_engram, prop_engram);
        let launch_us = t_submit.map_or(0u64, |t| t.elapsed().as_micros() as u64);
        let _prop_ticket = match prop_launched {
            Ok(ticket) => ticket,
            Err(err) => {
                self.wave_resident.invalidate();
                if drain_or_leak_staged_wave_upload(staged_upload, shutdown::requested(), || {
                    self.s.cuda.stream_sync(self.stream).is_ok()
                }) {
                    self.wave_upload.synced();
                }
                return Err(err);
            }
        };
        let launched_at = std::time::Instant::now();
        self.spec_idle = idle_window(self.spec_ready_at, t_round, launched_at);
        let handoff = self.hand_off_publications(group);
        let conf_plan = MaskedMidpointConfidencePlan::resolve(
            capture,
            self.is_dp_ep_world(),
            dp_ep_midpoint,
            hetero_phase2.is_some(),
            hetero_predicted,
            &plan.named,
            confidence_verifiers,
            dp_ep_retro_rungs.is_some(),
            want_feedback,
            self.mtp_confidence,
            self.is_leader() || crate::rank_group::installed_ref().is_none(),
            sa_ctx.is_some(),
        );
        let settled_masked_verify = conf_plan.settled_verify;
        let settled_verify_ref = settled_masked_verify.map(|(v_idx, _)| match v_idx {
            None => &plan.named,
            Some(idx) => &confidence_verifiers.expect("Some(idx) implies verifiers")[idx],
        });
        let read_conf = conf_plan.read_conf_midpoint;
        let read_conf_post_verify = conf_plan.read_conf_post_verify;
        let early_cap = self.compute_early_split_mask_cap(
            proposal,
            &plan.named,
            &proposal_plan,
            settled_verify_ref,
            confidence_verifiers,
            dp_ep_midpoint,
            hetero_phase2.is_some(),
        );
        self.acct(RoundSpan::ReadEnqueue);
        let conf_ahead = if read_conf {
            self.enqueue_split_confidence_reads_rows(report.frame, feedback_confidence_rows)
        } else {
            Ok(())
        };
        // Overlap a bounded host-tier KV restore (or already-quiesced pre-park)
        // slice onto `write_stream`/`read_stream` while Phase 1 `packed-proposal`
        // executes on `self.stream`; fenced unconditionally right after
        // `prop_waited` settles below, doubling split decode PCIe throughput
        // (`32 -> 64 MiB`/round H2D, `4 -> 8 MiB`/round D2H).
        let host_return_shadow_prop = self.enqueue_host_return_shadow_phase(
            u64::try_from(trace_step.saturating_add(1)).unwrap_or(0),
            0,
        );
        // Pre-warm pinned mask staging and finish catching up any submitted
        // lane not already advanced pre-launch inside Phase 1's GPU compute
        // shadow. Any error is deferred past Phase 1 sync and
        // `choose_split_verifier` so no GPU launch is abandoned and TP4
        // agreement never deadlocks.
        let shadow_mask_res = match pre_launch_mask_prep {
            PreLaunchMaskPrepare::NotRun | PreLaunchMaskPrepare::Partial => {
                self.prepare_split_masks_in_shadow(&proposal_plan, lanes, group)
            }
            PreLaunchMaskPrepare::AllCaughtUp => {
                if let Some(masks) = &mut self.packed_masks {
                    masks.warm_staging(self.stream);
                }
                Ok(())
            }
            PreLaunchMaskPrepare::Failed(err) => {
                if let Some(masks) = &mut self.packed_masks {
                    masks.warm_staging(self.stream);
                }
                Err(err)
            }
        };
        // Overlap per-lane Prompt+Self SA seeding / catch-up behind Phase 1's
        // GPU compute shadow (after mask catch-up so `lane_mask_sa_policy` is
        // exact) so midpoint `build_midpoint_preview` never stalls GPUs on
        // cold/multi-turn `seed_prompt` builds.
        if let Some((sa_buffers, sa_verify_width, _)) = sa_ctx {
            self.pre_sync_wide_sa_lanes(
                &proposal_plan,
                lanes,
                group,
                proposal.graph.width,
                sa_buffers.max_batch,
                sa_verify_width,
            );
        }
        let clamp_after_verify = self.packed_masks.is_some()
            && early_cap.is_none()
            && self.has_active_split_mask(&proposal_plan, group);
        let mut shadow_mask_res = Some(shadow_mask_res);
        let mut early_mask_uploaded = false;
        let mut late_mask_rows: Option<shadow_masks::RowSelection> = None;
        let mut early_mask_shadow: Option<Result<()>> = None;
        if self.packed_masks.is_some() && !clamp_after_verify {
            let cap = early_cap.unwrap_or(proposal.graph.width);
            let early = shadow_masks::early_split_mask_rows(&proposal_plan, group, cap);
            if early.any() {
                let prep = shadow_mask_res.take().unwrap();
                late_mask_rows = Some(early.invert());
                let res = prep.and_then(|()| {
                    self.publish_split_masks_selected(
                        &proposal_plan,
                        lanes,
                        group,
                        cap,
                        early.as_slice(),
                    )
                });
                match res {
                    Ok(uploaded) => {
                        early_mask_uploaded = uploaded;
                        early_mask_shadow = Some(Ok(()));
                    }
                    Err(err) => {
                        // Fail-closed: treat an errored shadow upload as
                        // potentially dirty on `self.stream`.
                        early_mask_uploaded = true;
                        early_mask_shadow = Some(Err(err));
                    }
                }
            }
        }
        self.acct(RoundSpan::Sync);
        let prop_single_stream = !early_mask_uploaded
            && read_conf
            && conf_ahead.is_ok()
            && self.readback_stream != self.stream
            && self.s.capture.is_none();
        let t_sync = crate::serve::host_trace::armed().then(std::time::Instant::now);
        let prop_waited = if read_conf {
            self.wave_ahead.wait_behind(
                prop_single_stream,
                || {
                    self.sync_stream_watched(
                        "mtp split proposal",
                        super::stall::RoundShape::default(),
                    )
                },
                || {
                    self.sync_stream_watched_on(
                        if prop_single_stream {
                            "mtp split proposal"
                        } else {
                            "mtp split proposal readback"
                        },
                        self.readback_stream,
                        super::stall::RoundShape::default(),
                    )
                },
            )
        } else {
            self.sync_stream_watched("mtp split proposal", super::stall::RoundShape::default())
        };
        if let Some(t) = t_sync {
            crate::serve::host_trace::note_sync(
                u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
        }
        self.acct_cut(RoundSpan::EngramFinish);
        if read_conf {
            self.wave_ahead.passed(prop_waited.is_ok());
            if prop_waited.is_err() {
                self.wave_ahead.leak_if_inflight();
            }
        }
        self.spec_boundary_waits.serving_syncs =
            self.spec_boundary_waits.serving_syncs.saturating_add(1);
        if prop_waited.is_err() {
            self.wave_resident.invalidate();
            if early_mask_uploaded {
                if let Some(masks) = self.packed_masks.as_mut() {
                    masks.abort_shadow_publish();
                }
            }
            settle_staged_wave_upload(staged_upload, false);
        } else {
            settle_staged_wave_upload(staged_upload, true);
        }
        if host_return_shadow_prop {
            self.finish_host_return_shadow();
        }
        self.finish_engram_after(prop_waited)?;
        self.wave_upload.synced();
        self.wave_resident.commit_synced();
        conf_ahead?;
        handoff?;
        let draft_us = u64::try_from(t_phase1.elapsed().as_micros()).unwrap_or(u64::MAX);

        let t_mid = std::time::Instant::now();
        let early_mask_res = if clamp_after_verify {
            None
        } else if let Some(early_res) = early_mask_shadow {
            let res = early_res.and_then(|()| {
                let Some(late) = late_mask_rows.as_ref() else {
                    return Ok(());
                };
                if late.any() {
                    self.publish_split_masks_selected(
                        &proposal_plan,
                        lanes,
                        group,
                        early_cap.unwrap_or(proposal.graph.width),
                        late.as_slice(),
                    )?;
                }
                Ok(())
            });
            Some(res)
        } else {
            Some(shadow_mask_res.take().unwrap().and_then(|()| {
                self.publish_split_masks(
                    &proposal_plan,
                    lanes,
                    group,
                    early_cap.unwrap_or(proposal.graph.width),
                )
            }))
        };
        let mut have_confidence = if read_conf {
            self.spec_boundary_waits.readbacks =
                self.spec_boundary_waits.readbacks.saturating_add(1);
            match self.wave_ahead.read_confidence_into_buf_rows(
                &self.s,
                report.frame,
                proposal.graph.drafts,
                feedback_confidence_rows,
            ) {
                Ok(present) => present,
                Err(error) => {
                    if self.trace_tokens {
                        serve_out!(
                            "[mtp] split confidence unavailable graph={} error={error:#}",
                            proposal.name
                        );
                    }
                    false
                }
            }
        } else {
            false
        };
        let sa_preview = if let Some((sa_buffers, sa_verify_width, sa_ext_d)) = sa_ctx {
            let mut preview =
                std::mem::take(&mut self.mtp_split_depth.sa_tail.wide_preview_scratch);
            preview.clear();
            let submitted_len = proposal_plan.submitted.len();
            if submitted_len > 0
                && submitted_len <= sa_buffers.max_batch
                && proposal.graph.drafts > 0
                && proposal.graph.drafts <= sa_buffers.prop_depth
            {
                let page_tokens = self.page_tokens;
                let mut sa_views: super::wide_successor::InlineStackVec<
                    crate::mtp_serve::sa_tail::SaLaneView<'_>,
                    256,
                > = super::wide_successor::InlineStackVec::new();
                for &lane_idx in &proposal_plan.submitted {
                    let live = &group[lane_idx];
                    let lane = &lanes[lane_idx];
                    let base_ceiling = proposal_plan
                        .lengths
                        .get(lane_idx)
                        .copied()
                        .flatten()
                        .unwrap_or(1)
                        .max(1);
                    let mask_policy = lane_mask_sa_policy(live, lane.lane.text.len());
                    sa_views.push(
                        crate::mtp_serve::sa_tail::SaLaneView {
                            slot: usize::try_from(live.slot).unwrap_or(0),
                            generation: u64::try_from(lane.lane.generation).unwrap_or(0),
                            prompt_ids: live.ids.as_ref(),
                            out_ids: live.out.as_slice(),
                            base_ceiling,
                            legal_phase2_ceiling:
                                crate::mtp_serve::sa_tail::SaTailRuntime::legal_phase2_ceiling(
                                    lane,
                                    live.pages.len(),
                                    page_tokens,
                                    sa_verify_width,
                                ),
                            mask_policy,
                        },
                        submitted_len,
                    );
                }
                let words = submitted_len
                    .checked_mul(sa_buffers.prop_depth)
                    .context("SA midpoint draft read count overflow")?;
                let mut raw_drafts =
                    std::mem::take(&mut self.mtp_split_depth.sa_tail.drafts_i32_scratch);
                raw_drafts.clear();
                let read_res = super::packed_mask::read_packed_drafts_span_i32(
                    &self.s,
                    sa_buffers.packed_drafts_va,
                    words,
                    &mut raw_drafts,
                );
                if let Err(err) = read_res {
                    self.mtp_split_depth.sa_tail.drafts_i32_scratch = raw_drafts;
                    self.mtp_split_depth.sa_tail.wide_preview_scratch = preview;
                    return Err(err);
                }
                let conf_opt = have_confidence.then(|| self.wave_ahead.confidence_buf_ref());
                let tokenizer = &self.tokenizer;
                let vocab_size = u32::try_from(tokenizer.id_bound()).unwrap_or(u32::MAX);
                self.mtp_split_depth.sa_tail.build_midpoint_preview(
                    &raw_drafts,
                    sa_buffers.prop_depth,
                    proposal.graph.width,
                    proposal.graph.drafts,
                    sa_verify_width,
                    sa_ext_d,
                    sa_views.as_slice(),
                    conf_opt,
                    vocab_size,
                    |tok| crate::mtp_serve::sa_tail::SaTokenClass::classify(tokenizer, tok),
                    &mut preview,
                );
                self.mtp_split_depth.sa_tail.drafts_i32_scratch = raw_drafts;
            }
            Some(preview)
        } else {
            None
        };
        let (chosen_verify, reason, estimate) =
            if let Some((v_idx, pre_reason)) = settled_masked_verify {
                let v = match v_idx {
                    None => &plan.named,
                    Some(idx) => &confidence_verifiers.expect("Some(idx) implies verifiers")[idx],
                };
                if !conf_plan.defer_conf_to_verify {
                    self.record_split_retrospective_audit(
                        dp_ep_retro_rungs,
                        conf_plan.masked_hetero_retro,
                        proposal,
                        confidence_verifiers,
                        v.graph.packed,
                        &proposal_plan,
                        lanes,
                        group,
                        have_confidence,
                        Some(draft_us),
                        hetero_phase2,
                    );
                }
                (v, pre_reason, None)
            } else if let Some(verifiers) = confidence_verifiers {
                let (idx, choice) = if let Some(ctx) = hetero_phase2 {
                    let (idx, choice) = self.choose_hetero_split_verifier_with_sa(
                        proposal,
                        verifiers,
                        &proposal_plan,
                        lanes,
                        group,
                        have_confidence,
                        sa_preview.as_ref(),
                        draft_us,
                        ctx,
                    )?;
                    if have_confidence {
                        self.mtp_split_depth.observe_hetero_midpoint_with_draft(
                            proposal.graph.batch,
                            ctx.verify_budget,
                            ctx.prefill_floor_us,
                            draft_us,
                            verifiers,
                            choice,
                        );
                    }
                    (idx, choice)
                } else {
                    self.choose_split_verifier(
                        proposal,
                        verifiers,
                        &proposal_plan,
                        lanes,
                        group,
                        have_confidence,
                        sa_preview.as_ref(),
                    )?
                };
                (&verifiers[idx], choice.reason, Some(choice))
            } else {
                self.record_split_retrospective_audit(
                    dp_ep_retro_rungs,
                    false,
                    proposal,
                    confidence_verifiers,
                    plan.named.graph.packed,
                    &proposal_plan,
                    lanes,
                    group,
                    have_confidence,
                    Some(draft_us),
                    hetero_phase2,
                );
                (&plan.named, SplitVerifyReason::WorldElected, None)
            };
        if let Some(mask_res) = early_mask_res {
            mask_res?;
        } else {
            shadow_mask_res.take().unwrap()?;
            self.publish_split_masks(
                &proposal_plan,
                lanes,
                group,
                mask_positions(chosen_verify, proposal_plan.submitted.len()),
            )?;
        }

        let mut verify_plan = RoundPlan {
            named: chosen_verify.clone(),
            lengths: proposal_plan.lengths,
            submitted: proposal_plan.submitted,
            total_rows: proposal_plan.total_rows,
            width_reason: proposal_plan.width_reason,
            probe: reason == SplitVerifyReason::CostCalibration,
            ledger_decision: proposal_plan.ledger_decision,
        };
        if let (Some((sa_buffers, _, sa_ext_d)), Some(preview)) = (sa_ctx, sa_preview) {
            let cuda = &self.s.cuda;
            let stream = self.stream;
            let sa_upload = &mut self.sa_upload;
            let upload_res = self.mtp_split_depth.stage_and_upload_wide_sa_phase2_with(
                sa_buffers,
                chosen_verify,
                sa_ext_d,
                &preview,
                &mut verify_plan,
                |src, copies| sa_upload.upload(cuda, stream, src, copies),
            );
            self.mtp_split_depth.sa_tail.wide_preview_scratch = preview;
            if let Some(dirty_prefix_bytes) = upload_res? {
                self.wave_resident.invalidate_spans(&[(
                    sa_buffers.prefix_limits_va,
                    0,
                    dirty_prefix_bytes,
                )]);
            }
        } else if let Some(sa_buffers) = self.s.staging.sa_extension {
            let cuda = &self.s.cuda;
            let stream = self.stream;
            let sa_upload = &mut self.sa_upload;
            self.mtp_split_depth
                .sa_tail
                .zero_dirty_sa_lengths_with(sa_buffers, |src, copies| {
                    sa_upload.upload(cuda, stream, src, copies)
                })?;
        }
        let mid_us = u64::try_from(t_mid.elapsed().as_micros()).unwrap_or(u64::MAX);

        // --- Phase 2: packed-verify (all 8 inputs already staged on device) ---
        let t_vbuild = timed.then(std::time::Instant::now);
        let verify_exec = match self.ensure_built(&chosen_verify.name, false, None, None) {
            Ok(exec) => exec,
            Err(err) => {
                self.wave_resident.invalidate();
                self.sa_upload.drain_or_leak_inflight(shutdown::requested());
                return Err(err);
            }
        };
        build_us =
            build_us.saturating_add(t_vbuild.map_or(0u64, |t| t.elapsed().as_micros() as u64));

        if let Some(choice) = estimate.filter(|_| self.trace_batch) {
            serve_out!(
                "[ batch ] split step {trace_step} proposal={} verify={} reason={} \
                 expected={:.2} est_us={:.0} draft_us={draft_us} mid_us={mid_us} lanes={}",
                proposal.name,
                chosen_verify.name,
                choice.reason.as_str(),
                choice.expected_emitted,
                choice.estimated_us,
                verify_plan.submitted.len()
            );
        }

        let t_phase2 = std::time::Instant::now();
        self.acct(RoundSpan::EngramArm);
        let (verify_engram, verify_live) =
            if self.engram_full() && self.engram_consumes(&chosen_verify.name) {
                verify_engram_extent(&verify_plan)
            } else {
                (0, 0)
            };
        let launch_events = self.arm_spec_launch_events();
        let saved_phase2_gate = hetero_phase2.map(|ctx| {
            (
                self.launch_gate_graph.replace(ctx.gate_label.clone()),
                self.launch_fingerprint.replace(ctx.fingerprint),
            )
        });
        let verify_launched = self.launch_with_engram(
            verify_exec,
            &chosen_verify.name,
            seq,
            verify_engram,
            verify_live,
        );
        if let Some((prev_gate, prev_fp)) = saved_phase2_gate {
            self.launch_gate_graph = prev_gate;
            self.launch_fingerprint = prev_fp;
        }
        self.timeline_launch.set(None);
        let gate_ns = self.timeline_gate_ns.get();
        let events_ok = self.timeline_events_ok.get();
        let _verify_ticket = match verify_launched {
            Ok(ticket) => ticket,
            Err(err) => {
                self.wave_resident.invalidate();
                self.sa_upload.drain_or_leak_inflight(shutdown::requested());
                return Err(err);
            }
        };
        if crate::planner_ledger::enabled() {
            let group_refs: Vec<&Live> = group.iter().collect();
            let ledger_decision = executor_ledger::decision_for(Some(&verify_plan));
            let _ = executor_ledger::launch(
                "spec",
                &verify_plan,
                &chosen_verify.name,
                seq,
                None,
                ledger_decision,
                ledger_decision.map(|_| "primary"),
                executor_ledger::group(),
                u64::try_from(trace_step).ok(),
                executor_ledger::next_round(),
                &group_refs,
                self.graph_builds > builds_before,
                build_us,
                stage_us,
                false,
            );
        }
        // Predict the next proposal, not the verifier's SA-adjusted lengths.
        self.acct(RoundSpan::Successor);
        let successor = self.prepare_wave_successor(prepare_next, group, lanes, plan, proposal);
        self.acct(RoundSpan::ReadEnqueue);
        let completion_rows =
            crate::session::CompletionRows::submitted(&verify_plan.submitted, slots);
        let verify_ahead = self.enqueue_split_verify_reads_with_confidence_bounded(
            report.frame,
            completion_rows,
            read_conf_post_verify,
            want_feedback && chosen_verify.graph.width > 1,
            feedback_confidence_rows,
            feedback_survival_rows,
        );
        // Overlap one bounded host-tier KV restore slice on `write_stream`
        // behind Phase 2 `packed-verify` compute; fenced unconditionally right
        // after `verify_waited` below before returning.
        let host_return_shadow = self
            .enqueue_host_return_shadow(u64::try_from(trace_step.saturating_add(1)).unwrap_or(0));
        self.acct(RoundSpan::Sync);
        let verify_single_stream =
            verify_ahead.is_ok() && self.readback_stream != self.stream && self.s.capture.is_none();
        let t_sync = crate::serve::host_trace::armed().then(std::time::Instant::now);
        let verify_waited = self.wave_ahead.wait_behind(
            verify_single_stream,
            || self.sync_stream_watched("mtp split verify", super::stall::RoundShape::default()),
            || {
                self.sync_stream_watched_on(
                    if verify_single_stream {
                        "mtp split verify"
                    } else {
                        "mtp split verify readback"
                    },
                    self.readback_stream,
                    super::stall::RoundShape::default(),
                )
            },
        );
        if let Some(t) = t_sync {
            crate::serve::host_trace::note_sync(
                u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
            );
        }
        self.acct_cut(RoundSpan::EngramFinish);
        self.wave_ahead.passed(verify_waited.is_ok());
        self.spec_boundary_waits.serving_syncs =
            self.spec_boundary_waits.serving_syncs.saturating_add(1);
        self.spec_ready_at = Some(std::time::Instant::now());
        if verify_waited.is_err() {
            self.wave_resident.invalidate();
            self.wave_ahead.leak_if_inflight();
            self.sa_upload.drain_or_leak_inflight(true);
        } else {
            self.sa_upload.mark_synced();
        }
        if host_return_shadow {
            self.finish_host_return_shadow();
        }
        self.finish_engram_after(verify_waited)?;
        verify_ahead?;
        successor?;
        let verify_us = u64::try_from(t_phase2.elapsed().as_micros()).unwrap_or(u64::MAX);
        let total_sync_us = draft_us.saturating_add(mid_us).saturating_add(verify_us);

        self.acct(RoundSpan::WakeProbe);
        self.spec_wake_us = if self.wants_wake_probe() {
            self.wake_after_wait(launch_events.as_ref(), events_ok, false)
        } else {
            None
        };
        if let Some((begin, end)) = launch_events {
            let graph = chosen_verify.graph;
            self.close_spec_timeline(
                begin,
                end,
                gate_ns,
                events_ok,
                self.round_lanes.max(1),
                Shape::named(&chosen_verify.name, graph),
            );
        }
        self.spec_build_us = build_us;
        self.spec_launch_us = launch_us;
        self.spec_gate_us = gate_ns / 1_000;
        self.acct(RoundSpan::Read);
        if self.logits_dump.is_some() {
            self.dump_logits()?;
        }

        let t_read = std::time::Instant::now();
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        let frame = report.frame;
        let (layout, frame) = self.read_staged_spec_wave(
            frame,
            completion_rows,
            &verify_plan,
            lanes,
            slots,
            table,
            pending,
        )?;
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        if let Some(present) = self.finish_deferred_split_confidence_audit(
            conf_plan,
            dp_ep_retro_rungs,
            proposal,
            confidence_verifiers,
            chosen_verify.graph.packed,
            &verify_plan,
            lanes,
            group,
            draft_us,
            hetero_phase2,
            |s| {
                s.wave_ahead.read_confidence_into_buf_rows(
                    &s.s,
                    report.frame,
                    proposal.graph.drafts,
                    feedback_confidence_rows,
                )
            },
        ) {
            have_confidence = present;
        }
        self.spec_stage_us = stage_us;
        self.spec_sync_us = total_sync_us;
        self.spec_read_us = u64::try_from(t_read.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.last_split_round = Some(SplitRoundTelemetry {
            batch: chosen_verify.graph.batch,
            packed: chosen_verify.graph.packed,
            draft_us,
            mid_us,
            verify_us,
            // HeteroSplit Phase 2 overlaps sibling prefills, so mark `steady = false`
            // to update online confidence calibration without skewing pure-decode
            // `verify_us` / `rates` timing buckets.
            steady: hetero_phase2.is_none() && self.graph_builds == builds_before,
            chained: false,
            confidence_ready: have_confidence,
            proposal_name: if self.trace_tokens {
                proposal.name.clone()
            } else {
                String::new()
            },
            verify_name: if self.trace_tokens {
                chosen_verify.name.clone()
            } else {
                String::new()
            },
            reason,
        });
        Ok((layout, frame, verify_plan))
    }

    /// Fold the committed split round's timings and per-lane censored outcomes
    /// back into [`Self::mtp_split_depth`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_split_round_commit(
        &mut self,
        telemetry: SplitRoundTelemetry,
        commits: &[crate::mtp_batch::LaneCommit],
        group: &[Live],
        slots: &[usize],
        row_to_submission: &[Option<usize>],
        confidence_matrix: Option<&crate::session::FeedbackMatrix>,
        survival_matrix: Option<&crate::session::FeedbackMatrix>,
        emitted: usize,
    ) {
        // Keep every rank's Prompt+Self SA automaton & hazard table in lockstep
        // (including TP4 followers) before applying the leader/owner gate on
        // metrics and SplitDepthController updates. Zero allocation on non-SA rounds.
        if self.mtp_split_depth.sa_tail.is_pending() {
            let mut sa_commit_lanes: super::wide_successor::InlineStackVec<
                crate::mtp_serve::sa_tail::SaCommitLane<'_>,
                256,
            > = super::wide_successor::InlineStackVec::new();
            let commit_cap = commits.len();
            for (row, commit) in commits.iter().enumerate() {
                let Some(live) = group.get(row) else {
                    continue;
                };
                let slot = slots
                    .get(row)
                    .copied()
                    .unwrap_or_else(|| usize::try_from(live.slot).unwrap_or(0));
                let generation = u64::try_from(cohort_generation(live)).unwrap_or(0);
                let (committed, verified_drafts, accepted, finished_or_refused) = match commit {
                    crate::mtp_batch::LaneCommit::Committed(outcome) => {
                        let rejected = outcome.publish.device_emitted > outcome.publish.accepted;
                        let extent = crate::mtp_serve::survival_extent(
                            outcome.publish.offered,
                            outcome.publish.accepted,
                            rejected,
                        );
                        (true, extent, outcome.publish.accepted, live.done)
                    }
                    crate::mtp_batch::LaneCommit::Refused(_) => (false, 0, 0, true),
                    crate::mtp_batch::LaneCommit::Idle => (false, 0, 0, false),
                };
                sa_commit_lanes.push(
                    crate::mtp_serve::sa_tail::SaCommitLane {
                        slot,
                        generation,
                        submission_row: row_to_submission.get(row).copied().flatten(),
                        prompt_ids: live.ids.as_ref(),
                        out_ids: live.out.as_slice(),
                        verified_drafts,
                        accepted,
                        committed,
                        finished_or_refused,
                    },
                    commit_cap,
                );
            }
            if let Some(sa_stats) = self
                .mtp_split_depth
                .sa_tail
                .observe_commit(sa_commit_lanes.as_slice())
            {
                if self.is_leader() || self.is_dp_ep_world() || self.rank_world().is_none() {
                    self.metrics.phase.record_sa_tail(sa_stats);
                }
            }
        }
        if !self.is_leader() && !self.is_dp_ep_world() && self.rank_world().is_some() {
            return;
        }
        let mut outcomes_stack = [SplitLaneOutcome {
            slot: 0,
            generation: 0,
            offered: 0,
            accepted: 0,
            confidence: &[],
            survival: None,
        }; INLINE_SPLIT_LANES];
        let mut outcomes_len = 0usize;
        let mut outcomes_heap: Vec<SplitLaneOutcome<'_>> = Vec::new();
        for (row, commit) in commits.iter().enumerate() {
            let crate::mtp_batch::LaneCommit::Committed(outcome) = commit else {
                continue;
            };
            let Some(sub_row) = row_to_submission.get(row).copied().flatten() else {
                continue;
            };
            let Some(confidence) = confidence_matrix.and_then(|m| m.row(sub_row)) else {
                continue;
            };
            let generation = group.get(row).map_or(0, cohort_generation);
            let rejected = outcome.publish.device_emitted > outcome.publish.accepted;
            let extent = crate::mtp_serve::survival_extent(
                outcome.publish.offered,
                outcome.publish.accepted,
                rejected,
            );
            let survival = survival_matrix
                .and_then(|m| m.row(slots[row]))
                .filter(|r| !r.is_empty())
                .filter(|r| crate::mtp_serve::validate_survival(r, extent).is_ok());
            let entry = SplitLaneOutcome {
                slot: slots[row],
                generation,
                offered: extent,
                accepted: outcome.publish.accepted,
                confidence,
                survival,
            };
            if outcomes_heap.is_empty() && outcomes_len < INLINE_SPLIT_LANES {
                outcomes_stack[outcomes_len] = entry;
                outcomes_len += 1;
            } else {
                if outcomes_heap.is_empty() {
                    outcomes_heap.reserve(commits.len());
                    outcomes_heap.extend_from_slice(&outcomes_stack[..outcomes_len]);
                }
                outcomes_heap.push(entry);
            }
        }
        let outcomes: &[SplitLaneOutcome<'_>] = if outcomes_heap.is_empty() {
            &outcomes_stack[..outcomes_len]
        } else {
            &outcomes_heap
        };
        let extra_host_us = self
            .spec_stage_us
            .saturating_add(self.spec_read_us)
            .saturating_add(self.plan_board_wait_us)
            .saturating_add(self.plan_board_wake_us);
        self.mtp_split_depth.observe_round_with_host(
            telemetry.batch,
            telemetry.packed,
            telemetry.draft_us,
            telemetry.mid_us,
            telemetry.verify_us,
            extra_host_us,
            telemetry.steady && !telemetry.chained,
            emitted,
            outcomes,
        );
        if self.trace_tokens {
            serve_out!(
                "[mtp] split proposal={} verify={} reason={} draft_us={} mid_us={} verify_us={} emitted={emitted}",
                telemetry.proposal_name,
                telemetry.verify_name,
                telemetry.reason.as_str(),
                telemetry.draft_us,
                telemetry.mid_us,
                telemetry.verify_us
            );
        }
    }

    /// Execute a two-phase split launch (`packed-proposal` -> `proposal_confidence`
    /// -> `SplitDepthController` -> `packed-verify`) for the single-request
    /// non-continuous `run_mtp` loop after inputs have already been uploaded to
    /// `self.stream`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_split_single_launch(
        &mut self,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        proposal_plan: &RoundPlan,
        lane: &crate::mtp_serve::ServingLane,
        mut mask: Option<&mut packed_mask::MaskLane>,
        seq: i64,
        frame: usize,
        length: usize,
        builds_before: u64,
        arena_in_flight: bool,
        pageable_in_flight: bool,
        pageable_buf: &mut Vec<u8>,
    ) -> Result<(
        RoundPlan,
        Option<Vec<f32>>,
        SplitRoundTelemetry,
        u64,
        u64,
        u64,
        u64,
        Option<u64>,
    )> {
        let prop_engram = if self.engram_full() && self.engram_consumes(&proposal.name) {
            proposal.graph.packed
        } else {
            0
        };
        let single_has_active_mask = self.packed_masks.is_some()
            && mask
                .as_deref()
                .is_some_and(super::packed_mask::MaskLane::is_active);
        let single_verify_engram = if verifiers.len() == 1
            && self.engram_full()
            && self.engram_consumes(&verifiers[0].name)
        {
            verifiers[0].graph.packed
        } else {
            0
        };
        let single_chain = split_chain_decision(
            self.is_dp_ep_world(),
            Some(verifiers),
            single_has_active_mask,
            self.s.capture.is_some(),
            prop_engram > 0 && single_verify_engram > 0,
        );
        if let SplitChainDecision::Chain {
            verify_index: Some(idx),
            reason,
        } = single_chain
        {
            let chosen_verify = &verifiers[idx];
            let t_build = std::time::Instant::now();
            let proposal_exec = match self.ensure_built(&proposal.name, false, None, None) {
                Ok(exec) => exec,
                Err(error) => {
                    if (arena_in_flight || pageable_in_flight)
                        && self.s.cuda.stream_sync(self.stream).is_err()
                    {
                        if arena_in_flight {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        if pageable_in_flight {
                            std::mem::forget(std::mem::take(pageable_buf));
                        }
                    }
                    return Err(error);
                }
            };
            let verify_exec = match self.ensure_built(&chosen_verify.name, false, None, None) {
                Ok(exec) => exec,
                Err(error) => {
                    if (arena_in_flight || pageable_in_flight)
                        && self.s.cuda.stream_sync(self.stream).is_err()
                    {
                        if arena_in_flight {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        if pageable_in_flight {
                            std::mem::forget(std::mem::take(pageable_buf));
                        }
                    }
                    return Err(error);
                }
            };
            let build_us = u64::try_from(t_build.elapsed().as_micros()).unwrap_or(u64::MAX);

            if let Some(masks) = &mut self.packed_masks {
                let mask_res = masks
                    .prepare_shadow_one(
                        self.stream,
                        (0, lane.lane.generation),
                        &lane.lane.text,
                        mask.as_deref_mut(),
                    )
                    .and_then(|()| {
                        masks.publish(
                            &self.s,
                            self.stream,
                            0,
                            length.min(mask_positions(chosen_verify, 1)),
                            (0, lane.lane.generation),
                            &lane.lane.text,
                            mask.take(),
                        )
                    });
                if let Err(error) = mask_res {
                    if (arena_in_flight || pageable_in_flight)
                        && self.s.cuda.stream_sync(self.stream).is_err()
                    {
                        if arena_in_flight {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        if pageable_in_flight {
                            std::mem::forget(std::mem::take(pageable_buf));
                        }
                    }
                    return Err(error);
                }
            }

            let verify_plan = RoundPlan {
                named: chosen_verify.clone(),
                lengths: proposal_plan.lengths.clone(),
                submitted: proposal_plan.submitted.clone(),
                total_rows: proposal_plan.total_rows,
                width_reason: proposal_plan.width_reason,
                probe: false,
                ledger_decision: proposal_plan.ledger_decision,
            };

            let t_chained = std::time::Instant::now();
            self.acct(RoundSpan::EngramArm);
            let prop_launched = self.launch_with_engram(
                proposal_exec,
                &proposal.name,
                seq,
                prop_engram,
                prop_engram,
            );
            let launch_us = u64::try_from(t_chained.elapsed().as_micros()).unwrap_or(u64::MAX);
            let _prop_ticket = match prop_launched {
                Ok(ticket) => ticket,
                Err(error) => {
                    if arena_in_flight || pageable_in_flight {
                        let synced = !shutdown::requested()
                            && self
                                .sync_stream_watched(
                                    "mtp split proposal error drain",
                                    super::stall::RoundShape::default(),
                                )
                                .is_ok();
                        if !synced {
                            if arena_in_flight {
                                std::mem::forget(self.mtp_upload_arena.take());
                            }
                            if pageable_in_flight {
                                std::mem::forget(std::mem::take(pageable_buf));
                            }
                        }
                    }
                    return Err(error);
                }
            };

            let (verify_engram, verify_live) =
                if self.engram_full() && self.engram_consumes(&chosen_verify.name) {
                    verify_engram_extent(&verify_plan)
                } else {
                    (0, 0)
                };
            let launch_events = self.arm_spec_launch_events();
            let verify_launched = if verify_engram == 0 {
                let span = self.acct(RoundSpan::Launch);
                let launched = self.launch(verify_exec, &chosen_verify.name);
                self.acct(span);
                launched.map(|()| None)
            } else {
                self.launch_with_engram(
                    verify_exec,
                    &chosen_verify.name,
                    seq,
                    verify_engram,
                    verify_live,
                )
            };
            self.timeline_launch.set(None);
            let gate_ns = self.timeline_gate_ns.get();
            let events_ok = self.timeline_events_ok.get();
            let _verify_ticket = match verify_launched {
                Ok(ticket) => ticket,
                Err(error) => {
                    let synced = !shutdown::requested()
                        && self
                            .sync_stream_watched(
                                "mtp split proposal error drain",
                                super::stall::RoundShape::default(),
                            )
                            .is_ok();
                    if synced {
                        if prop_engram > 0 {
                            let _ = self.finish_engram_after(Ok(()));
                        }
                    } else {
                        if arena_in_flight {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        if pageable_in_flight {
                            std::mem::forget(std::mem::take(pageable_buf));
                        }
                    }
                    return Err(error);
                }
            };

            let read_conf = self.mtp_confidence
                || self.needs_spec_feedback()
                || self.is_leader()
                || crate::rank_group::installed_ref().is_none();
            self.acct(RoundSpan::ReadEnqueue);
            let verify_ahead = self.enqueue_split_verify_reads_with_confidence_bounded(
                frame,
                crate::session::CompletionRows::one(0),
                read_conf,
                chosen_verify.graph.width > 1,
                1,
                1,
            );
            self.acct(RoundSpan::Sync);
            let verify_single_stream = verify_ahead.is_ok()
                && self.readback_stream != self.stream
                && self.s.capture.is_none();
            let width_one_i64 = i64::try_from(length).unwrap_or(i64::MAX);
            let verify_waited = self.wave_ahead.wait_behind(
                verify_single_stream,
                || self.sync_stream_watched_one("mtp split verify", length, frame),
                || {
                    self.sync_stream_watched_on(
                        if verify_single_stream {
                            "mtp split verify"
                        } else {
                            "mtp split verify readback"
                        },
                        self.readback_stream,
                        super::stall::RoundShape::spec(&[width_one_i64], Some((frame, 0))),
                    )
                },
            );
            self.acct_cut(RoundSpan::EngramFinish);
            self.wave_ahead.passed(verify_waited.is_ok());
            if verify_waited.is_err() {
                self.wave_ahead.leak_if_inflight();
                if arena_in_flight {
                    std::mem::forget(self.mtp_upload_arena.take());
                }
                if pageable_in_flight {
                    std::mem::forget(std::mem::take(pageable_buf));
                }
            }
            self.finish_engram_after(verify_waited)?;
            verify_ahead?;
            let verify_us = u64::try_from(t_chained.elapsed().as_micros()).unwrap_or(u64::MAX);

            let conf_values = if read_conf {
                let source =
                    crate::session::FeedbackSource::Ahead(self.wave_ahead.confidence_ahead());
                match crate::session::read_proposal_confidence_from_rows(
                    &self.s,
                    frame,
                    0,
                    proposal.graph.drafts,
                    source,
                    1,
                ) {
                    Ok(values) => Some(values),
                    Err(error) => {
                        if self.trace_tokens {
                            serve_out!(
                                "[mtp] split confidence unavailable graph={} error={error:#}",
                                proposal.name
                            );
                        }
                        None
                    }
                }
            } else {
                None
            };

            self.acct(RoundSpan::WakeProbe);
            let wake_us = self
                .wants_wake_probe()
                .then(|| self.wake_after_wait(launch_events.as_ref(), events_ok, false))
                .flatten();
            if let Some((begin, end)) = launch_events {
                let graph = chosen_verify.graph;
                self.close_spec_timeline(
                    begin,
                    end,
                    gate_ns,
                    events_ok,
                    1,
                    Shape::named(&chosen_verify.name, graph),
                );
            }

            let telemetry = SplitRoundTelemetry {
                batch: chosen_verify.graph.batch,
                packed: chosen_verify.graph.packed,
                draft_us: 0,
                mid_us: 0,
                verify_us,
                // Keep combined `(proposal + verify)` wall time out of separate
                // `draft_us` / `verify_us` controller buckets while still
                // calibrating `conf_prior` / `survival`.
                steady: false,
                chained: true,
                confidence_ready: conf_values.is_some(),
                proposal_name: if self.trace_tokens {
                    proposal.name.clone()
                } else {
                    String::new()
                },
                verify_name: if self.trace_tokens {
                    chosen_verify.name.clone()
                } else {
                    String::new()
                },
                reason,
            };
            return Ok((
                verify_plan,
                conf_values,
                telemetry,
                build_us,
                launch_us,
                verify_us,
                gate_ns,
                wake_us,
            ));
        }

        let t_build = std::time::Instant::now();
        let proposal_exec = match self.ensure_built(&proposal.name, false, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                if (arena_in_flight || pageable_in_flight)
                    && self.s.cuda.stream_sync(self.stream).is_err()
                {
                    if arena_in_flight {
                        std::mem::forget(self.mtp_upload_arena.take());
                    }
                    if pageable_in_flight {
                        std::mem::forget(std::mem::take(pageable_buf));
                    }
                }
                return Err(error);
            }
        };
        let mut build_us = u64::try_from(t_build.elapsed().as_micros()).unwrap_or(u64::MAX);

        // --- Phase 1: packed-proposal ---
        let t_phase1 = std::time::Instant::now();
        self.acct(RoundSpan::EngramArm);
        let prop_launched =
            self.launch_with_engram(proposal_exec, &proposal.name, seq, prop_engram, prop_engram);
        let launch_us = u64::try_from(t_phase1.elapsed().as_micros()).unwrap_or(u64::MAX);
        let _prop_ticket = match prop_launched {
            Ok(ticket) => ticket,
            Err(error) => {
                if arena_in_flight || pageable_in_flight {
                    let synced = !shutdown::requested()
                        && self
                            .sync_stream_watched(
                                "mtp split proposal error drain",
                                super::stall::RoundShape::default(),
                            )
                            .is_ok();
                    if !synced {
                        if arena_in_flight {
                            std::mem::forget(self.mtp_upload_arena.take());
                        }
                        if pageable_in_flight {
                            std::mem::forget(std::mem::take(pageable_buf));
                        }
                    }
                }
                return Err(error);
            }
        };
        let read_conf = self.mtp_confidence
            || self.needs_spec_feedback()
            || self.is_leader()
            || crate::rank_group::installed_ref().is_none();
        self.acct(RoundSpan::ReadEnqueue);
        let conf_ahead = if read_conf {
            self.enqueue_split_confidence_reads_rows(frame, 1)
        } else {
            Ok(())
        };
        let shadow_mask_res = if let Some(masks) = &mut self.packed_masks {
            masks.prepare_shadow_one(
                self.stream,
                (0, lane.lane.generation),
                &lane.lane.text,
                mask.as_deref_mut(),
            )
        } else {
            Ok(())
        };
        self.acct(RoundSpan::Sync);
        let prop_single_stream = read_conf
            && conf_ahead.is_ok()
            && self.readback_stream != self.stream
            && self.s.capture.is_none();
        let width_one_i64 = i64::try_from(length).unwrap_or(i64::MAX);
        let prop_waited = if read_conf {
            self.wave_ahead.wait_behind(
                prop_single_stream,
                || self.sync_stream_watched_one("mtp split proposal", length, frame),
                || {
                    self.sync_stream_watched_on(
                        if prop_single_stream {
                            "mtp split proposal"
                        } else {
                            "mtp split proposal readback"
                        },
                        self.readback_stream,
                        super::stall::RoundShape::spec(&[width_one_i64], Some((frame, 0))),
                    )
                },
            )
        } else {
            self.sync_stream_watched_one("mtp split proposal", length, frame)
        };
        self.acct_cut(RoundSpan::EngramFinish);
        if read_conf {
            self.wave_ahead.passed(prop_waited.is_ok());
            if prop_waited.is_err() {
                self.wave_ahead.leak_if_inflight();
            }
        }
        if prop_waited.is_err() {
            if arena_in_flight {
                std::mem::forget(self.mtp_upload_arena.take());
            }
            if pageable_in_flight {
                std::mem::forget(std::mem::take(pageable_buf));
            }
        }
        self.finish_engram_after(prop_waited)?;
        conf_ahead?;
        let draft_us = u64::try_from(t_phase1.elapsed().as_micros()).unwrap_or(u64::MAX);

        // The single-lane bonus counts against P just like the draft positions.
        let t_mid = std::time::Instant::now();
        let early_cap = common_mask_positions(verifiers, 1, length);
        let clamp_after_verify = early_cap.is_none()
            && self.packed_masks.is_some()
            && mask
                .as_deref()
                .is_some_and(super::packed_mask::MaskLane::is_active);
        let mut mask = mask;
        let mut shadow_mask_res = Some(shadow_mask_res);
        let early_mask_res = if clamp_after_verify {
            None
        } else {
            Some(shadow_mask_res.take().unwrap().and_then(|()| {
                if let Some(masks) = &mut self.packed_masks {
                    masks.publish(
                        &self.s,
                        self.stream,
                        0,
                        early_cap.unwrap_or(length),
                        (0, lane.lane.generation),
                        &lane.lane.text,
                        mask.take(),
                    )
                } else {
                    Ok(())
                }
            }))
        };
        let conf_values = if read_conf {
            let source = crate::session::FeedbackSource::Ahead(self.wave_ahead.confidence_ahead());
            match crate::session::read_proposal_confidence_from_rows(
                &self.s,
                frame,
                0,
                proposal.graph.drafts,
                source,
                1,
            ) {
                Ok(values) => Some(values),
                Err(error) => {
                    if self.trace_tokens {
                        serve_out!(
                            "[mtp] split confidence unavailable graph={} error={error:#}",
                            proposal.name
                        );
                    }
                    None
                }
            }
        } else {
            None
        };
        let leader_choice = if self.is_leader() || crate::rank_group::installed_ref().is_none() {
            let input = [SplitLaneInput {
                slot: 0,
                generation: lane.lane.generation,
                ceiling: length,
                confidence: conf_values.as_deref().unwrap_or(&[]),
            }];
            Some(with_verifier_refs(verifiers, |verifier_refs| {
                self.mtp_split_depth.choose_verify_graph_scheduled(
                    proposal.graph.batch,
                    &input,
                    verifier_refs,
                )
            }))
        } else {
            None
        };
        let agreed_packed = if let Some(world) = crate::rank_group::installed_ref() {
            world.agree_split_verify(self.rank, leader_choice.map(|c| c.packed))?
        } else {
            leader_choice
                .map(|c| c.packed)
                .unwrap_or_else(|| verifiers[0].graph.packed)
        };
        let (chosen_idx, chosen_verify) = verifiers
            .iter()
            .enumerate()
            .find(|(_, v)| v.graph.packed == agreed_packed)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "split verify agreement named packed={agreed_packed} which is not in {}'s verifiers",
                    proposal.name
                )
            })?;
        let choice = leader_choice.unwrap_or(SplitVerifyChoice {
            index: chosen_idx,
            packed: chosen_verify.graph.packed,
            expected_emitted: 0.0,
            estimated_us: self
                .mtp_split_depth
                .estimated_total_us(proposal.graph.batch, chosen_verify.graph.packed),
            reason: SplitVerifyReason::Dinkelbach,
        });
        if let Some(mask_res) = early_mask_res {
            mask_res?;
        } else {
            shadow_mask_res.take().unwrap()?;
            if let Some(masks) = &mut self.packed_masks {
                let clamped = length.min(mask_positions(chosen_verify, 1));
                masks.publish(
                    &self.s,
                    self.stream,
                    0,
                    clamped,
                    (0, lane.lane.generation),
                    &lane.lane.text,
                    mask,
                )?;
            }
        }
        let mid_us = u64::try_from(t_mid.elapsed().as_micros()).unwrap_or(u64::MAX);

        let verify_plan = RoundPlan {
            named: chosen_verify.clone(),
            lengths: proposal_plan.lengths.clone(),
            submitted: proposal_plan.submitted.clone(),
            total_rows: proposal_plan.total_rows,
            width_reason: proposal_plan.width_reason,
            probe: choice.reason == SplitVerifyReason::CostCalibration,
            ledger_decision: proposal_plan.ledger_decision,
        };

        // --- Phase 2: packed-verify ---
        let t_vbuild = std::time::Instant::now();
        let verify_exec = self.ensure_built(&chosen_verify.name, false, None, None)?;
        build_us = build_us
            .saturating_add(u64::try_from(t_vbuild.elapsed().as_micros()).unwrap_or(u64::MAX));

        let t_phase2 = std::time::Instant::now();
        self.acct(RoundSpan::EngramArm);
        let (verify_engram, verify_live) =
            if self.engram_full() && self.engram_consumes(&chosen_verify.name) {
                verify_engram_extent(&verify_plan)
            } else {
                (0, 0)
            };
        let launch_events = self.arm_spec_launch_events();
        let _verify_ticket = self.launch_with_engram(
            verify_exec,
            &chosen_verify.name,
            seq,
            verify_engram,
            verify_live,
        )?;
        self.timeline_launch.set(None);
        let gate_ns = self.timeline_gate_ns.get();
        let events_ok = self.timeline_events_ok.get();
        self.acct(RoundSpan::ReadEnqueue);
        let verify_ahead = self.enqueue_split_verify_reads_bounded(
            frame,
            crate::session::CompletionRows::one(0),
            chosen_verify.graph.width > 1,
            1,
        );
        self.acct(RoundSpan::Sync);
        let verify_single_stream =
            verify_ahead.is_ok() && self.readback_stream != self.stream && self.s.capture.is_none();
        let verify_waited = self.wave_ahead.wait_behind(
            verify_single_stream,
            || self.sync_stream_watched_one("mtp split verify", length, frame),
            || {
                self.sync_stream_watched_on(
                    if verify_single_stream {
                        "mtp split verify"
                    } else {
                        "mtp split verify readback"
                    },
                    self.readback_stream,
                    super::stall::RoundShape::spec(&[width_one_i64], Some((frame, 0))),
                )
            },
        );
        self.acct_cut(RoundSpan::EngramFinish);
        self.wave_ahead.passed(verify_waited.is_ok());
        if verify_waited.is_err() {
            self.wave_ahead.leak_if_inflight();
        }
        self.finish_engram_after(verify_waited)?;
        verify_ahead?;
        let verify_us = u64::try_from(t_phase2.elapsed().as_micros()).unwrap_or(u64::MAX);
        let total_sync_us = draft_us.saturating_add(mid_us).saturating_add(verify_us);

        self.acct(RoundSpan::WakeProbe);
        let wake_us = self
            .wants_wake_probe()
            .then(|| self.wake_after_wait(launch_events.as_ref(), events_ok, false))
            .flatten();
        if let Some((begin, end)) = launch_events {
            let graph = chosen_verify.graph;
            self.close_spec_timeline(
                begin,
                end,
                gate_ns,
                events_ok,
                1,
                Shape::named(&chosen_verify.name, graph),
            );
        }

        let telemetry = SplitRoundTelemetry {
            batch: chosen_verify.graph.batch,
            packed: chosen_verify.graph.packed,
            draft_us,
            mid_us,
            verify_us,
            steady: self.graph_builds == builds_before,
            chained: false,
            confidence_ready: conf_values.is_some(),
            proposal_name: if self.trace_tokens {
                proposal.name.clone()
            } else {
                String::new()
            },
            verify_name: if self.trace_tokens {
                chosen_verify.name.clone()
            } else {
                String::new()
            },
            reason: choice.reason,
        };
        Ok((
            verify_plan,
            conf_values,
            telemetry,
            build_us,
            launch_us,
            total_sync_us,
            gate_ns,
            wake_us,
        ))
    }

    /// Whether `plan`'s split execution graphs (proposal + every legal verify
    /// rung) all passed the boot outcome-independence probe. Falls back to the
    /// single-graph probe when split is inactive or does not apply to `plan`.
    pub(crate) fn split_plan_is_outcome_independent(
        &self,
        plan: &RoundPlan,
        catalog: Option<&SpeculativeCatalog>,
    ) -> bool {
        if let Some((proposal, verifiers)) =
            catalog.and_then(|cat| self.split_round_graph_refs(cat, plan))
        {
            return self.spec_frame_is_outcome_independent(&proposal.name)
                && verifiers
                    .iter()
                    .all(|v| self.spec_frame_is_outcome_independent(&v.name));
        }
        self.spec_frame_is_outcome_independent(&plan.named.name)
    }

    /// Lazily create the non-timing CUDA event recorded immediately after a
    /// pipelined split C1 `packed-proposal` launch.
    pub(crate) fn split_proposal_done_event(&mut self) -> Result<u64> {
        if let Some(event) = self.spec_queue.proposal_done_event {
            return Ok(event);
        }
        let event = self.s.cuda.event_create_disable_timing()?;
        self.spec_queue.proposal_done_event = Some(event);
        Ok(event)
    }

    /// Read round `t`'s `proposal_confidence` frame after `packed-proposal`
    /// finished on a pipelined C1 round. On mapped-host packages this reads
    /// straight from the host VA with zero D2H; on CPU tests it consumes any
    /// scripted confidence row from `spec_queue.test_split_confidences`.
    fn read_pipelined_split_confidence(
        &mut self,
        frame: usize,
        drafts: usize,
        proposal_name: &str,
    ) -> bool {
        #[cfg(test)]
        if self.s.session.is_none() {
            if let Some(row) = self.spec_queue.test_split_confidences.pop_front() {
                self.wave_ahead.set_test_confidence_row(&row);
                return true;
            }
            return false;
        }
        self.spec_boundary_waits.readbacks = self.spec_boundary_waits.readbacks.saturating_add(1);
        match self
            .wave_ahead
            .read_confidence_into_buf_rows(&self.s, frame, drafts, 1)
        {
            Ok(present) => present,
            Err(error) => {
                if self.trace_tokens {
                    serve_out!(
                        "[mtp] split confidence unavailable graph={proposal_name} error={error:#}"
                    );
                }
                false
            }
        }
    }

    /// Drain a launched split `packed-proposal` on error before returning so
    /// no in-flight staging bytes are freed while the GPU still reads them.
    fn drain_failed_split_proposal(&mut self) {
        self.wide_stage.clear_c1_resident_tracking();
        self.wave_resident.invalidate();
        if self.s.session.is_some()
            && !shutdown::requested()
            && self
                .sync_serving_stream_at(
                    "split proposal error drain",
                    super::stall::RoundShape::default(),
                )
                .is_ok()
        {
            self.wave_upload.synced();
            self.wide_stage.reap_c1_uploads(&self.s.cuda);
        }
    }

    /// Transition a launched one-lane split `packed-proposal` through the
    /// midpoint (`proposal_done_event` sync -> mapped-host `proposal_confidence`
    /// read -> `SplitDepthController` -> TP `agree_split_verify`) and launch
    /// phase 2 (`packed-verify`) reusing the already-staged ABI-6 inputs.
    pub(crate) fn complete_staged_split_to_verify(
        &mut self,
        staged: &mut StagedSpecRound,
        lane: &Live,
        queued: bool,
    ) -> Result<()> {
        let Some(split) = staged.split.take() else {
            return Ok(());
        };
        let round_started_at = split.round_started_at;
        let generation = lane.mtp.as_ref().map_or(0, |s| s.lane.generation);
        let ceiling = staged.lengths.first().copied().flatten().unwrap_or(1);
        let world = self.rank_world();
        let read_conf = self.needs_spec_feedback() || self.is_leader() || world.is_none();

        let (draft_us, prop_done_at, have_confidence) = if read_conf {
            if self.s.session.is_some() {
                if let Some(event) = self.spec_queue.proposal_done_event {
                    if let Err(error) = self.sync_raw_event_watched(
                        "mtp split proposal",
                        event,
                        super::stall::RoundShape::default(),
                    ) {
                        staged.split = Some(split);
                        self.drain_failed_split_proposal();
                        return Err(error);
                    }
                }
            }
            let done_at = std::time::Instant::now();
            let draft_us = u64::try_from(
                done_at
                    .saturating_duration_since(round_started_at)
                    .as_micros(),
            )
            .unwrap_or(u64::MAX);
            let have_conf = self.read_pipelined_split_confidence(
                staged.frame,
                split.proposal.graph.drafts,
                &split.proposal.name,
            );
            (draft_us, done_at, have_conf)
        } else {
            (0, std::time::Instant::now(), false)
        };

        let leader_choice = if self.is_leader() || world.is_none() {
            let slot = usize::try_from(lane.slot).unwrap_or(0);
            let conf_matrix = self.wave_ahead.confidence_buf_ref();
            let confidence = if have_confidence {
                conf_matrix.row(0).unwrap_or(&[])
            } else {
                &[]
            };
            let input = [SplitLaneInput {
                slot,
                generation,
                ceiling,
                confidence,
            }];
            Some(with_verifier_refs(&split.verifiers, |verifier_refs| {
                self.mtp_split_depth.choose_verify_graph_scheduled(
                    split.proposal.graph.batch,
                    &input,
                    verifier_refs,
                )
            }))
        } else {
            None
        };

        let agreed_packed = if let Some(world) = world.as_ref() {
            match world.agree_split_verify(self.rank, leader_choice.map(|c| c.packed)) {
                Ok(packed) => packed,
                Err(error) => {
                    staged.split = Some(split);
                    self.drain_failed_split_proposal();
                    return Err(error);
                }
            }
        } else {
            leader_choice
                .map(|c| c.packed)
                .unwrap_or_else(|| split.verifiers[0].graph.packed)
        };

        self.launch_agreed_split_verify(
            staged,
            split,
            leader_choice,
            agreed_packed,
            draft_us,
            prop_done_at,
            read_conf,
            have_confidence,
            queued,
        )
    }

    /// Lockstep midpoint for a queued split `packed-proposal` entering
    /// `decode_queued_step`. Every rank participates in
    /// `agree_split_verify_or_discard` so a rank-local `lane.gone` / `!open`
    /// vetoes phase 2 on all ranks cleanly without deadlock.
    ///
    /// Returns `Ok(Some(done))` when the proposal was discarded, or `Ok(None)`
    /// once phase 2 (`packed-verify`) is in flight in `self.spec_inflight_round`.
    pub(crate) fn complete_queued_split_step(
        &mut self,
        live: &mut Vec<Live>,
        local_ok: bool,
    ) -> Result<Option<Vec<Live>>> {
        let lane = &live[0];
        let (mut split, frame, ceiling, generation, prop_started_at) = {
            let Some(round) = self.spec_queue.round.as_mut() else {
                anyhow::bail!("the queued split proposal lost its record");
            };
            let Some(split) = round.split.take() else {
                anyhow::bail!("queued round is missing split metadata");
            };
            (
                split,
                round.frame,
                round.lengths.first().copied().flatten().unwrap_or(1),
                lane.mtp.as_ref().map_or(0, |s| s.lane.generation),
                self.spec_ready_at.unwrap_or(round.launched_at),
            )
        };

        let world = self.rank_world();
        let read_conf =
            local_ok && (self.needs_spec_feedback() || self.is_leader() || world.is_none());

        let (draft_us, prop_done_at, have_confidence) = if read_conf {
            if self.s.session.is_some() {
                if let Some(event) = self.spec_queue.proposal_done_event {
                    if let Err(error) = self.sync_raw_event_watched(
                        "mtp split proposal",
                        event,
                        super::stall::RoundShape::default(),
                    ) {
                        self.discard_queued_round("proposal_sync_error");
                        return Err(error);
                    }
                }
            }
            let done_at = std::time::Instant::now();
            let draft_us = u64::try_from(
                done_at
                    .saturating_duration_since(prop_started_at)
                    .as_micros(),
            )
            .unwrap_or(u64::MAX);
            let have_conf = self.read_pipelined_split_confidence(
                frame,
                split.proposal.graph.drafts,
                &split.proposal.name,
            );
            (draft_us, done_at, have_conf)
        } else {
            (0, std::time::Instant::now(), false)
        };

        let leader_choice = if local_ok && (self.is_leader() || world.is_none()) {
            let slot = usize::try_from(lane.slot).unwrap_or(0);
            let conf_matrix = self.wave_ahead.confidence_buf_ref();
            let confidence = if have_confidence {
                conf_matrix.row(0).unwrap_or(&[])
            } else {
                &[]
            };
            let input = [SplitLaneInput {
                slot,
                generation,
                ceiling,
                confidence,
            }];
            Some(with_verifier_refs(&split.verifiers, |verifier_refs| {
                self.mtp_split_depth.choose_verify_graph_scheduled(
                    split.proposal.graph.batch,
                    &input,
                    verifier_refs,
                )
            }))
        } else {
            None
        };

        let report = if !local_ok {
            Some(0usize)
        } else {
            leader_choice.map(|c| c.packed)
        };
        let agreed = if let Some(world) = world.as_ref() {
            match world.agree_split_verify_or_discard(self.rank, report) {
                Ok(choice) => choice,
                Err(error) => {
                    self.discard_queued_round("split_verify_agreement_error");
                    return Err(error);
                }
            }
        } else if local_ok {
            Some(
                leader_choice
                    .map(|c| c.packed)
                    .unwrap_or_else(|| split.verifiers[0].graph.packed),
            )
        } else {
            None
        };

        let Some(agreed_packed) = agreed else {
            self.acct_taint();
            self.note_queue_reason(super::queued::QueueRefusal::LaneEnded.token());
            self.discard_queued_round("lane_ended");
            if !local_ok {
                return Ok(Some(std::mem::take(live)));
            }
            return Ok(Some(Vec::new()));
        };

        self.spec_queue.next_serial = None;
        self.note_round_prepared(true, None);
        self.acct_queue(true, "none");
        if let Some(trace) = self.round_trace.as_mut() {
            trace.mark_spec();
        }
        if self.spec_post_sync_tail.has_read() {
            self.spec_post_sync_tail.launch()?;
            self.spec_post_sync_tail.reset()?;
        }
        let Some(mut queued) = self.spec_queue.round.take() else {
            anyhow::bail!("the queued split proposal lost its record");
        };
        split.round_started_at = prop_started_at;
        self.spec_post_sync_launches = self.spec_post_sync_launches.saturating_add(1);
        self.spec_idle = IdleWindow {
            idle_us: Some(0),
            pre_us: 0,
            arm_us: 0,
        };

        self.launch_agreed_split_verify(
            &mut queued,
            split,
            leader_choice,
            agreed_packed,
            draft_us,
            prop_done_at,
            read_conf,
            have_confidence,
            true,
        )?;
        self.spec_inflight = true;
        self.spec_inflight_round = Some(queued);
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_agreed_split_verify(
        &mut self,
        staged: &mut StagedSpecRound,
        mut split: StagedSplitRound,
        leader_choice: Option<SplitVerifyChoice>,
        agreed_packed: usize,
        draft_us: u64,
        prop_done_at: std::time::Instant,
        read_conf: bool,
        have_confidence: bool,
        queued: bool,
    ) -> Result<()> {
        let (chosen_idx, chosen_verify) = match split
            .verifiers
            .iter()
            .enumerate()
            .find(|(_, v)| v.graph.packed == agreed_packed)
        {
            Some(found) => found,
            None => {
                let proposal_name = split.proposal.name.clone();
                staged.split = Some(split);
                self.drain_failed_split_proposal();
                anyhow::bail!(
                    "split verify agreement named packed={agreed_packed} which is not in {proposal_name}'s verifiers"
                );
            }
        };
        let choice = leader_choice.unwrap_or(SplitVerifyChoice {
            index: chosen_idx,
            packed: chosen_verify.graph.packed,
            expected_emitted: 0.0,
            estimated_us: self
                .mtp_split_depth
                .estimated_total_us(split.proposal.graph.batch, chosen_verify.graph.packed),
            reason: SplitVerifyReason::Dinkelbach,
        });
        let verify_exec = match self.ensure_built(&chosen_verify.name, false, None, None) {
            Ok(exec) => exec,
            Err(error) => {
                staged.split = Some(split);
                self.drain_failed_split_proposal();
                return Err(error);
            }
        };
        staged.plan.named = chosen_verify.clone();
        staged.plan.probe = choice.reason == SplitVerifyReason::CostCalibration;
        staged.graph = chosen_verify.name.clone();
        staged.exec = verify_exec;
        staged.upload_event = None;
        split.draft_us = draft_us;
        split.reason = choice.reason;
        split.verify_launched = true;
        split.confidence = have_confidence.then(|| self.wave_ahead.take_confidence_matrix());
        staged.split = Some(split);
        let verify_launched_at = match self.submit_spec_round(staged, queued) {
            Ok(at) => at,
            Err(error) => {
                self.drain_failed_split_proposal();
                return Err(error);
            }
        };
        if let Some(split) = staged.split.as_mut() {
            split.mid_us = if read_conf {
                u64::try_from(
                    verify_launched_at
                        .saturating_duration_since(prop_done_at)
                        .as_micros(),
                )
                .unwrap_or(u64::MAX)
            } else {
                0
            };
        }
        Ok(())
    }

    /// Fold one settled pipelined split C1 round into [`Self::mtp_split_depth`]
    /// and emit `[mtp] split ...` under `EMBER_TRACE_TOKENS=1`.
    pub(crate) fn observe_pipelined_split_commit(
        &mut self,
        inflight: &StagedSpecRound,
        lane: &Live,
        outcome: &crate::mtp_serve::CommitOutcome,
        confidence: Option<&crate::session::FeedbackMatrix>,
        survival: Option<&[f32]>,
        verify_us: u64,
    ) {
        let Some(split) = inflight.split.as_ref() else {
            return;
        };
        if !self.is_leader() && !self.is_dp_ep_world() && self.rank_world().is_some() {
            return;
        }
        let steady = self.graph_builds == inflight.builds_before;
        let slot = usize::try_from(lane.slot).unwrap_or(0);
        let generation = lane.mtp.as_ref().map_or(0, |s| s.lane.generation);
        let rejected = outcome.publish.device_emitted > outcome.publish.accepted;
        let extent = crate::mtp_serve::survival_extent(
            outcome.publish.offered,
            outcome.publish.accepted,
            rejected,
        );
        let lane_outcome = confidence.and_then(|m| m.row(0)).map(|conf| {
            [SplitLaneOutcome {
                slot,
                generation,
                offered: extent,
                accepted: outcome.publish.accepted,
                confidence: conf,
                survival,
            }]
        });
        let outcomes: &[SplitLaneOutcome<'_>] =
            lane_outcome.as_ref().map_or(&[], |slice| slice.as_slice());
        // On a pipelined split C1 round, `draft_us + mid_us + verify_us`
        // telescopes across consecutive `verify_done_at` timestamps with zero
        // unmeasured inter-round host gap, so `extra_host_us = 0`.
        self.mtp_split_depth.observe_round_with_host(
            inflight.plan.named.graph.batch,
            inflight.plan.named.graph.packed,
            split.draft_us,
            split.mid_us,
            verify_us,
            0,
            steady,
            outcome.round_tokens,
            outcomes,
        );
        if self.trace_tokens {
            serve_out!(
                "[mtp] split proposal={} verify={} reason={} draft_us={} mid_us={} verify_us={} emitted={}",
                split.proposal.name,
                inflight.graph,
                split.reason.as_str(),
                split.draft_us,
                split.mid_us,
                verify_us,
                outcome.round_tokens
            );
        }
    }
}

#[cfg(test)]
mod split_phase2_overlap_tests {
    use super::*;
    use crate::serve::tests::{mtp_advanced_live, replay_serving};

    #[test]
    fn split_verify_engram_uses_staged_prefixes_not_physical_request_slots() {
        let names = [
            "packed-proposal4x8-drafts7",
            "packed-verify4x8-drafts7-tokens5",
            "packed-verify4x8-drafts7-tokens13",
        ];
        let (mut pkg, load_plan) = crate::contract_spec::measured_packed_gb202(&names);
        pkg.model
            .graphs
            .retain(|g| names.contains(&g.name.as_str()));
        let crate::mtp_serve::PackageEligibility::Eligible(cat) =
            SpeculativeCatalog::classify(&pkg.model)
        else {
            panic!("expected paired split graphs");
        };
        let mut serving = replay_serving(false, &[], false);
        serving.contracts = pkg;
        serving.plan_override = Some(load_plan);
        let lives = [(3, 2), (1, 4)].map(|(slot, limit)| {
            let (mut live, _, _) = mtp_advanced_live(41, 7, 512, &[]);
            live.slot = slot;
            live.pages = vec![10, 20];
            let lane = live.mtp.as_mut().unwrap();
            lane.limits.context_tokens = lane.lane.consumed + limit;
            live
        });
        let lanes = lives.each_ref().map(|l| l.mtp.clone().unwrap());
        // The incoming plan can be narrower than the proposal actually staged.
        let seed = RoundPlan {
            named: cat.split_verifiers()[0].clone(),
            lengths: vec![Some(1); 2],
            submitted: vec![0, 1],
            total_rows: 2,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let proposal = &cat.split_proposals()[0];
        let mut plan = Serving::split_proposal_plan(proposal, &seed, &lanes);
        let (frame, _, _, _) = serving
            .wave_frame(&plan, &lanes, &lives, cat.execution_rows_for(proposal), 1)
            .unwrap();
        let limits = frame
            .writes
            .iter()
            .find(|w| w.buffer == ember_core::contract::SPECULATIVE_PREFIX_LIMIT_BUFFER)
            .unwrap()
            .data
            .as_ref()
            .unwrap();
        assert_eq!(&limits[..8], &[2, 0, 0, 0, 4, 0, 0, 0]);
        assert!(limits[8..].iter().all(|&b| b == 0));
        for (verify, expected) in cat.split_verifiers().iter().zip([(5, 5), (13, 6)]) {
            plan.named = verify.clone();
            assert_eq!(verify_engram_extent(&plan), expected);
        }
    }

    #[test]
    fn split_phase2_prepare_wide_window_prebuilds_split_proposal_for_zero_postsync_hit() {
        let split_names = [
            "packed-speculative4x8-drafts7-tokens32",
            "packed-proposal4x8-drafts7",
            "packed-verify4x8-drafts7-tokens5",
            "packed-verify4x8-drafts7-tokens8",
            "packed-verify4x8-drafts7-tokens13",
            "packed-verify4x8-drafts7-tokens20",
            "packed-verify4x8-drafts7-tokens32",
        ];
        let (mut pkg, plan) = crate::contract_spec::measured_packed_gb202(&split_names);
        pkg.model
            .graphs
            .retain(|g| split_names.contains(&g.name.as_str()));
        let crate::mtp_serve::PackageEligibility::Eligible(catalog) =
            crate::mtp_serve::SpeculativeCatalog::classify(&pkg.model)
        else {
            panic!("measured split package must classify as eligible");
        };

        let mut serving = replay_serving(false, &[], false);
        serving.contracts = pkg;
        serving.plan_override = Some(plan);
        serving.mtp = true;
        serving.mtp_confidence = true;
        serving.mtp_split_enabled = true;
        serving.mtp_policy = crate::mtp_serve::VerificationPolicy {
            draft_tokens: 7,
            max_verification_tokens: 0,
            adaptive: true,
            alpha: 1.0,
        };
        serving.mtp_catalog = Some(catalog.clone());

        let c4_lives: Vec<Live> = (0..4usize)
            .map(|slot| {
                let (mut l, _, _) = mtp_advanced_live(41 + slot, 7, 512, &[]);
                l.slot = slot as i64;
                l.pages = vec![10 + slot as i32, 20 + slot as i32];
                l
            })
            .collect();
        let c4_lanes: Vec<_> = c4_lives.iter().map(|l| l.mtp.clone().unwrap()).collect();
        let fused_c4 = catalog
            .graphs()
            .iter()
            .find(|g| g.name == "packed-speculative4x8-drafts7-tokens32")
            .unwrap()
            .clone();
        let seed_c4 = RoundPlan {
            named: fused_c4,
            lengths: vec![Some(8); 4],
            submitted: vec![0, 1, 2, 3],
            total_rows: 32,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        let (proposal_c4, _verifiers) = serving
            .split_round_graphs(&catalog, &seed_c4)
            .expect("C4 split pair resolves");
        let proposal_plan_c4 = Serving::split_proposal_plan(&proposal_c4, &seed_c4, &c4_lanes);
        let exec_rows = catalog.execution_rows_for(&proposal_c4);
        let seq = serving.wave_sequence(&c4_lanes);
        serving.submission = seq;

        // Seed a window-agreed step plan for the next boundary (as
        // `prepare_wide_plan` produces on a TP world) and run
        // `stage_window_frame` as phase-2 `prepare_wide_window` does.
        let wide_round = CohortPlan {
            lanes: c4_lives
                .iter()
                .map(|lane| CohortLane {
                    slot: lane.slot,
                    generation: cohort_generation(lane),
                    speculable: lane.mtp.is_some(),
                })
                .collect(),
            groups: vec![CohortGroup {
                kind: CohortKind::Packed,
                lanes: vec![0, 1, 2, 3],
                spec: Some(seed_c4.clone()),
            }],
            priced: true,
            pricing_trace: None,
            device_window: true,
        };
        serving.prepared_step_plan = Some(PreparedStepPlan {
            plan: std::sync::Arc::new(crate::launch_plan::StepPlan {
                wide_round: Some(std::sync::Arc::new(wide_round)),
                ..crate::launch_plan::StepPlan::default()
            }),
            step: 1,
            generation: serving.generation,
            slots: vec![0, 1, 2, 3],
            pool_exhausted: std::collections::BTreeSet::new(),
            window: Some(crate::serve::step_plan::WindowBoard {
                plan_us: 10,
                wait_us: 0,
                wake_us: 0,
            }),
        });

        let postsync_before = serving.spec_frames_built_after_sync;
        serving.stage_window_frame(&c4_lives, &c4_lanes);
        assert!(
            serving
                .wide_stage
                .has_compiled_spec("packed-proposal4x8-drafts7"),
            "split phase-2 window compiled and prebuilt packed-proposal4x8-drafts7"
        );

        // Round k+1 enters `wave_frame` at `seq + 1` and hits the prebuilt
        // split proposal frame with zero post-sync frame rebuild.
        let next_seq = crate::serve::wave_plan::next_wave_sequence(seq, Some(seq));
        let (hit_frame, hit_report, _, _) = serving
            .wave_frame(&proposal_plan_c4, &c4_lanes, &c4_lives, exec_rows, next_seq)
            .expect("wave_frame hits prebuilt split proposal");
        assert_eq!(hit_report.graph, "packed-proposal4x8-drafts7");
        assert_eq!(
            serving.spec_frames_built_after_sync, postsync_before,
            "prebuilt split proposal must not rebuild post-sync"
        );

        // Fresh un-preloaded `wave_frame` builds byte-identical writes.
        let (fresh_frame, fresh_report, _, _) = serving
            .wave_frame(&proposal_plan_c4, &c4_lanes, &c4_lives, exec_rows, next_seq)
            .expect("fresh wave_frame succeeds");
        assert_eq!(serving.spec_frames_built_after_sync, postsync_before + 1);
        assert_eq!(hit_report.bytes, fresh_report.bytes);
        assert_eq!(hit_report.frame, fresh_report.frame);
        assert_eq!(hit_frame.writes, fresh_frame.writes);
    }
}

#[cfg(test)]
mod mask_budget_tests {
    use super::*;
    use ember_core::tool_parser::{
        DsmlMaskVocabulary, NativeParser, NativeToolFormat, ParserConfig,
    };

    #[test]
    fn tight_verifier_keeps_the_duplicate_key_veto_on_the_bonus() {
        let verifiers = [9, 64].map(|packed| NamedSpecGraph {
            name: format!("packed-verify8x8-drafts7-tokens{packed}"),
            graph: ember_core::mtp::SpecGraph {
                batch: 8,
                drafts: 7,
                width: 8,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: None,
        });
        // At eight live lanes P9 buys one extra row, not one per lane.
        // With just one submitted lane even the padded P9 can reach all eight.
        assert_eq!(common_mask_positions(&verifiers, 8, 8), None);
        assert_eq!(common_mask_positions(&verifiers, 1, 8), Some(8));
        assert_eq!(common_mask_positions(&verifiers, 8, 1), Some(1));

        let tokenizer = crate::recipe_conformance::tokenizer();
        let vocab = DsmlMaskVocabulary::new(&tokenizer);
        let mut config = ParserConfig::new(NativeToolFormat::Dsml {
            tag_separator: " ".into(),
        });
        config.reject_duplicate_parameters = true;
        let mut parser = NativeParser::new_mask_only(config);
        let prefix = "<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
            <｜DSML｜ parameter name=\"command\" string=\"true\">pwd</｜DSML｜ parameter>\
            <｜DSML｜ parameter name=\"com";
        let mut tail = Vec::new();
        for id in tokenizer.encode(prefix).unwrap() {
            vocab.advance_token(&mut parser, &mut tail, id).unwrap();
        }
        let [mand]: [u32; 1] = tokenizer.encode("mand").unwrap().try_into().unwrap();
        let [quote]: [u32; 1] = tokenizer.encode("\"").unwrap().try_into().unwrap();
        let drafts = [mand, quote, quote, quote, quote, quote, quote];
        let words = tokenizer.id_bound().div_ceil(32);
        let rows = |v| {
            let n = mask_positions(v, 8);
            let mut bits = vec![0; n * words];
            vocab
                .write_draft_masks(&parser, &tail, &[], &drafts[..n - 1], &mut bits, words)
                .unwrap();
            bits
        };
        let tight = rows(&verifiers[0]);
        let wide = rows(&verifiers[1]);
        assert_eq!(tight.len(), 2 * words);
        assert_eq!(wide.len(), 8 * words);
        assert_eq!(tight, wide[..2 * words]);
        let bit = 1 << (quote % 32);
        assert_ne!(tight[quote as usize / 32] & bit, 0); // "com" is a new key
        assert_eq!(tight[words + quote as usize / 32] & bit, 0); // "command" is not
    }

    #[test]
    fn dp_ep_first_draft_floor_unlocks_early_mask_overlap_on_c16_to_c256_and_preserves_clamping() {
        let make_ladder = |batch: usize, packeds: &[usize]| -> Vec<NamedSpecGraph> {
            packeds
                .iter()
                .map(|&packed| NamedSpecGraph {
                    name: format!("packed-verify{batch}x8-drafts7-tokens{packed}"),
                    graph: ember_core::mtp::SpecGraph {
                        batch,
                        drafts: 7,
                        width: 8,
                        packed,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 8,
                    draft_cursor_lag: None,
                })
                .collect()
        };

        // Full signed `package-dp4ep4-c64split` ladder (`docs/1181` table):
        // every steady multi-lane rung B >= 4 prunes its degenerate `B + 1`
        // verifier under `local_floor = 2 * B`, so every reachable rung shares
        // depth 8 and can publish masks before the 4-rank midpoint barrier.
        let steady_c16_to_c256: &[(usize, &[usize])] = &[
            (4, &[5, 13, 32]),
            (6, &[7, 18, 48]),
            (8, &[9, 24, 64]),
            (12, &[13, 35, 58, 96]),
            (16, &[17, 28, 47, 78, 128]),
            (24, &[25, 57, 128]),
            (32, &[33, 65, 128]),
            (64, &[65, 128]),
        ];
        for &(batch, packeds) in steady_c16_to_c256 {
            let verifiers = make_ladder(batch, packeds);
            // Baseline without floor deferred every steady rung due to `B + 1`.
            assert_eq!(
                common_mask_positions(&verifiers, batch, 8),
                None,
                "B={batch} baseline saw B+1"
            );
            // With `local_floor = 2 * batch`, all reachable rungs share cap 8.
            assert_eq!(
                common_mask_positions_from(&verifiers, batch * 2, batch, 8),
                Some(8),
                "B={batch} steady floor should publish masks before midpoint agree"
            );
            // Every reachable rung (`p >= 2 * batch || p == max_p`) agrees on 8.
            let max_p = *packeds.last().unwrap();
            for v in verifiers
                .iter()
                .filter(|v| v.graph.packed >= batch * 2 || v.graph.packed == max_p)
            {
                assert_eq!(mask_positions(v, batch).min(8), 8);
            }
        }

        // C1 (`[2, 4, 8]`, floor=2) and C8 (`[3, 7, 16]`, floor=4) keep
        // post-agreement clamping because reachable narrow rungs (`P=2/4`, `P=7`)
        // genuinely reduce mask rows below 8.
        let c1 = make_ladder(1, &[2, 4, 8]);
        assert_eq!(common_mask_positions_from(&c1, 2, 1, 8), None);
        let c8 = make_ladder(2, &[3, 7, 16]);
        assert_eq!(common_mask_positions_from(&c8, 4, 2, 8), None);

        // Mixed-ceiling B8 (1 drafting lane + 7 ceiling-1 lanes -> floor=9):
        // P=9 stays reachable and clamps to 2, so clamping remains deferred.
        let b8 = make_ladder(8, &[9, 24, 64]);
        assert_eq!(common_mask_positions_from(&b8, 9, 8, 8), None);

        // All pending-only lanes (`max_lane_ceiling = 1`): every reachable rung
        // clamps to 1, allowing early publication.
        assert_eq!(common_mask_positions_from(&b8, 8, 8, 1), Some(1));
        assert_eq!(common_mask_positions_from(&c1, 1, 1, 1), Some(1));

        // Exhaustive soundness across all 10 `package-dp4ep4-c64split` batches,
        // every partial-rank submission count `submitted in 1..=batch`, every
        // drafting-lane count `drafting in 0..=submitted`, and every possible
        // peer-raised world floor `world_floor >= local_floor`: whenever
        // `common_mask_positions_from` returns `Some(cap)`, every verifier
        // reachable by `DpEpSplitWorldController::elect` (including fallback
        // to `max_packed`) has exact clamped mask depth `cap`.
        let full_c64split: &[(usize, &[usize])] = &[
            (1, &[2, 4, 8]),
            (2, &[3, 7, 16]),
            (4, &[5, 13, 32]),
            (6, &[7, 18, 48]),
            (8, &[9, 24, 64]),
            (12, &[13, 35, 58, 96]),
            (16, &[17, 28, 47, 78, 128]),
            (24, &[25, 57, 128]),
            (32, &[33, 65, 128]),
            (64, &[65, 128]),
        ];
        for &(batch, packeds) in full_c64split {
            let verifiers = make_ladder(batch, packeds);
            let max_p = *packeds.last().unwrap();
            for submitted in 1..=batch {
                for drafting in 0..=submitted {
                    let local_floor = submitted + drafting;
                    let max_lane_ceiling = if drafting == 0 { 1 } else { 8 };
                    if let Some(early) = common_mask_positions_from(
                        &verifiers,
                        local_floor,
                        submitted,
                        max_lane_ceiling,
                    ) {
                        for world_floor in [local_floor, submitted * 2, batch * 2, max_p] {
                            let floor = world_floor.max(local_floor);
                            for v in verifiers
                                .iter()
                                .filter(|v| v.graph.packed >= floor || v.graph.packed == max_p)
                            {
                                assert_eq!(
                                    mask_positions(v, submitted).min(max_lane_ceiling),
                                    early,
                                    "B={batch} sub={submitted} draft={drafting} floor={floor} P={}",
                                    v.graph.packed
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dp_ep_split_bid_with_sa_passes_sa_tail_start_and_recovers_wide_upgrade_gain() {
        use crate::mtp_serve::dp_ep_split_depth::pair_index;
        use crate::mtp_serve::sa_tail::{SaLaneView, SaMidpointPreview, SaTailConfig};
        use crate::mtp_width::WidthReason;
        use crate::serve::tests::{mtp_advanced_live, replay_serving};

        let mut serving = replay_serving(false, &[], false);
        serving.mtp_confidence = true;
        serving.page_tokens = 128;
        serving.mtp_split_depth.sa_tail =
            crate::mtp_serve::sa_tail::SaTailRuntime::new(SaTailConfig::for_test(true));

        let batch = 64usize;
        let prompt: Vec<u32> = (1_000..1_040).collect();
        let out: Vec<u32> = vec![1_000];
        let mut group = Vec::with_capacity(batch);
        let mut lanes = Vec::with_capacity(batch);
        let mut raw_drafts = Vec::with_capacity(batch * 5);
        for i in 0..batch {
            let (mut live, _, _) = mtp_advanced_live(20 + i, 6, 128, &[]);
            live.slot = i as i64;
            live.ids = prompt.clone().into();
            live.out = out.clone();
            live.pages = vec![0, 1];
            let sidecar = live.mtp.clone().expect("mtp sidecar");
            lanes.push(sidecar);
            group.push(live);
            raw_drafts.extend_from_slice(&[1_001, 1_002, 1_003, 1_004, 1_005]);
        }

        // Seed confidence matrix with realistic high DSpark confidence `[0.95; 5]`.
        let high_row = [0.95f32; 5];
        let conf_rows: Vec<&[f32]> = vec![&high_row[..]; batch];
        serving.wave_ahead.restore_matrices(
            Some(crate::session::FeedbackMatrix::from_rows(&conf_rows)),
            None,
        );

        // Warm each lane's SA hazard posterior up to high `h_sa` (~0.94) via clean
        // SA commits before building the midpoint preview.
        let sa_views: Vec<SaLaneView<'_>> = (0..batch)
            .map(|i| SaLaneView {
                slot: i,
                generation: u64::try_from(lanes[i].lane.generation).unwrap_or(0),
                prompt_ids: group[i].ids.as_ref(),
                out_ids: group[i].out.as_slice(),
                base_ceiling: 6,
                legal_phase2_ceiling: 16,
                mask_policy: crate::mtp_serve::sa_tail::SaMaskPolicy::Unmasked,
            })
            .collect();
        let mut preview = SaMidpointPreview::default();
        serving.mtp_split_depth.sa_tail.build_midpoint_preview(
            &raw_drafts,
            5,
            6,
            5,
            16,
            10,
            &sa_views,
            Some(serving.wave_ahead.confidence_buf_ref()),
            100_000,
            |_| crate::mtp_serve::sa_tail::SaTokenClass::PlainUtf8(1),
            &mut preview,
        );
        assert!(preview.any_sa_candidate);
        // Elevate `h_sa` in preview to represent warmed code-copy lanes (`0.94`).
        for &(start, len) in &preview.preview_conf_spans {
            for val in &mut preview.preview_conf_flat[start + 5..start + len] {
                *val = 0.94;
            }
        }

        let proposal = NamedSpecGraph {
            name: "packed-proposal64x6-drafts5".into(),
            graph: ember_core::mtp::SpecGraph {
                batch,
                width: 6,
                drafts: 5,
                packed: batch,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 6,
            draft_cursor_lag: Some(0),
        };
        let proposal_plan = RoundPlan {
            named: proposal,
            lengths: vec![Some(6); batch],
            submitted: (0..batch).collect(),
            total_rows: batch * 6,
            width_reason: Some(WidthReason::Incumbent),
            probe: false,
            ledger_decision: None,
        };

        let packeds = [384usize, 1024];
        let sa_bid = serving.build_dp_ep_split_bid_for_packeds_with_sa(
            batch,
            1024,
            &packeds,
            &proposal_plan,
            &lanes,
            &group,
            true,
            Some(&preview),
        );
        let cold_bid = {
            let mut no_sa_tail = preview.clone();
            no_sa_tail.prop_depth = 0;
            serving.build_dp_ep_split_bid_for_packeds_with_sa(
                batch,
                1024,
                &packeds,
                &proposal_plan,
                &lanes,
                &group,
                true,
                Some(&no_sa_tail),
            )
        };
        let de_sa = sa_bid.delta_e[pair_index(0, 1)];
        let de_cold = cold_bid.delta_e[pair_index(0, 1)];
        assert!(
            de_sa > de_cold * 2.4 && de_sa > 300.0,
            "Wide DP-EP SA bid must pass sa_tail_start=5 and preserve full h_sa gain \
             across 384->1024 (de_sa={de_sa:.2}, de_cold={de_cold:.2})"
        );
    }
}

#[cfg(test)]
mod split_phase_chain_tests;

#[cfg(test)]
mod masked_chain_tests;
