//! Midpoint confidence-driven Phase-2 verifier depth selection, early-cap vs
//! post-agreement narrow DSML mask publishing, and `#563`/Engram error-exit
//! hardening for lockstep narrow split speculative waves
//! (`narrow-packed-proposal*` -> `proposal_confidence` -> `SplitDepthController`
//! -> `narrow-packed-verify*`).
//!
//! Narrow mode (`TP-Attention + EP-MoE`) executes the exact same cohort in
//! lockstep on all `W` ranks. Keeping its [`SplitDepthController`] on
//! [`DualModeWorldState`] (strictly isolated from Wide DP-EP's
//! `Serving::mtp_split_depth`) lets Rank 0 calibrate TP4 narrow timings and
//! per-slot confidence factors across `Narrow <-> Wide` transitions while
//! broadcasting each round's causal `P_t` decision to all `W` ranks via
//! [`DualModeWorldState::agree_narrow_split_verify`].

#[path = "narrow_fault.rs"]
mod narrow_fault;
#[path = "narrow_sa.rs"]
mod narrow_sa;
#[path = "narrow_split_helpers.rs"]
pub(super) mod narrow_split_helpers;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};

use super::{
    commit_mtp_outcome, dual_mode_lane_id, lane_device_eos_count, lane_remaining_budget,
    publication_may_defer, publish_mtp_round, DualModeEpochState, Live, NarrowCohortSlot, Serving,
};
use crate::dual_mode::live::DualModeOutcomeReport;
use crate::dual_mode::runtime::NarrowStepOutcome;
use crate::mtp_serve::split_depth::{
    SplitLaneInput, SplitLaneOutcome, SplitVerifyChoice, SplitVerifyReason,
};
use crate::mtp_serve::{NamedSpecGraph, SpecGraphRef, SpecGraphSlice};
use crate::serve::host_trace::{self, RoundSample};
use crate::serve::mtp::split_stage::{
    drain_or_leak_staged_wave_upload, settle_staged_wave_upload, StagedWaveUpload,
};
use crate::serve::mtp::wave_upload::PackedSlot;

/// Collect this rank's owned narrow cohort rows and minimal [`CompletionRows`]
/// span so Phase-2 verify readbacks target only owned slots (and return `None`
/// for pure-follower ranks so they enqueue zero completion/pending D2H DMAs).
fn collect_narrow_owned_rows(
    rank: usize,
    cohort: &[NarrowCohortSlot],
    lives: &[Live],
) -> (
    Vec<NarrowOwnedRow>,
    Vec<usize>,
    Option<crate::session::CompletionRows>,
    Vec<Option<usize>>,
) {
    let mut owned_rows_meta: Vec<NarrowOwnedRow> = Vec::new();
    let mut owned_slots: Vec<usize> = Vec::new();
    let mut cohort_live_idx: Vec<Option<usize>> = Vec::with_capacity(cohort.len());
    // Pre-index active owned lanes once on the stack when small (avoiding O(C * L) scans).
    let mut live_ids_inline = [(0u64, 0usize); INLINE_NARROW_LANES];
    let mut live_ids_len = 0usize;
    let mut live_ids_heap: Vec<(u64, usize)> = Vec::new();
    for (idx, lane) in lives.iter().enumerate() {
        if lane.done {
            continue;
        }
        let pair = (dual_mode_lane_id(rank, lane.lane_uid), idx);
        if live_ids_heap.is_empty() && live_ids_len < INLINE_NARROW_LANES {
            live_ids_inline[live_ids_len] = pair;
            live_ids_len += 1;
        } else {
            if live_ids_heap.is_empty() {
                live_ids_heap.reserve(lives.len());
                live_ids_heap.extend_from_slice(&live_ids_inline[..live_ids_len]);
            }
            live_ids_heap.push(pair);
        }
    }
    let live_ids: &[(u64, usize)] = if live_ids_heap.is_empty() {
        &live_ids_inline[..live_ids_len]
    } else {
        &live_ids_heap
    };
    for (sub_row, item) in cohort.iter().enumerate() {
        if item.owner_rank != rank {
            cohort_live_idx.push(None);
            continue;
        }
        let found = live_ids
            .iter()
            .find(|&&(lid, _)| lid == item.lane_id)
            .map(|&(_, idx)| idx);
        cohort_live_idx.push(found);
        if let Some(live_idx) = found {
            let lane = &lives[live_idx];
            if let Some(sidecar) = lane.mtp.as_ref() {
                owned_rows_meta.push(NarrowOwnedRow {
                    sub_row,
                    live_idx,
                    lane_id: item.lane_id,
                    slot: item.narrow_slot,
                    width: item.desired_tokens.max(1),
                    generation: sidecar.lane.generation,
                    last_sequence: sidecar.lane.last_sequence,
                });
                owned_slots.push(item.narrow_slot);
            }
        }
    }
    let owned_completion_rows = (!owned_slots.is_empty()).then(|| {
        crate::session::CompletionRows::covering(owned_slots.iter().map(|&slot| slot as i64))
    });
    (
        owned_rows_meta,
        owned_slots,
        owned_completion_rows,
        cohort_live_idx,
    )
}

/// Drain any owned lane IDs cancelled post-barrier on a prior round (e.g.
/// client TCP hang-up inside `publish_mtp_round`) into `outcomes` as
/// `finished: true` so peer ranks release their `LiveMirror`s leak-free.
pub(super) fn append_deferred_retired_outcomes(
    deferred: &mut Vec<u64>,
    outcomes: &mut Vec<NarrowStepOutcome>,
) {
    for retired_id in deferred.drain(..) {
        if !outcomes.iter().any(|o| o.lane_id == retired_id) {
            outcomes.push(NarrowStepOutcome {
                lane_id: retired_id,
                accepted_tokens: 0,
                new_pending_token: None,
                finished: true,
                newly_completed_blocks: Vec::new(),
                spec_offered: 0,
                spec_accepted: 0,
            });
        }
    }
}

/// Compact `Copy` per-lane metadata retained across Phase 1 and Phase 2 without
/// cloning per-lane KV page tables (`Vec<i32>`).
#[derive(Clone, Copy, Debug)]
struct NarrowStageMeta {
    narrow_slot: usize,
    generation: i64,
    desired_tokens: usize,
}

/// Compute the next narrow speculative `submission_sequence`, strictly greater
/// than both `submission` and every owned cohort lane's `last_sequence`
/// (exact parity with Wide's [`crate::serve::wave_plan::spec_wave_sequence`]).
///
/// Prevents `submission sequence N did not advance past N` after a trailing
/// prompt-end `snapshot*` or exact-resume rung sets `sidecar.lane.last_sequence`
/// ahead of `Serving::submission`.
#[inline]
fn narrow_spec_wave_sequence(submission: i64, owned: &[NarrowOwnedRow]) -> i64 {
    crate::serve::wave_plan::next_wave_sequence(
        submission,
        owned.iter().filter_map(|row| row.last_sequence).max(),
    )
}

/// Owned cohort lane metadata bound to its physical narrow slot for settled
/// `wave_ahead` completion/pending decoding.
#[derive(Clone, Copy, Debug)]
struct NarrowOwnedRow {
    sub_row: usize,
    live_idx: usize,
    lane_id: u64,
    slot: usize,
    width: usize,
    generation: i64,
    last_sequence: Option<i64>,
}

const INLINE_NARROW_VERIFIERS: usize = 16;
const INLINE_NARROW_LANES: usize = 32;

/// Zero-clone handle to a narrow speculative graph descriptor, borrowing
/// directly from the boot-indexed `SpeculativeCatalog` on every catalog hit
/// and allocating only on synthetic non-catalog fallback paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum NarrowGraphHandle {
    Indexed(SpecGraphRef),
    Owned(Box<NamedSpecGraph>),
}

impl std::ops::Deref for NarrowGraphHandle {
    type Target = NamedSpecGraph;

    #[inline]
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Indexed(r) => r,
            Self::Owned(g) => g,
        }
    }
}

/// Maximum per-lane token positions (`1..=D+1`) that constrained narrow DSML
/// masking can evaluate against `packed_grammar_drafts` (which holds `D`
/// proposal drafts per row). Unmasked/neutral rows still neutralize the full
/// `layout.width` (`D + 1 + E`) stride via `ResidentRow::AllOnes`.
#[must_use]
pub(super) fn narrow_mask_positions(verify: &NamedSpecGraph, submitted: usize) -> usize {
    verify
        .graph
        .lane_limit()
        .min(
            verify
                .graph
                .packed
                .saturating_sub(submitted.saturating_sub(1)),
        )
        .max(1)
}

/// Causal lower bound on packed verification tokens: one pending token per
/// submitted lane plus one first draft token for every lane whose ceiling
/// permits drafting (`desired_tokens > 1`), matching Wide's
/// `DpEpSplitRankProposal::first_draft_floor`.
#[must_use]
fn narrow_first_draft_floor(stage_meta: &[NarrowStageMeta]) -> usize {
    stage_meta.len() + stage_meta.iter().filter(|d| d.desired_tokens > 1).count()
}

/// Restrict `verifiers` (sorted ascending by `packed`) to the reachable suffix
/// `packed >= floor || packed == max_packed` so Narrow never wastes calibration
/// probes on degenerate `P = B + 1` rungs on multi-lane draft waves and unlocks
/// pre-barrier parallel DSML mask publishing across C4–C32.
#[must_use]
pub(super) fn narrow_reachable_verifiers(
    verifiers: &[NamedSpecGraph],
    floor: usize,
) -> &[NamedSpecGraph] {
    let Some(last) = verifiers.last() else {
        return verifiers;
    };
    let max_packed = last.graph.packed;
    let start = verifiers
        .iter()
        .position(|v| v.graph.packed >= floor || v.graph.packed == max_packed)
        .unwrap_or(verifiers.len().saturating_sub(1));
    &verifiers[start..]
}

/// Paired narrow verifiers share `(B, W, D)` and are sorted ascending by
/// `packed`. When both ends of the reachable suffix yield the exact same
/// reachable mask depth (e.g. `B = 4..32` on U245 / N32P256 once `first_draft_floor`
/// prunes `P = B + 1`), all `W` ranks can publish packed DSML masks before the
/// midpoint verifier barrier; when a narrower reachable rung clamps depth
/// (e.g. `B = 1` `P = 2/4` or `B = 2` `P = 7`), ranks wait for the agreed
/// verifier and publish only the clamped prefix.
#[must_use]
pub(super) fn narrow_common_mask_positions(
    verifiers: &[NamedSpecGraph],
    submitted: usize,
    max_lane_ceiling: usize,
) -> Option<usize> {
    let first = verifiers.first()?;
    let last = verifiers.last()?;
    let cap = max_lane_ceiling.max(1);
    let first_pos = narrow_mask_positions(first, submitted).min(cap);
    let last_pos = narrow_mask_positions(last, submitted).min(cap);
    (first_pos == last_pos).then_some(first_pos)
}

/// Whether a follower rank (`!is_leader`) may skip the midpoint GPU
/// `cuStreamSynchronize` between `narrow-packed-proposal` and
/// `narrow-packed-verify`.
///
/// Sound iff:
/// - not the leader (Rank 0 must sync Phase 1 to read `proposal_confidence`),
/// - unmasked (`bypass_midpoint`: followers do not read `packed_drafts`),
/// - capture is off, and
/// - at most one phase consumes an Engram mailbox frame (never holding two
///   simultaneous Engram tickets across `proposal` and `verify`).
#[must_use]
pub(super) fn narrow_follower_skips_midpoint_sync(
    is_leader: bool,
    bypass_midpoint: bool,
    capture_active: bool,
    prop_engram_armed: bool,
    any_verify_consumes_engram: bool,
) -> bool {
    if is_leader || !bypass_midpoint || capture_active {
        return false;
    }
    !(prop_engram_armed && any_verify_consumes_engram)
}

/// Borrow `verifiers` as `&[&NamedSpecGraph]` on the stack for typical ladders
/// (`<= 16` verifiers), falling back to a heap `Vec` only for wider ladders.
fn with_narrow_verifier_refs<'a, R>(
    verifiers: &'a [NamedSpecGraph],
    f: impl FnOnce(&[&'a NamedSpecGraph]) -> R,
) -> R {
    let Some(first) = verifiers.first() else {
        return f(&[]);
    };
    if verifiers.len() <= INLINE_NARROW_VERIFIERS {
        let mut stack = [first; INLINE_NARROW_VERIFIERS];
        for (dst, src) in stack.iter_mut().zip(verifiers.iter()) {
            *dst = src;
        }
        f(&stack[..verifiers.len()])
    } else {
        let heap: Vec<&'a NamedSpecGraph> = verifiers.iter().collect();
        f(&heap)
    }
}

/// Timing and selection telemetry captured by [`Serving::run_narrow_spec_step`]
/// for a split narrow round and folded into Rank 0's narrow
/// [`crate::mtp_serve::split_depth::SplitDepthController`] once all `W` ranks
/// exchange committed outcomes.
struct NarrowSplitTelemetry {
    batch: usize,
    packed: usize,
    draft_us: u64,
    mid_us: u64,
    verify_us: u64,
    stage_us: u64,
    steady: bool,
    chained: bool,
    have_confidence: bool,
    proposal_name: String,
    verify_name: String,
    reason: SplitVerifyReason,
}

/// Guarded driver seam for narrow split execution so `#563` pageable-upload
/// draining/leaking and armed Phase-1 Engram-ticket settlement on every error
/// exit are verifiable deterministically on CPU without CUDA.
pub(super) trait NarrowSplitPhaseOps {
    type EngramTicket;

    fn ensure_built(&mut self, name: &str) -> Result<u64>;
    fn engram_extent(&mut self, name: &str, live_cap: usize) -> Result<(usize, usize)>;
    fn neutralize_masks(&mut self, batch: usize) -> Result<()>;
    fn launch_proposal(
        &mut self,
        exec: u64,
        name: &str,
        tokens: usize,
        live: usize,
    ) -> Result<Self::EngramTicket>;
    fn has_ticket(ticket: &Self::EngramTicket) -> bool;
    /// Drain an in-flight Phase-1 Engram ticket on an error exit before
    /// dropping it (`stream_sync` unless shutdown, then `finish_engram_after`).
    fn drain_armed_proposal_ticket(&mut self, ticket: Self::EngramTicket);
    /// Launch Phase 2 without touching `delivery.abort()` when `prop_ticket` is
    /// still armed and Phase 2 consumes zero Engram rows (`verify_tokens == 0`).
    fn launch_verify_plain(&mut self, exec: u64, name: &str) -> Result<()>;
    fn launch_verify_with_engram(
        &mut self,
        exec: u64,
        name: &str,
        tokens: usize,
        live: usize,
    ) -> Result<Self::EngramTicket>;
    fn sync_stream_and_finish_engram(&mut self, any_ticket: bool) -> Result<()>;
}

/// Execute the chained unmasked narrow split pair (`proposal` -> `verify` with
/// zero midpoint sync) through [`NarrowSplitPhaseOps`], guaranteeing that:
/// - any error in `ensure_built` or `engram_extent` returns cleanly (letting
///   the caller settle its `PageableUploadOwner`),
/// - when Phase 1 armed an Engram ticket and Phase 2 consumes no Engram rows,
///   Phase 2 uses [`NarrowSplitPhaseOps::launch_verify_plain`] so a Phase-2
///   launch failure never calls `delivery.abort()` while Phase 1 is still
///   running on the stream, and
/// - any Phase-2 build/launch failure drains and settles an armed Phase-1
///   Engram ticket before returning.
pub(super) fn run_chained_narrow_split<O: NarrowSplitPhaseOps>(
    ops: &mut O,
    proposal_name: &str,
    verify_name: &str,
    batch: usize,
    total_rows: usize,
) -> Result<()> {
    ops.neutralize_masks(batch)?;
    let prop_exec = ops.ensure_built(proposal_name)?;
    let (prop_engram, prop_live) = ops.engram_extent(proposal_name, usize::MAX)?;
    let verify_exec = ops.ensure_built(verify_name)?;
    let (verify_engram, verify_live) = ops.engram_extent(verify_name, total_rows)?;
    let prop_ticket = ops.launch_proposal(prop_exec, proposal_name, prop_engram, prop_live)?;
    let prop_armed = O::has_ticket(&prop_ticket);

    // Never hold two simultaneous Engram mailbox tickets across proposal and
    // verify when both consume Engram.
    let (prop_ticket, _) = narrow_split_helpers::settle_narrow_proposal_engram_ticket(
        Some(prop_ticket),
        prop_armed,
        verify_engram,
        || ops.sync_stream_and_finish_engram(true),
    )?;
    let prop_still_armed = prop_ticket.as_ref().is_some_and(O::has_ticket);

    let verify_ticket = if prop_still_armed && verify_engram == 0 {
        if let Err(err) = ops.launch_verify_plain(verify_exec, verify_name) {
            if let Some(ticket) = prop_ticket {
                ops.drain_armed_proposal_ticket(ticket);
            }
            return Err(err);
        }
        None
    } else {
        match ops.launch_verify_with_engram(verify_exec, verify_name, verify_engram, verify_live) {
            Ok(ticket) => Some(ticket),
            Err(err) => {
                if let Some(ticket) = prop_ticket {
                    if O::has_ticket(&ticket) {
                        ops.drain_armed_proposal_ticket(ticket);
                    }
                }
                return Err(err);
            }
        }
    };

    let any_ticket = prop_still_armed || verify_ticket.as_ref().is_some_and(O::has_ticket);
    let final_res = ops.sync_stream_and_finish_engram(any_ticket);
    drop(verify_ticket);
    drop(prop_ticket);
    final_res
}

impl Serving {
    /// Sync this rank's parked checkpoints into `DualModeWorldState` only when
    /// `self.cached_head_sig()` has changed since the last sync — zero-lag
    /// cross-rank visibility before `agree_step`, O(1) no-op on steady rounds.
    pub(super) fn sync_parked_checkpoints_if_dirty(&self, epoch: &mut DualModeEpochState) {
        let sig = self.cached_head_sig();
        if epoch.last_synced_cached_sig.as_ref() != Some(&sig) {
            self.sync_parked_checkpoints_published_only(epoch);
        }
    }

    /// Hand off any deferred narrow streaming publications inside an active GPU
    /// compute shadow (`RoundSpan::Render` + `RoundSpan::Handoff`), recording
    /// any newly cancelled disconnected lane IDs in `deferred_retired` so peer
    /// ranks release their `LiveMirror`s on the next `exchange_outcomes`.
    pub(super) fn hand_off_narrow_publications_into(
        &mut self,
        deferred_retired: &mut Vec<u64>,
        lives: &mut [Live],
    ) -> Result<()> {
        if !lives.iter().any(|l| l.sink.owes_publication()) {
            return Ok(());
        }
        let mut was_live_inline = [false; INLINE_NARROW_LANES];
        let mut was_live_heap: Vec<bool> = Vec::new();
        if lives.len() <= INLINE_NARROW_LANES {
            for (i, lane) in lives.iter().enumerate() {
                was_live_inline[i] = !lane.done;
            }
        } else {
            was_live_heap = lives.iter().map(|l| !l.done).collect();
        }
        let res = self.hand_off_publications(lives);
        for (i, lane) in lives.iter().enumerate() {
            let was_live = if was_live_heap.is_empty() {
                was_live_inline[i]
            } else {
                was_live_heap[i]
            };
            if was_live && lane.done {
                deferred_retired.push(dual_mode_lane_id(self.rank, lane.lane_uid));
            }
        }
        res
    }

    /// Drain in-flight batched frames and publish any owed deferred narrow
    /// streaming deltas inline (invoked before non-`NarrowSpeculative` steps so
    /// clients never wait behind prefills/joins/idles and direct writes stay in
    /// strict round order).
    pub(super) fn settle_narrow_owed_publications(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
    ) -> Result<()> {
        if lives.is_empty() {
            return Ok(());
        }
        let mut was_live_inline = [false; INLINE_NARROW_LANES];
        let mut was_live_heap: Vec<bool> = Vec::new();
        if lives.len() <= INLINE_NARROW_LANES {
            for (i, lane) in lives.iter().enumerate() {
                was_live_inline[i] = !lane.done;
            }
        } else {
            was_live_heap = lives.iter().map(|l| !l.done).collect();
        }
        let res = self.settle_owed_publications(lives);
        for (i, lane) in lives.iter().enumerate() {
            let was_live = if was_live_heap.is_empty() {
                was_live_inline[i]
            } else {
                was_live_heap[i]
            };
            if was_live && lane.done {
                epoch
                    .deferred_retired_lanes
                    .push(dual_mode_lane_id(self.rank, lane.lane_uid));
            }
        }
        res
    }

    /// After a narrow speculative round's `exchange_outcomes` barrier: defer
    /// continuing plain streaming lanes (`owe_publication`) so detokenization,
    /// SSE formatting, and TCP handoff overlap inside the next round's GPU
    /// launch shadow (matching TP4 `split_stage.rs`); publish finishing and
    /// non-deferrable lanes inline after draining any earlier batched frames.
    pub(super) fn defer_or_publish_narrow_round(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
        committed_indices: &[(usize, u64, bool)],
    ) -> Result<()> {
        for &(live_idx, lid, was_done) in committed_indices {
            let lane = &mut lives[live_idx];
            if publication_may_defer(lane) {
                lane.sink.owe_publication();
            } else {
                self.settle_owed_publication(lane)?;
                publish_mtp_round(lane, &self.tokenizer, &mut self.metrics)?;
                if !was_done && lane.done {
                    epoch.deferred_retired_lanes.push(lid);
                }
            }
        }
        Ok(())
    }

    /// Prune retired owned lanes from `epoch` maps with a zero-allocation fast
    /// path on steady Narrow decode rounds where `lives` matches `enrolled_lanes`
    /// and no pending seeds are queued.
    pub(super) fn prune_retired_dual_mode_lanes(
        &self,
        epoch: &mut DualModeEpochState,
        lives: &[Live],
    ) -> Vec<u64> {
        let mut retired_lanes = Vec::new();
        if epoch.narrow_slots_by_lane.is_empty()
            && epoch.enrolled_lanes.is_empty()
            && epoch.mirrored_lanes.is_empty()
            && epoch.pending_seed_by_lane.is_empty()
            && epoch.narrow_mask_cache.is_empty()
            && !epoch.digests.has_lanes()
        {
            return retired_lanes;
        }
        // Fast path: steady Narrow decode where every live lane is already
        // enrolled, no lane exited, and no stale map entries exist.
        if epoch.dual_mode.active_mode() == crate::dual_mode::ExecutionMode::Narrow
            && narrow_split_helpers::narrow_prune_fast_path_maps_clean(epoch)
        {
            let mut active_count = 0usize;
            let mut all_enrolled = true;
            for lane in lives {
                if !lane.done {
                    active_count += 1;
                    let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
                    if !epoch.enrolled_lanes.contains(&lid) {
                        all_enrolled = false;
                        break;
                    }
                }
            }
            if all_enrolled && active_count == epoch.enrolled_lanes.len() {
                return retired_lanes;
            }
        }
        let active_ids: BTreeSet<u64> = lives
            .iter()
            .filter(|l| !l.done)
            .map(|l| dual_mode_lane_id(self.rank, l.lane_uid))
            .collect();
        if epoch.dual_mode.active_mode() == crate::dual_mode::ExecutionMode::Narrow {
            for &lid in &epoch.enrolled_lanes {
                if !active_ids.contains(&lid) {
                    retired_lanes.push(lid);
                }
            }
        }
        epoch
            .narrow_slots_by_lane
            .retain(|id, _| active_ids.contains(id));
        epoch.enrolled_lanes.retain(|id| active_ids.contains(id));
        epoch.mirrored_lanes.retain(|id| active_ids.contains(id));
        epoch
            .pending_seed_by_lane
            .retain(|id, _| active_ids.contains(id) || epoch.mirrors.contains_key(id));
        epoch
            .narrow_mask_cache
            .retain(|id, _| active_ids.contains(id));
        epoch.digests.retain_lanes(&active_ids);
        Self::retain_sharded_kv_lanes(epoch, &active_ids, self.rank);
        retired_lanes
    }

    /// Snapshot `lane`'s incremental DSML mask parser for a Narrow round,
    /// reusing the cached `Arc<MaskLane>` whenever `(slot, generation,
    /// committed_text_len)` has not changed since the last report (e.g. during
    /// sibling prefill, join, resume, or zero-accept steps).
    pub(super) fn narrow_mask_snapshot_cached(
        &self,
        epoch: &mut DualModeEpochState,
        lane_id: u64,
        lane: &mut Live,
    ) -> Result<Option<Arc<crate::serve::MaskLane>>> {
        let lane_slot = lane.slot;
        let (Some(mask), Some(sidecar)) = lane.packed_mask_and_mtp() else {
            return Ok(None);
        };
        let key = (lane_slot, sidecar.lane.generation, sidecar.lane.text.len());
        if let Some((slot, gen, len, cached)) = epoch.narrow_mask_cache.get(&lane_id) {
            if (*slot, *gen, *len) == key {
                return Ok(cached.clone());
            }
        }
        let snapshot = self
            .packed_masks
            .as_ref()
            .context("narrow DSML lane has no packed mask plane")?
            .narrow_snapshot(lane_slot, sidecar.lane.generation, &sidecar.lane.text, mask)?;
        epoch
            .narrow_mask_cache
            .insert(lane_id, (key.0, key.1, key.2, snapshot.clone()));
        Ok(snapshot)
    }

    /// Resolve the Engram hash-row extent for a `narrow-packed-proposal*`
    /// graph: consults `engram_rows_for` first (signed `PACKED_TOKEN` contract
    /// authority) and falls back to the proposal graph's declared `packed`
    /// extent (matching wide `split_stage.rs`) because `engram_tokens_for`
    /// only falls back by name for non-proposal speculative graphs.
    fn narrow_proposal_engram_rows(&self, prop: &str, fallback_packed: usize) -> usize {
        self.engram_rows_for(prop).ok().unwrap_or_else(|| {
            let prop_base = ember_core::strip_logical_decode_graph_prefix(prop);
            ember_core::mtp::SpecGraph::from_any_name(prop_base)
                .map(|(_, s)| s.packed)
                .unwrap_or(fallback_packed)
                .max(1)
        })
    }

    /// Resolve the signed [`NamedSpecGraph`] metadata for a narrow verify (or
    /// width-1) graph, preserving its declared `draft_cursor_lag` and
    /// `device_prefix` flags so `apply_commit_lag` binds ABI-6 lag (`Some(0)`)
    /// before commit.
    pub(super) fn narrow_verify_named(
        &self,
        verify_graph: &str,
        cohort_len: usize,
    ) -> Result<NarrowGraphHandle> {
        if let Some(named) = self
            .narrow_catalog_for(verify_graph)
            .and_then(|cat| cat.graph_ref_by_name(verify_graph))
        {
            return Ok(NarrowGraphHandle::Indexed(named));
        }
        let tail = ember_core::strip_logical_decode_graph_prefix(verify_graph);
        let (_, graph) = ember_core::mtp::SpecGraph::from_any_name(tail).with_context(|| {
            format!("narrow verifier {verify_graph:?} is not a speculative graph")
        })?;
        let contract = self
            .contracts
            .model
            .graphs
            .iter()
            .find(|g| g.name == verify_graph);
        let state_rows_per_request = contract
            .map(|c| c.state_rows_per_request.max(1))
            .unwrap_or_else(|| u64::try_from(self.state_block_rows.max(1)).unwrap_or(1));
        let draft_cursor_lag = contract.and_then(|c| c.draft_cursor_lag);
        let _ = cohort_len;
        Ok(NarrowGraphHandle::Owned(Box::new(NamedSpecGraph {
            name: verify_graph.to_string(),
            graph,
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request,
            draft_cursor_lag,
        })))
    }

    /// Eligible `device_prefix` Phase-2 verifiers (`cohort_len <= packed <= max_packed`)
    /// for narrow split midpoint confidence-driven depth selection.
    ///
    /// Depends exclusively on boot-wide flags (`adaptive`, `!deterministic`,
    /// `mtp_confidence`, `max_verification_tokens`, `narrow_mtp_catalog`) and
    /// world-agreed `(proposal_graph, verify_graph, cohort_len)` so every rank
    /// enters or bypasses the midpoint agreement barrier identically.
    pub(super) fn narrow_split_midpoint_verifiers(
        &self,
        proposal_graph: Option<&str>,
        verify_graph: &str,
        cohort_len: usize,
    ) -> Option<(SpecGraphRef, SpecGraphSlice)> {
        let prop_name = proposal_graph?;
        if !self.mtp_policy.adaptive || self.deterministic || !self.mtp_confidence {
            return None;
        }
        let cat = self.narrow_catalog_for(verify_graph)?;
        let proposal = cat.split_proposal_ref_by_name(prop_name)?;
        let fallback = cat.split_verifier_ref_by_name(verify_graph)?;
        let max_packed = if self.mtp_policy.max_verification_tokens > 0 {
            fallback
                .graph
                .packed
                .min(self.mtp_policy.max_verification_tokens)
        } else {
            fallback.graph.packed
        };
        let (verifiers, all_device_prefix) =
            cat.split_verifiers_slice_for(&proposal, cohort_len.max(1), max_packed)?;
        if verifiers.len() <= 1 || !all_device_prefix {
            return None;
        }
        Some((proposal, verifiers))
    }

    /// Run Rank 0's causal [`SplitDepthController`] over `stage_meta`
    /// and `self.wave_ahead.confidence_buf_ref()`, broadcast the agreed
    /// `packed` capacity across all `W` ranks via
    /// [`DualModeWorldState::agree_narrow_split_verify`], and return the
    /// selected verifier together with Rank 0's [`SplitVerifyChoice`] (if any).
    fn choose_and_agree_narrow_verifier<'a>(
        &self,
        epoch: &DualModeEpochState,
        proposal: &NamedSpecGraph,
        verifiers: &'a [NamedSpecGraph],
        fallback_packed: usize,
        stage_meta: &[NarrowStageMeta],
        have_confidence: bool,
    ) -> Result<(&'a NamedSpecGraph, Option<SplitVerifyChoice>)> {
        let leader_choice = if self.rank == 0 && have_confidence {
            let conf_matrix = self.wave_ahead.confidence_buf_ref();
            Some(Self::elect_narrow_split_verifier(
                epoch,
                proposal,
                verifiers,
                stage_meta,
                conf_matrix,
                None,
            ))
        } else {
            None
        };
        let clamped_fallback = verifiers
            .iter()
            .find(|v| v.graph.packed >= fallback_packed)
            .or_else(|| verifiers.last())
            .map_or(fallback_packed, |v| v.graph.packed);
        let leader_packed =
            (self.rank == 0).then(|| leader_choice.map_or(clamped_fallback, |c| c.packed));
        let agreed_packed = epoch
            .dual_mode
            .agree_narrow_split_verify(self.rank, leader_packed)?;
        let chosen = verifiers
            .iter()
            .find(|v| v.graph.packed == agreed_packed)
            .with_context(|| {
                format!(
                    "narrow split midpoint named packed={agreed_packed} which is not in {}'s verifiers",
                    proposal.name
                )
            })?;
        Ok((chosen, leader_choice))
    }

    fn elect_narrow_split_verifier(
        epoch: &DualModeEpochState,
        proposal: &NamedSpecGraph,
        verifiers: &[NamedSpecGraph],
        stage_meta: &[NarrowStageMeta],
        conf_matrix: &crate::session::FeedbackMatrix,
        sa_preview: Option<&crate::mtp_serve::sa_tail::SaMidpointPreview>,
    ) -> SplitVerifyChoice {
        let build_input = |sub_row: usize, row: &NarrowStageMeta| SplitLaneInput {
            slot: row.narrow_slot,
            generation: row.generation,
            ceiling: row.desired_tokens.max(1),
            confidence: conf_matrix.row(sub_row).unwrap_or(&[]),
        };
        let mut inputs: crate::serve::mtp::wide_successor::InlineStackVec<
            SplitLaneInput<'_>,
            INLINE_NARROW_LANES,
        > = crate::serve::mtp::wide_successor::InlineStackVec::new();
        for (sub_row, row) in stage_meta.iter().enumerate() {
            inputs.push(build_input(sub_row, row), stage_meta.len());
        }
        let inputs = inputs.as_mut_slice();
        if let Some(preview) = sa_preview {
            crate::mtp_serve::sa_tail::SaTailRuntime::apply_preview_to_split_inputs(
                preview, inputs,
            );
        }
        with_narrow_verifier_refs(verifiers, |vrefs| {
            epoch
                .dual_mode
                .choose_narrow_split_verify(proposal.graph.batch, inputs, vrefs)
        })
    }

    /// Fold one settled narrow split round's timings and all `W` ranks'
    /// exchanged censored survival outcomes into Rank 0's narrow
    /// [`crate::mtp_serve::split_depth::SplitDepthController`].
    #[allow(clippy::too_many_arguments)]
    fn observe_narrow_split_commit(
        &self,
        epoch: &DualModeEpochState,
        telemetry: &NarrowSplitTelemetry,
        cohort: &[NarrowCohortSlot],
        stage_meta: &[NarrowStageMeta],
        outcomes_batch: &[NarrowStepOutcome],
        read_us: u64,
        survival_matrix: Option<&crate::session::FeedbackMatrix>,
    ) {
        if self.rank != 0 {
            return;
        }
        let conf_matrix = telemetry
            .have_confidence
            .then(|| self.wave_ahead.confidence_buf_ref());
        let mut outcomes: crate::serve::mtp::wide_successor::InlineStackVec<
            SplitLaneOutcome<'_>,
            INLINE_NARROW_LANES,
        > = crate::serve::mtp::wide_successor::InlineStackVec::new();
        for (sub_row, (item, row)) in cohort.iter().zip(stage_meta.iter()).enumerate() {
            let Some(confidence) = conf_matrix.and_then(|m| m.row(sub_row)) else {
                continue;
            };
            if confidence.is_empty() {
                continue;
            }
            let Some(step_out) = outcomes_batch
                .get(sub_row)
                .filter(|o| o.lane_id == item.lane_id)
                .or_else(|| outcomes_batch.iter().find(|o| o.lane_id == item.lane_id))
            else {
                continue;
            };
            // Skip isolated faulted lanes (finished with zero offered/accepted
            // tokens) so per-lane device refusals never skew split-depth
            // acceptance calibration (matching Wide `spec_wave.rs`).
            if step_out.finished
                && step_out.accepted_tokens == 0
                && step_out.spec_offered == 0
                && step_out.spec_accepted == 0
            {
                continue;
            }
            let survival = survival_matrix
                .and_then(|m| m.row(row.narrow_slot))
                .filter(|r| !r.is_empty())
                .filter(|r| crate::mtp_serve::validate_survival(r, step_out.spec_offered).is_ok());
            outcomes.push(
                SplitLaneOutcome {
                    slot: row.narrow_slot,
                    generation: row.generation,
                    offered: step_out.spec_offered,
                    accepted: step_out.spec_accepted,
                    confidence,
                    survival,
                },
                cohort.len(),
            );
        }
        let lane_outcomes = outcomes.as_slice();
        let emitted: usize = outcomes_batch.iter().map(|o| o.accepted_tokens).sum();
        let extra_host_us = telemetry
            .stage_us
            .saturating_add(read_us)
            .saturating_add(epoch.last_step_agree_us);
        epoch.dual_mode.observe_narrow_split_round(
            telemetry.batch,
            telemetry.packed,
            telemetry.draft_us,
            telemetry.mid_us,
            telemetry.verify_us,
            extra_host_us,
            telemetry.steady && !telemetry.chained,
            emitted,
            lane_outcomes,
        );
        if self.trace_tokens {
            serve_out!(
                "[mtp] narrow split proposal={} verify={} reason={} draft_us={} mid_us={} verify_us={} emitted={emitted}",
                telemetry.proposal_name,
                telemetry.verify_name,
                telemetry.reason.as_str(),
                telemetry.draft_us,
                telemetry.mid_us,
                telemetry.verify_us,
            );
        }
    }

    /// Stage the narrow speculative wave directly from borrowed owned `Live`
    /// and peer `LiveMirror` page slices (zero `Vec<i32>` clones) through the
    /// cached [`CompiledGraphStage`] and pinned direct-pack arena
    /// ([`Serving::stage_compiled_spec_wave`]), falling back to compiled
    /// `Frame` staging when one-shot post-restore `request_pending_token`
    /// seeds or slot grammar masks are attached.
    #[allow(clippy::too_many_arguments)]
    fn stage_narrow_spec_wave(
        &mut self,
        epoch: &DualModeEpochState,
        lives: &[Live],
        cohort: &[NarrowCohortSlot],
        cohort_live_idx: &[Option<usize>],
        stage_graph: &str,
        execution_rows: u64,
        seq: i64,
        phase1_width_cap: Option<usize>,
    ) -> Result<(
        ember_core::frame::Frame,
        crate::contract_stage::Report,
        PackedSlot,
        u64,
        Vec<NarrowStageMeta>,
        Vec<u64>,
        usize,
    )> {
        use crate::serve::mtp::wide_successor::InlineStackVec;
        let mut spec_lanes_buf: InlineStackVec<
            crate::contract_stage::SpecStageLane<'_>,
            INLINE_NARROW_LANES,
        > = InlineStackVec::new();
        let mut stage_meta: Vec<NarrowStageMeta> = Vec::with_capacity(cohort.len());
        let mut sampling_ref: Option<&ember_core::stage::Sampling> = None;
        let mut max_budget = 1u32;
        let mut total_rows = 0usize;
        let has_pending_seeds = !epoch.pending_seed_by_lane.is_empty();
        let mut seeded_pending_lanes: Vec<u64> = Vec::new();
        let mut pending_seeds_buf: InlineStackVec<(usize, u32), INLINE_NARROW_LANES> =
            InlineStackVec::new();
        let grammar_words = self
            .grammar
            .as_ref()
            .map(|b| b.mask_words)
            .filter(|&w| w > 0);
        let mut grammar_overrides_buf: InlineStackVec<(usize, &[u32]), INLINE_NARROW_LANES> =
            InlineStackVec::new();
        let mut grammar_slots_buf: InlineStackVec<usize, INLINE_NARROW_LANES> =
            InlineStackVec::new();

        for (row, (item, &live_idx_opt)) in cohort.iter().zip(cohort_live_idx.iter()).enumerate() {
            let desired = phase1_width_cap
                .map_or(item.desired_tokens, |cap| item.desired_tokens.min(cap))
                .max(1);
            total_rows = total_rows.saturating_add(desired);
            if has_pending_seeds {
                if let Some(&pending_tok) = epoch.pending_seed_by_lane.get(&item.lane_id) {
                    seeded_pending_lanes.push(item.lane_id);
                    pending_seeds_buf.push((item.narrow_slot, pending_tok), cohort.len());
                }
            }
            let (stage_lane, opt_grammar_mask) = if item.owner_rank == self.rank {
                let live_idx = live_idx_opt.with_context(|| {
                    format!(
                        "rank {} missing owned lane {} for narrow cohort",
                        self.rank, item.lane_id
                    )
                })?;
                let lane = &lives[live_idx];
                if sampling_ref.is_none() {
                    sampling_ref = Some(&lane.sampling);
                }
                max_budget = max_budget.max(lane_remaining_budget(lane));
                let consumed = lane.mtp.as_ref().map_or_else(
                    || lane.ids.len().saturating_add(lane.generated),
                    |s| s.lane.consumed,
                );
                let pending = lane
                    .mtp
                    .as_ref()
                    .and_then(|s| s.lane.pending.map(i64::from))
                    .unwrap_or(lane.pending);
                let opt_mask =
                    grammar_words.and_then(|_| lane.grammar.as_ref().map(|g| g.launch_mask()));
                stage_meta.push(NarrowStageMeta {
                    narrow_slot: item.narrow_slot,
                    generation: lane.resume.generation,
                    desired_tokens: item.desired_tokens,
                });
                (
                    crate::contract_stage::SpecStageLane {
                        row,
                        slot: item.narrow_slot as i64,
                        state_slot: crate::contract_stage::speculative_state_slot(
                            item.narrow_slot as i64,
                            execution_rows,
                        ),
                        generation: lane.resume.generation,
                        consumed: consumed as i64,
                        length: desired,
                        pending,
                        pages: lane.pages.as_slice(),
                        seed: lane.sampling.seed,
                        top_k: lane.sampling.top_k,
                        eos_count: lane_device_eos_count(lane, self.eos.len()).min(self.eos.len()),
                    },
                    opt_mask,
                )
            } else {
                let mirror = epoch.mirrors.get(&item.lane_id).with_context(|| {
                    format!(
                        "rank {} missing LiveMirror {} for narrow cohort",
                        self.rank, item.lane_id
                    )
                })?;
                if sampling_ref.is_none() {
                    sampling_ref = Some(&mirror.sampling);
                }
                max_budget = max_budget.max(mirror.budget);
                let opt_mask = grammar_words.and(mirror.grammar_mask.as_deref());
                stage_meta.push(NarrowStageMeta {
                    narrow_slot: item.narrow_slot,
                    generation: mirror.generation,
                    desired_tokens: item.desired_tokens,
                });
                (
                    crate::contract_stage::SpecStageLane {
                        row,
                        slot: item.narrow_slot as i64,
                        state_slot: crate::contract_stage::speculative_state_slot(
                            item.narrow_slot as i64,
                            execution_rows,
                        ),
                        generation: mirror.generation,
                        consumed: mirror.consumed_tokens as i64,
                        length: desired,
                        pending: mirror.pending_token,
                        pages: mirror.pages.as_slice(),
                        seed: mirror.sampling.seed,
                        top_k: mirror.sampling.top_k,
                        eos_count: mirror.eos_count.min(self.eos.len()),
                    },
                    opt_mask,
                )
            };
            if let Some(mask) = opt_grammar_mask {
                grammar_overrides_buf.push((item.narrow_slot, mask), cohort.len());
                grammar_slots_buf.push(item.narrow_slot, cohort.len());
            }
            spec_lanes_buf.push(stage_lane, cohort.len());
        }

        let spec_lanes = spec_lanes_buf.as_slice();
        let grammar_overrides = grammar_overrides_buf.as_slice();
        let grammar_override_slots = grammar_slots_buf.as_slice();
        let pending_seeds = pending_seeds_buf.as_slice();
        let default_sampling = ember_core::stage::Sampling::default();
        let sampling = sampling_ref.unwrap_or(&default_sampling);
        let wave = crate::contract_spec::SpecWaveInputs {
            graph: stage_graph,
            lanes: spec_lanes,
            seq,
            budget: max_budget,
            sampling,
            execution_rows,
        };
        let overrides = ember_core::stage_contract::DirectSpecOverrides {
            grammar_words: grammar_words.unwrap_or(0),
            grammar_masks: grammar_overrides,
            pending_seeds,
        };
        let (mut frame, report, packed_slot, packed_epoch) = self
            .stage_compiled_spec_wave_with_overrides(
                &wave,
                true,
                overrides,
                grammar_override_slots,
            )?;
        // Only when direct pinned packing fell back to `Frame` do we append
        // one-shot `request_pending_token` seeds and `sampling_grammar_mask`
        // overrides onto `frame.writes`; `PackedSlot::Active` already packed
        // both in ascending VA order with resident diffing.
        if packed_slot == PackedSlot::None {
            if !pending_seeds.is_empty() {
                for &(narrow_slot, pending_tok) in pending_seeds {
                    if let Some(write) = crate::serve::waves::forced_pending_token_write(
                        self.load_plan(),
                        0,
                        narrow_slot as i64,
                        pending_tok,
                    ) {
                        frame.writes.push(write);
                    }
                }
            }
            if let Some(words) = grammar_words {
                for &(narrow_slot, mask) in grammar_overrides {
                    frame.writes.push(crate::grammar_serve::mask_write(
                        0,
                        narrow_slot,
                        words,
                        mask,
                    ));
                }
            }
        }
        Ok((
            frame,
            report,
            packed_slot,
            packed_epoch,
            stage_meta,
            seeded_pending_lanes,
            total_rows,
        ))
    }

    /// Launch Phase-2 narrow verify (or width-1 speculative), arm timeline
    /// events, enqueue overlapped async completion/pending readbacks on
    /// `self.readback_stream` for owned slots only (0 DMAs on pure followers),
    /// overlap host-return shadow traffic, wait via `wave_ahead.wait_behind`,
    /// settle Engram tickets, and close `ember_round_*` Prometheus telemetry.
    ///
    /// Returns `Ok(verify_us)` on clean sync, or `Err((err, sync_unproven))`
    /// where `sync_unproven == true` signals `#563` that `staged_upload` must
    /// stay leaked rather than freed.
    #[allow(clippy::too_many_arguments)]
    fn launch_and_sync_narrow_verify(
        &mut self,
        chosen_verify: &NamedSpecGraph,
        verify_exec: u64,
        seq: i64,
        verify_engram_tokens: usize,
        verify_engram_live: usize,
        prop_ticket: Option<crate::engram_delivery::EngramTicketGuard>,
        report_frame: usize,
        owned_completion_rows: Option<crate::session::CompletionRows>,
        survival_rows: Option<usize>,
        handoff: Option<(&mut Vec<u64>, &mut [Live])>,
        cohort_len: usize,
        trace_step: i64,
    ) -> std::result::Result<u64, (anyhow::Error, bool)> {
        let mut prop_ticket =
            self.settle_narrow_proposal_engram_before_verify(prop_ticket, verify_engram_tokens)?;
        let t_phase2 = Instant::now();
        let launch_events = self.arm_spec_launch_events();
        let verify_ticket = if prop_ticket.is_some() && verify_engram_tokens == 0 {
            let res = self.launch(verify_exec, &chosen_verify.name);
            self.timeline_launch.set(None);
            if let Err(err) = res {
                self.drain_narrow_armed_proposal_ticket(prop_ticket);
                return Err((err, false));
            }
            None
        } else {
            let res = self.launch_with_engram(
                verify_exec,
                &chosen_verify.name,
                seq,
                verify_engram_tokens,
                verify_engram_live,
            );
            self.timeline_launch.set(None);
            match res {
                Ok(ticket) => ticket,
                Err(err) => {
                    self.drain_narrow_armed_proposal_ticket(prop_ticket);
                    return Err((err, false));
                }
            }
        };
        let gate_ns = self.timeline_gate_ns.get();
        let events_ok = self.timeline_events_ok.get();

        let verify_ahead_ok = narrow_split_helpers::enqueue_narrow_split_verify_reads(
            self,
            report_frame,
            owned_completion_rows,
            survival_rows,
        );
        let host_return_shadow = self
            .enqueue_host_return_shadow(u64::try_from(trace_step.saturating_add(1)).unwrap_or(0));
        let handoff_res = match handoff {
            Some((deferred_retired, lives)) => {
                self.hand_off_narrow_publications_into(deferred_retired, lives)
            }
            None => Ok(()),
        };

        let sync_res = if owned_completion_rows.is_some() || survival_rows.is_some() {
            let single_stream =
                verify_ahead_ok && self.readback_stream != self.stream && self.s.capture.is_none();
            let t_sync = host_trace::armed().then(Instant::now);
            let waited = self.wave_ahead.wait_behind(
                single_stream,
                || self.s.cuda.stream_sync(self.stream),
                || self.s.cuda.stream_sync(self.readback_stream),
            );
            if let Some(t) = t_sync {
                host_trace::note_sync(u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX));
            }
            self.wave_ahead.passed(waited.is_ok());
            if waited.is_err() {
                self.wave_ahead.leak_if_inflight();
            }
            waited
        } else {
            let t_sync = host_trace::armed().then(Instant::now);
            let waited = self.s.cuda.stream_sync(self.stream);
            if let Some(t) = t_sync {
                host_trace::note_sync(u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX));
            }
            waited
        };
        if host_return_shadow {
            self.finish_host_return_shadow();
        }
        let any_ticket = verify_ticket.is_some() || prop_ticket.is_some();
        let final_res = if any_ticket {
            self.finish_engram_after(sync_res)
        } else {
            sync_res
        };
        drop(verify_ticket);
        drop(prop_ticket.take());
        if let Err(err) = final_res {
            return Err((err, true));
        }
        if let Some((begin, end)) = launch_events {
            self.close_spec_timeline(
                begin,
                end,
                gate_ns,
                events_ok,
                cohort_len.max(1),
                crate::serve::device_perf::Shape::named(&chosen_verify.name, chosen_verify.graph),
            );
        }
        if let Err(err) = handoff_res {
            return Err((err, false));
        }
        Ok(u64::try_from(t_phase2.elapsed().as_micros()).unwrap_or(u64::MAX))
    }

    /// Read settled completion records and pending words for this rank's owned
    /// narrow slots out of the overlapped `wave_ahead` pinned readback buffers,
    /// transparently recopying only if relaxed PCIe ordering leaves any owned
    /// row or pending word unsettled (exact parity with `read_staged_spec_wave`).
    fn read_narrow_owned_wave(
        &mut self,
        staged_frame: usize,
        rows: crate::session::CompletionRows,
        owned: &[NarrowOwnedRow],
        slots: &[usize],
        table: &mut Vec<u8>,
        pending: &mut Vec<i64>,
    ) -> Result<ember_core::completion::RecordLayout> {
        struct State<'a> {
            layout: Option<ember_core::completion::RecordLayout>,
            table: &'a mut Vec<u8>,
            pending: &'a mut Vec<i64>,
        }
        let mut state = State {
            layout: None,
            table,
            pending,
        };
        crate::session::settle_read_in_place(
            "narrow-spec-wave",
            &mut state,
            |state| {
                let ahead = self.wave_ahead.table();
                let (layout, _) = crate::session::read_completion_frame_into(
                    &self.s,
                    staged_frame,
                    rows,
                    ahead,
                    state.table,
                )?;
                let ahead = self.wave_ahead.pending();
                crate::session::read_pending_words_into(
                    &self.s,
                    &mut self.pending_page,
                    rows,
                    slots,
                    ahead,
                    state.pending,
                )?;
                state.layout = Some(layout);
                Ok(())
            },
            |state| {
                let Some(layout) = state.layout.as_ref() else {
                    return owned.len();
                };
                owned
                    .iter()
                    .zip(state.pending.iter())
                    .filter(|(row, word)| {
                        **word == crate::session::PENDING_UNLANDED
                            || !crate::session::round_row_follows(
                                state.table,
                                layout,
                                staged_frame,
                                row.slot,
                                row.generation,
                                row.last_sequence,
                            )
                    })
                    .count()
            },
        )?;
        state
            .layout
            .ok_or_else(|| anyhow::anyhow!("narrow-spec-wave copy produced no record layout"))
    }

    /// Execute one lockstep narrow speculative round (`narrow-packed-proposal*`
    /// -> optional midpoint confidence depth selection -> `narrow-packed-verify*`
    /// or `narrow-speculative*x1`) across all `W` ranks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_narrow_spec_step(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        proposal_graph: Option<&str>,
        verify_graph: &str,
        cohort: &[NarrowCohortSlot],
        bypass_midpoint: bool,
        fingerprint: ember_cuda::BatchFingerprint,
        trace_step: i64,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        self.launch_gate_graph = None;
        self.launch_fingerprint = Some(fingerprint);

        let mut midpoint_verifiers =
            self.narrow_split_midpoint_verifiers(proposal_graph, verify_graph, cohort.len());

        #[cfg(test)]
        if self.s.session.is_none() {
            return self.run_narrow_spec_step_sim(
                epoch,
                lives,
                proposal_graph,
                verify_graph,
                midpoint_verifiers.as_ref(),
                cohort,
                trace_step,
                first_error,
            );
        }

        // Real CUDA GPU narrow speculative execution path:
        // Stage the exact ordered mixed cohort (owned `Live`s + sibling
        // `LiveMirror`s sorted by `narrow_slot`) identically on all `W` ranks
        // through `wave_upload` packed pinned DMA + `wave_resident` delta
        // elision, launch Phase 1 with host-return shadow overlap, optionally
        // elect Phase 2's verifier rung `P_t` from Rank 0's `proposal_confidence`
        // and publish conditional DSML masks, then launch Phase 2 with
        // `arm_spec_launch_events` + overlapped `wave_ahead` readbacks on
        // `readback_stream`, commit owned records, exchange `NarrowStepOutcome`s,
        // and run detokenizer/SSE/native-parser publication AFTER the lockstep
        // barrier in parallel across ranks.
        let t_round = Instant::now();
        host_trace::begin_round();
        let stage_graph = proposal_graph.unwrap_or(verify_graph);
        let mut fallback_verify_named = self.narrow_verify_named(verify_graph, cohort.len())?;
        let execution_rows = self
            .narrow_catalog_for(verify_graph)
            .map(|c| c.execution_rows())
            .unwrap_or_else(|| u64::try_from(self.state_block_rows.max(1)).unwrap_or(1));
        let max_verify_packed = midpoint_verifiers.as_ref().map_or(
            fallback_verify_named.graph.packed,
            |(_, verifiers)| {
                verifiers
                    .iter()
                    .map(|v| v.graph.packed)
                    .max()
                    .unwrap_or(fallback_verify_named.graph.packed)
            },
        );
        self.mtp_fetch_ple(max_verify_packed.max(1))?;

        // Pre-resolve this rank's owned narrow rows & CompletionRows once
        // before launching Phase 2 so `enqueue_split_verify_reads` targets only
        // owned slots (0 readback DMAs on pure follower ranks) and so `seq`
        // strictly advances past every owned lane's `last_sequence` (matching
        // Wide's `Serving::wave_sequence` after a trailing `snapshot*` rung).
        let (mut owned_rows_meta, owned_slots, owned_completion_rows, cohort_live_idx) =
            collect_narrow_owned_rows(self.rank, cohort, lives);
        let mut my_outcomes = Vec::with_capacity(owned_rows_meta.len());
        let mut my_masks = Vec::new();

        let seq = narrow_spec_wave_sequence(self.submission, &owned_rows_meta);
        self.submission = seq;
        let sa_ctx = self.narrow_sa_context(
            proposal_graph,
            midpoint_verifiers.as_ref(),
            &fallback_verify_named,
            cohort,
        );
        let bypass_masks = bypass_midpoint;
        let bypass_chain = bypass_masks && sa_ctx.is_none();
        // Clear any Wide-mode SA lengths on device before launching a non-SA
        // lockstep Narrow verify wave so Wide -> Narrow transitions never leak
        // stale SA lengths into a shared `sa_extension_lengths` buffer.
        if sa_ctx.is_none() {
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
        }
        let phase1_width_cap = midpoint_verifiers
            .as_ref()
            .map(|(p, _)| p.graph.width)
            .or_else(|| {
                proposal_graph.and_then(|name| {
                    self.narrow_catalog_for(verify_graph)?
                        .split_proposal_ref_by_name(name)
                        .map(|p| p.graph.width)
                })
            });
        let (
            frame,
            report,
            packed_slot,
            packed_epoch,
            stage_meta,
            seeded_pending_lanes,
            total_rows,
        ) = self.stage_narrow_spec_wave(
            epoch,
            lives,
            cohort,
            &cohort_live_idx,
            stage_graph,
            execution_rows,
            seq,
            phase1_width_cap,
        )?;
        let feedback_confidence_rows = cohort.len().max(1);
        let feedback_survival_rows =
            narrow_split_helpers::narrow_feedback_survival_rows(&stage_meta);

        let mut staged_upload = match self.enqueue_wave_frame(&frame, packed_slot, packed_epoch) {
            Ok(zeros) => Some(StagedWaveUpload::armed(frame, zeros)),
            Err(err) => {
                if drain_or_leak_staged_wave_upload(
                    StagedWaveUpload::armed(frame, Vec::new()),
                    super::shutdown::requested(),
                    || self.s.cuda.stream_sync(self.stream).is_ok(),
                ) {
                    self.wave_upload.synced();
                }
                return Err(err);
            }
        };

        if let Some((_, ref verifiers)) = midpoint_verifiers {
            if let Some(forced_packed) = narrow_split_helpers::narrow_pre_launch_forced_verify(
                verifiers,
                &stage_meta,
                total_rows,
                sa_ctx.is_some(),
            ) {
                if let Some(forced_ref) = verifiers.ref_by_packed(forced_packed) {
                    fallback_verify_named = NarrowGraphHandle::Indexed(forced_ref);
                    midpoint_verifiers = None;
                }
            }
        }

        let builds_before = self.graph_builds;
        let mut sync_failed_unproven = false;
        let exec_res: Result<(NarrowGraphHandle, Option<NarrowSplitTelemetry>)> = (|| {
            if let Some((ref proposal_named, ref verifiers)) = midpoint_verifiers {
                // Multi-verifier adaptive narrow split wave (`narrow-packed-proposal*`
                // -> `proposal_confidence` -> `SplitDepthController` -> `narrow-packed-verify*`).
                if bypass_midpoint {
                    if let Some(masks) = &mut self.packed_masks {
                        masks.publish_narrow(
                            &self.s,
                            self.stream,
                            &[],
                            proposal_named.graph.batch,
                            1,
                        )?;
                    }
                }
                let prop_exec = self.ensure_built(&proposal_named.name, false, None, None)?;
                let (prop_engram, prop_live) =
                    if self.engram_full() && self.engram_consumes(&proposal_named.name) {
                        let rows = self.narrow_proposal_engram_rows(
                            &proposal_named.name,
                            proposal_named.graph.packed,
                        );
                        (rows, rows)
                    } else {
                        (0, 0)
                    };
                let stage_us = u64::try_from(t_round.elapsed().as_micros()).unwrap_or(u64::MAX);
                let t_phase1 = Instant::now();
                let mut prop_ticket = self.launch_with_engram(
                    prop_exec,
                    &proposal_named.name,
                    seq,
                    prop_engram,
                    prop_live,
                )?;
                let is_leader = self.rank == 0;
                let capture = self.s.capture.is_some();
                let any_verify_engram =
                    self.engram_full() && verifiers.iter().any(|v| self.engram_consumes(&v.name));
                let conf_ahead = if is_leader {
                    self.enqueue_split_confidence_reads_rows(report.frame, feedback_confidence_rows)
                } else {
                    Ok(())
                };
                let skip_follower_sync = if sa_ctx.is_some() {
                    narrow_sa::narrow_sa_rank_skips_midpoint_sync(
                        is_leader,
                        true,
                        !owned_rows_meta.is_empty(),
                        bypass_masks,
                        capture,
                        prop_ticket.is_some(),
                        any_verify_engram,
                    )
                } else {
                    narrow_follower_skips_midpoint_sync(
                        is_leader,
                        bypass_masks,
                        capture,
                        prop_ticket.is_some(),
                        any_verify_engram,
                    )
                };
                let prop_shadow = if !skip_follower_sync {
                    self.enqueue_host_return_shadow_phase(
                        u64::try_from(trace_step.saturating_add(1)).unwrap_or(0),
                        0,
                    )
                } else {
                    false
                };
                // Overlap the prior round's deferred SSE detokenization and
                // background writer handoff inside Phase 1's GPU compute shadow
                // (deferred error check after stream_sync keeps #563/Engram safe).
                let handoff_res = self
                    .hand_off_narrow_publications_into(&mut epoch.deferred_retired_lanes, lives);
                if let Some(ctx) = sa_ctx {
                    if !owned_rows_meta.is_empty() {
                        self.pre_sync_narrow_sa_lanes(
                            cohort,
                            &cohort_live_idx,
                            lives,
                            &epoch.sharded_kv_lanes,
                            &stage_meta,
                            ctx,
                        );
                    }
                }
                if is_leader {
                    let single_stream =
                        conf_ahead.is_ok() && self.readback_stream != self.stream && !capture;
                    let t_sync = host_trace::armed().then(Instant::now);
                    let waited = self.wave_ahead.wait_behind(
                        single_stream,
                        || self.s.cuda.stream_sync(self.stream),
                        || self.s.cuda.stream_sync(self.readback_stream),
                    );
                    if let Some(t) = t_sync {
                        host_trace::note_sync(
                            u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                        );
                    }
                    self.wave_ahead.passed(waited.is_ok());
                    if waited.is_err() {
                        self.wave_ahead.leak_if_inflight();
                        sync_failed_unproven = true;
                    }
                    if prop_shadow {
                        self.finish_host_return_shadow();
                    }
                    if prop_ticket.is_some() {
                        let fin = self.finish_engram_after(waited);
                        drop(prop_ticket.take());
                        fin?;
                    } else {
                        waited?;
                    }
                    conf_ahead?;
                    handoff_res?;
                } else if !skip_follower_sync {
                    let t_sync = host_trace::armed().then(Instant::now);
                    let waited = self.s.cuda.stream_sync(self.stream);
                    if let Some(t) = t_sync {
                        host_trace::note_sync(
                            u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                        );
                    }
                    if waited.is_err() {
                        sync_failed_unproven = true;
                    }
                    if prop_shadow {
                        self.finish_host_return_shadow();
                    }
                    if prop_ticket.is_some() {
                        let fin = self.finish_engram_after(waited);
                        drop(prop_ticket.take());
                        fin?;
                    } else {
                        waited?;
                    }
                    handoff_res?;
                } else if let Err(err) = handoff_res {
                    self.drain_narrow_armed_proposal_ticket(prop_ticket);
                    return Err(err);
                }
                let draft_us = u64::try_from(t_phase1.elapsed().as_micros()).unwrap_or(u64::MAX);

                let t_mid = Instant::now();
                let first_draft_floor = narrow_first_draft_floor(&stage_meta);
                let reachable_verifiers = narrow_reachable_verifiers(verifiers, first_draft_floor);
                // Constrained DSML lanes never receive SA extensions and
                // `packed_grammar_drafts` only carries `D` proposal drafts per
                // row, so keep `narrow_common_mask_positions` strictly bounded
                // by `proposal_named.graph.width` (`D + 1`).
                let max_lane_ceiling = stage_meta
                    .iter()
                    .map(|d| d.desired_tokens.max(1))
                    .max()
                    .unwrap_or(1)
                    .min(proposal_named.graph.width);
                let early_cap = (!bypass_masks)
                    .then(|| {
                        narrow_common_mask_positions(
                            reachable_verifiers,
                            cohort.len(),
                            max_lane_ceiling,
                        )
                    })
                    .flatten();
                let early_mask_res = early_cap.map(|cap| {
                    self.packed_masks
                        .as_mut()
                        .context("masked narrow verifier has no packed plane")
                        .and_then(|masks| {
                            masks.publish_narrow(
                                &self.s,
                                self.stream,
                                cohort,
                                proposal_named.graph.batch,
                                cap,
                            )
                        })
                });
                let have_confidence = if is_leader {
                    match self.wave_ahead.read_confidence_into_buf_rows(
                        &self.s,
                        report.frame,
                        proposal_named.graph.drafts,
                        feedback_confidence_rows,
                    ) {
                        Ok(present) => present,
                        Err(error) => {
                            if self.trace_tokens {
                                serve_out!(
                                    "[mtp] narrow split confidence unavailable graph={} error={error:#}",
                                    proposal_named.name
                                );
                            }
                            false
                        }
                    }
                } else {
                    false
                };
                let (chosen_verify, leader_choice, effective_total_rows) = if let Some(ctx) = sa_ctx
                {
                    let owned_rows = match self.extract_narrow_sa_owned_rows(
                        cohort,
                        &cohort_live_idx,
                        lives,
                        &epoch.sharded_kv_lanes,
                        &stage_meta,
                        ctx,
                    ) {
                        Ok(rows) => rows,
                        Err(err) => {
                            self.drain_narrow_armed_proposal_ticket(prop_ticket);
                            return Err(err);
                        }
                    };
                    let (chosen, choice, decision) = match self.choose_and_agree_narrow_verifier_sa(
                        epoch,
                        proposal_named,
                        reachable_verifiers,
                        fallback_verify_named.graph.packed,
                        &stage_meta,
                        have_confidence,
                        ctx,
                        owned_rows,
                    ) {
                        Ok(triple) => triple,
                        Err(err) => {
                            self.drain_narrow_armed_proposal_ticket(prop_ticket);
                            return Err(err);
                        }
                    };
                    let rows = match self.upload_narrow_sa_phase2(
                        ctx,
                        &decision.batch,
                        &stage_meta,
                        &decision.sa_lens,
                        &decision.prefix_limits,
                        chosen,
                        cohort,
                        &cohort_live_idx,
                        lives,
                        &mut owned_rows_meta,
                    ) {
                        Ok(rows) => rows,
                        Err(err) => {
                            self.drain_narrow_armed_proposal_ticket(prop_ticket);
                            return Err(err);
                        }
                    };
                    (chosen, choice, rows)
                } else {
                    let (chosen, choice) = match self.choose_and_agree_narrow_verifier(
                        epoch,
                        proposal_named,
                        reachable_verifiers,
                        fallback_verify_named.graph.packed,
                        &stage_meta,
                        have_confidence,
                    ) {
                        Ok(pair) => pair,
                        Err(err) => {
                            self.drain_narrow_armed_proposal_ticket(prop_ticket);
                            return Err(err);
                        }
                    };
                    (chosen, choice, total_rows)
                };
                let mask_post_res = if let Some(res) = early_mask_res {
                    res
                } else if !bypass_masks {
                    let max_width = narrow_mask_positions(chosen_verify, cohort.len());
                    self.packed_masks
                        .as_mut()
                        .context("masked narrow verifier has no packed plane")
                        .and_then(|masks| {
                            masks.publish_narrow(
                                &self.s,
                                self.stream,
                                cohort,
                                chosen_verify.graph.batch,
                                max_width,
                            )
                        })
                } else {
                    Ok(())
                };
                if let Err(err) = mask_post_res {
                    self.drain_narrow_armed_proposal_ticket(prop_ticket);
                    return Err(err);
                }
                let mid_us = u64::try_from(t_mid.elapsed().as_micros()).unwrap_or(u64::MAX);

                let verify_exec = match self.ensure_built(&chosen_verify.name, false, None, None) {
                    Ok(exec) => exec,
                    Err(err) => {
                        self.drain_narrow_armed_proposal_ticket(prop_ticket);
                        return Err(err);
                    }
                };
                let (verify_engram_tokens, verify_engram_live) =
                    if self.engram_full() && self.engram_consumes(&chosen_verify.name) {
                        match self.engram_rows_for(&chosen_verify.name) {
                            Ok(rows) => (rows, rows.min(effective_total_rows)),
                            Err(err) => {
                                self.drain_narrow_armed_proposal_ticket(prop_ticket);
                                return Err(err);
                            }
                        }
                    } else {
                        (0, 0)
                    };
                if prop_ticket.is_some() && verify_engram_tokens > 0 {
                    let t_sync = host_trace::armed().then(Instant::now);
                    let waited = self.s.cuda.stream_sync(self.stream);
                    if let Some(t) = t_sync {
                        host_trace::note_sync(
                            u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                        );
                    }
                    if waited.is_err() {
                        sync_failed_unproven = true;
                    }
                    let fin = self.finish_engram_after(waited);
                    drop(prop_ticket.take());
                    fin?;
                }
                let want_survival = is_leader && have_confidence && chosen_verify.graph.width > 1;
                let verify_us = match self.launch_and_sync_narrow_verify(
                    chosen_verify,
                    verify_exec,
                    seq,
                    verify_engram_tokens,
                    verify_engram_live,
                    prop_ticket,
                    report.frame,
                    owned_completion_rows,
                    want_survival.then_some(feedback_survival_rows),
                    None,
                    cohort.len(),
                    trace_step,
                ) {
                    Ok(us) => us,
                    Err((err, unproven)) => {
                        sync_failed_unproven |= unproven;
                        return Err(err);
                    }
                };
                let reason = leader_choice.map_or(SplitVerifyReason::WorldElected, |c| c.reason);
                let telemetry = NarrowSplitTelemetry {
                    batch: chosen_verify.graph.batch,
                    packed: chosen_verify.graph.packed,
                    draft_us,
                    mid_us,
                    verify_us,
                    stage_us,
                    steady: self.graph_builds == builds_before,
                    chained: false,
                    have_confidence,
                    proposal_name: if self.trace_tokens {
                        proposal_named.name.clone()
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
                let chosen_handle = verifiers
                    .ref_by_packed(chosen_verify.graph.packed)
                    .map(NarrowGraphHandle::Indexed)
                    .unwrap_or_else(|| NarrowGraphHandle::Owned(Box::new(chosen_verify.clone())));
                Ok((chosen_handle, Some(telemetry)))
            } else if let Some(prop) = proposal_graph {
                if bypass_chain {
                    // Single-verifier / non-adaptive unmasked split: chain
                    // Phase 1 + Phase 2 back-to-back with zero midpoint sync,
                    // overlapped async Phase-2 readbacks, and timeline telemetry.
                    struct LiveChainedNarrowOps<'a> {
                        serving: &'a mut Serving,
                        deferred_retired: &'a mut Vec<u64>,
                        lives: &'a mut [Live],
                        handoff_res: Result<()>,
                        seq: i64,
                        fallback_batch: usize,
                        report_frame: usize,
                        owned_completion_rows: Option<crate::session::CompletionRows>,
                        verify_graph: ember_core::mtp::SpecGraph,
                        verify_name: &'a str,
                        cohort_len: usize,
                        trace_step: i64,
                        launch_events: Option<(crate::serve::DenseEvent, crate::serve::DenseEvent)>,
                        gate_ns: u64,
                        events_ok: bool,
                        verify_ahead_ok: bool,
                        host_return_shadow: bool,
                        sync_failed_unproven: bool,
                    }
                    impl LiveChainedNarrowOps<'_> {
                        fn post_verify_launch(&mut self) {
                            self.serving.timeline_launch.set(None);
                            self.gate_ns = self.serving.timeline_gate_ns.get();
                            self.events_ok = self.serving.timeline_events_ok.get();
                            self.verify_ahead_ok = match self.owned_completion_rows {
                                Some(rows) => self
                                    .serving
                                    .enqueue_split_verify_reads(self.report_frame, rows, false)
                                    .is_ok(),
                                None => false,
                            };
                            self.host_return_shadow = self.serving.enqueue_host_return_shadow(
                                u64::try_from(self.trace_step.saturating_add(1)).unwrap_or(0),
                            );
                        }
                    }
                    impl NarrowSplitPhaseOps for LiveChainedNarrowOps<'_> {
                        type EngramTicket = Option<crate::engram_delivery::EngramTicketGuard>;

                        fn ensure_built(&mut self, name: &str) -> Result<u64> {
                            self.serving.ensure_built(name, false, None, None)
                        }

                        fn engram_extent(
                            &mut self,
                            name: &str,
                            live_cap: usize,
                        ) -> Result<(usize, usize)> {
                            if self.serving.engram_full() && self.serving.engram_consumes(name) {
                                let logical = ember_core::strip_logical_decode_graph_prefix(name);
                                let is_proposal = matches!(
                                    ember_core::mtp::SpecGraph::from_any_name(logical),
                                    Some((Some(ember_core::mtp::SplitPhase::Proposal), _))
                                );
                                let rows = if is_proposal {
                                    self.serving
                                        .narrow_proposal_engram_rows(name, self.fallback_batch)
                                } else {
                                    self.serving.engram_rows_for(name)?
                                };
                                Ok((rows, rows.min(live_cap)))
                            } else {
                                Ok((0, 0))
                            }
                        }

                        fn neutralize_masks(&mut self, batch: usize) -> Result<()> {
                            if let Some(masks) = &mut self.serving.packed_masks {
                                masks.publish_narrow(
                                    &self.serving.s,
                                    self.serving.stream,
                                    &[],
                                    batch,
                                    1,
                                )?;
                            }
                            Ok(())
                        }

                        fn launch_proposal(
                            &mut self,
                            exec: u64,
                            name: &str,
                            tokens: usize,
                            live: usize,
                        ) -> Result<Self::EngramTicket> {
                            self.serving
                                .launch_with_engram(exec, name, self.seq, tokens, live)
                        }

                        fn has_ticket(ticket: &Self::EngramTicket) -> bool {
                            ticket.is_some()
                        }

                        fn drain_armed_proposal_ticket(&mut self, ticket: Self::EngramTicket) {
                            self.serving.drain_narrow_armed_proposal_ticket(ticket);
                        }

                        fn launch_verify_plain(&mut self, exec: u64, name: &str) -> Result<()> {
                            self.launch_events = self.serving.arm_spec_launch_events();
                            let res = self.serving.launch(exec, name);
                            if res.is_ok() {
                                self.post_verify_launch();
                            } else {
                                self.serving.timeline_launch.set(None);
                                self.launch_events = None;
                            }
                            res
                        }

                        fn launch_verify_with_engram(
                            &mut self,
                            exec: u64,
                            name: &str,
                            tokens: usize,
                            live: usize,
                        ) -> Result<Self::EngramTicket> {
                            self.launch_events = self.serving.arm_spec_launch_events();
                            let res = self
                                .serving
                                .launch_with_engram(exec, name, self.seq, tokens, live);
                            if res.is_ok() {
                                self.post_verify_launch();
                            } else {
                                self.serving.timeline_launch.set(None);
                                self.launch_events = None;
                            }
                            res
                        }

                        fn sync_stream_and_finish_engram(
                            &mut self,
                            any_ticket: bool,
                        ) -> Result<()> {
                            let res = self.serving.hand_off_narrow_publications_into(
                                self.deferred_retired,
                                self.lives,
                            );
                            if self.handoff_res.is_ok() {
                                self.handoff_res = res;
                            }
                            let is_verify_sync = self.launch_events.is_some()
                                || self.verify_ahead_ok
                                || self.host_return_shadow;
                            let sync_res = if is_verify_sync && self.owned_completion_rows.is_some()
                            {
                                let single_stream = self.verify_ahead_ok
                                    && self.serving.readback_stream != self.serving.stream
                                    && self.serving.s.capture.is_none();
                                let t_sync = host_trace::armed().then(Instant::now);
                                let waited = self.serving.wave_ahead.wait_behind(
                                    single_stream,
                                    || self.serving.s.cuda.stream_sync(self.serving.stream),
                                    || {
                                        self.serving
                                            .s
                                            .cuda
                                            .stream_sync(self.serving.readback_stream)
                                    },
                                );
                                if let Some(t) = t_sync {
                                    host_trace::note_sync(
                                        u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                                    );
                                }
                                self.serving.wave_ahead.passed(waited.is_ok());
                                if waited.is_err() {
                                    self.serving.wave_ahead.leak_if_inflight();
                                }
                                waited
                            } else {
                                let t_sync = host_trace::armed().then(Instant::now);
                                let waited = self.serving.s.cuda.stream_sync(self.serving.stream);
                                if let Some(t) = t_sync {
                                    host_trace::note_sync(
                                        u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                                    );
                                }
                                waited
                            };
                            if self.host_return_shadow {
                                self.serving.finish_host_return_shadow();
                                self.host_return_shadow = false;
                            }
                            if sync_res.is_err() {
                                self.sync_failed_unproven = true;
                            }
                            let final_res = if any_ticket {
                                self.serving.finish_engram_after(sync_res)
                            } else {
                                sync_res
                            };
                            if final_res.is_ok() {
                                if let Some((begin, end)) = self.launch_events.take() {
                                    self.serving.close_spec_timeline(
                                        begin,
                                        end,
                                        self.gate_ns,
                                        self.events_ok,
                                        self.cohort_len.max(1),
                                        crate::serve::device_perf::Shape::named(
                                            self.verify_name,
                                            self.verify_graph,
                                        ),
                                    );
                                }
                            }
                            final_res
                        }
                    }

                    let mut ops = LiveChainedNarrowOps {
                        serving: self,
                        deferred_retired: &mut epoch.deferred_retired_lanes,
                        lives,
                        handoff_res: Ok(()),
                        seq,
                        fallback_batch: fallback_verify_named.graph.batch,
                        report_frame: report.frame,
                        owned_completion_rows,
                        verify_graph: fallback_verify_named.graph,
                        verify_name: &fallback_verify_named.name,
                        cohort_len: cohort.len(),
                        trace_step,
                        launch_events: None,
                        gate_ns: 0,
                        events_ok: false,
                        verify_ahead_ok: false,
                        host_return_shadow: false,
                        sync_failed_unproven: false,
                    };
                    let res = run_chained_narrow_split(
                        &mut ops,
                        prop,
                        &fallback_verify_named.name,
                        fallback_verify_named.graph.batch,
                        total_rows,
                    );
                    sync_failed_unproven |= ops.sync_failed_unproven;
                    res?;
                    ops.handoff_res?;
                    Ok((fallback_verify_named, None))
                } else {
                    // Single-verifier masked split: midpoint sync + coalesced
                    // narrow mask publish + Phase 2 verify with overlapped readback.
                    let prop_exec = self.ensure_built(prop, false, None, None)?;
                    let verify_exec =
                        self.ensure_built(&fallback_verify_named.name, false, None, None)?;
                    let (prop_engram, prop_live) = if self.engram_full()
                        && self.engram_consumes(prop)
                    {
                        let rows = self
                            .narrow_proposal_engram_rows(prop, fallback_verify_named.graph.batch);
                        (rows, rows)
                    } else {
                        (0, 0)
                    };
                    let verify_consumes_engram =
                        self.engram_full() && self.engram_consumes(&fallback_verify_named.name);
                    let mut prop_ticket =
                        self.launch_with_engram(prop_exec, prop, seq, prop_engram, prop_live)?;
                    let skip_single_sync = sa_ctx.is_some()
                        && narrow_sa::narrow_sa_rank_skips_midpoint_sync(
                            self.rank == 0,
                            false,
                            !owned_rows_meta.is_empty(),
                            bypass_masks,
                            self.s.capture.is_some(),
                            prop_ticket.is_some(),
                            verify_consumes_engram,
                        );
                    let prop_shadow = if !skip_single_sync {
                        self.enqueue_host_return_shadow_phase(
                            u64::try_from(trace_step.saturating_add(1)).unwrap_or(0),
                            0,
                        )
                    } else {
                        false
                    };
                    let handoff_res = self.hand_off_narrow_publications_into(
                        &mut epoch.deferred_retired_lanes,
                        lives,
                    );
                    if let Some(ctx) = sa_ctx {
                        if !owned_rows_meta.is_empty() {
                            self.pre_sync_narrow_sa_lanes(
                                cohort,
                                &cohort_live_idx,
                                lives,
                                &epoch.sharded_kv_lanes,
                                &stage_meta,
                                ctx,
                            );
                        }
                    }
                    if !skip_single_sync {
                        let t_sync = host_trace::armed().then(Instant::now);
                        let waited = self.s.cuda.stream_sync(self.stream);
                        if let Some(t) = t_sync {
                            host_trace::note_sync(
                                u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX),
                            );
                        }
                        if waited.is_err() {
                            sync_failed_unproven = true;
                        }
                        if prop_shadow {
                            self.finish_host_return_shadow();
                        }
                        if prop_ticket.is_some() {
                            let fin = self.finish_engram_after(waited);
                            drop(prop_ticket.take());
                            fin?;
                        } else {
                            waited?;
                        }
                        handoff_res?;
                    } else if let Err(err) = handoff_res {
                        self.drain_narrow_armed_proposal_ticket(prop_ticket);
                        return Err(err);
                    }
                    let effective_total_rows = if let Some(ctx) = sa_ctx {
                        let owned_rows = match self.extract_narrow_sa_owned_rows(
                            cohort,
                            &cohort_live_idx,
                            lives,
                            &epoch.sharded_kv_lanes,
                            &stage_meta,
                            ctx,
                        ) {
                            Ok(rows) => rows,
                            Err(err) => {
                                self.drain_narrow_armed_proposal_ticket(prop_ticket);
                                return Err(err);
                            }
                        };
                        let prop_width = ctx.prop_depth + 1;
                        let decision = match epoch.dual_mode.agree_narrow_sa_midpoint(
                            self.rank,
                            cohort.len(),
                            ctx.prop_depth,
                            ctx.sa_ext_d,
                            owned_rows,
                            |merged| {
                                let (lens, prefix_limits) = narrow_sa::with_narrow_base_ceilings(
                                    &stage_meta,
                                    prop_width,
                                    |base_ceilings| {
                                        self.mtp_split_depth.sa_tail.allocate_narrow_sa_plan(
                                            merged,
                                            base_ceilings,
                                            None,
                                            &fallback_verify_named,
                                            ctx.sa_ext_d,
                                            None,
                                            None,
                                        )
                                    },
                                );
                                Ok((fallback_verify_named.graph.packed, lens, prefix_limits))
                            },
                        ) {
                            Ok(d) => d,
                            Err(err) => {
                                self.drain_narrow_armed_proposal_ticket(prop_ticket);
                                return Err(err);
                            }
                        };
                        match self.upload_narrow_sa_phase2(
                            ctx,
                            &decision.batch,
                            &stage_meta,
                            &decision.sa_lens,
                            &decision.prefix_limits,
                            &fallback_verify_named,
                            cohort,
                            &cohort_live_idx,
                            lives,
                            &mut owned_rows_meta,
                        ) {
                            Ok(rows) => rows,
                            Err(err) => {
                                self.drain_narrow_armed_proposal_ticket(prop_ticket);
                                return Err(err);
                            }
                        }
                    } else {
                        total_rows
                    };
                    let mask_res = if !bypass_masks {
                        let max_width = narrow_mask_positions(&fallback_verify_named, cohort.len());
                        self.packed_masks
                            .as_mut()
                            .context("masked narrow verifier has no packed plane")
                            .and_then(|masks| {
                                masks.publish_narrow(
                                    &self.s,
                                    self.stream,
                                    cohort,
                                    fallback_verify_named.graph.batch,
                                    max_width,
                                )
                            })
                    } else if let Some(masks) = &mut self.packed_masks {
                        masks.publish_narrow(
                            &self.s,
                            self.stream,
                            &[],
                            fallback_verify_named.graph.batch,
                            1,
                        )
                    } else {
                        Ok(())
                    };
                    if let Err(err) = mask_res {
                        self.drain_narrow_armed_proposal_ticket(prop_ticket);
                        return Err(err);
                    }
                    let (verify_engram, verify_live) = if verify_consumes_engram {
                        match self.engram_rows_for(&fallback_verify_named.name) {
                            Ok(rows) => (rows, rows.min(effective_total_rows)),
                            Err(err) => {
                                self.drain_narrow_armed_proposal_ticket(prop_ticket);
                                return Err(err);
                            }
                        }
                    } else {
                        (0, 0)
                    };
                    if let Err((err, unproven)) = self.launch_and_sync_narrow_verify(
                        &fallback_verify_named,
                        verify_exec,
                        seq,
                        verify_engram,
                        verify_live,
                        prop_ticket,
                        report.frame,
                        owned_completion_rows,
                        None,
                        None,
                        cohort.len(),
                        trace_step,
                    ) {
                        sync_failed_unproven |= unproven;
                        return Err(err);
                    }
                    Ok((fallback_verify_named, None))
                }
            } else {
                // Width-1 narrow speculative graph (`narrow-speculative{B}x1`).
                let verify_exec =
                    self.ensure_built(&fallback_verify_named.name, false, None, None)?;
                let (verify_engram, verify_live) =
                    if self.engram_full() && self.engram_consumes(&fallback_verify_named.name) {
                        let rows = self.engram_rows_for(&fallback_verify_named.name)?;
                        (rows, rows.min(total_rows))
                    } else {
                        (0, 0)
                    };
                if let Err((err, unproven)) = self.launch_and_sync_narrow_verify(
                    &fallback_verify_named,
                    verify_exec,
                    seq,
                    verify_engram,
                    verify_live,
                    None,
                    report.frame,
                    owned_completion_rows,
                    None,
                    Some((&mut epoch.deferred_retired_lanes, lives)),
                    cohort.len(),
                    trace_step,
                ) {
                    sync_failed_unproven |= unproven;
                    return Err(err);
                }
                Ok((fallback_verify_named, None))
            }
        })();

        let (chosen_verify_named, split_telemetry) = match exec_res {
            Ok(out) => out,
            Err(err) => {
                self.wave_resident.invalidate();
                let mut sync_called = false;
                let mut sync_ok = false;
                if let Some(upload) = staged_upload.take() {
                    if sync_failed_unproven {
                        settle_staged_wave_upload(upload, false);
                    } else if drain_or_leak_staged_wave_upload(
                        upload,
                        super::shutdown::requested(),
                        || {
                            sync_called = true;
                            sync_ok = self.s.cuda.stream_sync(self.stream).is_ok();
                            sync_ok
                        },
                    ) {
                        self.wave_upload.synced();
                    }
                }
                if sync_ok {
                    self.sa_upload.mark_synced();
                } else {
                    self.sa_upload.drain_or_leak_inflight(
                        sync_failed_unproven || sync_called || super::shutdown::requested(),
                    );
                }
                return Err(err);
            }
        };
        if let Some(upload) = staged_upload.take() {
            settle_staged_wave_upload(upload, true);
        }
        self.wave_upload.synced();
        self.sa_upload.mark_synced();
        self.wave_resident.commit_synced();
        for lane_id in seeded_pending_lanes {
            epoch.pending_seed_by_lane.remove(&lane_id);
        }

        // Decode committed completion records + pending words for owned lanes
        // from the overlapped `wave_ahead` pinned readback buffers, then defer
        // detokenizer/SSE/native-parser publication until AFTER `exchange_outcomes`
        // so peer ranks never stall at the lockstep barrier on another rank's
        // TCP/SSE/parser tail.
        let t_read = Instant::now();
        let page_tokens = self.page_tokens.max(1);
        let mut committed_indices: Vec<(usize, u64, bool)> =
            Vec::with_capacity(owned_rows_meta.len());
        if let Some(rows) = owned_completion_rows {
            let mut table_buf = std::mem::take(&mut epoch.narrow_read_table);
            let mut pending_buf = std::mem::take(&mut epoch.narrow_read_pending);
            let layout_res = self.read_narrow_owned_wave(
                report.frame,
                rows,
                &owned_rows_meta,
                &owned_slots,
                &mut table_buf,
                &mut pending_buf,
            );
            let layout = match layout_res {
                Ok(layout) => layout,
                Err(err) => {
                    epoch.narrow_read_table = table_buf;
                    epoch.narrow_read_pending = pending_buf;
                    return Err(err);
                }
            };
            let decode_res = (|| -> Result<()> {
                for (idx, meta) in owned_rows_meta.iter().enumerate() {
                    let lane = &mut lives[meta.live_idx];
                    let Some(mut sidecar) = lane.mtp.take() else {
                        continue;
                    };
                    let before_consumed = sidecar.lane.consumed;
                    let before_generated = sidecar.lane.generated;
                    let before_blocks = before_consumed / page_tokens;
                    let record = ember_core::completion::read_record(
                        &table_buf,
                        &layout,
                        report.frame,
                        meta.slot,
                    )
                    .map_err(|fault| {
                        anyhow::anyhow!(
                            "reading narrow {} completion record for slot {}: {fault}",
                            chosen_verify_named.name,
                            meta.slot
                        )
                    })?;
                    let pending_word = crate::session::landed_or_unsampled(pending_buf[idx]);
                    // Bind the executed ABI-6 verifier's declared draft-cursor lag
                    // (`Some(0)` on ABI-6) before commit so the first post-prefill
                    // narrow speculative round never trips `RoundFault::DraftCursor`.
                    chosen_verify_named.apply_commit_lag(&mut sidecar.limits);
                    let commit_graph = if let Some(ctx) = sa_ctx {
                        chosen_verify_named
                            .graph
                            .with_sa_extension_depth(ctx.sa_ext_d)
                    } else {
                        chosen_verify_named.graph
                    };
                    let commit_res = if let Some(ref mut grammar) = lane.grammar {
                        let mut step_fn = |tok: u32| -> Result<bool> {
                            grammar
                                .advance(&[tok])
                                .map_err(|e| anyhow::anyhow!("{e}"))?;
                            if grammar.complete {
                                Ok(true)
                            } else {
                                if !grammar.launch_mask().iter().any(|&word| word != 0) {
                                    anyhow::bail!(
                                        "grammar returned an all-zero Tokens row instead of Complete"
                                    );
                                }
                                Ok(false)
                            }
                        };
                        sidecar.commit_with_grammar_flag(
                            &commit_graph,
                            meta.width,
                            &record,
                            pending_word,
                            Some(&mut step_fn),
                        )
                    } else {
                        sidecar
                            .commit_plain_typed(&commit_graph, meta.width, &record, pending_word)
                            .map_err(anyhow::Error::from)
                    };
                    let outcome = match commit_res {
                        Ok(outcome) => outcome,
                        Err(err) => {
                            let proposal = midpoint_verifiers
                                .as_ref()
                                .map(|(p, _)| p.name.as_str())
                                .or(proposal_graph);
                            let sa_offers = self.mtp_split_depth.sa_tail.pending_lane_offers(
                                Some(meta.sub_row),
                                meta.slot,
                                u64::try_from(meta.generation).unwrap_or(0),
                            );
                            let narrow_slot = epoch
                                .narrow_slots_by_lane
                                .get(&meta.lane_id)
                                .copied()
                                .unwrap_or(meta.slot);
                            let fault_ctx = narrow_fault::NarrowSpecFaultContext {
                                graph: &chosen_verify_named.name,
                                proposal_graph: proposal,
                                cohort_len: cohort.len(),
                                meta,
                                narrow_slot,
                                before_consumed,
                                before_generated,
                                sa_ext_d: sa_ctx.map(|c| c.sa_ext_d),
                                sa_offers,
                                bypass_midpoint,
                                sharded_kv: epoch.sharded_kv_lanes.contains_key(&meta.lane_id),
                                record: &record,
                                pending_word,
                            };
                            let refused = self.isolate_narrow_spec_lane_fault(
                                epoch, lane, sidecar, &fault_ctx, err,
                            );
                            my_outcomes.push(refused);
                            continue;
                        }
                    };
                    let rejected = outcome.publish.device_emitted > outcome.publish.accepted;
                    let spec_offered = crate::mtp_serve::survival_extent(
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        rejected,
                    );
                    let spec_accepted = outcome.publish.accepted;
                    let generated_after = u32::try_from(sidecar.lane.generated).unwrap_or(u32::MAX);
                    sidecar.observe_round(
                        outcome.publish.offered,
                        outcome.publish.accepted,
                        rejected,
                        generated_after,
                        None,
                    );
                    let after_consumed = sidecar.lane.consumed;
                    let new_pending = sidecar.lane.pending;
                    lane.mtp = Some(sidecar);
                    if lane.sink.owes_publication() {
                        self.settle_owed_publication(lane)?;
                    }
                    let prev_gen = lane.generated;
                    let out_before = lane.out.len();
                    commit_mtp_outcome(
                        lane,
                        &outcome,
                        trace_step,
                        &chosen_verify_named.name,
                        self.trace_tokens,
                    )?;
                    if lane.out.len() > out_before {
                        let out_after = lane.out.len();
                        let mode = if epoch.sharded_kv_lanes.contains_key(&meta.lane_id) {
                            crate::dogfood::ProvenanceMode::Cp4ShardedSplit
                        } else {
                            crate::dogfood::ProvenanceMode::NarrowSplit
                        };
                        let sa_offers = self.mtp_split_depth.sa_tail.pending_lane_offers(
                            Some(meta.sub_row),
                            meta.slot,
                            u64::try_from(meta.generation).unwrap_or(0),
                        );
                        if let Some(native) = lane.native.as_mut() {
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
                    self.metrics
                        .phase
                        .live_tokens()
                        .record_decode(lane.generated.saturating_sub(prev_gen) as u64);
                    let after_blocks = after_consumed / page_tokens;
                    let newly_completed_blocks =
                        epoch.digests.newly_completed_lane_blocks_with_salt(
                            meta.lane_id,
                            &lane.ids,
                            &lane.out,
                            before_blocks,
                            after_blocks,
                            page_tokens,
                            lane.cache_salt,
                        );
                    my_outcomes.push(NarrowStepOutcome {
                        lane_id: meta.lane_id,
                        accepted_tokens: after_consumed.saturating_sub(before_consumed),
                        new_pending_token: new_pending,
                        finished: lane.done,
                        newly_completed_blocks,
                        spec_offered,
                        spec_accepted,
                    });
                    if let Some(g) = lane.grammar.as_ref() {
                        my_masks.push((meta.lane_id, Some(Arc::<[u32]>::from(g.launch_mask()))));
                    }
                    committed_indices.push((meta.live_idx, meta.lane_id, lane.done));
                }
                Ok(())
            })();
            epoch.narrow_read_table = table_buf;
            epoch.narrow_read_pending = pending_buf;
            decode_res?;
        }
        self.observe_narrow_sa_commit(&owned_rows_meta, &my_outcomes, lives);
        append_deferred_retired_outcomes(&mut epoch.deferred_retired_lanes, &mut my_outcomes);

        let batch = epoch.dual_mode.exchange_outcomes(
            self.rank,
            DualModeOutcomeReport {
                rank: self.rank,
                outcomes: my_outcomes,
                grammar_masks: my_masks,
                max_submission: self.submission,
            },
        )?;
        self.submission = self.submission.max(batch.max_submission);
        let read_us = u64::try_from(t_read.elapsed().as_micros()).unwrap_or(u64::MAX);
        if let Some(ref telemetry) = split_telemetry {
            let have_survival = self.rank == 0
                && telemetry.have_confidence
                && chosen_verify_named.graph.width > 1
                && self
                    .wave_ahead
                    .read_survival_into_buf_rows(&self.s, report.frame, feedback_survival_rows)
                    .unwrap_or(false);
            let survival_buf = have_survival.then(|| self.wave_ahead.take_survival_matrix());
            self.observe_narrow_split_commit(
                epoch,
                telemetry,
                cohort,
                &stage_meta,
                &batch.outcomes,
                read_us,
                survival_buf.as_ref(),
            );
            if let Some(buf) = survival_buf {
                self.wave_ahead.restore_matrices(None, Some(buf));
            }
        }
        self.apply_mirror_outcomes(epoch, &batch);
        let round_wall_us = u64::try_from(t_round.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.record_pending_perf(round_wall_us);
        if self.rank == 0 {
            let round_emitted: usize = batch.outcomes.iter().map(|o| o.accepted_tokens).sum();
            if round_emitted > 0 {
                let g = chosen_verify_named.graph;
                let probe = split_telemetry
                    .as_ref()
                    .is_some_and(|t| matches!(t.reason, SplitVerifyReason::CostCalibration));
                self.note_planner_summary_spec(
                    g.batch,
                    g.width,
                    g.packed,
                    round_emitted,
                    probe,
                    crate::serve::device_perf::ShapeFamily::of_graph(&chosen_verify_named.name),
                );
            }
        }

        // Defer continuing plain streaming lanes (`owe_publication`) so SSE
        // rendering + background writer handoff overlap inside the next round's
        // GPU launch shadow (TP4 parity); finalize non-deferrable/done lanes
        // inline after draining any earlier batched frames.
        let t_publish = host_trace::armed().then(Instant::now);
        self.defer_or_publish_narrow_round(epoch, lives, &committed_indices)?;
        let publish_us = t_publish.map_or(0u64, |t| {
            u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX)
        });
        if host_trace::armed() {
            let wall = u64::try_from(t_round.elapsed().as_micros()).unwrap_or(u64::MAX);
            let (publication_us, sink_us) = host_trace::publication_totals();
            host_trace::record_wall(
                RoundSample {
                    rank: self.rank,
                    lanes: cohort.len(),
                    sync_us: host_trace::sync_totals(),
                    read_us,
                    commit_us: publish_us,
                    publication_us,
                    sink_us,
                    ..RoundSample::default()
                },
                wall,
            );
        }
        if lives.iter().any(|l| l.done) {
            let mut finished_lanes = Vec::new();
            let mut kept_lanes = Vec::with_capacity(lives.len());
            for lane in std::mem::take(lives) {
                if lane.done {
                    finished_lanes.push(lane);
                } else {
                    kept_lanes.push(lane);
                }
            }
            self.settle_finished_lanes(finished_lanes, &mut kept_lanes, first_error);
            *lives = kept_lanes;
        }
        Ok(())
    }

    fn drain_narrow_armed_proposal_ticket(
        &mut self,
        mut ticket: Option<crate::engram_delivery::EngramTicketGuard>,
    ) {
        if ticket.is_some() {
            let drained = if super::shutdown::requested() {
                Err(super::shutdown::error())
            } else {
                self.s.cuda.stream_sync(self.stream)
            };
            let _ = self.finish_engram_after(drained);
            drop(ticket.take());
        }
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn run_narrow_spec_step_sim(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        proposal_graph: Option<&str>,
        verify_graph: &str,
        midpoint_verifiers: Option<&(SpecGraphRef, SpecGraphSlice)>,
        cohort: &[NarrowCohortSlot],
        trace_step: i64,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        let mut my_outcomes = Vec::new();
        let mut my_masks = Vec::new();

        crate::serve::sim4::sleep_decode(cohort.len());
        if let Some(prop) = proposal_graph {
            self.launch(0, prop)?;
        }

        let (stage_lanes_owned, _, _) =
            self.collect_narrow_cohort_stage_data(epoch, lives, cohort)?;
        let stage_meta: Vec<NarrowStageMeta> = stage_lanes_owned
            .iter()
            .map(|r| NarrowStageMeta {
                narrow_slot: r.narrow_slot,
                generation: r.generation,
                desired_tokens: r.desired_tokens,
            })
            .collect();
        let fallback_named = self
            .narrow_verify_named(verify_graph, cohort.len())
            .unwrap_or_else(|_| {
                let tail = ember_core::strip_logical_decode_graph_prefix(verify_graph);
                let sg = ember_core::mtp::SplitSpecGraph::from_name(tail)
                    .map(|s| s.graph)
                    .or_else(|| ember_core::mtp::SpecGraph::from_name(tail))
                    .unwrap_or(ember_core::mtp::SpecGraph {
                        batch: cohort.len().max(1),
                        width: 8,
                        drafts: 7,
                        packed: cohort.len().max(1) * 8,
                    });
                NarrowGraphHandle::Owned(Box::new(NamedSpecGraph {
                    name: verify_graph.to_string(),
                    graph: sg,
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                }))
            });

        let (verify_named, sim_telemetry) =
            if let Some((proposal_named, verifiers)) = midpoint_verifiers {
                let first_draft_floor = narrow_first_draft_floor(&stage_meta);
                let reachable_verifiers = narrow_reachable_verifiers(verifiers, first_draft_floor);
                let conf_matrix = self.wave_ahead.confidence_buf_ref();
                let have_confidence = self.rank == 0
                    && !stage_meta.is_empty()
                    && (0..stage_meta.len())
                        .all(|r| conf_matrix.row(r).is_some_and(|row| !row.is_empty()));
                let (chosen, leader_choice) = self.choose_and_agree_narrow_verifier(
                    epoch,
                    proposal_named,
                    reachable_verifiers,
                    fallback_named.graph.packed,
                    &stage_meta,
                    have_confidence,
                )?;
                let reason = leader_choice.map_or(SplitVerifyReason::WorldElected, |c| c.reason);
                // Deterministic synthetic timings proportional to `packed` so
                // CPU multi-rank tests can exercise online calibration and
                // Dinkelbach narrowing end-to-end.
                let verify_us = 3_500u64.saturating_add((chosen.graph.packed as u64) * 120);
                let telemetry = NarrowSplitTelemetry {
                    batch: chosen.graph.batch,
                    packed: chosen.graph.packed,
                    draft_us: 1_000,
                    mid_us: 50,
                    verify_us,
                    stage_us: 25,
                    steady: true,
                    chained: false,
                    have_confidence,
                    proposal_name: proposal_named.name.clone(),
                    verify_name: chosen.name.clone(),
                    reason,
                };
                let chosen_handle = verifiers
                    .ref_by_packed(chosen.graph.packed)
                    .map(NarrowGraphHandle::Indexed)
                    .unwrap_or_else(|| NarrowGraphHandle::Owned(Box::new(chosen.clone())));
                (chosen_handle, Some(telemetry))
            } else {
                (fallback_named, None)
            };

        let my_ids: BTreeSet<u64> = cohort
            .iter()
            .filter(|c| c.owner_rank == self.rank)
            .map(|c| c.lane_id)
            .collect();
        let mut owned_ready: Vec<Live> = Vec::new();
        let mut others: Vec<Live> = Vec::new();
        for lane in std::mem::take(lives) {
            let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
            if !lane.done && my_ids.contains(&lid) && lane.mtp.is_some() {
                owned_ready.push(lane);
            } else {
                others.push(lane);
            }
        }
        owned_ready.sort_by_key(|l| l.slot);
        if owned_ready.is_empty() {
            self.launch(0, &verify_named.name)?;
            *lives = others;
        } else {
            let before_consumed: Vec<(u64, usize)> = owned_ready
                .iter()
                .map(|l| {
                    (
                        dual_mode_lane_id(self.rank, l.lane_uid),
                        l.mtp.as_ref().map_or(0, |s| s.lane.consumed),
                    )
                })
                .collect();
            let lengths: Vec<Option<usize>> = owned_ready
                .iter()
                .map(|l| {
                    let lid = dual_mode_lane_id(self.rank, l.lane_uid);
                    cohort
                        .iter()
                        .find(|c| c.lane_id == lid)
                        .map(|c| c.desired_tokens.max(1))
                })
                .collect();
            let submitted: Vec<usize> = (0..owned_ready.len()).collect();
            let total_rows: usize = lengths.iter().flatten().sum();
            let plan = crate::mtp_serve::RoundPlan {
                named: (*verify_named).clone(),
                lengths,
                submitted,
                total_rows,
                width_reason: None,
                probe: false,
                ledger_decision: None,
            };
            let finished = self.replay_dp_ep_spec_round(&mut owned_ready, trace_step, &plan)?;
            let page_tokens = self.page_tokens.max(1);
            for lane in owned_ready.iter().chain(finished.iter()) {
                let lid = dual_mode_lane_id(self.rank, lane.lane_uid);
                let prev = before_consumed
                    .iter()
                    .find(|(id, _)| *id == lid)
                    .map_or(0, |(_, c)| *c);
                let now = lane.mtp.as_ref().map_or(prev, |s| s.lane.consumed);
                let pending = lane.mtp.as_ref().and_then(|s| s.lane.pending);
                let (spec_offered, spec_accepted) = lane.mtp.as_ref().map_or((0, 0), |s| {
                    if !s.acceptance.prior && s.acceptance.offered > 0 {
                        (
                            s.acceptance.offered as usize,
                            s.acceptance.accepted as usize,
                        )
                    } else {
                        (0, 0)
                    }
                });
                let newly_completed_blocks = epoch.digests.newly_completed_lane_blocks_with_salt(
                    lid,
                    &lane.ids,
                    &lane.out,
                    prev / page_tokens,
                    now / page_tokens,
                    page_tokens,
                    lane.cache_salt,
                );
                my_outcomes.push(NarrowStepOutcome {
                    lane_id: lid,
                    accepted_tokens: now.saturating_sub(prev),
                    new_pending_token: pending,
                    finished: lane.done,
                    newly_completed_blocks,
                    spec_offered,
                    spec_accepted,
                });
                if let Some(g) = lane.grammar.as_ref() {
                    my_masks.push((lid, Some(Arc::<[u32]>::from(g.launch_mask()))));
                }
            }
            for done_lane in finished {
                if let Some(held) = self.finish_lane(done_lane, first_error) {
                    owned_ready.push(held);
                }
            }
            owned_ready.extend(others);
            *lives = owned_ready;
        }
        for item in cohort {
            epoch.pending_seed_by_lane.remove(&item.lane_id);
        }
        let batch = epoch.dual_mode.exchange_outcomes(
            self.rank,
            DualModeOutcomeReport {
                rank: self.rank,
                outcomes: my_outcomes,
                grammar_masks: my_masks,
                max_submission: self.submission,
            },
        )?;
        self.submission = self.submission.max(batch.max_submission);
        if let Some(ref telemetry) = sim_telemetry {
            self.observe_narrow_split_commit(
                epoch,
                telemetry,
                cohort,
                &stage_meta,
                &batch.outcomes,
                20,
                None,
            );
        }
        self.apply_mirror_outcomes(epoch, &batch);
        Ok(())
    }
}

#[cfg(test)]
mod narrow_split_tests {
    use super::*;
    use crate::dual_mode::runtime::DualModeWorldState;
    use crate::dual_mode::DualModePolicy;
    use anyhow::bail;
    use ember_core::mtp::SpecGraph;

    fn mk_verify(batch: usize, packed: usize) -> NamedSpecGraph {
        NamedSpecGraph {
            name: format!("narrow-packed-verify{batch}x8-drafts7-tokens{packed}"),
            graph: SpecGraph {
                batch,
                width: 8,
                drafts: 7,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 1,
            draft_cursor_lag: Some(0),
        }
    }

    #[test]
    fn common_mask_positions_overlaps_b8_to_b24_and_clamps_b1_to_b6() {
        // B=1 (P=2/4/8): P=2 clamps to 2 < 8 -> defer until midpoint agreement.
        let b1 = [mk_verify(1, 2), mk_verify(1, 4), mk_verify(1, 8)];
        assert_eq!(narrow_common_mask_positions(&b1, 1, 8), None);
        assert_eq!(narrow_mask_positions(&b1[0], 1), 2);
        assert_eq!(narrow_mask_positions(&b1[1], 1), 4);
        assert_eq!(narrow_mask_positions(&b1[2], 1), 8);
        // If every lane has ceiling <= 2, even B=1 can overlap early!
        assert_eq!(narrow_common_mask_positions(&b1, 1, 2), Some(2));

        // B=4 (P=8/16/32): P=8 clamps to 8 - 3 = 5 < 8 -> defer.
        let b4 = [mk_verify(4, 8), mk_verify(4, 16), mk_verify(4, 32)];
        assert_eq!(narrow_common_mask_positions(&b4, 4, 8), None);
        assert_eq!(narrow_mask_positions(&b4[0], 4), 5);
        assert_eq!(narrow_mask_positions(&b4[1], 4), 8);

        // B=8 (P=16/32/64): 16 - 7 = 9 >= 8 -> all rungs need full 8 positions -> early overlap!
        let b8 = [mk_verify(8, 16), mk_verify(8, 32), mk_verify(8, 64)];
        assert_eq!(narrow_common_mask_positions(&b8, 8, 8), Some(8));

        // B=16 (P=32/64/128): 32 - 15 = 17 >= 8 -> early overlap!
        let b16 = [mk_verify(16, 32), mk_verify(16, 64), mk_verify(16, 128)];
        assert_eq!(narrow_common_mask_positions(&b16, 16, 8), Some(8));

        // B=24 (P=48/96/128): 48 - 23 = 25 >= 8 -> early overlap!
        let b24 = [mk_verify(24, 48), mk_verify(24, 96), mk_verify(24, 128)];
        assert_eq!(narrow_common_mask_positions(&b24, 24, 8), Some(8));
    }

    #[test]
    fn follower_midpoint_sync_skip_respects_leader_mask_capture_and_dual_engram_gates() {
        assert!(!narrow_follower_skips_midpoint_sync(
            true, true, false, false, false
        ));
        assert!(narrow_follower_skips_midpoint_sync(
            false, true, false, false, false
        ));
        assert!(narrow_follower_skips_midpoint_sync(
            false, true, false, true, false
        ));
        assert!(narrow_follower_skips_midpoint_sync(
            false, true, false, false, true
        ));
        assert!(!narrow_follower_skips_midpoint_sync(
            false, false, false, false, false
        ));
        assert!(!narrow_follower_skips_midpoint_sync(
            false, true, true, false, false
        ));
        assert!(!narrow_follower_skips_midpoint_sync(
            false, true, false, true, true
        ));
    }

    #[test]
    fn chained_narrow_split_protects_armed_proposal_engram_ticket_on_verify_launch_failure() {
        #[derive(Default)]
        struct FakeOps {
            prop_engram: usize,
            verify_engram: usize,
            fail_verify_plain: bool,
            fail_build_verify: bool,
            events: Vec<String>,
        }
        impl NarrowSplitPhaseOps for FakeOps {
            type EngramTicket = bool;

            fn ensure_built(&mut self, name: &str) -> Result<u64> {
                self.events.push(format!("build:{name}"));
                if self.fail_build_verify && name.contains("verify") {
                    bail!("injected verify build failure");
                }
                Ok(if name.contains("proposal") { 1 } else { 2 })
            }

            fn engram_extent(&mut self, name: &str, live_cap: usize) -> Result<(usize, usize)> {
                let rows = if name.contains("proposal") {
                    self.prop_engram
                } else {
                    self.verify_engram
                };
                self.events
                    .push(format!("engram:{name}:{rows}:{}", rows.min(live_cap)));
                Ok((rows, rows.min(live_cap)))
            }

            fn neutralize_masks(&mut self, batch: usize) -> Result<()> {
                self.events.push(format!("neutral:{batch}"));
                Ok(())
            }

            fn launch_proposal(
                &mut self,
                _exec: u64,
                name: &str,
                tokens: usize,
                live: usize,
            ) -> Result<Self::EngramTicket> {
                self.events.push(format!("prop:{name}:{tokens}:{live}"));
                Ok(tokens > 0)
            }

            fn has_ticket(ticket: &Self::EngramTicket) -> bool {
                *ticket
            }

            fn drain_armed_proposal_ticket(&mut self, ticket: Self::EngramTicket) {
                self.events.push(format!("drain_prop_ticket:{ticket}"));
            }

            fn launch_verify_plain(&mut self, _exec: u64, name: &str) -> Result<()> {
                self.events.push(format!("verify_plain:{name}"));
                if self.fail_verify_plain {
                    bail!("injected verify launch failure");
                }
                Ok(())
            }

            fn launch_verify_with_engram(
                &mut self,
                _exec: u64,
                name: &str,
                tokens: usize,
                live: usize,
            ) -> Result<Self::EngramTicket> {
                self.events
                    .push(format!("verify_engram:{name}:{tokens}:{live}"));
                Ok(tokens > 0)
            }

            fn sync_stream_and_finish_engram(&mut self, any_ticket: bool) -> Result<()> {
                self.events.push(format!("sync:{any_ticket}"));
                Ok(())
            }
        }

        // 1. Armed Phase-1 Engram + Phase-2 Engram=0: uses `launch_verify_plain`
        //    (never `launch_with_engram` / `delivery.abort()`), and drains the
        //    armed proposal ticket cleanly on verify failure.
        let mut ops = FakeOps {
            prop_engram: 32,
            verify_engram: 0,
            fail_verify_plain: true,
            ..Default::default()
        };
        let err = run_chained_narrow_split(
            &mut ops,
            "narrow-packed-proposal4x8-drafts7",
            "narrow-packed-verify4x8-drafts7-tokens32",
            4,
            16,
        )
        .expect_err("injected verify failure must propagate");
        assert!(format!("{err:#}").contains("injected verify launch failure"));
        assert_eq!(
            ops.events,
            vec![
                "neutral:4",
                "build:narrow-packed-proposal4x8-drafts7",
                "engram:narrow-packed-proposal4x8-drafts7:32:32",
                "build:narrow-packed-verify4x8-drafts7-tokens32",
                "engram:narrow-packed-verify4x8-drafts7-tokens32:0:0",
                "prop:narrow-packed-proposal4x8-drafts7:32:32",
                "verify_plain:narrow-packed-verify4x8-drafts7-tokens32",
                "drain_prop_ticket:true",
            ]
        );

        // 2. Both phases consume Engram: drains proposal before launching verify,
        //    and clamps `verify_live` to `min(rows, total_rows)`.
        let mut both = FakeOps {
            prop_engram: 32,
            verify_engram: 32,
            ..Default::default()
        };
        run_chained_narrow_split(
            &mut both,
            "narrow-packed-proposal4x8-drafts7",
            "narrow-packed-verify4x8-drafts7-tokens32",
            4,
            12,
        )
        .expect("dual-engram split must serialize cleanly");
        assert_eq!(
            both.events,
            vec![
                "neutral:4",
                "build:narrow-packed-proposal4x8-drafts7",
                "engram:narrow-packed-proposal4x8-drafts7:32:32",
                "build:narrow-packed-verify4x8-drafts7-tokens32",
                "engram:narrow-packed-verify4x8-drafts7-tokens32:32:12",
                "prop:narrow-packed-proposal4x8-drafts7:32:32",
                "sync:true",
                "verify_engram:narrow-packed-verify4x8-drafts7-tokens32:32:12",
                "sync:true",
            ]
        );

        // 3. Build failure on verify stops before launching proposal.
        let mut build_fail = FakeOps {
            fail_build_verify: true,
            ..Default::default()
        };
        assert!(run_chained_narrow_split(
            &mut build_fail,
            "narrow-packed-proposal4x8-drafts7",
            "narrow-packed-verify4x8-drafts7-tokens32",
            4,
            12,
        )
        .is_err());
        assert!(!build_fail.events.iter().any(|e| e.starts_with("prop:")));
    }

    #[test]
    fn narrow_split_verify_board_agrees_across_four_ranks_and_isolates_timings() {
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 24,
        )));
        let agreed: Vec<usize> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|r| {
                    let dm = Arc::clone(&dm);
                    scope.spawn(move || {
                        dm.agree_narrow_split_verify(r, (r == 0).then_some(64))
                            .expect("agree narrow split verify")
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(agreed, vec![64, 64, 64, 64]);

        // Narrow SplitDepthController learns independently of Wide's controller.
        let before = dm.narrow_split_estimated_total_us(16, 64);
        dm.observe_narrow_split_round(16, 64, 900, 40, 4_200, 30, true, 48, &[]);
        let after = dm.narrow_split_estimated_total_us(16, 64);
        assert!(
            (after - (900.0 + 40.0 + 4_200.0 + 30.0)).abs() < 1e-3 && (before - after).abs() > 100.0,
            "narrow split timing model should update from observed narrow round: before={before}, after={after}"
        );
    }

    #[test]
    fn narrow_split_depth_controller_narrows_c16_modal_p61_to_p64_and_is_strictly_causal() {
        let dm = DualModeWorldState::new(DualModePolicy::for_narrow_lanes(4, 24));
        let v32 = mk_verify(16, 32);
        let v64 = mk_verify(16, 64);
        let v128 = mk_verify(16, 128);
        let cands = [&v32, &v64, &v128];

        // Calibrate all three C16 narrow verifier rungs (`SPLIT_COST_PROBE_SAMPLES` steady samples each).
        for _ in 0..4 {
            dm.observe_narrow_split_round(16, 32, 1_000, 60, 4_200, 40, true, 30, &[]);
            dm.observe_narrow_split_round(16, 64, 1_000, 60, 6_000, 40, true, 56, &[]);
            dm.observe_narrow_split_round(16, 128, 1_000, 60, 10_500, 40, true, 64, &[]);
        }

        // Modal C16 workload (~3.8 tokens/lane -> ~61 rows): high confidence on D0..D2, low past D3.
        let modal_conf = [0.95f32, 0.90, 0.80, 0.10, 0.05, 0.02, 0.01];
        let modal_lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 100 + slot as i64,
                ceiling: 8,
                confidence: &modal_conf,
            })
            .collect();
        let choice_modal = dm.choose_narrow_split_verify(16, &modal_lanes, &cands);
        assert_eq!(
            choice_modal.packed, 64,
            "modal C16 confidence must narrow from P=128 to P=64: {choice_modal:?}"
        );
        assert_eq!(choice_modal.reason, SplitVerifyReason::Dinkelbach);

        // Strict filtration causality (`F_{P=64}`): mutating deeper un-admitted confidences D4..D6
        // must NOT change the stopping decision at P=64!
        let perturbed_conf = [0.95f32, 0.90, 0.80, 0.10, 0.99, 0.99, 0.99];
        let perturbed_lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 100 + slot as i64,
                ceiling: 8,
                confidence: &perturbed_conf,
            })
            .collect();
        let choice_perturbed = dm.choose_narrow_split_verify(16, &perturbed_lanes, &cands);
        assert_eq!(
            choice_perturbed.packed, 64,
            "causal stopping at P=64 must ignore un-admitted deeper confidences D4..D6: {choice_perturbed:?}"
        );

        // High-confidence C16 wave (near-greedy copy / high draft survival across D0..D6)
        // must still upgrade to P=128 when marginal tokens beat extra verify time.
        let high_conf = [0.99f32, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93];
        let high_lanes: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|slot| SplitLaneInput {
                slot,
                generation: 200 + slot as i64,
                ceiling: 8,
                confidence: &high_conf,
            })
            .collect();
        let choice_high = dm.choose_narrow_split_verify(16, &high_lanes, &cands);
        assert_eq!(
            choice_high.packed, 128,
            "high-confidence C16 wave must keep P=128: {choice_high:?}"
        );
    }

    #[test]
    fn narrow_verify_apply_commit_lag_prevents_first_post_prefill_draft_cursor_fault() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &world,
        );
        serving
            .contracts
            .model
            .graphs
            .push(ember_core::GraphContract {
                name: "narrow-packed-verify4x8-drafts7-tokens16".to_string(),
                kind: crate::contract_stage::kind::SPECULATIVE,
                state_rows_per_request: 1,
                draft_cursor_lag: Some(0),
                pending_token: None,
                inputs: Vec::new(),
            });
        let named = serving
            .narrow_verify_named("narrow-packed-verify4x8-drafts7-tokens16", 4)
            .expect("resolve narrow verify");
        assert_eq!(named.draft_cursor_lag, Some(0));

        // Fresh post-prefill sidecar carries admission-derived lag_tokens = Some(1).
        let make_sidecar = || crate::mtp_serve::ServingLane {
            lane: ember_core::mtp::Lane::from_planning_state(
                77,
                300,
                300,
                0,
                0,
                Some(42),
                None,
                false,
                Vec::new(),
                Some(10),
            ),
            limits: ember_core::mtp::Limits {
                max_new_tokens: 64,
                context_tokens: 4096,
                eos_ids: vec![1],
                eos: ember_core::mtp::EosPolicy::new(false, 0),
                lag_tokens: Some(1),
                vocab: 129_280,
            },
            host_stop: false,
            host_stopped: false,
            skipped: 0,
            force_width_one: false,
            ledger_committed: false,
            acceptance: Default::default(),
            forecast: Default::default(),
            survival: Default::default(),
        };
        let record = ember_core::mtp::Record {
            generation: 77,
            sequence: 11,
            consumed: 304,
            generated: 4,
            sampled: 99,
            status: 1,
            error: 0,
            width: 8,
            offered: 7,
            accepted: 3,
            emitted: 4,
            copy_mask: 0,
            draft_cursor: 304,
            tokens: ember_core::mtp::padded_tokens(8, &[42, 55, 66, 99]),
        };

        // Without `apply_commit_lag`, ABI-6 `draft_cursor == consumed` fails with `DraftCursor`.
        let mut unfixed = make_sidecar();
        assert!(matches!(
            unfixed.commit_plain_typed(&named.graph, 8, &record, 99),
            Err(ember_core::mtp::RoundFault::DraftCursor {
                record: 304,
                expected: 303
            })
        ));

        // With `named.apply_commit_lag(&mut sidecar.limits)`, the exact same first round commits!
        let mut fixed = make_sidecar();
        named.apply_commit_lag(&mut fixed.limits);
        let outcome = fixed
            .commit_plain_typed(&named.graph, 8, &record, 99)
            .expect("apply_commit_lag must allow first post-prefill ABI-6 narrow commit");
        assert_eq!(outcome.publish.published, vec![42, 55, 66, 99]);
    }

    #[test]
    fn narrow_owned_rows_skips_pure_follower_and_spans_only_owned_slots() {
        let make_sidecar = |gen: i64| crate::mtp_serve::ServingLane {
            lane: ember_core::mtp::Lane::from_planning_state(
                gen,
                16,
                16,
                0,
                0,
                Some(42),
                None,
                false,
                Vec::new(),
                Some(3),
            ),
            limits: ember_core::mtp::Limits {
                max_new_tokens: 32,
                context_tokens: 4096,
                eos_ids: vec![1],
                eos: ember_core::mtp::EosPolicy::new(false, 0),
                lag_tokens: Some(0),
                vocab: 129_280,
            },
            host_stop: false,
            host_stopped: false,
            skipped: 0,
            force_width_one: false,
            ledger_committed: false,
            acceptance: Default::default(),
            forecast: Default::default(),
            survival: Default::default(),
        };

        let (c0, _cl0) = crate::serve::tests::deferred_pair();
        let mut l0 = crate::serve::tests::test_live(c0);
        l0.slot = 1;
        l0.lane_uid = 10;
        l0.resume.generation = 10;
        l0.mtp = Some(make_sidecar(10));

        let (c1, _cl1) = crate::serve::tests::deferred_pair();
        let mut l1 = crate::serve::tests::test_live(c1);
        l1.slot = 5;
        l1.lane_uid = 11;
        l1.resume.generation = 11;
        l1.mtp = Some(make_sidecar(11));

        let lives_r0 = vec![l0, l1];
        let cohort = vec![
            NarrowCohortSlot {
                lane_id: dual_mode_lane_id(0, 10),
                owner_rank: 0,
                narrow_slot: 1,
                desired_tokens: 8,
                width_one: false,
                mask: None,
            },
            NarrowCohortSlot {
                lane_id: dual_mode_lane_id(2, 20),
                owner_rank: 2,
                narrow_slot: 3,
                desired_tokens: 8,
                width_one: false,
                mask: None,
            },
            NarrowCohortSlot {
                lane_id: dual_mode_lane_id(0, 11),
                owner_rank: 0,
                narrow_slot: 5,
                desired_tokens: 4,
                width_one: false,
                mask: None,
            },
        ];

        // Owner rank 0 targets only slots [1, 5] (`CompletionRows` = 1..6), skipping peer slot 3.
        let (rows0, slots0, comp0, idx0) = collect_narrow_owned_rows(0, &cohort, &lives_r0);
        assert_eq!(rows0.len(), 2);
        assert_eq!(slots0, vec![1, 5]);
        assert!(comp0.is_some());
        assert_eq!(idx0, vec![Some(0), None, Some(1)]);
        assert_eq!(rows0[0].slot, 1);
        assert_eq!(rows0[0].width, 8);
        assert_eq!(rows0[1].slot, 5);
        assert_eq!(rows0[1].width, 4);

        // Pure-follower rank 1 owns zero cohort slots -> `None` (0 completion/pending D2H DMAs!).
        let (rows1, slots1, comp1, idx1) = collect_narrow_owned_rows(1, &cohort, &[]);
        assert!(rows1.is_empty());
        assert!(slots1.is_empty());
        assert!(comp1.is_none());
        assert_eq!(idx1, vec![None, None, None]);
    }

    #[test]
    fn deferred_retired_lanes_propagates_post_barrier_hangup_to_peer_mirrors() {
        let mut deferred = vec![101u64, 202u64];
        let mut outcomes = vec![NarrowStepOutcome {
            lane_id: 101,
            accepted_tokens: 2,
            new_pending_token: None,
            finished: true,
            newly_completed_blocks: Vec::new(),
            spec_offered: 2,
            spec_accepted: 2,
        }];
        append_deferred_retired_outcomes(&mut deferred, &mut outcomes);
        assert!(deferred.is_empty());
        assert_eq!(outcomes.len(), 2, "must deduplicate 101 and append 202");
        assert_eq!(outcomes[1].lane_id, 202);
        assert!(outcomes[1].finished);
        assert_eq!(outcomes[1].accepted_tokens, 0);
    }

    #[test]
    fn narrow_resident_elision_keeps_pending_seed_and_seq_non_elidable() {
        use crate::serve::mtp::wave_upload::is_resident_eligible;

        // Hot narrow staging buffers elided on steady rounds by `wave_resident`:
        for buf in [
            "page_tables",
            "draft_page_tables",
            "row_slot_ids",
            "row_generations",
            "live_rows",
            "sample_enabled",
            "speculative_prefix_limits",
            "sampling_grammar_mask",
            "request_state_rows",
        ] {
            assert!(
                is_resident_eligible(buf),
                "narrow hot buffer {buf} must be resident-elidable"
            );
        }
        // Per-round / one-shot mutable buffers that MUST NEVER be elided:
        for buf in [
            "submission_sequence",
            "frame_index",
            "request_pending_token",
            "query_lengths",
        ] {
            assert!(
                !is_resident_eligible(buf),
                "mutable narrow buffer {buf} must never be resident-elided"
            );
        }
    }

    #[test]
    fn narrow_spec_wave_sequence_advances_past_trailing_snapshot_last_sequence() {
        // Reproduces the U245 C1 wave-2 abort (`david/ember#998` c102904):
        // `narrow-terminal_prefill*` launched at `cohort_seq = 60` (`self.submission = 60`),
        // `finish_packed_lane_post_launch` stamped the trailing prompt-end `snapshot*`
        // rung at `sequence = 61`, and `install_mtp_prefill` recorded
        // `sidecar.lane.last_sequence = Some(61)` without bumping `self.submission`.
        // Blind `self.submission + 1` staged `61`, tripping
        // `submission sequence 61 did not advance past 61`; `narrow_spec_wave_sequence`
        // must stage `62 > 61` (and match `submission + 1` on follower ranks with no owned rows).
        let owned = vec![NarrowOwnedRow {
            sub_row: 0,
            live_idx: 0,
            lane_id: 1,
            slot: 0,
            width: 8,
            generation: 2,
            last_sequence: Some(61),
        }];
        assert_eq!(narrow_spec_wave_sequence(60, &owned), 62);
        assert_eq!(narrow_spec_wave_sequence(61, &owned), 62);
        assert_eq!(narrow_spec_wave_sequence(65, &owned), 66);
        assert_eq!(narrow_spec_wave_sequence(60, &[]), 61);

        // Multi-lane cohort: advances strictly past the highest owned `last_sequence`.
        let multi = vec![
            NarrowOwnedRow {
                sub_row: 0,
                live_idx: 0,
                lane_id: 1,
                slot: 0,
                width: 8,
                generation: 2,
                last_sequence: Some(58),
            },
            NarrowOwnedRow {
                sub_row: 1,
                live_idx: 1,
                lane_id: 2,
                slot: 1,
                width: 8,
                generation: 3,
                last_sequence: Some(74),
            },
        ];
        assert_eq!(narrow_spec_wave_sequence(60, &multi), 75);
    }

    #[test]
    fn narrow_first_draft_floor_prunes_degenerate_b_plus_1_and_unlocks_early_dsml_mask_overlap() {
        let mk_verifiers = |batch: usize, packeds: &[usize]| -> Vec<NamedSpecGraph> {
            packeds
                .iter()
                .map(|&packed| NamedSpecGraph {
                    name: format!("narrow-packed-verify{batch}x8-drafts7-tokens{packed}"),
                    graph: ember_core::mtp::SpecGraph {
                        batch,
                        width: 8,
                        drafts: 7,
                        packed,
                    },
                    device_prefix: true,
                    draft_bindings: false,
                    state_rows_per_request: 8,
                    draft_cursor_lag: None,
                })
                .collect()
        };
        let mk_meta = |n: usize, desired_tokens: usize| -> Vec<NarrowStageMeta> {
            (0..n)
                .map(|slot| NarrowStageMeta {
                    narrow_slot: slot,
                    generation: 1,
                    desired_tokens,
                })
                .collect()
        };

        // B = 1 (`[2, 4, 8]`): `floor = 2`, all 3 rungs kept (C1 adaptivity preserved).
        let v1 = mk_verifiers(1, &[2, 4, 8]);
        let r1 = narrow_reachable_verifiers(&v1, narrow_first_draft_floor(&mk_meta(1, 8)));
        assert_eq!(
            r1.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
            vec![2, 4, 8]
        );
        assert_eq!(narrow_common_mask_positions(r1, 1, 8), None);

        // B = 2 (`[3, 7, 16]`): `floor = 4` prunes degenerate `P = 3`, keeps `[7, 16]`.
        let v2 = mk_verifiers(2, &[3, 7, 16]);
        let r2 = narrow_reachable_verifiers(&v2, narrow_first_draft_floor(&mk_meta(2, 8)));
        assert_eq!(
            r2.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
            vec![7, 16]
        );
        assert_eq!(
            narrow_common_mask_positions(r2, 2, 8),
            None,
            "B=2 P=7 clamps mask depth to 6 < 8 and must still wait for midpoint"
        );

        // N32/P256 steady C4..C32 ladders: raw `P_min = B + 1` previously returned
        // `None` (0% mask overlap); pruning below `first_draft_floor = 2*B` unlocks
        // `Some(8)` pre-barrier parallel DSML mask publishing at every batch!
        let n32_ladders: &[(usize, &[usize], &[usize])] = &[
            (4, &[5, 13, 32], &[13, 32]),
            (6, &[7, 18, 48], &[18, 48]),
            (8, &[9, 24, 64], &[24, 64]),
            (12, &[13, 35, 96], &[35, 96]),
            (16, &[17, 47, 128], &[47, 128]),
            (24, &[25, 69, 115, 192], &[69, 115, 192]),
            (32, &[33, 55, 92, 153, 256], &[92, 153, 256]),
        ];
        for &(batch, raw_p, expected_p) in n32_ladders {
            let verifiers = mk_verifiers(batch, raw_p);
            assert_eq!(
                narrow_common_mask_positions(&verifiers, batch, 8),
                None,
                "unpruned B={batch} ladder had P_min=B+1 blocking early mask overlap"
            );
            let floor = narrow_first_draft_floor(&mk_meta(batch, 8));
            assert_eq!(floor, 2 * batch);
            let reachable = narrow_reachable_verifiers(&verifiers, floor);
            assert_eq!(
                reachable.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
                expected_p,
                "B={batch} reachable rungs mismatch"
            );
            assert_eq!(
                narrow_common_mask_positions(reachable, batch, 8),
                Some(8),
                "B={batch} must unlock pre-barrier early DSML mask overlap (cap=8)"
            );
        }

        // Budget-end wave (`desired_tokens == 1` on all lanes): `floor = B`, so
        // `P = B + 1` remains reachable for `CeilingCap` to pick the cheapest rung.
        let v8 = mk_verifiers(8, &[9, 24, 64]);
        let end_floor = narrow_first_draft_floor(&mk_meta(8, 1));
        assert_eq!(end_floor, 8);
        let r8_end = narrow_reachable_verifiers(&v8, end_floor);
        assert_eq!(
            r8_end.iter().map(|v| v.graph.packed).collect::<Vec<_>>(),
            vec![9, 24, 64]
        );
    }

    #[test]
    fn choose_and_agree_narrow_verifier_clamps_pruned_fallback_packed_to_reachable_verifiers() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1]).expect("2-rank world");
        let dm = Arc::new(crate::dual_mode::runtime::DualModeWorldState::new(
            crate::dual_mode::DualModePolicy::for_narrow_lanes(2, 16),
        ));
        let proposal = crate::mtp_serve::NamedSpecGraph {
            name: "narrow-propose8x8".to_string(),
            graph: ember_core::mtp::SpecGraph {
                batch: 8,
                width: 8,
                drafts: 7,
                packed: 64,
            },
            draft_bindings: false,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            device_prefix: true,
        };
        let verifiers: Vec<crate::mtp_serve::NamedSpecGraph> = [24usize, 64]
            .into_iter()
            .map(|packed| crate::mtp_serve::NamedSpecGraph {
                name: format!("narrow-packed-verify8x8-drafts7-tokens{packed}"),
                graph: ember_core::mtp::SpecGraph {
                    batch: 8,
                    width: 8,
                    drafts: 7,
                    packed,
                },
                draft_bindings: false,
                state_rows_per_request: 1,
                draft_cursor_lag: None,
                device_prefix: true,
            })
            .collect();
        let meta = vec![NarrowStageMeta {
            narrow_slot: 0,
            generation: 1,
            desired_tokens: 8,
        }];

        let chosen_packed: Vec<usize> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2usize)
                .map(|rank| {
                    let world = Arc::clone(&world);
                    let dm = Arc::clone(&dm);
                    let proposal = &proposal;
                    let verifiers = &verifiers;
                    let meta = &meta;
                    scope.spawn(move || {
                        let s = crate::serve::sim4::sim::sim_serving(
                            &crate::serve::sim4::sim::SimConfig::default(),
                            rank,
                            &world,
                        );
                        let epoch = DualModeEpochState::new(
                            dm,
                            crate::dual_mode::live::NarrowGraphMenu::default(),
                        );
                        // Fallback packed=9 was pruned below `first_draft_floor=16`, so
                        // `verifiers` only contains `[24, 64]`. With `have_confidence=false`,
                        // leader must clamp fallback onto `24` instead of broadcasting `9`!
                        let (chosen, choice) = s
                            .choose_and_agree_narrow_verifier(
                                &epoch, proposal, verifiers, 9, meta, false,
                            )
                            .expect("fallback packed must clamp onto reachable verifiers");
                        assert!(choice.is_none());
                        chosen.graph.packed
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(chosen_packed, vec![24, 24]);
    }

    fn build_narrow_benchmark_fixture(
        batch: usize,
    ) -> (
        crate::contract_stage::PackageContracts,
        ember_core::LoadPlan,
        String,
    ) {
        let graph = format!("narrow-packed-proposal{batch}x8-drafts7");
        let (mut pkg, mut plan) = crate::contract_spec::measured_packed_gb202(&[graph.as_str()]);
        let cap = 64u64;
        plan.concurrency = cap;
        let mut alloc_offsets: std::collections::HashMap<String, u64> =
            std::collections::HashMap::new();
        for buf in &mut plan.buffers {
            if let Some(first) = buf.shape.first_mut() {
                if *first < cap && *first > 1 {
                    let scale = cap.div_ceil(*first);
                    *first = cap;
                    buf.capacity = buf.capacity.saturating_mul(scale);
                }
            }
            if buf.name == "page_tables" {
                buf.shape = vec![cap, 256];
                buf.capacity = cap * 256 * 4;
            }
            if let Some(ref alloc) = buf.device {
                let off = alloc_offsets.entry(alloc.clone()).or_insert(0);
                buf.offset = Some(*off);
                *off += (buf.capacity + 255) & !255;
            }
        }
        for alloc in &mut plan.allocations {
            let needed = alloc_offsets.get(&alloc.name).copied().unwrap_or(0);
            if alloc.size < needed {
                alloc.size = needed;
            }
        }
        // Add `sampling_grammar_mask` matching DSV41 129,280 vocab (4,040 u32 words/slot).
        let mask_words = 4040u64;
        let mask_bytes = cap * mask_words * 4;
        let backing = plan.allocations[0].name.clone();
        let mask_off = (plan.allocations[0].size + 255) & !255;
        plan.allocations[0].size = mask_off + mask_bytes;
        plan.buffers.push(ember_core::plan::BufferBinding {
            name: "sampling_grammar_mask".to_string(),
            capacity: mask_bytes,
            dtype: "uint32".to_string(),
            shape: vec![cap, mask_words],
            device: Some(backing),
            offset: Some(mask_off),
            arena_selector: None,
        });
        let template = pkg
            .model
            .graphs
            .iter()
            .find(|g| g.name == graph)
            .unwrap()
            .clone();
        // Pad catalog to 235 graphs BEFORE target graph so linear scan sees realistic N32/P256 depth.
        let mut padded = Vec::with_capacity(235);
        for i in 0..234 {
            let mut dummy = template.clone();
            dummy.name = format!("dummy-graph-{i}");
            padded.push(dummy);
        }
        let mut target = template;
        if !target
            .inputs
            .iter()
            .any(|i| i.name == "sampling_grammar_mask")
        {
            target.inputs.push(ember_core::contract::ContractInput {
                name: "sampling_grammar_mask".to_string(),
                source: 29,
                indexing: 3,
                value_offset: 0,
                padding: -1,
                tensor: None,
            });
        }
        padded.push(target);
        pkg.model.graphs = padded;
        (pkg, plan, graph)
    }

    fn build_narrow_cohort_fixture(
        batch: usize,
        s: &mut Serving,
        epoch: &mut DualModeEpochState,
    ) -> (Vec<Live>, Vec<std::net::TcpStream>, Vec<NarrowCohortSlot>) {
        let owned_count = batch / 4;
        let mut lives: Vec<Live> = Vec::with_capacity(owned_count);
        let mut clients = Vec::with_capacity(owned_count);
        let mut cohort: Vec<NarrowCohortSlot> = Vec::with_capacity(batch);
        for slot in 0..batch {
            let owner_rank = slot % 4;
            let uid = 100 + slot as u64;
            let lid = dual_mode_lane_id(owner_rank, uid);
            let pages: Vec<i32> = (0..180).map(|p| (slot * 200 + p) as i32).collect();
            cohort.push(NarrowCohortSlot {
                lane_id: lid,
                owner_rank,
                narrow_slot: slot,
                desired_tokens: 8,
                width_one: false,
                mask: None,
            });
            if owner_rank == s.rank {
                let (conn, client) = crate::serve::tests::deferred_pair();
                clients.push(client);
                let mut live = crate::serve::tests::test_live(conn);
                live.slot = slot as i64;
                live.lane_uid = uid;
                live.ids = Arc::new(vec![1u32; 23_040]);
                live.pages = pages;
                live.resume.generation = 1;
                live.mtp = Some(crate::mtp_serve::ServingLane {
                    lane: ember_core::mtp::Lane::from_planning_state(
                        1,
                        23_040,
                        23_040,
                        0,
                        0,
                        Some(42),
                        None,
                        false,
                        Vec::new(),
                        Some(1),
                    ),
                    limits: ember_core::mtp::Limits {
                        max_new_tokens: 512,
                        context_tokens: 65_536,
                        eos_ids: vec![1],
                        eos: ember_core::mtp::EosPolicy::new(false, 0),
                        lag_tokens: Some(0),
                        vocab: 129_280,
                    },
                    host_stop: false,
                    host_stopped: false,
                    skipped: 0,
                    force_width_one: false,
                    ledger_committed: false,
                    acceptance: Default::default(),
                    survival: Default::default(),
                    forecast: Default::default(),
                });
                epoch.enrolled_lanes.insert(lid);
                epoch.mirrored_lanes.insert(lid);
                epoch.narrow_slots_by_lane.insert(lid, slot);
                lives.push(live);
            } else {
                epoch.mirrors.insert(
                    lid,
                    crate::serve::dp_ep_wave::dual_mode_step::LiveMirror {
                        state_slot: slot as i64 * 8,
                        generation: 1,
                        ids: Arc::new(vec![1u32; 23_040]),
                        sampling: ember_core::stage::Sampling::default(),
                        budget: 512,
                        eos_count: 1,
                        consumed_tokens: 23_040,
                        pending_token: 42,
                        pages,
                        page_leases: Vec::new(),
                        pinned_blocks: Vec::new(),
                        prompt_blocks: Arc::from([]),
                        block_digests: Vec::new(),
                        grammar_mask: None,
                    },
                );
            }
        }
        (lives, clients, cohort)
    }

    #[test]
    fn stage_narrow_spec_wave_compiled_and_direct_pack_match_speculative_batch_parity() {
        for &batch in &[4usize, 32usize] {
            let (pkg, plan, graph) = build_narrow_benchmark_fixture(batch);
            let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
            let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
                4, 32,
            )));
            let mut s = crate::serve::sim4::sim::sim_serving(
                &crate::serve::sim4::sim::SimConfig {
                    page_tokens: 128,
                    ..Default::default()
                },
                0,
                &world,
            );
            s.contracts = pkg;
            s.plan_override = Some(plan);
            s.wave_resident = crate::serve::mtp::wave_upload::WaveResident::new(true);
            let mut epoch = DualModeEpochState::new(
                Arc::clone(&dm),
                crate::dual_mode::live::NarrowGraphMenu::default(),
            );
            let (mut lives, _clients, cohort) =
                build_narrow_cohort_fixture(batch, &mut s, &mut epoch);
            let (_, _, _, cohort_live_idx) = collect_narrow_owned_rows(0, &cohort, &lives);

            for round in 0..3i64 {
                if round == 2 {
                    lives[0].pages.push(999);
                }
                let seq = 50 + round;
                let (got_frame, got_report, _, _, got_meta, got_seeded, got_rows) = s
                    .stage_narrow_spec_wave(
                        &epoch,
                        &lives,
                        &cohort,
                        &cohort_live_idx,
                        &graph,
                        8,
                        seq,
                        None,
                    )
                    .expect("compiled narrow staging");
                assert!(got_seeded.is_empty());
                assert_eq!(got_meta.len(), batch);
                assert_eq!(got_rows, batch * 8);

                // Reference: baseline uncompiled `speculative_batch`.
                let load_plan = s.plan_override.as_ref().unwrap();
                let mut ref_lanes = Vec::with_capacity(batch);
                for (row, item) in cohort.iter().enumerate() {
                    if item.owner_rank == 0 {
                        let lane = &lives[cohort_live_idx[row].unwrap()];
                        ref_lanes.push(crate::contract_stage::SpecStageLane {
                            row,
                            slot: item.narrow_slot as i64,
                            state_slot: crate::contract_stage::speculative_state_slot(
                                item.narrow_slot as i64,
                                8,
                            ),
                            generation: lane.resume.generation,
                            consumed: 23_040,
                            length: 8,
                            pending: 42,
                            pages: lane.pages.as_slice(),
                            seed: lane.sampling.seed,
                            top_k: lane.sampling.top_k,
                            eos_count: lane_device_eos_count(lane, s.eos.len()).min(s.eos.len()),
                        });
                    } else {
                        let m = epoch.mirrors.get(&item.lane_id).unwrap();
                        ref_lanes.push(crate::contract_stage::SpecStageLane {
                            row,
                            slot: item.narrow_slot as i64,
                            state_slot: crate::contract_stage::speculative_state_slot(
                                item.narrow_slot as i64,
                                8,
                            ),
                            generation: m.generation,
                            consumed: m.consumed_tokens as i64,
                            length: 8,
                            pending: m.pending_token,
                            pages: m.pages.as_slice(),
                            seed: m.sampling.seed,
                            top_k: m.sampling.top_k,
                            eos_count: m.eos_count.min(s.eos.len()),
                        });
                    }
                }
                let (ref_frame, ref_report) = crate::contract_stage::speculative_batch(
                    &s.contracts,
                    load_plan,
                    &graph,
                    &ref_lanes,
                    seq,
                    512,
                    &lives[0].sampling,
                    &s.eos,
                    8,
                )
                .expect("baseline speculative_batch");
                assert_eq!(got_report.graph, ref_report.graph);
                assert_eq!(got_report.bytes, ref_report.bytes);
                assert_eq!(got_report.frame, ref_report.frame);
                assert_eq!(
                    got_frame.writes, ref_frame.writes,
                    "C{batch} round {round}: compiled narrow stage frame writes must match speculative_batch byte-for-byte"
                );
            }
            // Confirm `wide_stage.spec_stage` cached the `narrow-packed-proposal*` graph!
            let load_plan = s.plan_override.as_ref().unwrap();
            assert!(
                s.wide_stage
                    .spec_stage(&s.contracts, load_plan, &graph)
                    .is_some(),
                "CompiledSpecCache must cache narrow-prefixed speculative graph {graph}"
            );
        }
    }

    #[test]
    fn narrow_prune_retired_dual_mode_lanes_fast_path_and_retirement_clear_mask_cache() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1]).unwrap();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            2, 8,
        )));
        let s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &world,
        );
        let mut epoch = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );
        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut live = crate::serve::tests::test_live(conn);
        live.lane_uid = 7;
        live.slot = 0;
        let lid = dual_mode_lane_id(0, 7);
        epoch.enrolled_lanes.insert(lid);
        epoch.mirrored_lanes.insert(lid);
        epoch.narrow_slots_by_lane.insert(lid, 0);
        epoch.narrow_mask_cache.insert(lid, (0, 1, 0, None));
        let mut lives = vec![live];

        // Steady fast path: zero retired lanes, cache entry preserved.
        assert!(s
            .prune_retired_dual_mode_lanes(&mut epoch, &lives)
            .is_empty());
        assert!(epoch.narrow_mask_cache.contains_key(&lid));

        // When lane completes/exits, slow path retires `lid` and clears `narrow_mask_cache`.
        lives[0].done = true;
        let retired = s.prune_retired_dual_mode_lanes(&mut epoch, &lives);
        assert_eq!(retired, vec![lid]);
        assert!(!epoch.enrolled_lanes.contains(&lid));
        assert!(!epoch.narrow_mask_cache.contains_key(&lid));
    }

    #[test]
    #[ignore]
    fn bench_narrow_c4_c32_hot_path() {
        use std::hint::black_box;
        use std::time::Instant;

        for &batch in &[4usize, 32usize] {
            let (pkg, plan, graph) = build_narrow_benchmark_fixture(batch);
            let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
            let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
                4, 32,
            )));
            let mut s = crate::serve::sim4::sim::sim_serving(
                &crate::serve::sim4::sim::SimConfig {
                    page_tokens: 128,
                    ..Default::default()
                },
                0,
                &world,
            );
            s.contracts = pkg;
            s.plan_override = Some(plan);
            s.wave_resident = crate::serve::mtp::wave_upload::WaveResident::new(true);
            let mut epoch = DualModeEpochState::new(
                Arc::clone(&dm),
                crate::dual_mode::live::NarrowGraphMenu::default(),
            );
            let (mut lives, _clients, cohort) =
                build_narrow_cohort_fixture(batch, &mut s, &mut epoch);
            let (_, _, _, cohort_live_idx) = collect_narrow_owned_rows(0, &cohort, &lives);

            // Warmup compiled cache and direct-pack resident shadow.
            let _ = s
                .stage_narrow_spec_wave(
                    &epoch,
                    &lives,
                    &cohort,
                    &cohort_live_idx,
                    &graph,
                    8,
                    10,
                    None,
                )
                .expect("warmup compiled stage");

            // Prepare steady direct-pack arena + resident shadow (exact production CUDA steady state).
            let load_plan = s.plan_override.as_ref().unwrap().clone();
            let graph_idx = s
                .contracts
                .model
                .graphs
                .iter()
                .position(|g| g.name == graph)
                .unwrap();
            let contract = s.contracts.model.graphs[graph_idx].clone();
            let logical = ember_core::strip_narrow_graph_prefix(&graph).unwrap_or(&graph);
            let (_, spec) = ember_core::mtp::SpecGraph::from_any_name(logical).unwrap();
            let compiled = ember_core::stage_contract::CompiledGraphStage::compile(
                &contract,
                &load_plan,
                Some(&s.contracts.model.cache),
            );
            let mut direct_upload = crate::serve::mtp::wave_upload::WaveUpload::default();
            let mut direct_resident = crate::serve::mtp::wave_upload::WaveResident::new(true);
            let mut spec_lanes_buf: Vec<crate::contract_stage::SpecStageLane<'_>> =
                Vec::with_capacity(batch);
            for (row, (item, &live_idx_opt)) in
                cohort.iter().zip(cohort_live_idx.iter()).enumerate()
            {
                if item.owner_rank == 0 {
                    let lane = &lives[live_idx_opt.unwrap()];
                    spec_lanes_buf.push(crate::contract_stage::SpecStageLane {
                        row,
                        slot: item.narrow_slot as i64,
                        state_slot: crate::contract_stage::speculative_state_slot(
                            item.narrow_slot as i64,
                            8,
                        ),
                        generation: lane.resume.generation,
                        consumed: 23_040,
                        length: 8,
                        pending: 42,
                        pages: lane.pages.as_slice(),
                        seed: lane.sampling.seed,
                        top_k: lane.sampling.top_k,
                        eos_count: 0,
                    });
                } else {
                    let m = epoch.mirrors.get(&item.lane_id).unwrap();
                    spec_lanes_buf.push(crate::contract_stage::SpecStageLane {
                        row,
                        slot: item.narrow_slot as i64,
                        state_slot: crate::contract_stage::speculative_state_slot(
                            item.narrow_slot as i64,
                            8,
                        ),
                        generation: m.generation,
                        consumed: m.consumed_tokens as i64,
                        length: 8,
                        pending: m.pending_token,
                        pages: m.pages.as_slice(),
                        seed: m.sampling.seed,
                        top_k: m.sampling.top_k,
                        eos_count: 0,
                    });
                }
            }
            let sampling = ember_core::stage::Sampling::default();
            // Warmup direct-pack once to prime resident shadow.
            {
                let wave = crate::contract_spec::SpecWaveInputs {
                    graph: &graph,
                    lanes: &spec_lanes_buf,
                    seq: 11,
                    budget: 512,
                    sampling: &sampling,
                    execution_rows: 8,
                };
                let _ = direct_upload
                    .pack_speculative_wave_compiled(
                        &compiled,
                        &contract,
                        spec,
                        &s.contracts,
                        &load_plan,
                        &wave,
                        &s.eos,
                        &direct_resident,
                        false,
                    )
                    .unwrap()
                    .expect("direct pack warmup");
                direct_resident.commit_synced();
                direct_upload.synced();
            }

            let iters = 400usize;
            let mut baseline_ns = Vec::with_capacity(iters);
            let mut baseline_bytes = 0usize;
            for i in 0..iters {
                let seq = 20 + i as i64;
                let t0 = Instant::now();
                let (frame, report) = crate::contract_stage::speculative_batch(
                    &s.contracts,
                    &load_plan,
                    &graph,
                    &spec_lanes_buf,
                    seq,
                    512,
                    &sampling,
                    &s.eos,
                    8,
                )
                .unwrap();
                baseline_bytes = frame
                    .writes
                    .iter()
                    .map(|w| w.data.as_ref().map_or(0, Vec::len))
                    .sum();
                black_box((frame, report));
                baseline_ns.push(t0.elapsed().as_nanos() as u64);
            }
            baseline_ns.sort_unstable();

            let mut compiled_ns = Vec::with_capacity(iters);
            for i in 0..iters {
                let seq = 500 + i as i64;
                let t0 = Instant::now();
                let (frame, report, _, _, _, _, _) = s
                    .stage_narrow_spec_wave(
                        &epoch,
                        &lives,
                        &cohort,
                        &cohort_live_idx,
                        &graph,
                        8,
                        seq,
                        None,
                    )
                    .unwrap();
                black_box((frame, report));
                compiled_ns.push(t0.elapsed().as_nanos() as u64);
            }
            compiled_ns.sort_unstable();

            let mut direct_ns = Vec::with_capacity(iters);
            for i in 0..iters {
                let seq = 1000 + i as i64;
                let wave = crate::contract_spec::SpecWaveInputs {
                    graph: &graph,
                    lanes: &spec_lanes_buf,
                    seq,
                    budget: 512,
                    sampling: &sampling,
                    execution_rows: 8,
                };
                let t0 = Instant::now();
                let report = direct_upload
                    .pack_speculative_wave_compiled(
                        &compiled,
                        &contract,
                        spec,
                        &s.contracts,
                        &load_plan,
                        &wave,
                        &s.eos,
                        &direct_resident,
                        false,
                    )
                    .unwrap()
                    .expect("direct pack");
                direct_upload.synced();
                black_box(report);
                direct_ns.push(t0.elapsed().as_nanos() as u64);
            }
            direct_ns.sort_unstable();

            let mut report_ns = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                s.advance_dp_ep_local_rungs_for_mode(&mut lives, Some(&epoch))
                    .unwrap();
                let retired = s.prune_retired_dual_mode_lanes(&mut epoch, &lives);
                let rep = s
                    .build_dual_mode_report(&mut epoch, &mut lives, 0, true, false, retired)
                    .unwrap();
                black_box(rep);
                report_ns.push(t0.elapsed().as_nanos() as u64);
            }
            report_ns.sort_unstable();

            println!(
                "BENCH_AFTER C{batch}: baseline_stage p50={:.2} us (heap={baseline_bytes} B) | compiled_frame p50={:.2} us | direct_pack p50={:.2} us p95={:.2} us (heap=0 B) | report+local_rungs+prune p50={:.2} us p95={:.2} us",
                baseline_ns[iters / 2] as f64 / 1000.0,
                compiled_ns[iters / 2] as f64 / 1000.0,
                direct_ns[iters / 2] as f64 / 1000.0,
                direct_ns[iters * 95 / 100] as f64 / 1000.0,
                report_ns[iters / 2] as f64 / 1000.0,
                report_ns[iters * 95 / 100] as f64 / 1000.0,
            );
        }
    }

    #[test]
    fn narrow_deferred_publication_matches_inline_bytes_orders_finish_and_tracks_hangups() {
        use std::sync::Mutex;

        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 32,
        )));
        let mut s_def = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        let mut s_inl = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens: 128,
                ..Default::default()
            },
            0,
            &world,
        );
        let mut epoch = DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );

        let mk_sidecar = || crate::mtp_serve::ServingLane {
            lane: ember_core::mtp::Lane::from_planning_state(
                1,
                16,
                16,
                0,
                0,
                Some(2),
                None,
                false,
                Vec::new(),
                Some(1),
            ),
            limits: ember_core::mtp::Limits {
                max_new_tokens: 64,
                context_tokens: 1_024,
                eos_ids: vec![1],
                eos: ember_core::mtp::EosPolicy::new(false, 0),
                lag_tokens: Some(0),
                vocab: 129_280,
            },
            host_stop: false,
            host_stopped: false,
            skipped: 0,
            force_width_one: false,
            ledger_committed: false,
            acceptance: Default::default(),
            survival: Default::default(),
            forecast: Default::default(),
        };

        let make_streaming_live = |uid: u64, slot: i64| {
            let (conn, client) = crate::serve::tests::deferred_pair();
            let mut live = crate::serve::tests::test_live(conn);
            live.slot = slot;
            live.lane_uid = uid;
            live.streaming = true;
            live.chunk.id = format!("chatcmpl-parity-{uid}");
            live.chunk.created = 1;
            live.mtp = Some(mk_sidecar());
            let frames: Arc<Mutex<Vec<Vec<u8>>>> = Arc::new(Mutex::new(Vec::new()));
            let rec = Arc::clone(&frames);
            live.sink
                .set_writer(crate::serve::stream::StreamOut::spawn_with(
                    128,
                    move |frame: &[u8]| {
                        rec.lock().expect("lock").push(frame.to_vec());
                        Ok(())
                    },
                ));
            (live, client, frames)
        };

        let (live_def, _c1, frames_def) = make_streaming_live(77, 0);
        let (mut live_inl, _c2, frames_inl) = make_streaming_live(77, 0);
        let mut lives = vec![live_def];
        let lid = dual_mode_lane_id(0, 77);

        for r in 0..5u32 {
            // Prior round handed off inside the next round's GPU launch shadow.
            s_def
                .hand_off_narrow_publications_into(&mut epoch.deferred_retired_lanes, &mut lives)
                .unwrap();
            assert!(!lives[0].sink.owes_publication());

            let tok = 2 + (r % 3);
            lives[0].out.push(tok);
            live_inl.out.push(tok);

            let is_last = r == 4;
            if is_last {
                lives[0].done = true;
                live_inl.done = true;
            }
            s_def
                .defer_or_publish_narrow_round(&mut epoch, &mut lives, &[(0, lid, is_last)])
                .unwrap();
            publish_mtp_round(&mut live_inl, &s_inl.tokenizer, &mut s_inl.metrics).unwrap();
            assert_eq!(lives[0].sink.owes_publication(), !is_last);
        }
        assert_eq!(s_def.round_publisher.handed_off, 4);
        assert!(epoch.deferred_retired_lanes.is_empty());

        // Settle owed delta before a non-speculative step drains cleanly.
        let (mut live_settle, _c3, frames_settle) = make_streaming_live(88, 1);
        live_settle.out.push(3);
        let lid_settle = dual_mode_lane_id(0, 88);
        let mut settle_lives = vec![live_settle];
        s_def
            .defer_or_publish_narrow_round(&mut epoch, &mut settle_lives, &[(0, lid_settle, false)])
            .unwrap();
        assert!(settle_lives[0].sink.owes_publication());
        s_def
            .settle_narrow_owed_publications(&mut epoch, &mut settle_lives)
            .unwrap();
        assert!(!settle_lives[0].sink.owes_publication());

        // Hang-up observed during shadow handoff appends `lane_id` to `deferred_retired_lanes`.
        let (conn_gone, _client_gone) = crate::serve::tests::deferred_pair();
        let mut live_gone = crate::serve::tests::test_live(conn_gone);
        live_gone.slot = 2;
        live_gone.lane_uid = 99;
        live_gone.streaming = true;
        live_gone.chunk.id = "chatcmpl-gone".to_string();
        live_gone.chunk.created = 1;
        live_gone.mtp = Some(mk_sidecar());
        // Writer fails asynchronously with `BrokenPipe` on the first handed-off
        // frame, closing its queue so the next shadow handoff cancels the lane.
        live_gone
            .sink
            .set_writer(crate::serve::stream::StreamOut::spawn_with(4, |_| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "peer closed",
                ))
            }));
        let lid_gone = dual_mode_lane_id(0, 99);
        let mut gone_lives = vec![live_gone];
        assert!(!gone_lives[0].done);
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while !gone_lives[0].done && Instant::now() < deadline {
            gone_lives[0].out.push(3);
            s_def
                .defer_or_publish_narrow_round(&mut epoch, &mut gone_lives, &[(0, lid_gone, false)])
                .unwrap();
            s_def
                .hand_off_narrow_publications_into(
                    &mut epoch.deferred_retired_lanes,
                    &mut gone_lives,
                )
                .unwrap();
            s_def.round_publisher.drain();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(gone_lives[0].done && gone_lives[0].gone);
        assert!(
            epoch.deferred_retired_lanes.contains(&lid_gone),
            "shadow handoff disconnect must enqueue lane for mirror retirement"
        );

        drop(lives);
        drop(live_inl);
        drop(settle_lives);
        drop(gone_lives);
        let def = frames_def.lock().expect("lock").clone();
        let inl = frames_inl.lock().expect("lock").clone();
        assert_eq!(
            def, inl,
            "deferred narrow SSE frames must match inline byte-for-byte"
        );
        assert!(!frames_settle.lock().expect("lock").is_empty());
    }

    #[test]
    fn digest_cache_parent_slot_chain_link_reuses_verified_prefix_and_rejects_mutation() {
        use std::collections::VecDeque;

        use crate::dual_mode::digest_cache::DualModeDigestCache;
        use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
        use crate::serve::cache::ChainLink;
        use crate::serve::CachedPrefix;
        use crate::session_cache::BlockChain;

        let page_tokens = 16usize;
        let mk = |slot: i64, seq: u64, parent: Option<i64>, tokens: Vec<u32>| {
            let stored = tokens.len().div_ceil(page_tokens);
            CachedPrefix {
                key: PackageIdentity::new(PrefixIdentity {
                    tokens: tokens.into(),
                    render: RenderIdentity {
                        style: 0,
                        thinking: false,
                    },
                    images: Vec::new(),
                    page_tokens: page_tokens as u32,
                }),
                slot,
                page_base: 0,
                pages: (0..stored as i32).collect(),
                lease: None,
                stored_pages: stored,
                page_count: stored,
                snapshot_pages: 0..0,
                in_use: false,
                shared_readers: 0,
                row_reuse_inflight: false,
                poisoned: false,
                host_origin: None,
                writer: None,
                seq,
                last_used: seq,
                last_active_ms: 0,
                arm: StateArm::Speculative,
                chain: None,
                link: parent.map(|p| ChainLink {
                    parent: Some(p),
                    reply: false,
                    stored_alloc: seq,
                    stored_turns: seq,
                    had_child: false,
                    shared_or_forked: false,
                    reused: false,
                }),
            }
        };

        let parent: Vec<u32> = (0..32 * page_tokens).map(|i| 10 + i as u32).collect();
        let mut child = parent.clone();
        for i in 0..(4 * page_tokens) {
            child.push(70_000 + i as u32);
        }
        let mut mutated_child = child.clone();
        mutated_child[page_tokens * 3 + 7] ^= 0x1234;

        let mut cached = VecDeque::new();
        cached.push_back(mk(1, 1, None, parent.clone()));
        let mut dc = DualModeDigestCache::default();
        let _ = dc.refresh_cached(&cached, page_tokens);
        assert_eq!(dc.cached_entry_hashed_blocks(1), Some(32));

        // Child sharing `parent_slot = 1` hashes only its 4 appended blocks.
        cached.push_back(mk(2, 2, Some(1), child.clone()));
        let blocks = dc.refresh_cached(&cached, page_tokens);
        assert_eq!(dc.cached_entry_hashed_blocks(2), Some(4));
        for d in BlockChain::new(page_tokens, [0u8; 32], &child).hashes() {
            assert!(blocks.contains(d));
        }

        // Interior mutation with identical first/last tokens must hash all 36 blocks cleanly.
        cached.push_back(mk(3, 3, Some(1), mutated_child.clone()));
        let blocks2 = dc.refresh_cached(&cached, page_tokens);
        assert_eq!(dc.cached_entry_hashed_blocks(3), Some(36));
        for d in BlockChain::new(page_tokens, [0u8; 32], &mutated_child).hashes() {
            assert!(blocks2.contains(d));
        }
    }

    #[test]
    fn observe_narrow_split_commit_forwards_agree_us_and_validates_survival_rows() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).unwrap();
        let make_env = |agree_us: u64| {
            let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
                4, 32,
            )));
            let mut s = crate::serve::sim4::sim::sim_serving(
                &crate::serve::sim4::sim::SimConfig {
                    page_tokens: 128,
                    ..Default::default()
                },
                0,
                &world,
            );
            s.wave_ahead.set_test_confidence_row(&[0.9, 0.8, 0.7]);
            let mut epoch = DualModeEpochState::new(
                Arc::clone(&dm),
                crate::dual_mode::live::NarrowGraphMenu::default(),
            );
            epoch.last_step_agree_us = agree_us;
            (dm, s, epoch)
        };
        let cohort = [NarrowCohortSlot {
            lane_id: dual_mode_lane_id(0, 1),
            owner_rank: 0,
            narrow_slot: 0,
            desired_tokens: 4,
            width_one: false,
            mask: None,
        }];
        let stage_meta = [NarrowStageMeta {
            narrow_slot: 0,
            generation: 1,
            desired_tokens: 4,
        }];
        let outcomes = [NarrowStepOutcome {
            lane_id: dual_mode_lane_id(0, 1),
            accepted_tokens: 2,
            new_pending_token: Some(7),
            finished: false,
            newly_completed_blocks: Vec::new(),
            spec_offered: 3,
            spec_accepted: 1,
        }];
        let telemetry = NarrowSplitTelemetry {
            batch: 4,
            packed: 16,
            draft_us: 1_000,
            mid_us: 50,
            verify_us: 3_000,
            stage_us: 25,
            steady: true,
            chained: false,
            have_confidence: true,
            proposal_name: String::new(),
            verify_name: String::new(),
            reason: SplitVerifyReason::Dinkelbach,
        };

        let (_, s_low, ep_low) = make_env(0);
        let (_, s_high, ep_high) = make_env(5_000);
        let valid_surv = crate::session::FeedbackMatrix::from_rows(&[&[0.85, 0.60, 0.40]]);
        let invalid_surv = crate::session::FeedbackMatrix::from_rows(&[&[f32::NAN, 1.5, -0.2]]);
        for _ in 0..8 {
            s_low.observe_narrow_split_commit(
                &ep_low,
                &telemetry,
                &cohort,
                &stage_meta,
                &outcomes,
                20,
                Some(&valid_surv),
            );
            s_high.observe_narrow_split_commit(
                &ep_high,
                &telemetry,
                &cohort,
                &stage_meta,
                &outcomes,
                20,
                Some(&invalid_surv),
            );
        }
        // Higher `last_step_agree_us` lowers the observed steady round rate `lambda`
        // (matching TP4 `plan_board_wait_us`), and invalid survival rows are ignored cleanly.
        let v_small = mk_verify(4, 8);
        let v_big = mk_verify(4, 16);
        let vrefs = [&v_small, &v_big];
        let inputs = [SplitLaneInput {
            slot: 0,
            generation: 1,
            ceiling: 4,
            confidence: &[0.9, 0.8, 0.7],
        }];
        let c_low = ep_low
            .dual_mode
            .choose_narrow_split_verify(4, &inputs, &vrefs);
        let c_high = ep_high
            .dual_mode
            .choose_narrow_split_verify(4, &inputs, &vrefs);
        assert!(
            c_low.packed == 8 || c_low.packed == 16,
            "valid survival observation keeps causal choice in verifier menu"
        );
        assert!(
            c_high.packed == 8 || c_high.packed == 16,
            "invalid survival row falls back cleanly to binary outcome"
        );
    }

    #[test]
    fn narrow_indexed_lookups_owned_rows_and_out_of_order_commit_match_reference() {
        let world = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &world,
        );
        serving.mtp_policy.adaptive = true;
        serving.deterministic = false;
        serving.mtp_confidence = true;
        let mut abi6_inputs: Vec<ember_core::ContractInput> = crate::mtp_serve::REQUIRED_INPUTS
            .iter()
            .filter(|r| {
                !matches!(
                    r.buffer,
                    "query_lengths"
                        | "draft_page_tables"
                        | "copy_grammar_mask"
                        | "copy_grammar_mask_count"
                )
            })
            .map(|r| ember_core::ContractInput {
                name: r.buffer.to_string(),
                source: r.source,
                indexing: r.indexing,
                value_offset: 0,
                padding: r.padding,
                tensor: None,
            })
            .collect();
        abi6_inputs.push(ember_core::ContractInput {
            name: "speculative_prefix_limits".into(),
            source: 40,
            indexing: 2,
            value_offset: 0,
            padding: 0,
            tensor: None,
        });
        let mk_contract = |name: &str| ember_core::GraphContract {
            name: name.to_string(),
            kind: crate::contract_stage::kind::SPECULATIVE,
            state_rows_per_request: 8,
            draft_cursor_lag: Some(0),
            pending_token: None,
            inputs: abi6_inputs.clone(),
        };
        let mut model = serving.contracts.model.clone();
        model.version = 6;
        model.vocabulary = 129_280;
        model.cache = ember_core::contract::CacheContract {
            page_tokens: 128,
            page_tables: vec![ember_core::contract::PageTableView {
                buffer: "page_tables".into(),
                page_offset: 0,
            }],
            regions: 1,
        };
        model.graphs = vec![
            mk_contract("narrow-packed-proposal16x8-drafts7"),
            mk_contract("narrow-packed-verify16x8-drafts7-tokens32"),
            mk_contract("narrow-packed-verify16x8-drafts7-tokens64"),
            mk_contract("narrow-packed-verify16x8-drafts7-tokens128"),
        ];
        if let crate::mtp_serve::PackageEligibility::Eligible(cat) =
            crate::mtp_serve::SpeculativeCatalog::classify_narrow(&model)
        {
            serving.narrow_mtp_catalog = Some(cat);
        } else {
            panic!(
                "expected eligible narrow split catalog, got {:?}",
                crate::mtp_serve::SpeculativeCatalog::classify_narrow(&model)
            );
        }

        let handle = serving
            .narrow_verify_named("narrow-packed-verify16x8-drafts7-tokens128", 16)
            .expect("indexed verify");
        assert!(matches!(handle, NarrowGraphHandle::Indexed(_)));
        assert_eq!(handle.graph.packed, 128);

        let (prop, verifiers) = serving
            .narrow_split_midpoint_verifiers(
                Some("narrow-packed-proposal16x8-drafts7"),
                "narrow-packed-verify16x8-drafts7-tokens128",
                16,
            )
            .expect("midpoint verifiers");
        assert_eq!(prop.name, "narrow-packed-proposal16x8-drafts7");
        let packeds: Vec<usize> = verifiers.iter().map(|v| v.graph.packed).collect();
        assert_eq!(packeds, vec![32, 64, 128]);
        assert_eq!(
            verifiers.ref_by_packed(64).expect("ref 64").name,
            "narrow-packed-verify16x8-drafts7-tokens64"
        );

        // Verify `collect_narrow_owned_rows` at C32 and C36 matches `CompletionRows::submitted`.
        for count in [32usize, 36usize] {
            let mut lives = Vec::with_capacity(count);
            let mut cohort = Vec::with_capacity(count);
            for i in 0..count {
                let (c, _cl) = crate::serve::tests::deferred_pair();
                let mut l = crate::serve::tests::test_live(c);
                l.slot = i as i64;
                l.lane_uid = 100 + i as u64;
                l.resume.generation = 10 + i as i64;
                l.mtp = Some(crate::mtp_serve::ServingLane {
                    lane: ember_core::mtp::Lane::from_planning_state(
                        l.resume.generation,
                        16,
                        16,
                        0,
                        0,
                        Some(42),
                        None,
                        false,
                        Vec::new(),
                        Some(3),
                    ),
                    limits: ember_core::mtp::Limits {
                        max_new_tokens: 32,
                        context_tokens: 4096,
                        eos_ids: vec![1],
                        eos: ember_core::mtp::EosPolicy::new(false, 0),
                        lag_tokens: Some(0),
                        vocab: 129_280,
                    },
                    host_stop: false,
                    host_stopped: false,
                    skipped: 0,
                    force_width_one: false,
                    ledger_committed: false,
                    acceptance: Default::default(),
                    forecast: Default::default(),
                    survival: Default::default(),
                });
                cohort.push(NarrowCohortSlot {
                    lane_id: dual_mode_lane_id(0, l.lane_uid),
                    owner_rank: 0,
                    narrow_slot: i,
                    desired_tokens: 8,
                    width_one: false,
                    mask: None,
                });
                lives.push(l);
            }
            let (rows, slots, comp, idx) = collect_narrow_owned_rows(0, &cohort, &lives);
            assert_eq!(rows.len(), count);
            assert_eq!(slots.len(), count);
            assert_eq!(idx.len(), count);
            let expected_indices: Vec<usize> = (0..count).collect();
            let expected_comp =
                crate::session::CompletionRows::submitted(&expected_indices, &slots);
            assert_eq!(
                comp.expect("comp").pending_range(512),
                expected_comp.pending_range(512)
            );
        }

        // Permuted multi-rank `outcomes_batch` (C16) must produce identical
        // `SplitDepthController` decisions to aligned `outcomes_batch`.
        let make_commit_env = || {
            let w = crate::rank_group::RankWorld::new(vec![0, 1, 2, 3]).expect("world");
            let mut s = crate::serve::sim4::sim::sim_serving(
                &crate::serve::sim4::sim::SimConfig::default(),
                0,
                &w,
            );
            let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
                4, 32,
            )));
            let ep =
                DualModeEpochState::new(dm, crate::dual_mode::live::NarrowGraphMenu::default());
            let conf_rows: Vec<[f32; 3]> = (0..16)
                .map(|i| {
                    let base = 0.55 + ((i % 4) as f32) * 0.1;
                    [base, base - 0.15, base - 0.30]
                })
                .collect();
            let conf_refs: Vec<&[f32]> = conf_rows.iter().map(|r| &r[..]).collect();
            s.wave_ahead.restore_matrices(
                Some(crate::session::FeedbackMatrix::from_rows(&conf_refs)),
                None,
            );
            (s, ep)
        };
        let cohort: Vec<NarrowCohortSlot> = (0..16)
            .map(|i| NarrowCohortSlot {
                lane_id: dual_mode_lane_id(i % 4, 200 + i as u64),
                owner_rank: i % 4,
                narrow_slot: i,
                desired_tokens: 4,
                width_one: false,
                mask: None,
            })
            .collect();
        let stage_meta: Vec<NarrowStageMeta> = cohort
            .iter()
            .map(|c| NarrowStageMeta {
                narrow_slot: c.narrow_slot,
                generation: 1 + c.narrow_slot as i64,
                desired_tokens: 4,
            })
            .collect();
        let aligned_outcomes: Vec<NarrowStepOutcome> = cohort
            .iter()
            .enumerate()
            .map(|(i, c)| NarrowStepOutcome {
                lane_id: c.lane_id,
                accepted_tokens: 1 + (i % 4),
                new_pending_token: Some(50 + i as u32),
                finished: false,
                newly_completed_blocks: Vec::new(),
                spec_offered: 3,
                spec_accepted: i % 4,
            })
            .collect();
        let mut permuted_outcomes: Vec<NarrowStepOutcome> =
            aligned_outcomes.iter().rev().cloned().collect();
        // Append a duplicate trailing `lane_id` to verify first-occurrence parity.
        let mut dup = permuted_outcomes[0].clone();
        dup.spec_accepted = 0;
        permuted_outcomes.push(dup);
        let telemetry = NarrowSplitTelemetry {
            batch: 16,
            packed: 64,
            draft_us: 1_100,
            mid_us: 40,
            verify_us: 5_200,
            stage_us: 20,
            steady: true,
            chained: false,
            have_confidence: true,
            proposal_name: String::new(),
            verify_name: String::new(),
            reason: SplitVerifyReason::Dinkelbach,
        };
        let (s_aligned, ep_aligned) = make_commit_env();
        let (s_perm, ep_perm) = make_commit_env();
        for _ in 0..8 {
            s_aligned.observe_narrow_split_commit(
                &ep_aligned,
                &telemetry,
                &cohort,
                &stage_meta,
                &aligned_outcomes,
                25,
                None,
            );
            s_perm.observe_narrow_split_commit(
                &ep_perm,
                &telemetry,
                &cohort,
                &stage_meta,
                &permuted_outcomes,
                25,
                None,
            );
        }
        let v32 = mk_verify(16, 32);
        let v64 = mk_verify(16, 64);
        let v128 = mk_verify(16, 128);
        let vrefs = [&v32, &v64, &v128];
        let inputs: Vec<SplitLaneInput<'_>> = (0..16)
            .map(|i| SplitLaneInput {
                slot: i,
                generation: 1 + i as i64,
                ceiling: 4,
                confidence: &[0.75, 0.60, 0.45],
            })
            .collect();
        let c_aligned = ep_aligned
            .dual_mode
            .choose_narrow_split_verify(16, &inputs, &vrefs);
        let c_perm = ep_perm
            .dual_mode
            .choose_narrow_split_verify(16, &inputs, &vrefs);
        assert_eq!(c_aligned.packed, c_perm.packed);
        assert_eq!(c_aligned.reason, c_perm.reason);
    }
}
