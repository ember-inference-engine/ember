//! Lockstep Narrow TP4 Prompt+Self Suffix-Automaton (SA) tail midpoint wiring
//! (`david/ember#2334`).
//!
//! Keeps [`super::narrow_split`] concise while giving both multi-verifier and
//! single-verifier Narrow TP4 split waves (`narrow-packed-proposal*` ->
//! `narrow-packed-verify*` with `sa_extension_depth > 0`) full cross-rank
//! owned-lane SA extraction, single-wakeup lockstep exchange, bit-identical
//! Phase-2 upload, zero-owned follower sync bypass, and post-commit acceptance
//! accounting with zero prompt replication across ranks.

use anyhow::{Context, Result};

use super::{DualModeEpochState, Live, NarrowCohortSlot, NarrowOwnedRow, NarrowStageMeta, Serving};
use crate::mtp_serve::sa_tail::{
    NarrowSaMergedBatch, NarrowSaOwnedRow, SaCommitLane, SaLaneView, SaMaskPolicy, SaTailRuntime,
    SaTokenClass,
};
use crate::mtp_serve::split_depth::SplitVerifyChoice;
use crate::mtp_serve::{NamedSpecGraph, SpecGraphRef, SpecGraphSlice};
use crate::serve::mtp::wide_successor::InlineStackVec;
use crate::session::sa_extension::SaExtensionBuffers;

const INLINE_NARROW_SA_LANES: usize = 32;

/// Resolved Narrow SA tail geometry for one split speculative round.
#[derive(Clone, Copy, Debug)]
pub(super) struct NarrowSaContext {
    pub(super) buffers: SaExtensionBuffers,
    pub(super) prop_depth: usize,
    pub(super) verify_width: usize,
    pub(super) sa_ext_d: usize,
}

/// Whether this rank can safely skip `cuStreamSynchronize` between Phase 1
/// (`narrow-packed-proposal*`) and Phase 2 (`narrow-packed-verify*`) on an
/// SA-extended Narrow split wave.
///
/// Sound iff:
/// - this rank owns zero lanes in the cohort (`!rank_owns_any_lane`), so it
///   never reads mapped-host `packed_drafts` or queries its local SA table;
/// - for multi-verifier waves (`has_midpoint_verifiers`), this rank is not
///   Rank 0 (Rank 0 must sync to read `proposal_confidence`);
/// - `bypass_masks` is true (unmasked; no `packed_grammar_drafts` readback);
/// - capture is inactive; and
/// - at most one phase holds an Engram ticket
///   (`!(prop_engram_armed && any_verify_consumes_engram)`).
///
/// Phase-2 SA H2D uploads enqueue onto `self.stream` (`cuMemcpyHtoDAsync` /
/// `cuMemcpyBatchAsync_v2`), which hardware-orders strictly after Phase 1.
#[must_use]
pub(super) fn narrow_sa_rank_skips_midpoint_sync(
    is_leader: bool,
    has_midpoint_verifiers: bool,
    rank_owns_any_lane: bool,
    bypass_masks: bool,
    capture_active: bool,
    prop_engram_armed: bool,
    any_verify_consumes_engram: bool,
) -> bool {
    if rank_owns_any_lane || !bypass_masks || capture_active {
        return false;
    }
    if has_midpoint_verifiers && is_leader {
        return false;
    }
    !(prop_engram_armed && any_verify_consumes_engram)
}

/// Compute per-row Phase-1 proposal ceilings (`desired_tokens.min(prop_width).max(1)`)
/// on the stack for typical Narrow cohorts (`<= 32` lanes), falling back to a
/// heap `Vec` only for wider cohorts.
pub(super) fn with_narrow_base_ceilings<R>(
    stage_meta: &[NarrowStageMeta],
    prop_width: usize,
    f: impl FnOnce(&[usize]) -> R,
) -> R {
    let mut ceilings: InlineStackVec<usize, INLINE_NARROW_SA_LANES> = InlineStackVec::new();
    for meta in stage_meta {
        ceilings.push(meta.desired_tokens.min(prop_width).max(1), stage_meta.len());
    }
    f(ceilings.as_slice())
}

/// World-invariant pre-launch SA eligibility check over the lockstep
/// [`NarrowCohortSlot`] cohort.
///
/// Returns `true` iff at least one cohort lane can legally extend beyond
/// `prop_width` (not width-one, staged at full `prop_width`, and either
/// unmasked/retired or outside an open DSML frame / inside `Mode::DsmlValue`
/// `StopsOnly`) AND the target verifier rung has packed-budget headroom:
/// - When `unified_confidence` is `true` (adaptive multi-verifier Narrow wave
///   with live `proposal_confidence`, matching Wide `split_stage.rs`), unified
///   two-regime causal waterfill can trim low-confidence DSpark tails down to
///   `1` token per lane to fund high-confidence SA tails whenever
///   `cohort.len() + prop_width <= max_verify_packed` (unlocking SA-16 on
///   saturated Narrow cohorts such as `B=32, P=192` or `B=16, P=96`).
/// - When `unified_confidence` is `false` (single-verifier `bypass_chain` wave
///   without confidence waterfill), requires strict spare headroom above full
///   Phase-1 proposals (`proposal_base_tokens < max_verify_packed`) to preserve
///   zero-midpoint-sync `bypass_chain`.
///
/// Every input comes strictly from the world-agreed `cohort` slice, boot-time
/// confidence mode, and signed graph metadata, guaranteeing identical
/// `sa_ctx.is_some()` and `bypass_chain` decisions across all TP/CP ranks.
#[must_use]
pub(super) fn narrow_cohort_sa_eligible(
    cohort: &[NarrowCohortSlot],
    prop_width: usize,
    max_verify_packed: usize,
    unified_confidence: bool,
) -> bool {
    if cohort.is_empty() || prop_width == 0 {
        return false;
    }
    let mut proposal_base_tokens = 0usize;
    let mut any_eligible = false;
    for item in cohort {
        let base_lim = if item.width_one {
            1
        } else {
            item.desired_tokens.min(prop_width).max(1)
        };
        proposal_base_tokens = proposal_base_tokens.saturating_add(base_lim);
        if !any_eligible
            && !item.width_one
            && base_lim == prop_width
            && item
                .mask
                .as_deref()
                .is_none_or(|m| !m.is_active() || m.sa_base_eligible())
        {
            any_eligible = true;
        }
    }
    let has_headroom = if unified_confidence {
        cohort.len().saturating_add(prop_width) <= max_verify_packed
    } else {
        proposal_base_tokens < max_verify_packed
    };
    any_eligible && has_headroom
}

impl Serving {
    /// Detect whether this Narrow split wave targets an SA-extended verifier
    /// family (`sa_extension_depth > 0`) on a non-deterministic boot with all
    /// four device SA buffers mapped, packed-budget headroom, and at least one
    /// SA-eligible lane in the world-agreed `cohort`.
    ///
    /// Returning `None` when no lane can extend or packed headroom is zero
    /// preserves zero-midpoint-sync `bypass_chain` on unmasked cohorts and
    /// avoids wasted SA midpoint barriers on open-frame DSML cohorts.
    pub(super) fn narrow_sa_context(
        &self,
        proposal_graph: Option<&str>,
        midpoint_verifiers: Option<&(SpecGraphRef, SpecGraphSlice)>,
        fallback: &NamedSpecGraph,
        cohort: &[NarrowCohortSlot],
    ) -> Option<NarrowSaContext> {
        let prop_name = proposal_graph?;
        if self.deterministic {
            return None;
        }
        let cat = self.narrow_catalog_for(&fallback.name)?;
        let owned_proposal;
        let proposal: &NamedSpecGraph = if let Some((prop_ref, _)) = midpoint_verifiers {
            prop_ref
        } else {
            owned_proposal = cat.split_proposal_ref_by_name(prop_name)?;
            &owned_proposal
        };
        let rep = midpoint_verifiers
            .and_then(|(_, v)| v.last())
            .unwrap_or(fallback);
        let sa_ext_d = rep.sa_extension_depth_for(proposal);
        if sa_ext_d == 0 {
            return None;
        }
        let buffers = self.s.staging.sa_extension?;
        if !self
            .mtp_split_depth
            .sa_tail
            .is_active_for(sa_ext_d, Some(buffers))
        {
            return None;
        }
        let unified_confidence = midpoint_verifiers.is_some() && self.mtp_confidence;
        if !narrow_cohort_sa_eligible(
            cohort,
            proposal.graph.width,
            rep.graph.packed,
            unified_confidence,
        ) {
            return None;
        }
        Some(NarrowSaContext {
            buffers,
            prop_depth: rep.graph.drafts,
            verify_width: rep.graph.width,
            sa_ext_d,
        })
    }

    /// Pre-seed / catch up this rank's owned Narrow/CP4 lanes inside Phase-1
    /// `packed-proposal`'s GPU compute shadow so midpoint
    /// `extract_narrow_sa_owned_rows` hits O(1) already-synced automatons
    /// instead of stalling the 4-rank TP/CP lockstep barrier on `seed_prompt`.
    /// Pure CPU and infallible; O(1) no-op on zero-owned follower ranks.
    pub(super) fn pre_sync_narrow_sa_lanes(
        &mut self,
        cohort: &[NarrowCohortSlot],
        cohort_live_idx: &[Option<usize>],
        lives: &[Live],
        sharded_kv_lanes: &std::collections::BTreeMap<
            u64,
            crate::serve::dp_ep_wave::dual_mode_step::dcp_sharded::ShardedKvLaneState,
        >,
        stage_meta: &[NarrowStageMeta],
        ctx: NarrowSaContext,
    ) {
        if cohort.is_empty()
            || cohort.len() > ctx.buffers.max_batch
            || ctx.prop_depth == 0
            || ctx.prop_depth > ctx.buffers.prop_depth
        {
            return;
        }
        let prop_width = ctx.prop_depth + 1;
        let page_tokens = self.page_tokens;
        for (row_idx, item) in cohort.iter().enumerate() {
            if item.owner_rank != self.rank {
                continue;
            }
            let base_ceiling = stage_meta
                .get(row_idx)
                .map_or(1, |m| m.desired_tokens.min(prop_width).max(1));
            if base_ceiling != prop_width {
                continue;
            }
            let Some(live_idx) = cohort_live_idx.get(row_idx).copied().flatten() else {
                continue;
            };
            let Some(live) = lives.get(live_idx) else {
                continue;
            };
            let Some(sidecar) = live.mtp.as_ref() else {
                continue;
            };
            let mask_policy = item.mask.as_deref().map_or(SaMaskPolicy::Unmasked, |m| {
                m.sa_midpoint_policy(sidecar.lane.text.len())
            });
            if !mask_policy.allows_sa() {
                continue;
            }
            let logical_pages = sharded_kv_lanes
                .get(&item.lane_id)
                .map_or(live.pages.len(), |st| st.logical_pages);
            let legal_ceil = SaTailRuntime::legal_phase2_ceiling(
                sidecar,
                logical_pages,
                page_tokens,
                ctx.verify_width,
            )
            .min(ctx.verify_width);
            if legal_ceil <= prop_width {
                continue;
            }
            let fleet_scope = self.lane_sa_fleet_scope(live);
            self.mtp_split_depth.sa_tail.sync_lane_scoped(
                item.narrow_slot,
                u64::try_from(sidecar.lane.generation).unwrap_or(0),
                live.ids.as_ref(),
                live.out.as_slice(),
                fleet_scope,
            );
        }
    }

    /// Read Phase-1 `packed_drafts` and run local `SaTailRuntime` queries on
    /// ONLY this rank's owned Narrow rows (`owner_rank == self.rank`).
    ///
    /// Returns an empty `Vec` immediately without touching mapped-host
    /// `packed_drafts` when this rank owns zero lanes in `cohort` (e.g. 3/4
    /// ranks at `C=1`, 2/4 at `C=2`, 1/4 at `C=3`), enabling zero-owned
    /// followers to bypass Phase-1 `stream_sync` safely.
    pub(super) fn extract_narrow_sa_owned_rows(
        &mut self,
        cohort: &[NarrowCohortSlot],
        cohort_live_idx: &[Option<usize>],
        lives: &[Live],
        sharded_kv_lanes: &std::collections::BTreeMap<
            u64,
            crate::serve::dp_ep_wave::dual_mode_step::dcp_sharded::ShardedKvLaneState,
        >,
        stage_meta: &[NarrowStageMeta],
        ctx: NarrowSaContext,
    ) -> Result<Vec<NarrowSaOwnedRow>> {
        if cohort.is_empty()
            || cohort.len() > ctx.buffers.max_batch
            || ctx.prop_depth == 0
            || ctx.prop_depth > ctx.buffers.prop_depth
            || !cohort.iter().any(|item| item.owner_rank == self.rank)
        {
            return Ok(Vec::new());
        }
        let words = cohort
            .len()
            .checked_mul(ctx.buffers.prop_depth)
            .context("narrow SA midpoint draft read count overflow")?;
        let mut raw_drafts = std::mem::take(&mut self.mtp_split_depth.sa_tail.drafts_i32_scratch);
        raw_drafts.clear();
        let read_res = crate::serve::mtp::packed_mask::read_packed_drafts_span_i32(
            &self.s,
            ctx.buffers.packed_drafts_va,
            words,
            &mut raw_drafts,
        );
        if let Err(err) = read_res {
            self.mtp_split_depth.sa_tail.drafts_i32_scratch = raw_drafts;
            return Err(err);
        }
        let page_tokens = self.page_tokens;
        let vocab_size = u32::try_from(self.tokenizer.id_bound()).unwrap_or(u32::MAX);
        let mut views: InlineStackVec<(usize, SaLaneView<'_>), INLINE_NARROW_SA_LANES> =
            InlineStackVec::new();
        for (row_idx, item) in cohort.iter().enumerate() {
            if item.owner_rank != self.rank {
                continue;
            }
            let Some(live_idx) = cohort_live_idx.get(row_idx).copied().flatten() else {
                continue;
            };
            let Some(live) = lives.get(live_idx) else {
                continue;
            };
            let Some(sidecar) = live.mtp.as_ref() else {
                continue;
            };
            let mask_policy = item.mask.as_deref().map_or(SaMaskPolicy::Unmasked, |m| {
                m.sa_midpoint_policy(sidecar.lane.text.len())
            });
            let generation = u64::try_from(sidecar.lane.generation).unwrap_or(0);
            if mask_policy.allows_sa() {
                let fleet_scope = self.lane_sa_fleet_scope(live);
                self.mtp_split_depth.sa_tail.sync_lane_scoped(
                    item.narrow_slot,
                    generation,
                    live.ids.as_ref(),
                    live.out.as_slice(),
                    fleet_scope,
                );
            }
            let logical_pages = sharded_kv_lanes
                .get(&item.lane_id)
                .map_or(live.pages.len(), |st| st.logical_pages);
            views.push(
                (
                    row_idx,
                    SaLaneView {
                        slot: item.narrow_slot,
                        generation,
                        prompt_ids: live.ids.as_ref(),
                        out_ids: live.out.as_slice(),
                        base_ceiling: stage_meta
                            .get(row_idx)
                            .map_or(1, |m| m.desired_tokens.min(ctx.prop_depth + 1).max(1)),
                        legal_phase2_ceiling: SaTailRuntime::legal_phase2_ceiling(
                            sidecar,
                            logical_pages,
                            page_tokens,
                            ctx.verify_width,
                        ),
                        mask_policy,
                    },
                ),
                cohort.len(),
            );
        }
        let tokenizer = &self.tokenizer;
        let owned_rows = self.mtp_split_depth.sa_tail.extract_narrow_owned_sa_rows(
            &raw_drafts,
            ctx.buffers.prop_depth,
            ctx.prop_depth + 1,
            ctx.prop_depth,
            ctx.verify_width,
            ctx.sa_ext_d,
            views.as_slice(),
            vocab_size,
            |tok| SaTokenClass::classify(tokenizer, tok),
        );
        self.mtp_split_depth.sa_tail.drafts_i32_scratch = raw_drafts;
        self.sync_sa_tail_memory_metrics();
        Ok(owned_rows)
    }

    /// Fused single-wakeup Narrow SA midpoint: exchanges owned SA candidate
    /// rows, runs Rank 0's causal [`SplitDepthController`] + SA length
    /// allocation once, and broadcasts one shared
    /// [`crate::dual_mode::live::NarrowSaMidpointDecision`] across all ranks.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn choose_and_agree_narrow_verifier_sa<'a>(
        &mut self,
        epoch: &DualModeEpochState,
        proposal: &NamedSpecGraph,
        verifiers: &'a [NamedSpecGraph],
        fallback_packed: usize,
        stage_meta: &[NarrowStageMeta],
        have_confidence: bool,
        ctx: NarrowSaContext,
        owned_rows: Vec<NarrowSaOwnedRow>,
    ) -> Result<(
        &'a NamedSpecGraph,
        Option<SplitVerifyChoice>,
        std::sync::Arc<crate::dual_mode::live::NarrowSaMidpointDecision>,
    )> {
        let clamped_fallback = verifiers
            .iter()
            .find(|v| v.graph.packed >= fallback_packed)
            .or_else(|| verifiers.last())
            .map_or(fallback_packed, |v| v.graph.packed);
        let mut leader_choice: Option<SplitVerifyChoice> = None;
        let mut sa_preview =
            std::mem::take(&mut self.mtp_split_depth.sa_tail.narrow_preview_scratch);
        let decision_res = epoch.dual_mode.agree_narrow_sa_midpoint(
            self.rank,
            stage_meta.len(),
            ctx.prop_depth,
            ctx.sa_ext_d,
            owned_rows,
            |merged| {
                with_narrow_base_ceilings(stage_meta, proposal.graph.width, |base_ceilings| {
                    let conf_opt = have_confidence.then(|| self.wave_ahead.confidence_buf_ref());
                    let choice = if let Some(conf_matrix) = conf_opt {
                        let verify_width = verifiers
                            .iter()
                            .map(|v| v.graph.width)
                            .max()
                            .unwrap_or(proposal.graph.width);
                        self.mtp_split_depth
                            .sa_tail
                            .build_narrow_preview_for_leader(
                                merged,
                                base_ceilings,
                                proposal.graph.width,
                                verify_width,
                                Some(conf_matrix),
                                &mut sa_preview,
                            );
                        Some(Self::elect_narrow_split_verifier(
                            epoch,
                            proposal,
                            verifiers,
                            stage_meta,
                            conf_matrix,
                            Some(&sa_preview),
                        ))
                    } else {
                        None
                    };
                    leader_choice = choice;
                    let packed = choice.map_or(clamped_fallback, |c| c.packed);
                    let chosen = verifiers
                        .iter()
                        .find(|v| v.graph.packed == packed)
                        .with_context(|| {
                            format!(
                                "narrow split midpoint named packed={packed} which is not in {}'s verifiers",
                                proposal.name
                            )
                        })?;
                    let sa_ext_d = chosen.sa_extension_depth_for(proposal);
                    let mut slot_gens_buf: InlineStackVec<(usize, i64), INLINE_NARROW_SA_LANES> =
                        InlineStackVec::new();
                    for meta in stage_meta {
                        slot_gens_buf.push((meta.narrow_slot, meta.generation), stage_meta.len());
                    }
                    let (sa_lens, prefix_limits) = if conf_opt.is_some() {
                        epoch.dual_mode.with_narrow_split_depth(|narrow_ctrl| {
                            self.mtp_split_depth.sa_tail.allocate_narrow_sa_plan(
                                merged,
                                base_ceilings,
                                Some(slot_gens_buf.as_slice()),
                                chosen,
                                sa_ext_d,
                                conf_opt,
                                Some(narrow_ctrl),
                            )
                        })
                    } else {
                        self.mtp_split_depth.sa_tail.allocate_narrow_sa_plan(
                            merged,
                            base_ceilings,
                            Some(slot_gens_buf.as_slice()),
                            chosen,
                            sa_ext_d,
                            None,
                            None,
                        )
                    };
                    Ok((packed, sa_lens, prefix_limits))
                })
            },
        );
        self.mtp_split_depth.sa_tail.narrow_preview_scratch = sa_preview;
        let decision = decision_res?;
        let chosen = verifiers
            .iter()
            .find(|v| v.graph.packed == decision.packed)
            .with_context(|| {
                format!(
                    "narrow split midpoint named packed={} which is not in {}'s verifiers",
                    decision.packed, proposal.name
                )
            })?;
        Ok((chosen, leader_choice, decision))
    }

    /// Upload bit-identical `(sa_extension_drafts, sa_extension_lengths,
    /// speculative_prefix_limits)` across all `W` ranks, invalidate
    /// `wave_resident` when prefix limits changed, update owned commit widths,
    /// and return the effective Phase-2 `total_rows` for Engram delivery.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_narrow_sa_phase2(
        &mut self,
        ctx: NarrowSaContext,
        merged: &NarrowSaMergedBatch,
        stage_meta: &[NarrowStageMeta],
        agreed_sa_lens: &[u8],
        agreed_prefix_limits: &[u8],
        chosen_verify: &NamedSpecGraph,
        cohort: &[NarrowCohortSlot],
        cohort_live_idx: &[Option<usize>],
        lives: &[Live],
        owned_rows_meta: &mut [NarrowOwnedRow],
    ) -> Result<usize> {
        let buffers = ctx.buffers;
        let prop_width = ctx.prop_depth + 1;
        let rank = self.rank;
        let build_slot_gen = |row_idx: usize, item: &NarrowCohortSlot| {
            if item.owner_rank != rank {
                return None;
            }
            let live_idx = cohort_live_idx.get(row_idx).copied().flatten()?;
            let sidecar = lives.get(live_idx)?.mtp.as_ref()?;
            Some((
                item.narrow_slot,
                u64::try_from(sidecar.lane.generation).unwrap_or(0),
            ))
        };
        let mut slot_gens_buf: InlineStackVec<Option<(usize, u64)>, INLINE_NARROW_SA_LANES> =
            InlineStackVec::new();
        for (row_idx, item) in cohort.iter().enumerate() {
            slot_gens_buf.push(build_slot_gen(row_idx, item), cohort.len());
        }
        let owned_slot_gens = slot_gens_buf.as_slice();
        let mut updated_limits_buf: InlineStackVec<usize, INLINE_NARROW_SA_LANES> =
            InlineStackVec::new();
        updated_limits_buf.fill_exact(stage_meta.len(), 1);
        let updated_limits = updated_limits_buf.as_mut_slice();
        let cuda = &self.s.cuda;
        let stream = self.stream;
        let sa_tail = &mut self.mtp_split_depth.sa_tail;
        let sa_upload = &mut self.sa_upload;
        let (total_rows, dirty_prefix_bytes) =
            with_narrow_base_ceilings(stage_meta, prop_width, |base_ceilings| {
                sa_tail.stage_and_upload_narrow_phase2_direct(
                    buffers,
                    merged,
                    base_ceilings,
                    agreed_sa_lens,
                    agreed_prefix_limits,
                    chosen_verify,
                    ctx.sa_ext_d,
                    owned_slot_gens,
                    updated_limits,
                    |max_bytes, pack| sa_upload.upload_packed_with(cuda, stream, max_bytes, pack),
                )
            })?;
        if let Some(dirty_prefix_bytes) = dirty_prefix_bytes {
            self.wave_resident.invalidate_spans(&[(
                buffers.prefix_limits_va,
                0,
                dirty_prefix_bytes,
            )]);
        }
        for meta in owned_rows_meta.iter_mut() {
            if let Some(&updated) = updated_limits.get(meta.sub_row) {
                meta.width = updated.max(1);
            }
        }
        Ok(total_rows)
    }

    /// Observe settled Narrow Phase-2 outcomes on this rank's owned lanes so
    /// the local `PromptSelfSuffixAutomaton` and `SuffixHazardEstimator` stay
    /// synchronized across Narrow decode rounds and release finished slots.
    pub(super) fn observe_narrow_sa_commit(
        &mut self,
        owned_rows_meta: &[NarrowOwnedRow],
        outcomes: &[crate::dual_mode::runtime::NarrowStepOutcome],
        lives: &[Live],
    ) {
        if !self.mtp_split_depth.sa_tail.is_pending() {
            return;
        }
        let mut commits: InlineStackVec<SaCommitLane<'_>, INLINE_NARROW_SA_LANES> =
            InlineStackVec::new();
        for meta in owned_rows_meta {
            let Some(lane) = lives.get(meta.live_idx) else {
                continue;
            };
            // Fast O(1) direct-index probe on lockstep-ordered `outcomes`,
            // falling back to linear scan only if row order diverges.
            let out = outcomes
                .get(meta.sub_row)
                .filter(|o| o.lane_id == meta.lane_id)
                .or_else(|| outcomes.iter().find(|o| o.lane_id == meta.lane_id));
            let generation = u64::try_from(meta.generation).unwrap_or(0);
            commits.push(
                SaCommitLane {
                    submission_row: Some(meta.sub_row),
                    slot: meta.slot,
                    generation,
                    prompt_ids: lane.ids.as_ref(),
                    out_ids: lane.out.as_slice(),
                    verified_drafts: out.map_or(0, |o| o.spec_offered),
                    accepted: out.map_or(0, |o| o.spec_accepted),
                    committed: out.is_some() && lane.failure.is_none(),
                    finished_or_refused: lane.done
                        || lane.failure.is_some()
                        || out.is_some_and(|o| o.finished),
                },
                owned_rows_meta.len(),
            );
        }
        if let Some(mut stats) = self
            .mtp_split_depth
            .sa_tail
            .observe_commit(commits.as_slice())
        {
            // Every rank in a Narrow SA lockstep round arms `ember_sa_tail_*`
            // emission identically so `WorldProxy`'s `Scope::Sum` never rejects
            // a follower rank whose owned `accepted_tokens` is still zero.
            self.metrics.phase.arm_sa_tail();
            // In Narrow TP4 lockstep, only rank 0 records fleet-level round,
            // triggered-lane, draft-token, and H2D byte counters while every
            // rank contributes its own owned `accepted_tokens` so `WorldProxy`
            // `Scope::Sum` never 4x overcounts.
            if self.rank != 0 {
                stats.rounds = 0;
                stats.triggered_lanes = 0;
                stats.draft_tokens = 0;
                stats.h2d_bytes = 0;
            }
            if stats.rounds > 0 || stats.accepted_tokens > 0 {
                self.metrics.phase.record_sa_tail(stats);
            }
        }
        self.sync_sa_tail_memory_metrics();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_sa_rank_skips_midpoint_sync_exhaustively_guards_all_hazards() {
        // Zero-owned follower on unmasked, non-capture, non-conflicting-engram
        // multi-verifier SA wave safely skips Phase-1 stream_sync (e.g. ranks 1..3 at C=1).
        assert!(narrow_sa_rank_skips_midpoint_sync(
            false, true, false, true, false, false, false
        ));
        // Allowed when only proposal or only verify consumes Engram, never both.
        assert!(narrow_sa_rank_skips_midpoint_sync(
            false, true, false, true, false, true, false
        ));
        assert!(narrow_sa_rank_skips_midpoint_sync(
            false, true, false, true, false, false, true
        ));
        assert!(!narrow_sa_rank_skips_midpoint_sync(
            false, true, false, true, false, true, true
        ));
        // Must NOT skip if this rank owns any lane (needs packed_drafts host read).
        assert!(!narrow_sa_rank_skips_midpoint_sync(
            false, true, true, true, false, false, false
        ));
        // Multi-verifier leader (rank 0) must ALWAYS sync to read proposal_confidence.
        assert!(!narrow_sa_rank_skips_midpoint_sync(
            true, true, false, true, false, false, false
        ));
        // Single-verifier leader owning zero lanes does not read proposal_confidence
        // or packed_drafts, so it can safely skip sync.
        assert!(narrow_sa_rank_skips_midpoint_sync(
            true, false, false, true, false, false, false
        ));
        // Masked or capture mode must NEVER skip sync.
        assert!(!narrow_sa_rank_skips_midpoint_sync(
            false, true, false, false, false, false, false
        ));
        assert!(!narrow_sa_rank_skips_midpoint_sync(
            false, true, false, true, true, false, false
        ));
    }

    #[test]
    fn with_narrow_base_ceilings_matches_inline_and_heap_paths() {
        let mk = |n: usize| -> Vec<NarrowStageMeta> {
            (0..n)
                .map(|i| NarrowStageMeta {
                    narrow_slot: i,
                    generation: 1,
                    desired_tokens: (i % 18),
                })
                .collect()
        };
        for n in [0usize, 1, 16, 32, 33, 64] {
            let meta = mk(n);
            let expected: Vec<usize> = meta.iter().map(|m| m.desired_tokens.clamp(1, 6)).collect();
            with_narrow_base_ceilings(&meta, 6, |got| assert_eq!(got, expected.as_slice()));
        }
    }

    #[test]
    fn narrow_cohort_sa_eligible_gates_open_dsml_and_saturated_cohorts_to_restore_bypass_chain() {
        use std::sync::Arc;

        let tokenizer = Arc::new(
            ember_core::Tokenizer::from_json(
                &zstd::stream::decode_all(
                    std::fs::read(
                        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                            .join("../../fixtures/deepseek-recipe/tokenizer.json.zst"),
                    )
                    .expect("read frozen DSV41 tokenizer")
                    .as_slice(),
                )
                .expect("decompress tokenizer"),
            )
            .expect("load tokenizer"),
        );
        let eos = tokenizer
            .special_id("<｜end▁of▁sentence｜>")
            .expect("EOS token");
        let mut config = ember_core::tool_parser::ParserConfig::new(
            ember_core::tool_parser::NativeToolFormat::Dsml {
                tag_separator: " ".into(),
            },
        );
        config.declared_tools = Some(vec!["bash".to_string()]);
        config.reject_duplicate_parameters = true;
        let layout = crate::packed_mask_contract::Layout {
            batch: 4,
            width: 16,
            depth: 5,
            words: tokenizer.id_bound().div_ceil(32),
            mask_va: 0x10_0000,
            drafts_va: 0x20_0000,
        };
        let masks =
            crate::serve::mtp::packed_mask::PackedMasks::new(layout, Arc::clone(&tokenizer))
                .expect("packed masks");

        let mut reasoning_lane =
            *crate::serve::MaskLane::new(&config, true, &[eos], &[]).expect("reasoning mask lane");
        let reasoning_ids = tokenizer.encode("Thinking through code").unwrap();
        let reasoning_mask = masks
            .narrow_snapshot(0, 1, &reasoning_ids, &mut reasoning_lane)
            .unwrap()
            .expect("active reasoning snapshot");

        let mut open_lane =
            *crate::serve::MaskLane::new(&config, true, &[eos], &[]).expect("open-frame mask lane");
        let open_ids = tokenizer
            .encode("Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">")
            .unwrap();
        let open_mask = masks
            .narrow_snapshot(1, 1, &open_ids, &mut open_lane)
            .unwrap()
            .expect("active open-frame snapshot");

        let mk_slot = |lane_id: u64,
                       desired_tokens: usize,
                       width_one: bool,
                       mask: Option<Arc<crate::serve::MaskLane>>| {
            NarrowCohortSlot {
                lane_id,
                owner_rank: 0,
                narrow_slot: lane_id as usize,
                desired_tokens,
                width_one,
                mask,
            }
        };

        // 1. Active unconstrained DSML reasoning lane at C=1 (`P=16`, `prop_width=6`): eligible!
        let c1_reasoning = [mk_slot(0, 6, false, Some(Arc::clone(&reasoning_mask)))];
        assert!(narrow_cohort_sa_eligible(&c1_reasoning, 6, 16, false));
        assert!(narrow_cohort_sa_eligible(&c1_reasoning, 6, 16, true));
        // C=1 at `P=6` cannot hold even 1 SA token (`1 + 6 = 7 > 6`): ineligible in both modes.
        assert!(!narrow_cohort_sa_eligible(&c1_reasoning, 6, 6, false));
        assert!(!narrow_cohort_sa_eligible(&c1_reasoning, 6, 6, true));
        // C=1 at `P=7` (`1 + 6 == 7`) holds 1 SA token: eligible in both modes.
        assert!(narrow_cohort_sa_eligible(&c1_reasoning, 6, 7, false));
        assert!(narrow_cohort_sa_eligible(&c1_reasoning, 6, 7, true));

        // 2. Active open-invoke DSML lane at C=1: ineligible in both modes (skips wasted barriers).
        let c1_open = [mk_slot(0, 6, false, Some(Arc::clone(&open_mask)))];
        assert!(!narrow_cohort_sa_eligible(&c1_open, 6, 16, false));
        assert!(!narrow_cohort_sa_eligible(&c1_open, 6, 16, true));

        // 2b. Active `Mode::DsmlValue` lane at C=1: eligible via `StopsOnly(16)`!
        let mut value_lane =
            *crate::serve::MaskLane::new(&config, true, &[eos], &[]).expect("value mask lane");
        let value_ids = tokenizer
            .encode(
                "Plan.</think>\n<｜DSML｜ calls><｜DSML｜ invoke name=\"bash\">\
                 <｜DSML｜ parameter name=\"cmd\" string=\"true\">echo hi",
            )
            .unwrap();
        let value_mask = masks
            .narrow_snapshot(2, 1, &value_ids, &mut value_lane)
            .unwrap()
            .expect("active value snapshot");
        let c1_value = [mk_slot(0, 6, false, Some(value_mask))];
        assert!(narrow_cohort_sa_eligible(&c1_value, 6, 16, false));
        assert!(narrow_cohort_sa_eligible(&c1_value, 6, 16, true));

        // 3. Mixed cohort (1 open-frame + 1 unconstrained reasoning):
        let mixed = [
            mk_slot(0, 6, false, Some(Arc::clone(&open_mask))),
            mk_slot(1, 6, false, Some(Arc::clone(&reasoning_mask))),
        ];
        assert!(narrow_cohort_sa_eligible(&mixed, 6, 32, false));
        assert!(narrow_cohort_sa_eligible(&mixed, 6, 32, true));
        // Saturated `B=2, P=12` (`2 * 6 == 12`): without confidence waterfill ineligible
        // (restores `bypass_chain`); with unified confidence waterfill (`2 + 6 = 8 <= 12`)
        // eligible so high-conf reasoning lane can take SA tokens while trimming lane 0!
        assert!(!narrow_cohort_sa_eligible(&mixed, 6, 12, false));
        assert!(narrow_cohort_sa_eligible(&mixed, 6, 12, true));
        // Tightest possible unified bound (`2 + 6 == 8`) vs impossible (`7 < 8`):
        assert!(narrow_cohort_sa_eligible(&mixed, 6, 8, true));
        assert!(!narrow_cohort_sa_eligible(&mixed, 6, 7, true));

        // 4. Unmasked saturated cohorts (`B=16, P=96` and Export #1 `B=32, P=192`):
        //    - Single-verifier (`unified_confidence = false`): ineligible -> preserves `bypass_chain`.
        //    - Adaptive multi-verifier (`unified_confidence = true`): eligible -> unlocks SA-16
        //      unified causal waterfill (matching Wide `split_stage.rs` and `allocate_narrow_sa_plan`).
        let saturated16: Vec<NarrowCohortSlot> =
            (0..16).map(|i| mk_slot(i as u64, 6, false, None)).collect();
        assert!(!narrow_cohort_sa_eligible(&saturated16, 6, 96, false));
        assert!(narrow_cohort_sa_eligible(&saturated16, 6, 96, true));
        assert!(narrow_cohort_sa_eligible(&saturated16, 6, 128, false));

        let saturated32: Vec<NarrowCohortSlot> =
            (0..32).map(|i| mk_slot(i as u64, 6, false, None)).collect();
        assert!(!narrow_cohort_sa_eligible(&saturated32, 6, 192, false));
        assert!(narrow_cohort_sa_eligible(&saturated32, 6, 192, true));
        assert!(narrow_cohort_sa_eligible(&saturated32, 6, 38, true));
        assert!(!narrow_cohort_sa_eligible(&saturated32, 6, 37, true));

        // 5. All width-one or below-proposal-width lanes: ineligible in both modes.
        let width_one = [mk_slot(0, 1, true, None), mk_slot(1, 1, true, None)];
        assert!(!narrow_cohort_sa_eligible(&width_one, 6, 32, false));
        assert!(!narrow_cohort_sa_eligible(&width_one, 6, 32, true));
        let short_tail = [mk_slot(0, 4, false, None)];
        assert!(!narrow_cohort_sa_eligible(&short_tail, 6, 16, false));
        assert!(!narrow_cohort_sa_eligible(&short_tail, 6, 16, true));
        assert!(!narrow_cohort_sa_eligible(&[], 6, 16, false));
        assert!(!narrow_cohort_sa_eligible(&[], 6, 16, true));
    }

    #[test]
    fn dsml_value_stops_only_policy_filters_stops_bytes_and_non_plain_identically_in_wide_and_narrow(
    ) {
        use crate::mtp_serve::sa_tail::{SaMidpointPreview, SaTailConfig};

        const STOP_TOK: u32 = 900;
        const PARTIAL_UTF8: u32 = 901;
        const VIS_ADDED: u32 = 902;
        let stops = [STOP_TOK];
        // Every ordinary token has byte length 4; special tokens classify cleanly.
        let classify = |tok: u32| match tok {
            VIS_ADDED => SaTokenClass::VisibleAdded,
            PARTIAL_UTF8 => SaTokenClass::OtherPlain,
            _ => SaTokenClass::PlainUtf8(4),
        };

        // 5 sequences in prompt:
        // - row 0: plain `[100..116]` with generous headroom (100B) -> full 10 SA tokens
        // - row 1: plain `[100..116]` with tight headroom (32B = 5*4 prop + 3*4 SA) -> 3 SA tokens
        // - row 2: `[200..205, 205, 206, STOP_TOK, 208..215]` -> truncates at STOP_TOK -> 2 SA tokens
        // - row 3: `[300..305, 305, PARTIAL_UTF8, 307..315]` -> DsmlValueStopsOnly truncates at 1;
        //          AllOnesPlain accepts full 10!
        // - row 4: `[400, 401, STOP_TOK, 403, 404, 405..415]` -> stop in prop_drafts -> 0 SA tokens
        let mut prompt: Vec<u32> = (100..116).collect();
        prompt.extend_from_slice(&[200, 201, 202, 203, 204, 205, 206, STOP_TOK]);
        prompt.extend(208..216);
        prompt.extend_from_slice(&[300, 301, 302, 303, 304, 305, PARTIAL_UTF8]);
        prompt.extend(307..316);
        prompt.extend_from_slice(&[400, 401, STOP_TOK, 403, 404]);
        prompt.extend(405..416);

        #[rustfmt::skip]
        let raw_drafts: Vec<i32> = vec![
            101, 102, 103, 104, 105, // row 0
            101, 102, 103, 104, 105, // row 1
            200, 201, 202, 203, 204, // row 2
            300, 301, 302, 303, 304, // row 3 (DsmlValueStopsOnly)
            300, 301, 302, 303, 304, // row 4 (AllOnesPlain on same partial UTF-8)
            400, 401, STOP_TOK as i32, 403, 404, // row 5 (stop in prop_drafts)
        ];
        let mk_view = |slot: usize, mask_policy| SaLaneView {
            slot,
            generation: (slot + 1) as u64,
            prompt_ids: &prompt,
            out_ids: &[],
            base_ceiling: 6,
            legal_phase2_ceiling: 16,
            mask_policy,
        };
        let views = [
            mk_view(
                0,
                SaMaskPolicy::DsmlValueStopsOnly {
                    max_extra_bytes: 100,
                    stop_ids: &stops,
                },
            ),
            mk_view(
                1,
                SaMaskPolicy::DsmlValueStopsOnly {
                    max_extra_bytes: 32,
                    stop_ids: &stops,
                },
            ),
            mk_view(
                2,
                SaMaskPolicy::DsmlValueStopsOnly {
                    max_extra_bytes: 100,
                    stop_ids: &stops,
                },
            ),
            mk_view(
                3,
                SaMaskPolicy::DsmlValueStopsOnly {
                    max_extra_bytes: 100,
                    stop_ids: &stops,
                },
            ),
            mk_view(4, SaMaskPolicy::AllOnesPlain),
            mk_view(
                5,
                SaMaskPolicy::DsmlValueStopsOnly {
                    max_extra_bytes: 100,
                    stop_ids: &stops,
                },
            ),
        ];

        let mut wide_rt = SaTailRuntime::new(SaTailConfig::for_test(true));
        let mut preview = SaMidpointPreview::default();
        wide_rt.build_midpoint_preview(
            &raw_drafts,
            5,
            6,
            5,
            16,
            10,
            &views,
            None,
            4096,
            classify,
            &mut preview,
        );
        assert_eq!(
            preview.sa_tokens(0),
            &[106, 107, 108, 109, 110, 111, 112, 113, 114, 115]
        );
        assert_eq!(preview.sa_tokens(1), &[106, 107, 108]);
        assert_eq!(preview.sa_tokens(2), &[205, 206]);
        assert_eq!(preview.sa_tokens(3), &[305]);
        assert_eq!(preview.sa_tokens(4).len(), 10);
        assert!(preview.sa_tokens(5).is_empty());

        let mut narrow_rt = SaTailRuntime::new(SaTailConfig::for_test(true));
        let owned_views: Vec<(usize, SaLaneView<'_>)> = views.into_iter().enumerate().collect();
        let owned = narrow_rt.extract_narrow_owned_sa_rows(
            &raw_drafts,
            5,
            6,
            5,
            16,
            10,
            &owned_views,
            4096,
            classify,
        );
        assert_eq!(owned.len(), 5);
        for row in &owned {
            assert_eq!(
                row.sa_tokens.as_slice(),
                preview.sa_tokens(row.row_idx),
                "narrow and wide must produce identical SA tokens on row {}",
                row.row_idx
            );
        }
    }

    #[test]
    fn wide_and_narrow_sa_separate_prose_and_dsml_value_hazard_regimes_end_to_end() {
        use crate::mtp_serve::sa_tail::{
            NarrowSaMergedBatch, SaCommitLane, SaMidpointPreview, SaTailConfig,
        };
        use crate::mtp_serve::{NamedSpecGraph, RoundPlan};
        use crate::session::sa_extension::SaExtensionBuffers;
        use crate::session::FeedbackMatrix;
        use ember_core::mtp::SpecGraph;
        use ember_core::SaHazardRegime;

        // Identical k=5 match on both rows: row 0 in AllOnesPlain (Prose), row 1 in
        // DsmlValueStopsOnly (DsmlValue).
        let prompt: Vec<u32> = (100..120u32).collect();
        let raw_drafts: Vec<i32> = vec![100, 101, 102, 103, 104, 100, 101, 102, 103, 104];
        let conf_rows: [&[f32]; 2] = [&[0.95f32; 5], &[0.95f32; 5]];
        let conf = FeedbackMatrix::from_rows(&conf_rows);
        let stops: [u32; 0] = [];
        let views = [
            SaLaneView {
                slot: 0,
                generation: 1,
                prompt_ids: &prompt,
                out_ids: &[],
                base_ceiling: 6,
                legal_phase2_ceiling: 16,
                mask_policy: SaMaskPolicy::AllOnesPlain,
            },
            SaLaneView {
                slot: 1,
                generation: 2,
                prompt_ids: &prompt,
                out_ids: &[],
                base_ceiling: 6,
                legal_phase2_ceiling: 16,
                mask_policy: SaMaskPolicy::DsmlValueStopsOnly {
                    max_extra_bytes: 256,
                    stop_ids: &stops,
                },
            },
        ];
        let make_verify = |packed: usize| NamedSpecGraph {
            name: format!("packed-verify2x16-drafts5-tokens{packed}"),
            graph: SpecGraph {
                batch: 2,
                drafts: 5,
                width: 16,
                packed,
            },
            device_prefix: true,
            draft_bindings: false,
            state_rows_per_request: 8,
            draft_cursor_lag: Some(0),
        };
        let tight_verify = make_verify(18);
        let wide_verify = make_verify(32);
        let buffers = SaExtensionBuffers {
            drafts_va: 0x1000,
            lengths_va: 0x2000,
            prefix_limits_va: 0x3000,
            packed_drafts_va: 0x4000,
            max_batch: 2,
            prop_depth: 5,
            ext_depth: 10,
        };

        // 1. Wide: identical k=5 match -> DsmlValue gets higher h_sa and wins tight
        //    unified waterfill budget over Prose, and commit feedback updates each
        //    regime independently without cross-contamination.
        let mut wide_rt = SaTailRuntime::new(SaTailConfig::for_test(true));
        let mut preview = SaMidpointPreview::default();
        wide_rt.build_midpoint_preview(
            &raw_drafts,
            5,
            6,
            5,
            16,
            10,
            &views,
            Some(&conf),
            4096,
            |_| SaTokenClass::PlainUtf8(4),
            &mut preview,
        );
        assert_eq!(preview.sa_match_lens, vec![5, 5]);
        assert_eq!(
            preview.sa_regimes,
            vec![SaHazardRegime::Prose, SaHazardRegime::DsmlValue]
        );
        assert!(
            preview.sa_hazards[1] > preview.sa_hazards[0] + 0.15,
            "DsmlValue k=5 hazard ({:.3}) must exceed Prose k=5 ({:.3})",
            preview.sa_hazards[1],
            preview.sa_hazards[0]
        );
        let tight_staged = wide_rt.build_phase2_plan(&preview, &tight_verify, 10, None);
        assert!(
            tight_staged.plan.sa_extension_lengths[1] > tight_staged.plan.sa_extension_lengths[0],
            "tight waterfill must allocate more SA tokens to DsmlValue ({}) than Prose ({})",
            tight_staged.plan.sa_extension_lengths[1],
            tight_staged.plan.sa_extension_lengths[0]
        );

        let before_prose_5 = wide_rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 5);
        let before_dsml_5 = wide_rt.match_len_hazard_in_regime(SaHazardRegime::DsmlValue, 5);
        let before_prose_6 = wide_rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 6);
        let full_staged = wide_rt.build_phase2_plan(&preview, &wide_verify, 10, None);
        let mut plan = RoundPlan {
            named: wide_verify.clone(),
            lengths: vec![Some(6), Some(6)],
            submitted: vec![0, 1],
            total_rows: 12,
            width_reason: None,
            probe: false,
            ledger_decision: None,
        };
        wide_rt
            .upload_and_arm_phase2_with(
                buffers,
                &wide_verify,
                10,
                &full_staged,
                &preview,
                &mut plan,
                |_, _| Ok(()),
            )
            .expect("arm wide SA");
        wide_rt.observe_commit(&[
            SaCommitLane {
                slot: 0,
                generation: 1,
                submission_row: Some(0),
                prompt_ids: &prompt,
                out_ids: &[],
                verified_drafts: 15,
                accepted: 5, // Prose k=5 miss
                committed: true,
                finished_or_refused: false,
            },
            SaCommitLane {
                slot: 1,
                generation: 2,
                submission_row: Some(1),
                prompt_ids: &prompt,
                out_ids: &[],
                verified_drafts: 15,
                accepted: 15, // DsmlValue k=5 10/10 hit
                committed: true,
                finished_or_refused: false,
            },
        ]);
        assert!(wide_rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 5) < before_prose_5);
        assert!(wide_rt.match_len_hazard_in_regime(SaHazardRegime::DsmlValue, 5) > before_dsml_5);
        assert!(
            (wide_rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 6) - before_prose_6).abs()
                < 1e-12
        );

        // 2. Narrow/CP4: exact same regime-aware hazard & commit attribution with
        //    zero changes to cross-rank `NarrowSaOwnedRow` payloads.
        let mut narrow_rt = SaTailRuntime::new(SaTailConfig::for_test(true));
        let owned_views = vec![(0usize, views[0]), (1usize, views[1])];
        let owned = narrow_rt.extract_narrow_owned_sa_rows(
            &raw_drafts,
            5,
            6,
            5,
            16,
            10,
            &owned_views,
            4096,
            |_| SaTokenClass::PlainUtf8(4),
        );
        assert_eq!(owned.len(), 2);
        assert!(
            owned[1].sa_hazard > owned[0].sa_hazard + 0.15,
            "narrow DsmlValue k=5 hazard ({:.3}) must exceed Prose ({:.3})",
            owned[1].sa_hazard,
            owned[0].sa_hazard
        );
        let merged = NarrowSaMergedBatch {
            prop_depth: 5,
            sa_ext_depth: 10,
            rows: vec![Some(owned[0].clone()), Some(owned[1].clone())],
        };
        let n_before_prose_5 = narrow_rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 5);
        let n_before_dsml_5 = narrow_rt.match_len_hazard_in_regime(SaHazardRegime::DsmlValue, 5);
        let mut updated = [6usize, 6];
        narrow_rt
            .stage_and_upload_narrow_phase2_into(
                buffers,
                &merged,
                &[6, 6],
                &[10, 10],
                &[],
                &wide_verify,
                10,
                &[Some((0, 1)), Some((1, 2))],
                &mut updated,
                |_, _| Ok(()),
            )
            .expect("stage narrow SA");
        narrow_rt.observe_commit(&[
            SaCommitLane {
                slot: 0,
                generation: 1,
                submission_row: Some(0),
                prompt_ids: &prompt,
                out_ids: &[],
                verified_drafts: 15,
                accepted: 5, // Prose k=5 miss
                committed: true,
                finished_or_refused: false,
            },
            SaCommitLane {
                slot: 1,
                generation: 2,
                submission_row: Some(1),
                prompt_ids: &prompt,
                out_ids: &[],
                verified_drafts: 15,
                accepted: 15, // DsmlValue k=5 10/10 hit
                committed: true,
                finished_or_refused: false,
            },
        ]);
        assert!(narrow_rt.match_len_hazard_in_regime(SaHazardRegime::Prose, 5) < n_before_prose_5);
        assert!(
            narrow_rt.match_len_hazard_in_regime(SaHazardRegime::DsmlValue, 5) > n_before_dsml_5
        );
    }
}
