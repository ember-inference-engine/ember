//! Multi-lane lockstep `narrow-packed_prefill*` /
//! `narrow-terminal_packed_prefill*` execution across all `W` ranks in Narrow
//! dual-mode (`TP-Attention + EP-local-MoE`).
//!
//! When `>= 2` enrolled Narrow lanes have compatible packable prompt chunks
//! ready (e.g., concurrent C2–C24 multi-turn tool-output suffixes or arrival
//! bursts), all `W` ranks stage the identical ordered cohort (owned `Live`s +
//! follower `LiveMirror`s sorted by `narrow_slot`) into a single
//! `contract_stage::prefill_batch` launch and exchange post-launch outcomes in
//! one barrier instead of launching `K` serial single-lane `narrow-prefill*`
//! waves.

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};

use super::narrow_resume::build_active_live_index;
use super::upcast_engram;
use super::{
    dual_mode_lane_id, lane_device_eos_count, lane_remaining_budget, DualModeEpochState,
    FastU64Map, Live, Serving,
};
use crate::dual_mode::live::{
    DualModeOutcomeReport, NarrowPackedPrefillLane, NextNarrowPackedEngram,
};
use crate::dual_mode::prefill_burst::{select_narrow_packed_cohort, NarrowPackedCandidate};
use crate::dual_mode::runtime::NarrowStepOutcome;
use crate::engram_delivery::{
    engram_window_fingerprint, PackedLookaheadKey, PackedLookaheadLaneKey, PackedPromptWindow,
};
use crate::serve::PrearmedEngram;

/// Joining lane candidate queued inside `apply_narrow_joins` for chunk-0
/// Deferred Engram prearming right before rank-local `init*`/`restore*` and
/// `exchange_phase2_sync`.
pub(super) enum NarrowJoinEngramTarget {
    Owner {
        lane_id: u64,
        narrow_slot: usize,
        lane_idx: usize,
    },
    Mirror {
        lane_id: u64,
        owner_rank: usize,
        narrow_slot: usize,
        ids: Arc<Vec<u32>>,
        graph: String,
        start: usize,
        end: usize,
        is_mtp: bool,
    },
}

/// Deterministic per-lane Engram lookahead key for Narrow packed prefill,
/// identical across owner and all `W - 1` follower ranks (`narrow_slot` and
/// `narrow_generation` are world-agreed at `NarrowJoin`).
#[inline]
fn narrow_packed_lane_key(
    narrow_slot: usize,
    generation: i64,
    ids: &[u32],
    start: usize,
    end: usize,
) -> PackedLookaheadLaneKey {
    PackedLookaheadLaneKey {
        slot: narrow_slot as i64,
        generation,
        start,
        end,
        prompt_hash: engram_window_fingerprint(ids, start, end),
    }
}

/// Build the `sampling_grammar_mask` row for one lane in a multi-lane packed
/// prefill cohort. Owner lanes stage their live grammar mask; follower ranks
/// mirror the owner-published `grammar_mask`; unconstrained lanes stage
/// `Disabled` (all-ones) so a previous request's row cannot leak.
fn packed_prefill_grammar_row<'a>(
    narrow_slot: usize,
    lane_id: u64,
    owner_idx: Option<usize>,
    lives: &'a [Live],
    mirrors: &'a std::collections::BTreeMap<u64, super::LiveMirror>,
) -> (usize, ember_core::stage_contract::DirectGrammarRow<'a>) {
    use ember_core::stage_contract::DirectGrammarRow;
    let entry = if let Some(idx) = owner_idx {
        match lives.get(idx).and_then(|lane| lane.grammar.as_ref()) {
            Some(grammar) => DirectGrammarRow::Mask(grammar.launch_mask()),
            None => DirectGrammarRow::Disabled,
        }
    } else {
        match mirrors
            .get(&lane_id)
            .and_then(|mirror| mirror.grammar_mask.as_deref())
        {
            Some(mask) => DirectGrammarRow::Mask(mask),
            None => DirectGrammarRow::Disabled,
        }
    };
    (narrow_slot, entry)
}

impl Serving {
    /// Arm chunk-0 Deferred Engram prefetches for newly joined Narrow lanes.
    ///
    /// When `>= 2` packable lanes join Narrow together with no other pending
    /// Narrow prefill lanes queued and `epoch.narrow_menu.prefill_batches`
    /// packs them into a Wave-0 `narrow-packed_prefill*` cohort, arms that
    /// entire cohort into **one** single `PrefetchSlot` via
    /// [`Self::prefetch_packed_prefill_lookahead`] (preventing
    /// `PREFETCH_POOL_SLOTS = 8` overflow on `C=16..32` bursts and upgrading
    /// Wave 0 to an `O(1)` pinned-plane swap). Otherwise preserves the existing
    /// per-lane 4->1 coalesced prearm loop.
    pub(super) fn prearm_narrow_join_engrams(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
        targets: Vec<NarrowJoinEngramTarget>,
        initial_narrow_wave: bool,
        cp4_max_tokens_cap: Option<usize>,
    ) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        if self.engram_delivery.is_some()
            && self.engram_full()
            && targets.len() >= 2
            && !epoch.narrow_menu.prefill_batches.is_empty()
            && self.try_prearm_narrow_join_packed_cohort(
                epoch,
                lives,
                &targets,
                initial_narrow_wave,
                cp4_max_tokens_cap,
            )?
        {
            return Ok(());
        }
        for target in targets {
            match target {
                NarrowJoinEngramTarget::Owner { lane_idx, .. } => {
                    self.prefetch_first_narrow_engram_rung(
                        &mut lives[lane_idx],
                        cp4_max_tokens_cap,
                    )?;
                }
                NarrowJoinEngramTarget::Mirror {
                    lane_id,
                    ids,
                    graph,
                    start,
                    end,
                    ..
                } => {
                    let mut armed: Option<PrearmedEngram> = None;
                    self.prefetch_prefill_lookahead(
                        &ids, &graph, 0, start, end, false, &mut armed,
                    )?;
                    if let Some(prearmed) = armed {
                        epoch.mirror_prearmed.insert(lane_id, prearmed);
                    }
                }
            }
        }
        Ok(())
    }

    /// Predict Wave 0 of a multi-lane Narrow join burst using the exact
    /// [`select_narrow_packed_cohort`] planner and arm its Engram rows into one
    /// single `PrefetchSlot`. Returns `Ok(true)` iff Wave 0 was armed as a
    /// packed cohort.
    fn try_prearm_narrow_join_packed_cohort(
        &mut self,
        epoch: &DualModeEpochState,
        lives: &[Live],
        targets: &[NarrowJoinEngramTarget],
        initial_narrow_wave: bool,
        cp4_max_tokens_cap: Option<usize>,
    ) -> Result<bool> {
        // When other enrolled Narrow lanes already have pending prefill, let
        // per-lane prearming run so Wave 0 can freely combine old + new lanes.
        if !initial_narrow_wave {
            let target_ids: Vec<u64> = targets
                .iter()
                .map(|t| match t {
                    NarrowJoinEngramTarget::Owner { lane_id, .. }
                    | NarrowJoinEngramTarget::Mirror { lane_id, .. } => *lane_id,
                })
                .collect();
            let other_owned_prefill = lives.iter().any(|l| {
                if l.done || (l.mtp_prefill.is_none() && l.prefill.is_none()) {
                    return false;
                }
                let lid = dual_mode_lane_id(self.rank, l.lane_uid);
                epoch.enrolled_lanes.contains(&lid) && !target_ids.contains(&lid)
            });
            let other_mirror_prefill = epoch
                .mirrors
                .iter()
                .any(|(lid, m)| !target_ids.contains(lid) && m.consumed_tokens < m.ids.len());
            if other_owned_prefill || other_mirror_prefill {
                return Ok(false);
            }
        }

        let graph_index = self.dp_ep_graph_index();
        struct JoinCand<'a> {
            lane_id: u64,
            owner_rank: usize,
            narrow_slot: usize,
            generation: i64,
            ids: &'a [u32],
            prompt_start: usize,
            prompt_end: usize,
            sample: bool,
            is_mtp: bool,
            packable: bool,
            sampling: Option<&'a ember_core::stage::Sampling>,
            budget: u32,
        }

        let mut cands: Vec<JoinCand<'_>> = Vec::with_capacity(targets.len());
        for target in targets {
            match target {
                NarrowJoinEngramTarget::Owner {
                    lane_id,
                    narrow_slot,
                    lane_idx,
                } => {
                    let Some(lane) = lives.get(*lane_idx) else {
                        continue;
                    };
                    let (reports, start_next, is_mtp) = if let Some(st) = lane.mtp_prefill.as_ref()
                    {
                        (st.reports.as_slice(), st.next, true)
                    } else if let Some(st) = lane.prefill.as_ref() {
                        (st.reports.as_slice(), st.next, false)
                    } else {
                        continue;
                    };
                    let Some(first_idx) = (start_next..reports.len())
                        .find(|&i| !graph_index.is_state_transfer(&reports[i].graph))
                    else {
                        continue;
                    };
                    let (rung_opt, _, _) = self.build_next_narrow_prefill_rung_with_cp4_cap(
                        &graph_index,
                        lane,
                        is_mtp,
                        &reports[first_idx],
                        cp4_max_tokens_cap,
                    );
                    let Some(rung) = rung_opt else {
                        continue;
                    };
                    if rung.prompt_end <= rung.prompt_start || rung.prompt_end > lane.ids.len() {
                        continue;
                    }
                    cands.push(JoinCand {
                        lane_id: *lane_id,
                        owner_rank: self.rank,
                        narrow_slot: *narrow_slot,
                        generation: lane.resume.generation,
                        ids: &lane.ids,
                        prompt_start: rung.prompt_start,
                        prompt_end: rung.prompt_end,
                        sample: rung.sample,
                        is_mtp: rung.is_mtp,
                        packable: rung.packable,
                        sampling: Some(&lane.sampling),
                        budget: lane_remaining_budget(lane),
                    });
                }
                NarrowJoinEngramTarget::Mirror {
                    lane_id,
                    owner_rank,
                    narrow_slot,
                    ids,
                    graph,
                    start,
                    end,
                    is_mtp,
                } => {
                    let Some(mirror) = epoch.mirrors.get(lane_id) else {
                        continue;
                    };
                    let s = (*start).min(ids.len());
                    let e = (*end).min(ids.len());
                    if e <= s {
                        continue;
                    }
                    let packable =
                        !graph.starts_with("cp4_") && graph_index.is_prefill_graph(graph);
                    cands.push(JoinCand {
                        lane_id: *lane_id,
                        owner_rank: *owner_rank,
                        narrow_slot: *narrow_slot,
                        generation: mirror.generation,
                        ids: &mirror.ids,
                        prompt_start: s,
                        prompt_end: e,
                        sample: e >= ids.len(),
                        is_mtp: *is_mtp,
                        packable,
                        sampling: Some(&mirror.sampling),
                        budget: mirror.budget,
                    });
                }
            }
        }
        drop(graph_index);
        if cands.len() < 2 {
            return Ok(false);
        }
        // Match `decide_step`'s deterministic `(narrow_slot, lane_id)` ordering.
        cands.sort_unstable_by_key(|c| (c.narrow_slot, c.lane_id));

        let pack_candidates: Vec<NarrowPackedCandidate<'_>> = cands
            .iter()
            .filter(|c| c.packable)
            .map(|c| NarrowPackedCandidate {
                lane_id: c.lane_id,
                owner_rank: c.owner_rank,
                narrow_slot: c.narrow_slot,
                prompt_start: c.prompt_start,
                prompt_end: c.prompt_end,
                sample: c.sample,
                is_mtp: c.is_mtp,
                sampling: c.sampling,
                budget: c.budget,
            })
            .collect();
        let Some(cohort) = select_narrow_packed_cohort(&epoch.narrow_menu, &pack_candidates) else {
            return Ok(false);
        };
        let has_terminal_single = !cohort.sample && cands.iter().any(|c| c.sample);
        if has_terminal_single || !self.engram_consumes(&cohort.graph) {
            return Ok(false);
        }

        let mut lane_keys = Vec::with_capacity(cohort.lanes.len());
        let mut windows = Vec::with_capacity(cohort.lanes.len());
        for item in &cohort.lanes {
            let pos = cands
                .partition_point(|c| (c.narrow_slot, c.lane_id) < (item.narrow_slot, item.lane_id));
            let Some(cand) = cands
                .get(pos)
                .filter(|c| c.narrow_slot == item.narrow_slot && c.lane_id == item.lane_id)
                .or_else(|| cands.iter().find(|c| c.lane_id == item.lane_id))
            else {
                return Ok(false);
            };
            if item.prompt_start >= item.prompt_end || item.prompt_end > cand.ids.len() {
                return Ok(false);
            }
            lane_keys.push(narrow_packed_lane_key(
                item.narrow_slot,
                cand.generation,
                cand.ids,
                item.prompt_start,
                item.prompt_end,
            ));
            windows.push(PackedPromptWindow {
                prompt: cand.ids,
                start: item.prompt_start,
                end: item.prompt_end,
            });
        }
        self.prefetch_packed_prefill_lookahead(
            &cohort.graph,
            PackedLookaheadKey { lanes: lane_keys },
            &windows,
        )
    }

    /// Arm wave `k + 1`'s CPU-only `Deferred` Engram host gather across all
    /// `W` ranks (1 single `PrefetchSlot` for a predicted next packed cohort,
    /// or 1 per-lane gather on owner + followers for a trailing single-lane
    /// Narrow prefill). Returns `Ok(true)` iff a new arm was stored here.
    fn arm_narrow_packed_next_engram(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
        next: &NextNarrowPackedEngram,
    ) -> Result<bool> {
        if self.engram_delivery.is_none() || !self.engram_full() {
            return Ok(false);
        }
        match next {
            NextNarrowPackedEngram::Packed { graph, lanes } => {
                if lanes.len() < 2 || !self.engram_consumes(graph) {
                    return Ok(false);
                }
                let owned_count = lanes
                    .iter()
                    .filter(|item| item.owner_rank == self.rank)
                    .count();
                let owned_index_map: Option<FastU64Map<usize>> =
                    if owned_count > 2 && lives.len() > 16 {
                        Some(build_active_live_index(self.rank, lives))
                    } else {
                        None
                    };
                let mut lane_keys = Vec::with_capacity(lanes.len());
                let mut windows = Vec::with_capacity(lanes.len());
                for item in lanes {
                    if item.owner_rank == self.rank {
                        let Some(lane) = (if let Some(ref map) = owned_index_map {
                            map.get(&item.lane_id).map(|&idx| &lives[idx])
                        } else {
                            lives.iter().find(|l| {
                                !l.done && dual_mode_lane_id(self.rank, l.lane_uid) == item.lane_id
                            })
                        }) else {
                            return Ok(false);
                        };
                        if lane.restore_refused()
                            || item.prompt_start >= item.prompt_end
                            || item.prompt_end > lane.ids.len()
                        {
                            return Ok(false);
                        }
                        lane_keys.push(narrow_packed_lane_key(
                            item.narrow_slot,
                            lane.resume.generation,
                            &lane.ids,
                            item.prompt_start,
                            item.prompt_end,
                        ));
                        windows.push(PackedPromptWindow {
                            prompt: &lane.ids,
                            start: item.prompt_start,
                            end: item.prompt_end,
                        });
                    } else {
                        let Some(mirror) = epoch.mirrors.get(&item.lane_id) else {
                            return Ok(false);
                        };
                        if item.prompt_start >= item.prompt_end
                            || item.prompt_end > mirror.ids.len()
                        {
                            return Ok(false);
                        }
                        lane_keys.push(narrow_packed_lane_key(
                            item.narrow_slot,
                            mirror.generation,
                            &mirror.ids,
                            item.prompt_start,
                            item.prompt_end,
                        ));
                        windows.push(PackedPromptWindow {
                            prompt: &mirror.ids,
                            start: item.prompt_start,
                            end: item.prompt_end,
                        });
                    }
                }
                self.prefetch_packed_prefill_lookahead(
                    graph,
                    PackedLookaheadKey { lanes: lane_keys },
                    &windows,
                )
            }
            NextNarrowPackedEngram::Single {
                lane_id,
                owner_rank,
                graph,
                prompt_start,
                prompt_end,
            } => {
                if !self.engram_consumes(graph) {
                    return Ok(false);
                }
                if *owner_rank == self.rank {
                    let Some(lane) = lives
                        .iter_mut()
                        .find(|l| !l.done && dual_mode_lane_id(self.rank, l.lane_uid) == *lane_id)
                    else {
                        return Ok(false);
                    };
                    if lane.restore_refused() {
                        return Ok(false);
                    }
                    let next_seq = self.submission.saturating_add(1);
                    let Live {
                        ids,
                        prefill,
                        mtp_prefill,
                        ..
                    } = lane;
                    let prearmed = if let Some(st) = mtp_prefill.as_mut() {
                        &mut st.prearmed
                    } else if let Some(st) = prefill.as_mut() {
                        &mut st.prearmed
                    } else {
                        return Ok(false);
                    };
                    if prearmed.is_some() {
                        return Ok(false);
                    }
                    self.prefetch_prefill_lookahead(
                        ids,
                        graph,
                        next_seq,
                        *prompt_start,
                        *prompt_end,
                        false,
                        prearmed,
                    )?;
                    Ok(prearmed.is_some())
                } else {
                    if epoch.mirror_prearmed.contains_key(lane_id) {
                        return Ok(false);
                    }
                    let Some(mirror) = epoch.mirrors.get(lane_id) else {
                        return Ok(false);
                    };
                    let mut armed: Option<PrearmedEngram> = None;
                    self.prefetch_prefill_lookahead(
                        &mirror.ids,
                        graph,
                        0,
                        *prompt_start,
                        *prompt_end,
                        false,
                        &mut armed,
                    )?;
                    if let Some(prearmed) = armed {
                        epoch.mirror_prearmed.insert(*lane_id, prearmed);
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                }
            }
        }
    }

    /// Release a pre-launched wave `k + 1` Engram arm if wave `k`'s launch fails.
    fn clear_narrow_packed_next_engram(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut [Live],
        next: &NextNarrowPackedEngram,
    ) {
        match next {
            NextNarrowPackedEngram::Packed { .. } => {
                self.clear_packed_engram_lookahead();
            }
            NextNarrowPackedEngram::Single {
                lane_id,
                owner_rank,
                ..
            } => {
                if *owner_rank == self.rank {
                    if let Some(lane) = lives
                        .iter_mut()
                        .find(|l| !l.done && dual_mode_lane_id(self.rank, l.lane_uid) == *lane_id)
                    {
                        upcast_engram::clear_lane_prearmed(lane, lane.mtp_prefill.is_some());
                    }
                } else {
                    epoch.mirror_prearmed.remove(lane_id);
                }
            }
        }
    }
}

/// Operations driving the launch -> post-launch lookahead arm -> stream drain ->
/// Engram finish -> error-cleanup lifecycle of a Narrow packed prefill wave.
trait NarrowPackedLaunchOps {
    type Ticket;

    fn launch(&mut self) -> Result<Option<Self::Ticket>>;
    fn arm_next_engram(&mut self) -> Result<bool>;
    fn stream_sync(&mut self) -> Result<()>;
    fn finish_engram_after(&mut self, sync_res: Result<()>) -> Result<()>;
    fn mark_stream_drained(&mut self);
    fn clear_next_engram(&mut self);
    fn settle_abandoned_upload(&mut self);
}

/// Execute wave `k`'s launch/sync/Engram-finish lifecycle and return whether
/// wave `k + 1`'s Engram lookahead is armed upon `Ok`.
///
/// Guarantees:
/// - Both pre-launched (`prelaunched_next == true`) and post-launched
///   (`arm_next_engram() -> Ok(true)`) wave `k + 1` Engram arms are cleared on
///   any launch, sync, Engram-finish, or lookahead-arm error.
/// - As soon as `stream_sync()` returns `Ok(())`, `mark_stream_drained()` runs
///   immediately so subsequent `finish_engram_after` or `arm_next_engram`
///   failures never call `settle_abandoned_upload()` on an already-drained
///   stream.
/// - When `stream_sync()` fails or is never reached, `settle_abandoned_upload()`
///   always runs to drain or conservatively detach in-flight pageable uploads.
fn run_narrow_packed_launch_lifecycle<O: NarrowPackedLaunchOps>(
    ops: &mut O,
    prelaunched_next: bool,
) -> Result<bool> {
    let mut armed_next = prelaunched_next;
    let mut stream_synced = false;

    let res = (|| -> Result<()> {
        let ticket = ops.launch()?;
        let next_res = if !prelaunched_next && ticket.is_some() {
            match ops.arm_next_engram() {
                Ok(armed) => {
                    armed_next |= armed;
                    Ok(())
                }
                Err(err) => Err(err),
            }
        } else {
            Ok(())
        };
        let sync_res = ops.stream_sync();
        if sync_res.is_ok() {
            ops.mark_stream_drained();
            stream_synced = true;
        }
        let final_res = if ticket.is_some() {
            ops.finish_engram_after(sync_res)
        } else {
            sync_res
        };
        drop(ticket);
        final_res?;
        next_res
    })();

    if let Err(err) = res {
        if armed_next {
            ops.clear_next_engram();
        }
        if !stream_synced {
            ops.settle_abandoned_upload();
        }
        return Err(err);
    }

    Ok(armed_next)
}

struct NarrowPackedLaunchCtx<'a> {
    serving: &'a mut Serving,
    epoch: &'a mut DualModeEpochState,
    lives: &'a mut [Live],
    exec: u64,
    graph: &'a str,
    cohort_seq: i64,
    engram_tokens: usize,
    engram_live: usize,
    packed_prearmed: Option<crate::engram_delivery::PendingPrefetch>,
    stitched_pendings: Option<Vec<crate::engram_delivery::PendingPrefetch>>,
    next_engram: Option<&'a NextNarrowPackedEngram>,
    staged: &'a mut crate::serve::mtp::wave_upload::PageableUploadOwner,
    enqueued: bool,
}

impl NarrowPackedLaunchOps for NarrowPackedLaunchCtx<'_> {
    type Ticket = crate::engram_delivery::EngramTicketGuard;

    fn launch(&mut self) -> Result<Option<Self::Ticket>> {
        if let Some(pending) = self.packed_prearmed.take() {
            self.serving.launch_with_engram_packed_prearmed(
                self.exec,
                self.graph,
                self.cohort_seq,
                self.engram_tokens,
                pending,
            )
        } else if let Some(pendings) = self.stitched_pendings.take() {
            self.serving.launch_with_engram_prearmed_concat(
                self.exec,
                self.graph,
                self.cohort_seq,
                self.engram_tokens,
                pendings,
            )
        } else {
            self.serving.launch_with_engram(
                self.exec,
                self.graph,
                self.cohort_seq,
                self.engram_tokens,
                self.engram_live,
            )
        }
    }

    fn arm_next_engram(&mut self) -> Result<bool> {
        match self.next_engram {
            Some(next) => self
                .serving
                .arm_narrow_packed_next_engram(self.epoch, self.lives, next),
            None => Ok(false),
        }
    }

    fn stream_sync(&mut self) -> Result<()> {
        self.serving.s.cuda.stream_sync(self.serving.stream)
    }

    fn finish_engram_after(&mut self, sync_res: Result<()>) -> Result<()> {
        self.serving.finish_engram_after(sync_res)
    }

    fn mark_stream_drained(&mut self) {
        self.staged.mark_drained();
        self.serving.prefill_upload_synced();
    }

    fn clear_next_engram(&mut self) {
        if let Some(next) = self.next_engram {
            self.serving
                .clear_narrow_packed_next_engram(self.epoch, self.lives, next);
        }
    }

    fn settle_abandoned_upload(&mut self) {
        self.serving
            .settle_abandoned_prefill_upload(self.staged, self.enqueued);
    }
}

#[cfg(test)]
mod launch_lifecycle_tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use anyhow::anyhow;

    use super::*;

    struct MockTicket(Rc<RefCell<Vec<&'static str>>>);

    impl Drop for MockTicket {
        fn drop(&mut self) {
            self.0.borrow_mut().push("drop_ticket");
        }
    }

    struct MockLaunchOps {
        events: Rc<RefCell<Vec<&'static str>>>,
        launch_outcome: Option<Result<bool>>,
        arm_outcome: Option<Result<bool>>,
        sync_outcome: Option<Result<()>>,
        finish_engram_err: Option<anyhow::Error>,
    }

    impl MockLaunchOps {
        fn new(
            launch_outcome: Result<bool>,
            arm_outcome: Result<bool>,
            sync_outcome: Result<()>,
            finish_engram_err: Option<anyhow::Error>,
        ) -> Self {
            Self {
                events: Rc::new(RefCell::new(Vec::new())),
                launch_outcome: Some(launch_outcome),
                arm_outcome: Some(arm_outcome),
                sync_outcome: Some(sync_outcome),
                finish_engram_err,
            }
        }

        fn events(&self) -> Vec<&'static str> {
            self.events.borrow().clone()
        }
    }

    impl NarrowPackedLaunchOps for MockLaunchOps {
        type Ticket = MockTicket;

        fn launch(&mut self) -> Result<Option<Self::Ticket>> {
            self.events.borrow_mut().push("launch");
            match self.launch_outcome.take().expect("single launch call") {
                Ok(true) => Ok(Some(MockTicket(Rc::clone(&self.events)))),
                Ok(false) => Ok(None),
                Err(err) => Err(err),
            }
        }

        fn arm_next_engram(&mut self) -> Result<bool> {
            self.events.borrow_mut().push("arm_next");
            self.arm_outcome.take().expect("single arm_next call")
        }

        fn stream_sync(&mut self) -> Result<()> {
            self.events.borrow_mut().push("stream_sync");
            self.sync_outcome.take().expect("single stream_sync call")
        }

        fn finish_engram_after(&mut self, sync_res: Result<()>) -> Result<()> {
            match sync_res {
                Ok(()) => {
                    self.events.borrow_mut().push("finish_engram_after:ok");
                    self.finish_engram_err.take().map_or(Ok(()), Err)
                }
                Err(err) => {
                    self.events.borrow_mut().push("finish_engram_after:err");
                    Err(err)
                }
            }
        }

        fn mark_stream_drained(&mut self) {
            self.events.borrow_mut().push("mark_stream_drained");
        }

        fn clear_next_engram(&mut self) {
            self.events.borrow_mut().push("clear_next_engram");
        }

        fn settle_abandoned_upload(&mut self) {
            self.events.borrow_mut().push("settle_abandoned_upload");
        }
    }

    #[test]
    fn post_launch_arm_clears_next_engram_and_settles_upload_on_stream_sync_error() {
        let mut ops = MockLaunchOps::new(
            Ok(true),
            Ok(true),
            Err(anyhow!("cuda stream sync failed")),
            None,
        );
        let err = run_narrow_packed_launch_lifecycle(&mut ops, false)
            .expect_err("stream sync error must propagate");
        assert!(err.to_string().contains("cuda stream sync failed"));
        assert_eq!(
            ops.events(),
            vec![
                "launch",
                "arm_next",
                "stream_sync",
                "finish_engram_after:err",
                "drop_ticket",
                "clear_next_engram",
                "settle_abandoned_upload",
            ]
        );
    }

    #[test]
    fn post_launch_arm_clears_next_engram_and_skips_abandoned_settle_when_finish_engram_fails_after_sync(
    ) {
        let mut ops = MockLaunchOps::new(
            Ok(true),
            Ok(true),
            Ok(()),
            Some(anyhow!("engram worker failed")),
        );
        let err = run_narrow_packed_launch_lifecycle(&mut ops, false)
            .expect_err("engram finish error must propagate");
        assert!(err.to_string().contains("engram worker failed"));
        assert_eq!(
            ops.events(),
            vec![
                "launch",
                "arm_next",
                "stream_sync",
                "mark_stream_drained",
                "finish_engram_after:ok",
                "drop_ticket",
                "clear_next_engram",
            ]
        );
    }

    #[test]
    fn post_launch_arm_error_after_successful_sync_marks_drained_without_abandoned_settle() {
        let mut ops = MockLaunchOps::new(
            Ok(true),
            Err(anyhow!("prefetch pool exhausted")),
            Ok(()),
            None,
        );
        let err = run_narrow_packed_launch_lifecycle(&mut ops, false)
            .expect_err("arm_next error must propagate after draining launch");
        assert!(err.to_string().contains("prefetch pool exhausted"));
        assert_eq!(
            ops.events(),
            vec![
                "launch",
                "arm_next",
                "stream_sync",
                "mark_stream_drained",
                "finish_engram_after:ok",
                "drop_ticket",
            ]
        );
    }

    #[test]
    fn prelaunched_arm_and_happy_paths_preserve_cleanup_and_armed_return() {
        let mut launch_fail =
            MockLaunchOps::new(Err(anyhow!("graph launch failed")), Ok(false), Ok(()), None);
        let err = run_narrow_packed_launch_lifecycle(&mut launch_fail, true)
            .expect_err("launch error must propagate");
        assert!(err.to_string().contains("graph launch failed"));
        assert_eq!(
            launch_fail.events(),
            vec!["launch", "clear_next_engram", "settle_abandoned_upload"]
        );

        let mut happy_armed = MockLaunchOps::new(Ok(true), Ok(true), Ok(()), None);
        assert!(run_narrow_packed_launch_lifecycle(&mut happy_armed, false)
            .expect("happy post-launch arm should succeed"));
        assert_eq!(
            happy_armed.events(),
            vec![
                "launch",
                "arm_next",
                "stream_sync",
                "mark_stream_drained",
                "finish_engram_after:ok",
                "drop_ticket",
            ]
        );

        let mut no_ticket = MockLaunchOps::new(Ok(false), Ok(true), Ok(()), None);
        assert!(!run_narrow_packed_launch_lifecycle(&mut no_ticket, false)
            .expect("non-engram launch should succeed"));
        assert_eq!(
            no_ticket.events(),
            vec!["launch", "stream_sync", "mark_stream_drained"]
        );
    }
}

impl Serving {
    /// Execute one lockstep multi-lane `narrow-packed_prefill*` /
    /// `narrow-terminal_packed_prefill*` launch across all `W` ranks and
    /// synchronize post-rung state via a single `exchange_outcomes` barrier.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn run_narrow_packed_prefill_step(
        &mut self,
        epoch: &mut DualModeEpochState,
        lives: &mut Vec<Live>,
        graph: &str,
        sample: bool,
        is_mtp: bool,
        lanes: &[NarrowPackedPrefillLane],
        next_engram: Option<&NextNarrowPackedEngram>,
        fingerprint: ember_cuda::BatchFingerprint,
        first_error: &mut Option<anyhow::Error>,
    ) -> Result<()> {
        self.launch_gate_graph = None;
        self.launch_fingerprint = Some(fingerprint);
        let mut my_outcomes = Vec::new();
        let mut my_masks = Vec::new();

        #[cfg(test)]
        if self.s.session.is_none() {
            crate::serve::sim4::sleep_prefill();
            self.launch(0, graph)?;
            let cohort_seq = self.submission.saturating_add(1).max(1);
            self.submission = cohort_seq;
            self.prefill_launches = self.prefill_launches.saturating_add(1);
            let completion_frames = self.completion_frame_count();
            let cohort_frame = cohort_seq.rem_euclid(completion_frames) as usize;
            let now = Instant::now();
            for item in lanes {
                if item.owner_rank != self.rank {
                    continue;
                }
                if let Some(lane_idx) = lives.iter().position(|l| {
                    !l.done && dual_mode_lane_id(self.rank, l.lane_uid) == item.lane_id
                }) {
                    let lane = &mut lives[lane_idx];
                    if lane.per_request.prefill_started.is_none() {
                        lane.per_request.prefill_started = Some(now);
                    }
                    if let Some(st) = lane.mtp_prefill.as_mut() {
                        st.whole_ladder = false;
                    } else if let Some(st) = lane.prefill.as_mut() {
                        st.whole_ladder = false;
                    }
                    crate::serve::sim4::note_prefill(lane.slot, graph);
                    self.finish_packed_lane_post_launch(
                        &mut lives[lane_idx],
                        graph,
                        sample,
                        is_mtp,
                        cohort_seq,
                        cohort_frame,
                        completion_frames,
                    )?;
                    let lane = &lives[lane_idx];
                    let consumed_delta = item.prompt_end.saturating_sub(item.prompt_start);
                    self.metrics
                        .phase
                        .live_tokens()
                        .record_prefill(consumed_delta as u64);
                    let pending = lane
                        .mtp
                        .as_ref()
                        .and_then(|s| s.lane.pending)
                        .or_else(|| u32::try_from(lane.pending).ok());
                    my_outcomes.push(NarrowStepOutcome {
                        lane_id: item.lane_id,
                        accepted_tokens: consumed_delta,
                        new_pending_token: pending,
                        finished: lane.done,
                        newly_completed_blocks: Vec::new(),
                        spec_offered: 0,
                        spec_accepted: 0,
                    });
                    let mask = lane
                        .grammar
                        .as_ref()
                        .map(|g| Arc::from(g.launch_mask().to_vec().into_boxed_slice()));
                    my_masks.push((item.lane_id, mask));
                }
            }
            self.sweep_done_lanes(lives, first_error);
            super::narrow_split::append_deferred_retired_outcomes(
                &mut epoch.deferred_retired_lanes,
                &mut my_outcomes,
            );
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
            self.apply_mirror_outcomes(epoch, &batch);
            return Ok(());
        }

        // Real CUDA multi-lane packed narrow prefill: build the executable and
        // resolve Engram row extent BEFORE enqueueing pageable DMA writes
        // (`#563` upload-safety), then stage owned `Live` + follower `LiveMirror`
        // rows identically across all `W` ranks via `contract_stage::prefill_batch`.
        let execution_rows = self
            .dp_ep_graph_index()
            .state_rows_per_request(graph, &self.contracts.model.graphs)
            .unwrap_or(1)
            .max(u64::try_from(self.state_block_rows.max(1)).unwrap_or(1));
        let total_tokens: usize = lanes
            .iter()
            .map(|l| l.prompt_end.saturating_sub(l.prompt_start))
            .sum();
        let exec = self.ensure_built(graph, false, None, None)?;
        let (engram_tokens, engram_live) = if self.engram_full() && self.engram_consumes(graph) {
            let rows = self.engram_rows_for(graph)?;
            (rows, total_tokens.min(rows))
        } else {
            (0, 0)
        };

        const INLINE_LANES: usize = 32;
        let now = Instant::now();
        let mut stack_owner_indices = [None::<usize>; INLINE_LANES];
        let mut heap_owner_indices: Vec<Option<usize>> = Vec::new();
        let owner_indices: &mut [Option<usize>] = if lanes.len() <= INLINE_LANES {
            &mut stack_owner_indices[..lanes.len()]
        } else {
            heap_owner_indices.resize(lanes.len(), None);
            &mut heap_owner_indices
        };
        let owned_count = lanes
            .iter()
            .filter(|item| item.owner_rank == self.rank)
            .count();
        let owned_index_map: Option<FastU64Map<usize>> = if owned_count > 2 && lives.len() > 16 {
            Some(build_active_live_index(self.rank, lives))
        } else {
            None
        };
        for (item, slot_out) in lanes.iter().zip(owner_indices.iter_mut()) {
            if item.owner_rank == self.rank {
                let idx = if let Some(ref map) = owned_index_map {
                    map.get(&item.lane_id).copied()
                } else {
                    lives.iter().position(|l| {
                        !l.done && dual_mode_lane_id(self.rank, l.lane_uid) == item.lane_id
                    })
                }
                .with_context(|| {
                    format!(
                        "rank {} missing owned lane {} for narrow packed prefill {graph}",
                        self.rank, item.lane_id
                    )
                })?;
                let lane = &mut lives[idx];
                if lane.per_request.prefill_started.is_none() {
                    lane.per_request.prefill_started = Some(now);
                }
                if let Some(st) = lane.mtp_prefill.as_mut() {
                    st.whole_ladder = false;
                } else if let Some(st) = lane.prefill.as_mut() {
                    st.whole_ladder = false;
                }
                *slot_out = Some(idx);
            }
        }
        let engram_active = engram_tokens > 0 && !lanes.is_empty();
        let (mut packed_prearmed, stitch) =
            if let Some(delivery) = self.engram_delivery.as_mut().filter(|_| engram_active) {
                let gathers = lanes
                    .iter()
                    .zip(owner_indices.iter())
                    .map(|(item, owner_idx)| {
                        let arm = if let Some(idx) = *owner_idx {
                            let lane = &lives[idx];
                            lane.mtp_prefill
                                .as_ref()
                                .and_then(|s| s.prearmed.as_ref())
                                .or_else(|| lane.prefill.as_ref().and_then(|s| s.prearmed.as_ref()))
                        } else {
                            epoch.mirror_prearmed.get(&item.lane_id)
                        };
                        match arm {
                            Some(PrearmedEngram::Gathered { pending, .. }) => Some(pending),
                            _ => None,
                        }
                    });
                delivery.select_packed_prefetch(gathers, |pos| {
                    let item = &lanes[pos];
                    if let Some(idx) = owner_indices[pos] {
                        let lane = &lives[idx];
                        let start = item.prompt_start.min(lane.ids.len());
                        let end = item.prompt_end.min(lane.ids.len());
                        narrow_packed_lane_key(
                            item.narrow_slot,
                            lane.resume.generation,
                            &lane.ids,
                            start,
                            end,
                        )
                    } else if let Some(mirror) = epoch.mirrors.get(&item.lane_id) {
                        let start = item.prompt_start.min(mirror.ids.len());
                        let end = item.prompt_end.min(mirror.ids.len());
                        narrow_packed_lane_key(
                            item.narrow_slot,
                            mirror.generation,
                            &mirror.ids,
                            start,
                            end,
                        )
                    } else {
                        PackedLookaheadLaneKey {
                            slot: item.narrow_slot as i64,
                            generation: -1,
                            start: item.prompt_start,
                            end: item.prompt_end,
                            prompt_hash: 0,
                        }
                    }
                })
            } else {
                (None, false)
            };
        if total_tokens == 0 || total_tokens > engram_tokens {
            packed_prearmed = None;
        }
        let mut stitched_pendings: Option<Vec<crate::engram_delivery::PendingPrefetch>> =
            (engram_active && packed_prearmed.is_none() && stitch)
                .then(|| Vec::with_capacity(lanes.len()));
        let mut stitched_tokens = 0usize;
        for (item, owner_idx) in lanes.iter().zip(owner_indices.iter()) {
            if let Some(idx) = *owner_idx {
                let lane = &mut lives[idx];
                let mut raw_prearmed = upcast_engram::take_lane_prearmed_for_upcast(lane);
                let matched = stitched_pendings.is_some().then(|| {
                    upcast_engram::take_upcast_prearmed_pending(
                        &mut raw_prearmed,
                        engram_tokens > 0,
                        &lane.ids,
                        item.prompt_start,
                        item.prompt_end,
                        engram_tokens,
                        None,
                    )
                });
                drop(raw_prearmed);
                if let Some(pendings) = stitched_pendings.as_mut() {
                    if let Some(Some(p)) = matched {
                        stitched_tokens = stitched_tokens
                            .saturating_add(item.prompt_end.saturating_sub(item.prompt_start));
                        pendings.push(p);
                    } else {
                        stitched_pendings = None;
                    }
                }
            } else {
                let mut raw_prearmed = epoch.mirror_prearmed.remove(&item.lane_id);
                let matched = stitched_pendings.is_some().then(|| {
                    epoch.mirrors.get(&item.lane_id).and_then(|mirror| {
                        let start = item.prompt_start.min(mirror.ids.len());
                        let end = item.prompt_end.min(mirror.ids.len());
                        upcast_engram::take_upcast_prearmed_pending(
                            &mut raw_prearmed,
                            engram_tokens > 0,
                            &mirror.ids,
                            start,
                            end,
                            engram_tokens,
                            None,
                        )
                    })
                });
                drop(raw_prearmed);
                if let Some(pendings) = stitched_pendings.as_mut() {
                    if let Some(Some(p)) = matched {
                        stitched_tokens = stitched_tokens
                            .saturating_add(item.prompt_end.saturating_sub(item.prompt_start));
                        pendings.push(p);
                    } else {
                        stitched_pendings = None;
                    }
                }
            }
        }
        if stitched_tokens == 0 || stitched_tokens > engram_tokens {
            stitched_pendings = None;
        }

        let extra_grammar_words = sample
            .then(|| {
                self.grammar
                    .as_ref()
                    .map(|b| b.mask_words)
                    .filter(|&w| w > 0)
            })
            .flatten();
        let cohort_seq = self.submission.saturating_add(1).max(1);
        let (frame, cohort_report) = {
            let mut batch_lanes: Vec<crate::contract_stage::PrefillBatchLaneRef<'_>> =
                Vec::with_capacity(lanes.len());
            let mut stack_gram = [(
                0usize,
                ember_core::stage_contract::DirectGrammarRow::Disabled,
            ); INLINE_LANES];
            let mut heap_gram: Vec<(usize, ember_core::stage_contract::DirectGrammarRow<'_>)> =
                if extra_grammar_words.is_some() && lanes.len() > INLINE_LANES {
                    Vec::with_capacity(lanes.len())
                } else {
                    Vec::new()
                };
            for (pos, (item, owner_idx)) in lanes.iter().zip(owner_indices.iter()).enumerate() {
                if extra_grammar_words.is_some() {
                    let entry = packed_prefill_grammar_row(
                        item.narrow_slot,
                        item.lane_id,
                        *owner_idx,
                        lives.as_slice(),
                        &epoch.mirrors,
                    );
                    if lanes.len() <= INLINE_LANES {
                        stack_gram[pos] = entry;
                    } else {
                        heap_gram.push(entry);
                    }
                }
                if let Some(idx) = *owner_idx {
                    let lane = &lives[idx];
                    anyhow::ensure!(
                        item.prompt_start < item.prompt_end && item.prompt_end <= lane.ids.len(),
                        "owner narrow packed prefill {graph}: invalid span {}..{} (len {})",
                        item.prompt_start,
                        item.prompt_end,
                        lane.ids.len()
                    );
                    batch_lanes.push(crate::contract_stage::PrefillBatchLaneRef {
                        slot: lane.slot,
                        state_slot: lane.state_slot,
                        generation: lane.resume.generation,
                        consumed: item.prompt_start as i64,
                        tokens: &lane.ids[item.prompt_start..item.prompt_end],
                        pages: &lane.pages,
                        sample,
                        sampling: &lane.sampling,
                        budget: lane_remaining_budget(lane),
                        eos_count: lane_device_eos_count(lane, self.eos.len()),
                    });
                } else {
                    let mirror = epoch.mirrors.get(&item.lane_id).with_context(|| {
                        format!(
                            "rank {} missing LiveMirror {} for narrow packed prefill {graph}",
                            self.rank, item.lane_id
                        )
                    })?;
                    let start = item.prompt_start.min(mirror.ids.len());
                    let end = item.prompt_end.min(mirror.ids.len());
                    anyhow::ensure!(
                        start < end,
                        "mirror narrow packed prefill {graph}: invalid span {}..{} (len {})",
                        item.prompt_start,
                        item.prompt_end,
                        mirror.ids.len()
                    );
                    batch_lanes.push(crate::contract_stage::PrefillBatchLaneRef {
                        slot: item.narrow_slot as i64,
                        state_slot: mirror.state_slot,
                        generation: mirror.generation,
                        consumed: start as i64,
                        tokens: &mirror.ids[start..end],
                        pages: &mirror.pages,
                        sample,
                        sampling: &mirror.sampling,
                        budget: mirror.budget,
                        eos_count: mirror.eos_count.min(self.eos.len()),
                    });
                }
            }
            let grammar_override = extra_grammar_words.map(|words| {
                let rows = if lanes.len() <= INLINE_LANES {
                    &stack_gram[..lanes.len()]
                } else {
                    heap_gram.as_slice()
                };
                ember_core::stage_contract::DirectGrammarOverride {
                    words,
                    rows,
                    report_bytes:
                        ember_core::stage_contract::DirectGrammarReportBytes::IncludeIfContractBound,
                }
            });
            self.stage_packed_prefill_into_upload_with_grammar(
                graph,
                &batch_lanes,
                cohort_seq,
                execution_rows,
                grammar_override,
                true,
            )?
        };

        self.submission = cohort_seq;
        self.prefill_launches = self.prefill_launches.saturating_add(1);
        let (enqueued, upload_res) =
            self.enqueue_staged_prefill_or_direct(frame.as_ref(), "narrow packed prefill");
        let mut staged = match upload_res {
            Ok(owner) => owner,
            Err((mut owner, err)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued);
                return Err(err);
            }
        };
        let peer_exec = self.s.cuda.is_peer_copy_graph(exec);
        let has_prearmed = packed_prearmed.is_some() || stitched_pendings.is_some();
        // Overlap wave `k + 1`'s CPU-only Deferred Engram host gather before
        // `#1236` peer-copy `LaunchGate::launch` synchronously drains wave `k`.
        let prelaunched_next = if peer_exec && has_prearmed {
            match next_engram {
                Some(next) => match self.arm_narrow_packed_next_engram(epoch, lives, next) {
                    Ok(armed) => armed,
                    Err(err) => {
                        drop(packed_prearmed);
                        drop(stitched_pendings);
                        self.settle_abandoned_prefill_upload(&mut staged, enqueued);
                        return Err(err);
                    }
                },
                None => false,
            }
        } else {
            false
        };

        let launched_at = Instant::now();
        let armed_next = {
            let mut launch_ctx = NarrowPackedLaunchCtx {
                serving: self,
                epoch,
                lives: lives.as_mut_slice(),
                exec,
                graph,
                cohort_seq,
                engram_tokens,
                engram_live,
                packed_prearmed,
                stitched_pendings,
                next_engram,
                staged: &mut staged,
                enqueued,
            };
            run_narrow_packed_launch_lifecycle(&mut launch_ctx, prelaunched_next)?
        };
        drop(staged);
        let wall_us = u64::try_from(launched_at.elapsed().as_micros()).unwrap_or(u64::MAX);

        let completion_frames = self.completion_frame_count();
        for (item, owner_idx) in lanes.iter().zip(owner_indices.iter()) {
            let Some(idx) = *owner_idx else {
                continue;
            };
            self.note_gap_prefill(lives[idx].slot, wall_us);
            if let Err(err) = self.finish_packed_lane_post_launch(
                &mut lives[idx],
                graph,
                sample,
                is_mtp,
                cohort_seq,
                cohort_report.frame,
                completion_frames,
            ) {
                if armed_next {
                    if let Some(next) = next_engram {
                        self.clear_narrow_packed_next_engram(epoch, lives, next);
                    }
                }
                return Err(err);
            }
            let lane = &lives[idx];
            let consumed_delta = item.prompt_end.saturating_sub(item.prompt_start);
            self.metrics
                .phase
                .live_tokens()
                .record_prefill(consumed_delta as u64);
            let pending = lane
                .mtp
                .as_ref()
                .and_then(|s| s.lane.pending)
                .or_else(|| u32::try_from(lane.pending).ok());
            my_outcomes.push(NarrowStepOutcome {
                lane_id: item.lane_id,
                accepted_tokens: consumed_delta,
                new_pending_token: pending,
                finished: lane.done,
                newly_completed_blocks: Vec::new(),
                spec_offered: 0,
                spec_accepted: 0,
            });
            let mask = lane
                .grammar
                .as_ref()
                .map(|g| Arc::from(g.launch_mask().to_vec().into_boxed_slice()));
            my_masks.push((item.lane_id, mask));
        }
        self.sweep_done_lanes(lives, first_error);
        super::narrow_split::append_deferred_retired_outcomes(
            &mut epoch.deferred_retired_lanes,
            &mut my_outcomes,
        );

        let batch = match epoch.dual_mode.exchange_outcomes(
            self.rank,
            DualModeOutcomeReport {
                rank: self.rank,
                outcomes: my_outcomes,
                grammar_masks: my_masks,
                max_submission: self.submission,
            },
        ) {
            Ok(batch) => batch,
            Err(err) => {
                if armed_next {
                    if let Some(next) = next_engram {
                        self.clear_narrow_packed_next_engram(epoch, lives, next);
                    }
                }
                return Err(err);
            }
        };
        self.submission = self.submission.max(batch.max_submission);
        self.apply_mirror_outcomes(epoch, &batch);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_packed_prefill_grammar_rows_use_per_lane_grammar_masks() {
        use ember_core::stage_contract::DirectGrammarRow;

        const TOKENIZER: &str = r#"{
            "decoder": {"type": "ByteLevel"},
            "model": {"vocab": {"{": 0, "}": 1, "a": 2}},
            "added_tokens": [{"id": 3, "content": "<|end|>", "special": true}]
        }"#;
        let engine =
            ember_core::grammar::GrammarEngine::from_tokenizer_json(TOKENIZER.as_bytes(), 3, 1)
                .expect("fixture tokenizer");
        let grammar =
            crate::grammar_serve::GrammarLane::new(&engine, serde_json::json!({"type": "object"}))
                .expect("object grammar lane");
        let expected_owner_mask = grammar.launch_mask().to_vec();

        let (conn, _client) = crate::serve::tests::deferred_pair();
        let mut owner = crate::serve::tests::test_live(conn);
        owner.grammar = Some(grammar);
        let lives = vec![owner];
        let empty_mirrors = std::collections::BTreeMap::new();
        let (slot, row) = packed_prefill_grammar_row(5, 0x1234, Some(0), &lives, &empty_mirrors);
        assert_eq!(slot, 5);
        match row {
            DirectGrammarRow::Mask(mask) => {
                assert_eq!(mask, expected_owner_mask.as_slice());
            }
            DirectGrammarRow::Disabled => {
                panic!("constrained owner packed prefill must stage its grammar mask")
            }
        }

        let (conn2, _client2) = crate::serve::tests::deferred_pair();
        let unconstrained = vec![crate::serve::tests::test_live(conn2)];
        let (_, row) =
            packed_prefill_grammar_row(6, 0x2345, Some(0), &unconstrained, &empty_mirrors);
        assert!(matches!(row, DirectGrammarRow::Disabled));

        let mirror_mask: Arc<[u32]> = Arc::from([0u32, 1, 0, 1].as_slice());
        let mut mirrors = std::collections::BTreeMap::new();
        mirrors.insert(
            0x5678,
            super::super::LiveMirror {
                state_slot: 8,
                generation: 1,
                ids: Arc::new(Vec::new()),
                sampling: ember_core::stage::Sampling::default(),
                budget: 16,
                eos_count: 1,
                consumed_tokens: 0,
                pending_token: -1,
                pages: Vec::new(),
                page_leases: Vec::new(),
                pinned_blocks: Vec::new(),
                prompt_blocks: Arc::from([]),
                block_digests: Vec::new(),
                grammar_mask: Some(Arc::clone(&mirror_mask)),
            },
        );
        let (slot, row) = packed_prefill_grammar_row(9, 0x5678, None, &unconstrained, &mirrors);
        assert_eq!(slot, 9);
        match row {
            DirectGrammarRow::Mask(mask) => assert_eq!(mask, mirror_mask.as_ref()),
            DirectGrammarRow::Disabled => {
                panic!("constrained follower packed prefill must stage the mirror grammar mask")
            }
        }
    }

    #[test]
    fn narrow_packed_lane_key_matches_identically_across_owner_and_mirrors_and_rejects_drift() {
        let ids: Vec<u32> = (1000..1512).collect();
        let owner_key = narrow_packed_lane_key(7, 42, &ids, 128, 384);
        let mirror_key = narrow_packed_lane_key(7, 42, &ids, 128, 384);
        assert_eq!(owner_key, mirror_key);
        assert_eq!(owner_key.slot, 7);
        assert_eq!(owner_key.generation, 42);
        assert_eq!(owner_key.start, 128);
        assert_eq!(owner_key.end, 384);

        // Any change in slot, generation, span, or token content diverges fail-closed.
        assert_ne!(owner_key, narrow_packed_lane_key(8, 42, &ids, 128, 384));
        assert_ne!(owner_key, narrow_packed_lane_key(7, 43, &ids, 128, 384));
        assert_ne!(owner_key, narrow_packed_lane_key(7, 42, &ids, 128, 385));
        let mut altered = ids.clone();
        altered[126] ^= 1; // look-back token inside 3-token context window!
        assert_ne!(owner_key, narrow_packed_lane_key(7, 42, &altered, 128, 384));
    }
}
