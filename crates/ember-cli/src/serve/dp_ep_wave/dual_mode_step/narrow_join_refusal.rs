//! Fail-closed `NarrowJoin` rank-local `restore*` refusal isolation, structured
//! 1-line device diagnostics, source checkpoint invalidation/quarantine, and
//! lockstep cold `init*` fallback (`david/ember#2516`).
//!
//! Previously, any single rank-local `restore*` refusal (`status 3, error 72`
//! or unreadable completion header) inside [`Serving::apply_narrow_joins`]
//! returned `Err` *before* `exchange_phase2_sync`, escalating one refused prefix
//! restore into a full 4-rank `dp_ep_wave_failed` world abort.
//!
//! With this module:
//! 1. Both pipelined (`M >= 2`) and single-op (`M == 1`) `NarrowJoin` state
//!    bursts collect per-slot `restore*` refusals with rich diagnostics
//!    (`rank`, `slot`, `state_slot`, `prefix_slot`, `gen`, `consumed`,
//!    `tail_block`, `tail_rem`, `pages_len`, `tail_page`, `is_owner`,
//!    `source_rank`, `src_row`, `grammar_enabled`, `budget`, `eos_count`),
//!    increment `ember_prefix_refused_restores_total`, and skip any dependent
//!    post-restore `snapshot*` on refused slots.
//! 2. All `W` ranks still reach `exchange_phase2_sync`, union
//!    `refused_narrow_slots` across the world, and agree on one strictly greater
//!    world-monotonic `fallback_generation` per refused narrow slot.
//! 3. Non-refused lanes commit identically to the happy path; for every refused
//!    slot, `source_rank` invalidates its local `CachedPrefix` chain, peer ranks
//!    quarantine the source checkpoint in `DualModeWorldState` (`#2573` parity),
//!    all stale pins/leases/Engram prearms are released first, fresh writable KV
//!    pages are leased, owners restage cold from token 0, mirrors reset to token
//!    0, and all `W` ranks execute one lockstep cold `init*` burst + submission
//!    sync — zero world abort and zero client HTTP 500s.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use super::narrow_pipeline::{NarrowJoinRestoreRefusal, RankLocalStateOp};
#[cfg(test)]
use super::run_local_dtod_op;
use super::{
    lane_device_eos_count, lane_remaining_budget, narrow_lookahead_tokens,
    sampling_has_active_penalties, DualModeEpochState, Live, Serving,
};
use crate::dual_mode::live::{NarrowJoinAssignment, Phase2SyncReport};
use crate::dual_mode::peer_block_cache::PinnedBlockSource;
use crate::dual_mode::runtime::DualModeWorldState;
use crate::serve::cache::PrefixDecisionView;
use crate::serve::kv_boot::{kv_pool_lease_growable_request_for, pooled_admission_pages};
use crate::serve::transfer::state_transfer_refusal;

/// Per-assignment metadata captured during `apply_narrow_joins` for diagnostic
/// reporting, source quarantine/invalidation, and cold `init*` recovery.
#[derive(Clone, Debug)]
pub(super) struct NarrowJoinAssignMeta {
    pub(super) assign_idx: usize,
    pub(super) lane_id: u64,
    pub(super) owner_rank: usize,
    pub(super) owner_live_idx: Option<usize>,
    pub(super) prev_local_prefix_len: usize,
    pub(super) prev_local_prefix_slot: i64,
    pub(super) source_rank: Option<usize>,
    pub(super) src_snapshot_row: Option<usize>,
    pub(super) checkpoint_id: Option<u64>,
    pub(super) has_narrow_prefill: bool,
}

/// Mutable state accumulated across `apply_narrow_joins` (including any
/// mid-batch transfer-row flush) and committed atomically after
/// `exchange_phase2_sync`.
pub(super) struct NarrowJoinBurstState {
    pub(super) pending_join_ops: Vec<RankLocalStateOp>,
    pub(super) owner_skip_indices: Vec<(usize, usize)>,
    pub(super) owner_hydrated_checkpoints: Vec<(usize, usize, usize)>,
    pub(super) owner_hydrated_partial_checkpoints: Vec<(usize, usize, i64, usize)>,
    pub(super) owner_width_one_armed: Vec<(usize, i64, i64)>,
    #[cfg(test)]
    pub(super) join_mock_dtods: Vec<(usize, i64, i64)>,
    pub(super) local_refused_restores: Vec<NarrowJoinRestoreRefusal>,
    pub(super) assign_meta: BTreeMap<usize, NarrowJoinAssignMeta>,
}

impl NarrowJoinBurstState {
    pub(super) fn with_capacity(assignments: usize) -> Self {
        Self {
            pending_join_ops: Vec::with_capacity(assignments),
            owner_skip_indices: Vec::new(),
            owner_hydrated_checkpoints: Vec::new(),
            owner_hydrated_partial_checkpoints: Vec::new(),
            owner_width_one_armed: Vec::new(),
            #[cfg(test)]
            join_mock_dtods: Vec::new(),
            local_refused_restores: Vec::new(),
            assign_meta: BTreeMap::new(),
        }
    }
}

/// Format one structured 1-line diagnostic warning for a refused `NarrowJoin`
/// `restore*` op (kept pure so unit tests can assert every field).
pub(super) fn format_narrow_join_restore_refusal(
    rank: usize,
    r: &NarrowJoinRestoreRefusal,
    meta: Option<&NarrowJoinAssignMeta>,
) -> String {
    let is_owner = meta.is_some_and(|m| m.owner_rank == rank);
    let source_rank = meta.and_then(|m| m.source_rank);
    let src_row = meta.and_then(|m| m.src_snapshot_row);
    format!(
        "NarrowJoin {} refused rank={rank} slot={} state_slot={} prefix_slot={} gen={} \
         consumed={} tail_block={} tail_rem={} pages_len={} tail_page={:?} is_owner={is_owner} \
         source_rank={source_rank:?} src_row={src_row:?} grammar_enabled={} budget={} \
         eos_count={}: {}",
        r.graph,
        r.slot,
        r.state_slot,
        r.prefix_slot,
        r.generation,
        r.consumed,
        r.tail_block,
        r.tail_rem,
        r.pages_len,
        r.tail_page,
        r.grammar_enabled,
        r.budget,
        r.eos_count,
        r.refusal,
    )
}

#[cfg(test)]
mod test_inject {
    use std::cell::RefCell;
    use std::collections::BTreeSet;

    thread_local! {
        static REFUSE_RESTORE_SLOTS: RefCell<BTreeSet<(usize, i64)>> =
            const { RefCell::new(BTreeSet::new()) };
    }

    pub(super) fn take_injected_refusal(rank: usize, slot: i64) -> bool {
        REFUSE_RESTORE_SLOTS.with(|cell| cell.borrow_mut().remove(&(rank, slot)))
    }

    pub(crate) fn with_injected_narrow_join_restore_refusals<T>(
        targets: &[(usize, i64)],
        f: impl FnOnce() -> T,
    ) -> T {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                REFUSE_RESTORE_SLOTS.with(|cell| cell.borrow_mut().clear());
            }
        }
        REFUSE_RESTORE_SLOTS.with(|cell| {
            let mut set = cell.borrow_mut();
            set.clear();
            for &pair in targets {
                set.insert(pair);
            }
        });
        let _guard = Guard;
        f()
    }
}

impl Serving {
    /// Core single-op rank-local `restore*` executor shared by
    /// `execute_rank_local_restore_with_prompt` (strict error return for
    /// Phase-2c / `wide_rebalance`) and `execute_narrow_join_state_burst`
    /// (collects device/readback refusals into `refusals` without aborting).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_rank_local_restore_collect_refusal(
        &mut self,
        slot: i64,
        state_slot: i64,
        prefix_slot: i64,
        generation: i64,
        consumed: usize,
        pages: &[i32],
        prompt: &[u32],
        sampling: &ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<&[u32]>,
        eos_count: usize,
        fast_device_refusal: bool,
        refusals: Option<&mut Vec<NarrowJoinRestoreRefusal>>,
    ) -> Result<()> {
        let restore_name = crate::contract_stage::restore_graph_name(&self.contracts.model)
            .context("dual-mode Phase-2c sampler hydration requires a declared restore* graph")?;
        #[cfg(test)]
        if self.s.session.is_none() {
            self.submission = self.submission.saturating_add(1);
            let launch_res = self.launch(0, &restore_name);
            launch_res?;
            if test_inject::take_injected_refusal(self.rank, slot) {
                let refusal_text =
                    "the package refused the transfer (status 3, error 72)".to_string();
                let diag = NarrowJoinRestoreRefusal::new(
                    restore_name,
                    slot,
                    state_slot,
                    prefix_slot,
                    generation,
                    consumed,
                    self.page_tokens,
                    pages,
                    grammar_mask.is_some(),
                    budget,
                    eos_count,
                    refusal_text,
                );
                if let Some(out) = refusals {
                    out.push(diag);
                    return Ok(());
                }
                bail!(
                    "dual-mode Phase-2c {} refused slot {slot} \
                     (prefix_slot={prefix_slot}, state_slot={state_slot}, consumed={consumed}): \
                     {} [gen={generation}, pages_len={}, tail_block={}, tail_rem={}, \
                     tail_page={:?}, grammar_enabled={}, budget={budget}, eos_count={eos_count}]",
                    diag.graph,
                    diag.refusal,
                    diag.pages_len,
                    diag.tail_block,
                    diag.tail_rem,
                    diag.tail_page,
                    diag.grammar_enabled,
                );
            }
            self.record_slot_epoch(slot, generation);
            return Ok(());
        }
        self.submission = self.submission.saturating_add(1);
        let seq = self.submission;
        let (planned, frame_idx) = {
            let (graph_idx, compiled) = self
                .wide_stage
                .graph_stage(&self.contracts, &self.s.plan, &restore_name)
                .with_context(|| format!("restore graph {restore_name:?} missing from contract"))?;
            let contract = &self.contracts.model.graphs[graph_idx];
            let ctx = super::narrow_pipeline::build_rank_local_restore_ctx(
                &self.s.plan,
                contract,
                &self.contracts.model.cache,
                &self.eos,
                self.state_block_rows,
                slot,
                state_slot,
                prefix_slot,
                generation,
                seq,
                consumed,
                pages,
                prompt,
                sampling,
                budget,
                grammar_mask,
                eos_count,
            );
            (
                compiled.plan_local_state(contract, &self.s.plan, &ctx),
                compiled.completion_frame(seq),
            )
        };
        if let Some(reason) = planned.capacity_refused() {
            bail!("dual-mode rank-local restore {restore_name}: {reason}");
        }
        let mut writes = planned.writes;
        if !planned.grammar_mask {
            self.append_local_admission_grammar_writes(&mut writes, grammar_mask);
        }
        let exec = self.ensure_built(&restore_name, false, None, None)?;
        let page_table = super::narrow_pipeline::rank_local_page_table_arg(&writes, slot, pages);
        let enqueued = !writes.is_empty() || page_table.is_some();
        let mut staged = match self.enqueue_local_stage_writes_opt_page_table(
            &writes,
            page_table,
            None,
            if refusals.is_some() {
                "dual-mode NarrowJoin restore"
            } else {
                "dual-mode Phase-2c restore"
            },
        ) {
            Ok(owner) => owner,
            Err((mut owner, err)) => {
                self.settle_abandoned_prefill_upload(&mut owner, enqueued);
                return Err(err);
            }
        };
        let saved_fp = self.launch_fingerprint.take();
        let saved_gate = self.launch_gate_graph.take();
        let mut stream_synced = false;
        let mut restored_ok = false;
        let page_tokens = self.page_tokens;
        let res = (|| -> Result<()> {
            let _ticket = self.launch_with_engram(exec, &restore_name, seq, 0, 0)?;
            self.wave_resident
                .invalidate_sampling_grammar_mask_slot(&self.s.staging, slot);
            let _ = self
                .wave_ahead
                .enqueue_transfer_header(&self.s, self.stream, frame_idx, slot);
            let sync_res = self.s.cuda.stream_sync(self.stream);
            self.wave_ahead.transfer_header_passed(sync_res.is_ok());
            sync_res?;
            stream_synced = true;
            self.wave_resident.commit_admission_synced();
            let resume = crate::contract_stage::Resume {
                prefix_len: consumed,
                prefix_slot,
                snapshot_slot: state_slot,
                generation,
                page_base: 0,
            };
            let facts = ember_core::completion::StateTransferFacts {
                generation,
                sequence: seq,
                consumed: consumed as i64,
                generated: 0,
            };
            let phase = if refusals.is_some() {
                "NarrowJoin"
            } else {
                "Phase-2c"
            };
            let settled = super::narrow_pipeline::settle_dual_mode_transfer_header(
                &self.s,
                self.rank,
                self.stream,
                phase,
                &restore_name,
                crate::contract_stage::kind::RESTORE,
                frame_idx,
                slot,
                &resume,
                facts,
                fast_device_refusal,
                true,
                self.wave_ahead.take_transfer_header(),
            );
            match settled {
                Ok(header) => {
                    if let Some(refusal) = state_transfer_refusal(
                        crate::contract_stage::kind::RESTORE,
                        &resume,
                        &header,
                        facts,
                    ) {
                        let diag = NarrowJoinRestoreRefusal::new(
                            restore_name,
                            slot,
                            state_slot,
                            prefix_slot,
                            generation,
                            consumed,
                            page_tokens,
                            pages,
                            grammar_mask.is_some(),
                            budget,
                            eos_count,
                            refusal.to_string(),
                        );
                        if let Some(out) = refusals {
                            out.push(diag);
                            return Ok(());
                        }
                        bail!(
                            "dual-mode Phase-2c {} refused slot {slot} \
                             (prefix_slot={prefix_slot}, state_slot={state_slot}, \
                             consumed={consumed}): {} [gen={generation}, pages_len={}, \
                             tail_block={}, tail_rem={}, tail_page={:?}, grammar_enabled={}, \
                             budget={budget}, eos_count={eos_count}]",
                            diag.graph,
                            diag.refusal,
                            diag.pages_len,
                            diag.tail_block,
                            diag.tail_rem,
                            diag.tail_page,
                            diag.grammar_enabled,
                        );
                    }
                    restored_ok = true;
                    Ok(())
                }
                Err(err) => {
                    if let Some(out) = refusals.filter(|_| !crate::serve::shutdown::requested()) {
                        out.push(NarrowJoinRestoreRefusal::new(
                            restore_name,
                            slot,
                            state_slot,
                            prefix_slot,
                            generation,
                            consumed,
                            page_tokens,
                            pages,
                            grammar_mask.is_some(),
                            budget,
                            eos_count,
                            format!("{err:#}"),
                        ));
                        Ok(())
                    } else {
                        Err(err)
                    }
                }
            }
        })();
        self.launch_fingerprint = saved_fp;
        self.launch_gate_graph = saved_gate;
        if stream_synced {
            staged.mark_drained();
            self.prefill_upload.synced();
            if restored_ok {
                self.record_slot_epoch(slot, generation);
            }
        } else {
            self.settle_abandoned_prefill_upload(&mut staged, enqueued);
        }
        res
    }

    /// Execute any queued `NarrowJoin` rank-local ops (mid-batch tx-row flush
    /// or final burst), logging rich 1-line diagnostics and collecting refused
    /// `restore*` slots into `state.local_refused_restores` without aborting.
    pub(super) fn flush_narrow_join_ops(
        &mut self,
        state: &mut NarrowJoinBurstState,
        stream_needs_drain: &mut bool,
        #[cfg_attr(not(test), allow(unused_variables))] dm: &Arc<DualModeWorldState>,
        #[cfg_attr(not(test), allow(unused_variables))] memory: Option<
            &Arc<crate::dual_mode::transfer::PeerMemoryTable>,
        >,
        #[cfg_attr(not(test), allow(unused_variables))] use_snapshot_ring_hydration: bool,
    ) -> Result<()> {
        if !state.pending_join_ops.is_empty() {
            let flushed = std::mem::take(&mut state.pending_join_ops);
            let refused = self.execute_narrow_join_state_burst(&flushed)?;
            *stream_needs_drain = false;
            let mut refused_slots: BTreeSet<usize> = BTreeSet::new();
            for r in refused {
                self.metrics.prefix_refused_restores =
                    self.metrics.prefix_refused_restores.saturating_add(1);
                let slot_usize = usize::try_from(r.slot).unwrap_or(usize::MAX);
                let line = format_narrow_join_restore_refusal(
                    self.rank,
                    &r,
                    state.assign_meta.get(&slot_usize),
                );
                serve_err!("[  warn  ] {line}");
                refused_slots.insert(slot_usize);
                state.local_refused_restores.push(r);
            }
            #[cfg(test)]
            if self.s.session.is_none() && use_snapshot_ring_hydration {
                if let Some(mem) = memory {
                    for (narrow_slot, p_slot, d_slot) in state.join_mock_dtods.drain(..) {
                        if refused_slots.contains(&narrow_slot) {
                            continue;
                        }
                        let p_row = usize::try_from(p_slot).context("prefix_slot negative")?;
                        let dst_row = usize::try_from(d_slot).context("state_slot negative")?;
                        let (s_va, _, row_bytes) = mem.state_row_va(self.rank, p_row)?;
                        let (d_va, _, _) = mem.state_row_va(self.rank, dst_row)?;
                        run_local_dtod_op(self, dm, self.stream, d_va, s_va, row_bytes)?;
                    }
                } else {
                    state.join_mock_dtods.clear();
                }
            }
        } else if *stream_needs_drain && self.s.session.is_some() {
            self.s.cuda.stream_sync(self.stream)?;
            *stream_needs_drain = false;
        }
        Ok(())
    }

    /// Synchronize `NarrowJoin` across all `W` ranks via `exchange_phase2_sync`,
    /// commit non-refused lanes, release P2P source pins, and recover any
    /// world-agreed refused `restore*` slots via lockstep cold `init*`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_narrow_join_sync_and_recover(
        &mut self,
        epoch: &mut DualModeEpochState,
        dm: &Arc<DualModeWorldState>,
        assignments: &[NarrowJoinAssignment],
        lives: &mut [Live],
        state: NarrowJoinBurstState,
        has_init: bool,
        fallback_page: &mut u32,
        all_owner_d2d_pins: &mut Vec<PinnedBlockSource>,
        all_reserved_tx_rows: &mut Vec<usize>,
        owner_retained_hyd_slots: &mut Vec<i64>,
        source_pinned_slots: &mut Vec<i64>,
        source_reserved_rows: &mut Vec<usize>,
    ) -> Result<()> {
        let my_rank = self.rank;
        let mut refused_local: Vec<usize> = state
            .local_refused_restores
            .iter()
            .filter_map(|r| usize::try_from(r.slot).ok())
            .collect();
        refused_local.sort_unstable();
        refused_local.dedup();

        let slot_epoch_floors: Vec<(usize, i64)> = assignments
            .iter()
            .map(|a| {
                let local_gen = self
                    .generations
                    .get(&(a.narrow_slot as i64))
                    .copied()
                    .unwrap_or(0);
                (a.narrow_slot, a.narrow_generation.max(local_gen))
            })
            .collect();

        // Barrier: synchronize `self.submission`, union refused narrow slots,
        // and prove every peer finished reading parked P2P sources.
        let sync = dm.exchange_phase2_sync(
            my_rank,
            Phase2SyncReport {
                snapshot_rows: Vec::new(),
                max_submission: self.submission,
                refused_narrow_slots: refused_local,
                slot_epoch_floors,
            },
        )?;
        self.submission = self.submission.max(sync.max_submission);

        // Release P2P source pins & transfer rows immediately after the barrier
        // so any invalidated `CachedPrefix` can retire its KV lease before cold
        // fallback allocates fresh writable pages (preventing 2x peak KV usage).
        let d2d_pins = std::mem::take(all_owner_d2d_pins);
        if !d2d_pins.is_empty() {
            self.release_pinned_blocks(&d2d_pins);
        }
        let tx_rows = std::mem::take(all_reserved_tx_rows);
        if !tx_rows.is_empty() {
            self.release_dual_mode_transfer_snapshot_rows(&tx_rows);
        }
        let src_pins = std::mem::take(source_pinned_slots);
        if !src_pins.is_empty() {
            self.release_cached_pins(&src_pins);
        }
        let src_rows = std::mem::take(source_reserved_rows);
        if !src_rows.is_empty() {
            self.release_dual_mode_transfer_snapshot_rows(&src_rows);
        }

        if sync.refused_narrow_slots.is_empty() {
            let armed: Vec<(i64, i64)> = state
                .owner_width_one_armed
                .into_iter()
                .map(|(_, s, g)| (s, g))
                .collect();
            self.note_dual_mode_width_one_armed(&armed);
            for (_, idx) in state.owner_skip_indices {
                self.skip_leading_owner_local_init_or_restore(&mut lives[idx]);
            }
            for (_, idx, boundary) in state.owner_hydrated_checkpoints {
                Self::mark_hydrated_exact_resume_checkpoint(&mut lives[idx], boundary);
            }
            for (_, idx, snap_slot, boundary) in state.owner_hydrated_partial_checkpoints {
                owner_retained_hyd_slots.retain(|&s| s != snap_slot);
                let _ = self.publish_narrow_hydrated_prefix(&mut lives[idx], snap_slot, boundary);
            }
            return Ok(());
        }

        let refused_set: BTreeSet<usize> = sync
            .refused_narrow_slots
            .iter()
            .map(|&(slot, _)| slot)
            .collect();

        // Commit every non-refused lane identically to the happy path.
        let ok_armed: Vec<(i64, i64)> = state
            .owner_width_one_armed
            .into_iter()
            .filter(|(ns, _, _)| !refused_set.contains(ns))
            .map(|(_, s, g)| (s, g))
            .collect();
        self.note_dual_mode_width_one_armed(&ok_armed);
        for (ns, idx) in state.owner_skip_indices {
            if !refused_set.contains(&ns) {
                self.skip_leading_owner_local_init_or_restore(&mut lives[idx]);
            }
        }
        for (ns, idx, boundary) in state.owner_hydrated_checkpoints {
            if !refused_set.contains(&ns) {
                Self::mark_hydrated_exact_resume_checkpoint(&mut lives[idx], boundary);
            }
        }
        for (ns, idx, snap_slot, boundary) in state.owner_hydrated_partial_checkpoints {
            if !refused_set.contains(&ns) {
                owner_retained_hyd_slots.retain(|&s| s != snap_slot);
                let _ = self.publish_narrow_hydrated_prefix(&mut lives[idx], snap_slot, boundary);
            }
        }
        // Release any un-published partial snapshot rows belonging to refused
        // lanes before Pass 2 allocates fresh snapshot slots.
        for slot in owner_retained_hyd_slots.drain(..) {
            self.reserved_snapshots.remove(&slot);
        }

        self.recover_refused_narrow_join_restores(
            epoch,
            dm,
            assignments,
            lives,
            &sync.refused_narrow_slots,
            &state.assign_meta,
            has_init,
            fallback_page,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn recover_refused_narrow_join_restores(
        &mut self,
        epoch: &mut DualModeEpochState,
        dm: &Arc<DualModeWorldState>,
        assignments: &[NarrowJoinAssignment],
        lives: &mut [Live],
        refused_slots: &[(usize, i64)],
        assign_meta: &BTreeMap<usize, NarrowJoinAssignMeta>,
        has_init: bool,
        fallback_page: &mut u32,
    ) -> Result<()> {
        let my_rank = self.rank;
        let page_tokens = self.page_tokens.max(1);
        let lookahead = narrow_lookahead_tokens(self.mtp_policy.draft_tokens, &epoch.narrow_menu);

        // Drop any cohort-packed Engram lookahead armed with stale hydrated start
        // offsets before Pass 1/2 demote the refused lane(s) to token 0.
        self.clear_packed_engram_lookahead();

        // Pass 1: Release all refused lanes' old pins, Engram prearms, & KV
        // page leases FIRST so `shared_readers` drops to 0 before invalidating
        // refused source prefix entries — guaranteeing poisoned prefixes retire
        // immediately and return their KV pages to `kv_pool` before Pass 2
        // allocates fresh writable cold pages.
        for &(narrow_slot, _) in refused_slots {
            let Some(meta) = assign_meta.get(&narrow_slot) else {
                continue;
            };
            epoch.mirror_prearmed.remove(&meta.lane_id);

            if meta.owner_rank == my_rank {
                if let Some(idx) = meta.owner_live_idx.filter(|&i| !lives[i].done) {
                    lives[idx].cache_boundary = 0;
                    lives[idx].per_request.peer_hydrated = false;
                    lives[idx].per_request.hydrated_cached_tokens = 0;
                    if meta.prev_local_prefix_len > 0 {
                        let ticket = lives[idx].prefix_ticket.take();
                        let snap_slot = lives[idx].resume.snapshot_slot;
                        let lane_slot = lives[idx].slot;
                        self.prefix_abandon_lane(
                            lane_slot,
                            ticket,
                            meta.prev_local_prefix_slot,
                            snap_slot,
                        );
                        lives[idx].pages.clear();
                        lives[idx].pool_lease = None;
                        lives[idx].resume.page_base = 0;
                        lives[idx].checkpoint_arm = None;
                        lives[idx].host_origin = None;
                    }
                    lives[idx].resume.prefix_len = 0;
                    lives[idx].resume.prefix_slot = -1;
                }
            } else if let Some(mirror) = epoch.mirrors.get_mut(&meta.lane_id) {
                let old_pins = std::mem::take(&mut mirror.pinned_blocks);
                mirror.page_leases.clear();
                mirror.pages.clear();
                mirror.block_digests.clear();
                self.release_pinned_blocks(&old_pins);
            }

            if meta.source_rank == Some(my_rank) {
                if let Some(src_row) = meta.src_snapshot_row {
                    if let Ok(slot_i64) = i64::try_from(src_row) {
                        self.invalidate_prefix_entry(slot_i64, "NarrowJoin restore1 refused");
                    }
                }
            } else if let Some(cid) = meta.checkpoint_id {
                let _ = dm.retire_refused_parked_checkpoint(cid);
            }
            if meta.owner_rank == my_rank
                && meta.source_rank == Some(my_rank)
                && meta.prev_local_prefix_len > 0
                && Some(meta.prev_local_prefix_slot)
                    != meta
                        .src_snapshot_row
                        .and_then(|row| i64::try_from(row).ok())
            {
                self.invalidate_prefix_entry(
                    meta.prev_local_prefix_slot,
                    "NarrowJoin restore1 refused",
                );
            }
        }

        anyhow::ensure!(
            has_init,
            "NarrowJoin restore1 cold fallback requires a declared init* graph"
        );

        // Pass 2: Allocate fresh writable KV pages, restage owners cold from
        // token 0 at the world-agreed `fallback_gen`, reset mirrors to token 0,
        // and queue one lockstep `RankLocalStateOp::Init` burst across all ranks.
        let mut fallback_init_ops: Vec<RankLocalStateOp> = Vec::with_capacity(refused_slots.len());
        let mut fallback_w1_armed: Vec<(i64, i64)> = Vec::new();
        let mut fallback_owner_skips: Vec<usize> = Vec::new();
        let cohort = lives.len().max(1);

        for &(narrow_slot, fallback_gen) in refused_slots {
            let Some(meta) = assign_meta.get(&narrow_slot) else {
                continue;
            };
            let assign = &assignments[meta.assign_idx];
            let ann = &assign.announcement;
            let state_slot = self.live_state_slot(narrow_slot as i64);
            self.record_slot_epoch(narrow_slot as i64, fallback_gen);
            anyhow::ensure!(
                meta.has_narrow_prefill,
                "NarrowJoin restore1 cold fallback on slot {narrow_slot} requires narrow prefill graphs"
            );

            if meta.owner_rank == my_rank {
                epoch.mirrored_lanes.insert(ann.lane_id);
                if let Some(idx) = meta.owner_live_idx.filter(|&i| !lives[i].done) {
                    if meta.prev_local_prefix_len > 0 {
                        let ids_arc = Arc::clone(&lives[idx].ids);
                        let budget = lives[idx].budget;
                        match self.fresh_snapshot_slot(lives, narrow_slot, &ids_arc, budget, 0) {
                            Ok(snap_slot) => {
                                lives[idx].resume.snapshot_slot = snap_slot;
                                lives[idx].prefix_ticket = Some(self.prefix_hook.grant_fresh());
                                lives[idx].prefix_view = Some(PrefixDecisionView {
                                    decision: "miss",
                                    reason: "restore_refused",
                                });
                            }
                            Err(_) => {
                                lives[idx].resume.snapshot_slot = 0;
                                lives[idx].prefix_ticket = None;
                                lives[idx].prefix_view = Some(PrefixDecisionView {
                                    decision: "bypass",
                                    reason: "user_opt_out",
                                });
                            }
                        }
                        if self.kv_pool.is_some() {
                            let want = pooled_admission_pages(
                                page_tokens,
                                ids_arc.len(),
                                budget.max(1),
                                0,
                                true,
                            );
                            let (is_vmm, free_now, vram_cap) =
                                self.kv_pool.as_ref().map_or((false, 0, 0), |pool| {
                                    if pool.has_host_vmm_tier() {
                                        let ts = pool.tier_stats();
                                        (true, ts.vram_free, ts.vram_capacity)
                                    } else {
                                        (false, pool.free_pages(), pool.capacity())
                                    }
                                });
                            if free_now < want {
                                let missing = want.saturating_sub(free_now);
                                if is_vmm {
                                    let _ = self
                                        .peer_block_cache
                                        .evict_unpinned_vram(missing, vram_cap as u64);
                                    let _ = self.reclaim_idle_vram_prefixes_until(want);
                                } else {
                                    let _ = self.peer_block_cache.evict_unpinned(missing);
                                    let _ = self.evict_idle_prefixes_until(want);
                                }
                            }
                            let mut admission = match self.kv_pool.as_ref() {
                                Some(pool) => kv_pool_lease_growable_request_for(
                                    pool,
                                    page_tokens,
                                    ids_arc.len(),
                                    budget.max(1),
                                    0,
                                )
                                .map_err(anyhow::Error::new)?,
                                None => unreachable!("checked kv_pool.is_some()"),
                            };
                            self.clear_lease_pages(&mut admission.lease);
                            let (pages, lease) =
                                self.compose_pool_pages(&lives[idx].resume, admission)?;
                            lives[idx].pages = pages;
                            lives[idx].pool_lease = Some(lease);
                        } else {
                            let ceiling = self.lane_page_ceiling(narrow_slot);
                            let mut resume_copy = lives[idx].resume;
                            self.lease_admission(
                                lives,
                                &ids_arc,
                                budget.max(1),
                                &mut resume_copy,
                                ceiling,
                            )?;
                            lives[idx].resume = resume_copy;
                        }
                    } else {
                        lives[idx].prefix_view = Some(PrefixDecisionView {
                            decision: "miss",
                            reason: "restore_refused",
                        });
                    }

                    self.restage_owner_lane_for_narrow(
                        &mut lives[idx],
                        narrow_slot,
                        fallback_gen,
                        None,
                        None,
                        cohort,
                        false,
                    )?;
                    lives[idx].cache_boundary = 0;
                    if let Some(st) = lives[idx].mtp_prefill.as_mut() {
                        st.cache_boundary = 0;
                    }

                    let (pages, prompt, sampling, budget, eos_count) = {
                        let lane = &lives[idx];
                        (
                            lane.pages.clone(),
                            sampling_has_active_penalties(&lane.sampling)
                                .then(|| Arc::clone(&lane.ids)),
                            lane.sampling.clone(),
                            lane_remaining_budget(lane),
                            lane_device_eos_count(lane, self.eos.len()),
                        )
                    };
                    let (mask, arm_w1) = self.dual_mode_owner_admission_grammar(&lives[idx]);
                    fallback_init_ops.push(RankLocalStateOp::Init {
                        slot: narrow_slot as i64,
                        state_slot,
                        generation: fallback_gen,
                        pages,
                        prompt,
                        sampling,
                        budget,
                        grammar_mask: mask,
                        eos_count,
                    });
                    if arm_w1 {
                        fallback_w1_armed.push((narrow_slot as i64, fallback_gen));
                    }
                    fallback_owner_skips.push(idx);
                }
            } else if let Some(mirror) = epoch.mirrors.get_mut(&ann.lane_id) {
                let total_pages = ann
                    .prompt_tokens
                    .len()
                    .saturating_add(lookahead)
                    .div_ceil(page_tokens)
                    .max(1);
                let allocated =
                    self.alloc_rank_mirror_pages_for_write(total_pages, fallback_page)?;
                let mut pages = Vec::with_capacity(allocated.len());
                let mut leases = Vec::with_capacity(allocated.len());
                for (pid, lease) in allocated {
                    pages.push(pid as i32);
                    leases.push(lease);
                }
                mirror.generation = fallback_gen;
                mirror.consumed_tokens = 0;
                mirror.pending_token = -1;
                mirror.pages = pages.clone();
                mirror.page_leases = leases;
                mirror.pinned_blocks.clear();
                mirror.block_digests.clear();
                fallback_init_ops.push(RankLocalStateOp::Init {
                    slot: narrow_slot as i64,
                    state_slot,
                    generation: fallback_gen,
                    pages,
                    prompt: sampling_has_active_penalties(&ann.sampling)
                        .then(|| Arc::clone(&ann.prompt_tokens)),
                    sampling: ann.sampling.clone(),
                    budget: ann.budget,
                    grammar_mask: ann.grammar_mask.as_ref().map(|m| m.to_vec()),
                    eos_count: ann.eos_count,
                });
            }
        }

        // Pass 3: Execute the cold `init*` burst across all `W` ranks and
        // resynchronize `self.submission` so every rank enters Narrow lockstep
        // on the exact same completion frame before bumping trailing ladder
        // sequence numbers.
        if !fallback_init_ops.is_empty() {
            self.execute_rank_local_state_burst(&fallback_init_ops)?;
            self.note_dual_mode_width_one_armed(&fallback_w1_armed);
        }
        let sync2 = dm.exchange_phase2_sync(
            my_rank,
            Phase2SyncReport {
                snapshot_rows: Vec::new(),
                max_submission: self.submission,
                ..Default::default()
            },
        )?;
        self.submission = self.submission.max(sync2.max_submission);
        for idx in fallback_owner_skips {
            self.skip_leading_owner_local_init_or_restore(&mut lives[idx]);
        }

        serve_err!(
            "[  warn  ] NarrowJoin. recovered {} refused restore1 slot(s) via cold init1 fallback \
             (rank={my_rank}, slots={refused_slots:?})",
            refused_slots.len()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_mode::live::{
        dual_mode_lane_id, NarrowGraphMenu, NarrowJoinAnnouncement, NarrowJoinAssignment,
    };
    use crate::dual_mode::transfer::{PeerRankMemory, PeerRowPool};
    use crate::dual_mode::{CheckpointHydrationPlan, DualModePolicy, PeerPageCopy};
    use crate::serve::cache::CachedPrefix;
    use crate::serve::dp_ep_wave::dual_mode_step::DualModeEpochState;
    use crate::serve::sim4::Hooks;
    use crate::session::KvPlane;
    use crate::session_cache::BlockChain;
    use std::sync::{atomic::AtomicBool, Mutex};
    use std::time::Duration;

    fn make_dp_ep_world(degree: usize) -> Arc<crate::rank_group::RankWorld> {
        let world = crate::rank_group::RankWorld::new((0..degree as i32).collect()).expect("world");
        if degree >= 2 {
            let contract = ember_core::ParallelismContract::dp_ep(
                degree,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpCodec::Mxfp8,
                ember_core::EpExpertLayout::Interleaved,
                false,
            )
            .expect("dp-ep contract")
            .with_dp_ep_narrow_lanes(16)
            .expect("narrow lanes");
            world.install_parallelism(contract).expect("install dp-ep");
        }
        world
    }

    fn make_serving_with_ring(
        world: &Arc<crate::rank_group::RankWorld>,
        rank: usize,
        page_tokens: usize,
        pool_pages: usize,
    ) -> Serving {
        let mut s = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig {
                page_tokens,
                ..Default::default()
            },
            rank,
            world,
        );
        s.generation = 1;
        s.page_tokens = page_tokens;
        s.contracts.model.cache.page_tokens = page_tokens as u64;
        s.prefix_cache = true;
        s.session_cache = true;
        s.exact_resume = true;
        s.exact_continue = true;
        s.max_batch = 16;
        s.slot_lo = 17;
        s.slot_hi = 32;
        s.snapshot_row_lo = 17;
        s.state_block_rows = 1;
        s.kv_pool = Some(ember_core::PagePool::new(pool_pages));
        if let Some(boot) = s.prefix_boot.as_mut() {
            boot.context.page_tokens = page_tokens as u32;
            boot.capacity_pages = Some(pool_pages as u64);
        }
        for (name, kind) in [
            ("init1", crate::contract_stage::kind::INIT),
            ("prefill256", crate::contract_stage::kind::PREFILL),
            ("narrow-prefill256", crate::contract_stage::kind::PREFILL),
            ("decode1", crate::contract_stage::kind::DECODE),
            ("narrow-decode16", crate::contract_stage::kind::DECODE),
            ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
            ("restore1", crate::contract_stage::kind::RESTORE),
            ("resume1", crate::contract_stage::kind::RESUME),
            ("narrow-resume16", crate::contract_stage::kind::RESUME),
        ] {
            if !s.contracts.model.graphs.iter().any(|g| g.name == name) {
                s.contracts.model.graphs.push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                });
            }
        }
        s
    }

    fn make_hooks(
        world: &Arc<crate::rank_group::RankWorld>,
        rank: usize,
    ) -> (Hooks, Arc<Mutex<Vec<(u64, u64, String)>>>) {
        let launches = Arc::new(Mutex::new(Vec::new()));
        let hooks = Hooks {
            world: Arc::clone(world),
            rank,
            ordinal: 0,
            launches: Arc::clone(&launches),
            prefill_delay: Duration::ZERO,
            decode_delay: Arc::new(|_| Duration::ZERO),
            refuse_next_state: std::cell::Cell::new(false),
            perturbation: None,
            perturb_calls: std::cell::Cell::new(0),
            perturb_fired: Arc::new(AtomicBool::new(false)),
        };
        (hooks, launches)
    }

    fn register_mock_peer_memory(dm: &DualModeWorldState, ranks: usize) {
        for r in 0..ranks {
            dm.register_peer_memory(PeerRankMemory {
                rank: r,
                context: (r + 1) as u64,
                kv_planes: vec![KvPlane {
                    va: 0x1000_0000 + (r as u64) * 0x0100_0000,
                    page_bytes: 4096,
                    pages: 1024,
                    ..Default::default()
                }],
                state_pool: PeerRowPool {
                    base_va: 0x2000_0000 + (r as u64) * 0x0100_0000,
                    row_stride: 256,
                    rows: 40,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .expect("register peer memory");
        }
    }

    #[test]
    fn diagnostic_formatter_reports_tail_block_pages_owner_source_and_grammar() {
        let pages: Vec<i32> = (100..136).collect();
        let refusal = NarrowJoinRestoreRefusal::new(
            "restore1".to_string(),
            9,
            10,
            257,
            7,
            4310,
            128,
            &pages,
            true,
            128,
            1,
            "the package refused the transfer (status 3, error 72)".to_string(),
        );
        let meta = NarrowJoinAssignMeta {
            assign_idx: 0,
            lane_id: 42,
            owner_rank: 3,
            owner_live_idx: Some(0),
            prev_local_prefix_len: 4310,
            prev_local_prefix_slot: 257,
            source_rank: Some(3),
            src_snapshot_row: Some(257),
            checkpoint_id: Some(42),
            has_narrow_prefill: true,
        };
        let line = format_narrow_join_restore_refusal(3, &refusal, Some(&meta));
        assert!(line.contains("NarrowJoin restore1 refused rank=3 slot=9 state_slot=10"));
        assert!(line.contains("prefix_slot=257 gen=7 consumed=4310"));
        assert!(line.contains("tail_block=33 tail_rem=86 pages_len=36 tail_page=Some(133)"));
        assert!(line.contains("is_owner=true source_rank=Some(3) src_row=Some(257)"));
        assert!(line.contains("grammar_enabled=true budget=128 eos_count=1"));
        assert!(line.contains("status 3, error 72"));
    }

    #[test]
    fn merge_phase2_sync_unions_refused_slots_and_derives_world_monotonic_fallback_epochs() {
        let world = make_dp_ep_world(4);
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        let batches: Vec<_> = std::thread::scope(|scope| {
            (0..4usize)
                .map(|r| {
                    let dm = Arc::clone(&dm);
                    let _ = &world;
                    scope.spawn(move || {
                        let refused = match r {
                            1 => vec![3],
                            2 => vec![1, 3],
                            _ => Vec::new(),
                        };
                        dm.exchange_phase2_sync(
                            r,
                            Phase2SyncReport {
                                snapshot_rows: Vec::new(),
                                max_submission: 10 + r as i64,
                                refused_narrow_slots: refused,
                                slot_epoch_floors: vec![
                                    (1, if r == 0 { 9 } else { 5 }),
                                    (3, if r == 3 { 14 } else { 7 }),
                                ],
                            },
                        )
                        .expect("phase2 sync")
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("rank joined"))
                .collect()
        });
        for b in &batches {
            assert_eq!(b.max_submission, 13);
            assert_eq!(
                b.refused_narrow_slots,
                vec![(1, 10), (3, 15)],
                "every rank must observe the exact same unioned slots and max_epoch+1 fallback epochs"
            );
        }
    }

    #[test]
    fn four_rank_owner_only_narrow_join_restore_refusal_recovers_cold_without_world_abort() {
        // Reproduces the exact `c141694` / `c143321` failure pattern:
        // - 2 lanes join in Narrow mode (slot 0 owned by Rank 0, slot 1 owned by Rank 2).
        // - Both restore a non-page-aligned cached prefix (`consumed = 22`, `page_tokens = 16`,
        //   `tail_block = 1`, `tail_rem = 6`) from their owner's local `CachedPrefix` row 17.
        // - Only Rank 2 refuses `restore1` on its own slot 1 (status 3, error 72) while
        //   slot 0 succeeds on all 4 ranks and slot 1 succeeds on Ranks 0, 1, 3.
        // Expected:
        // - Zero world abort!
        // - Slot 0 stays restored at `consumed = 22` across all 4 ranks.
        // - Slot 1 invalidates Rank 2's row 17, releases shared pins/leases, re-leases
        //   fresh writable KV pages, restages Rank 2 cold (`prefix_len = 0`, `cached = 0`),
        //   resets mirrors on Ranks 0/1/3 to `consumed_tokens = 0` with fresh writable pages,
        //   and executes cold `init1` at `fallback_gen > narrow_gen` across all 4 ranks!
        const PAGE: usize = 16;
        const PREFIX_LEN: usize = 22; // 22 % 16 == 6 != 0
        let world = make_dp_ep_world(4);
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        register_mock_peer_memory(&dm, 4);

        let p0: Vec<u32> = (100..136).collect();
        let p1: Vec<u32> = (200..236).collect();
        let b0 = BlockChain::new(PAGE, [0x33u8; 32], &p0).hashes().to_vec();
        let b1 = BlockChain::new(PAGE, [0x33u8; 32], &p1).hashes().to_vec();
        let l0 = dual_mode_lane_id(0, 101);
        let l1 = dual_mode_lane_id(2, 202);
        let gen0 = dm.alloc_slot_epoch(0, 1);
        let gen1 = dm.alloc_slot_epoch(1, 1);

        let make_hyd = |lane_id: u64, src_rank: usize, src_pid: u32| CheckpointHydrationPlan {
            checkpoint_id: lane_id,
            source_rank: src_rank,
            hit_blocks: 1,
            hit_tokens: PREFIX_LEN,
            prefix_reused_pages: 0,
            cached_page_binds: Vec::new(),
            page_copies: (0..4usize)
                .filter(|&r| r != src_rank)
                .map(|dst_rank| PeerPageCopy {
                    lane_id,
                    src_rank,
                    dst_rank,
                    block_index: 0,
                    src_page_id: src_pid,
                    bytes: 4096,
                })
                .collect(),
            snapshot_copies: 3,
            total_bytes: 3 * 4096,
            bottleneck_bytes: 4096,
            estimated_us: 10,
        };

        let make_ann = |owner_rank: usize,
                        uid: u64,
                        prompt: &[u32],
                        blocks: &[crate::session_cache::BlockDigest],
                        src_pid: u32| {
            NarrowJoinAnnouncement {
                lane_id: dual_mode_lane_id(owner_rank, uid),
                owner_rank,
                owner_local_slot: 0,
                generation: 1,
                prompt_tokens: Arc::new(prompt.to_vec()),
                prompt_blocks: Arc::from(blocks.to_vec().into_boxed_slice()),
                owner_local_prefix_len: PREFIX_LEN,
                owner_local_snapshot_row: Some(17),
                owner_local_prefix_pages: vec![src_pid],
                owner_exact_resume: false,
                sampling: ember_core::stage::Sampling::default(),
                budget: 16,
                eos_count: 1,
                penalties_active: false,
                is_mtp: false,
                has_narrow_prefill: true,
                grammar_mask: None,
            }
        };

        let results: Vec<_> = std::thread::scope(|scope| {
            (0..4usize)
                .map(|r| {
                    let world = Arc::clone(&world);
                    let dm = Arc::clone(&dm);
                    let p0 = p0.clone();
                    let p1 = p1.clone();
                    let b0 = b0.clone();
                    let b1 = b1.clone();
                    scope.spawn(move || {
                        let (hooks, launches) = make_hooks(&world, r);
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut s = make_serving_with_ring(&world, r, PAGE, 64);
                            let mut epoch = DualModeEpochState::new(
                                Arc::clone(&dm),
                                NarrowGraphMenu {
                                    dense_graphs: vec![(16, "narrow-decode16".to_string())],
                                    resume_graphs: vec![(16, "narrow-resume16".to_string())],
                                    has_narrow_prefill: true,
                                    ..NarrowGraphMenu::default()
                                },
                            );

                            // Seed local cached prefix at row 17 on owners Rank 0 and Rank 2.
                            let mut lives = Vec::new();
                            let mut src_pid0 = 0u32;
                            let mut src_pid1 = 0u32;
                            if r == 0 || r == 2 {
                                let (uid, prompt) = if r == 0 { (101, &p0) } else { (202, &p1) };
                                let prefix_lease =
                                    s.kv_pool.as_ref().unwrap().lease(1).expect("prefix lease");
                                let pid = prefix_lease.pages()[0];
                                if r == 0 {
                                    src_pid0 = pid as u32;
                                } else {
                                    src_pid1 = pid as u32;
                                }
                                let key = s.prefix_boot.as_ref().unwrap().key(
                                    prompt[..PREFIX_LEN].to_vec(),
                                    crate::serve::prefix_render(false, &s.render),
                                );
                                let mut entry = CachedPrefix {
                                    key,
                                    slot: 17,
                                    page_base: 0,
                                    stored_pages: 1,
                                    page_count: 1,
                                    snapshot_pages: 0..0,
                                    pages: vec![pid as i32],
                                    lease: Some(prefix_lease),
                                    in_use: true,
                                    shared_readers: 1,
                                    row_reuse_inflight: false,
                                    poisoned: false,
                                    host_origin: None,
                                    writer: None,
                                    arm: crate::prefix_cache::StateArm::Dense,
                                    seq: 1,
                                    last_used: 1,
                                    last_active_ms: 0,
                                    chain: None,
                                    link: None,
                                };
                                entry.in_use = true;
                                s.cached.push_front(entry);

                                let suffix_lease =
                                    s.kv_pool.as_ref().unwrap().lease(3).expect("suffix lease");
                                let mut pages = vec![pid as i32];
                                pages.extend(suffix_lease.pages().iter().map(|&p| p as i32));
                                let mut live =
                                    crate::serve::tests::test_live(crate::serve::tests::pair().0);
                                live.lane_uid = uid;
                                live.slot = 0;
                                live.state_slot = s.live_state_slot(0);
                                live.ids = Arc::new(prompt.clone());
                                live.budget = 16;
                                live.pages = pages;
                                live.pool_lease = Some(suffix_lease);
                                live.resume.prefix_len = PREFIX_LEN;
                                live.resume.prefix_slot = 17;
                                live.resume.snapshot_slot = 18;
                                live.resume.generation = 1;
                                live.prefix_ticket = Some(s.prefix_hook.grant_hit());
                                s.reserved_snapshots.insert(18);
                                lives.push(live);
                            }

                            let assignments = vec![
                                NarrowJoinAssignment {
                                    announcement: make_ann(0, 101, &p0, &b0, src_pid0),
                                    narrow_slot: 0,
                                    narrow_generation: gen0,
                                    hydration: Some(make_hyd(l0, 0, src_pid0)),
                                    hydration_src_snapshot_row: Some(17),
                                },
                                NarrowJoinAssignment {
                                    announcement: make_ann(2, 202, &p1, &b1, src_pid1),
                                    narrow_slot: 1,
                                    narrow_generation: gen1,
                                    hydration: Some(make_hyd(l1, 2, src_pid1)),
                                    hydration_src_snapshot_row: Some(17),
                                },
                            ];

                            // Inject `restore1` refusal ONLY on Rank 2 slot 1!
                            let targets = if r == 2 { &[(2usize, 1i64)][..] } else { &[] };
                            test_inject::with_injected_narrow_join_restore_refusals(
                                targets,
                                || {
                                    s.apply_narrow_joins(&mut epoch, &assignments, &mut lives)
                                        .expect(
                                            "NarrowJoin must recover cleanly without world abort",
                                        );
                                },
                            );

                            let launched: Vec<String> = launches
                                .lock()
                                .unwrap()
                                .iter()
                                .map(|(_, _, g)| g.clone())
                                .collect();
                            let mirror_l0 = epoch
                                .mirrors
                                .get(&l0)
                                .map(|m| (m.consumed_tokens, m.generation, m.pages.len()));
                            let mirror_l1 = epoch
                                .mirrors
                                .get(&l1)
                                .map(|m| (m.consumed_tokens, m.generation, m.pages.len()));
                            let owner_state = lives.first().map(|l| {
                                (
                                    l.resume.prefix_len,
                                    l.resume.prefix_slot,
                                    l.resume.generation,
                                    l.reported_cached_tokens(),
                                    l.pages.len(),
                                    l.pool_lease.as_ref().map_or(0, |lease| lease.pages().len()),
                                )
                            });
                            let row17_alive = s.cached.iter().any(|e| e.slot == 17 && !e.poisoned);
                            (
                                r,
                                s.submission,
                                s.metrics.prefix_refused_restores,
                                launched,
                                mirror_l0,
                                mirror_l1,
                                owner_state,
                                row17_alive,
                                s.reserved_snapshots.clone(),
                            )
                        })
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("rank thread"))
                .collect()
        });

        assert!(
            !world.is_aborted(),
            "single-rank NarrowJoin restore1 refusal must NEVER abort the world"
        );
        let local_graphs = world.dp_ep_step_telemetry().recent_local_graphs;
        assert_eq!(
            local_graphs
                .iter()
                .filter(|g| g.as_str() == "init1")
                .count(),
            4,
            "all 4 ranks must execute cold init1 fallback for slot 1: {local_graphs:?}"
        );
        assert_eq!(
            local_graphs
                .iter()
                .filter(|g| g.as_str() == "restore1")
                .count(),
            8,
            "all 4 ranks must attempt restore1 on both slots: {local_graphs:?}"
        );
        // Every rank must finish on the exact same synchronized submission!
        let sub0 = results[0].1;
        for (r, sub, refused_cnt, _launched, m0, m1, owner, row17_alive, _reserved) in &results {
            assert_eq!(
                *sub, sub0,
                "rank {r} submission must stay world-synchronized"
            );
            assert_eq!(
                *refused_cnt,
                u64::from(*r == 2),
                "rank {r} prefix_refused_restores counter"
            );
            if *r != 0 {
                let (consumed, gen, pages_len) = m0.expect("mirror for healthy slot 0");
                assert_eq!(
                    consumed, PREFIX_LEN,
                    "healthy slot 0 stays restored on rank {r}"
                );
                assert_eq!(gen, gen0, "healthy slot 0 generation unchanged on rank {r}");
                assert!(pages_len >= 3);
            }
            if *r != 2 {
                let (consumed, gen, pages_len) = m1.expect("mirror for recovered slot 1");
                assert_eq!(
                    consumed, 0,
                    "recovered slot 1 mirror resets to token 0 on rank {r}"
                );
                assert!(
                    gen > gen1,
                    "recovered slot 1 fallback_gen ({gen}) must strictly exceed gen1 ({gen1})"
                );
                assert!(
                    pages_len >= 3,
                    "recovered mirror has fresh full-prompt pages"
                );
            }
            if *r == 0 {
                let (plen, pslot, gen, cached, _, _) = owner.expect("rank 0 owner lane");
                assert_eq!(plen, PREFIX_LEN, "healthy slot 0 owner stays restored");
                assert_eq!(pslot, 17);
                assert_eq!(gen, gen0);
                assert_eq!(cached, PREFIX_LEN);
                assert!(*row17_alive, "healthy rank 0 row 17 must remain cached");
            }
            if *r == 2 {
                let (plen, pslot, gen, cached, pages_len, lease_len) =
                    owner.expect("rank 2 owner lane");
                assert_eq!(plen, 0, "recovered slot 1 owner demotes to prefix_len=0");
                assert_eq!(pslot, -1, "recovered slot 1 owner clears prefix_slot");
                assert!(gen > gen1, "recovered slot 1 owner advances generation");
                assert_eq!(
                    cached, 0,
                    "recovered slot 1 reports 0 cached_tokens truthfully"
                );
                assert!(pages_len >= 3, "recovered owner has full prompt pages");
                assert_eq!(
                    lease_len, pages_len,
                    "recovered owner exclusively owns all writable pages (no shared prefix alias)"
                );
                assert!(
                    !*row17_alive,
                    "refused row 17 on rank 2 must be invalidated/retired"
                );
            }
        }
        // All 4 ranks must agree on the EXACT same fallback generation for slot 1!
        let fallback_gen_r0 = results[0].5.unwrap().1;
        let fallback_gen_r1 = results[1].5.unwrap().1;
        let fallback_gen_r2 = results[2].6.unwrap().2;
        let fallback_gen_r3 = results[3].5.unwrap().1;
        assert_eq!(fallback_gen_r0, fallback_gen_r1);
        assert_eq!(fallback_gen_r0, fallback_gen_r2);
        assert_eq!(fallback_gen_r0, fallback_gen_r3);
    }

    #[test]
    fn four_rank_peer_only_exact_resume_refusal_quarantines_source_and_skips_snapshot() {
        // Tests BOTH:
        // 1. Cross-rank exact full-prompt resume (`use_narrow_resume == true`, `consumed == prompt_len`)
        //    where Rank 1 (owner, cold local miss) hydrates from Rank 0's parked checkpoint AND queues
        //    a dependent post-restore `snapshot1` on slot 0.
        // 2. Peer Rank 3 refuses `restore1` on slot 0 while Rank 0, 1, 2 succeed ->
        //    - Rank 0's local `CachedPrefix` row 17 is invalidated AND `ParkedCheckpointStore`
        //      quarantines the checkpoint (`retire_refused_parked_checkpoint`)!
        //    - Rank 1 does NOT publish any phantom `cache_boundary`, restages a full cold prefill
        //      ladder from token 0, and keeps its exclusive writable pool lease!
        //    - All 4 ranks execute cold `init1` at `fallback_gen > gen0` with zero world abort!
        const PAGE: usize = 16;
        let prompt: Vec<u32> = (500..532).collect(); // 32 tokens = 2 exact pages
        let blocks = BlockChain::new(PAGE, [0x33u8; 32], &prompt)
            .hashes()
            .to_vec();
        let world = make_dp_ep_world(4);
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        register_mock_peer_memory(&dm, 4);

        // Register Rank 0's checkpoint in ParkedCheckpointStore so we can verify quarantine!
        let parked_cid = dm.register_parked_checkpoint(
            0,
            prompt.len(),
            blocks.clone(),
            Vec::new(),
            vec![0, 1],
            Some(17),
        );
        assert!(parked_cid > 0);
        let lane_id = dual_mode_lane_id(1, 303);
        let gen0 = dm.alloc_slot_epoch(0, 1);

        let ann = NarrowJoinAnnouncement {
            lane_id,
            owner_rank: 1,
            owner_local_slot: 0,
            generation: 1,
            prompt_tokens: Arc::new(prompt.clone()),
            prompt_blocks: Arc::from(blocks.clone().into_boxed_slice()),
            owner_local_prefix_len: 0,
            owner_local_snapshot_row: None,
            owner_local_prefix_pages: Vec::new(),
            owner_exact_resume: false,
            sampling: ember_core::stage::Sampling::default(),
            budget: 16,
            eos_count: 1,
            penalties_active: false,
            is_mtp: false,
            has_narrow_prefill: true,
            grammar_mask: None,
        };
        let hyd = CheckpointHydrationPlan {
            checkpoint_id: parked_cid,
            source_rank: 0,
            hit_blocks: 2,
            hit_tokens: prompt.len(),
            prefix_reused_pages: 0,
            cached_page_binds: Vec::new(),
            page_copies: (1..4usize)
                .flat_map(|dst_rank| {
                    (0..2usize).map(move |block_index| PeerPageCopy {
                        lane_id,
                        src_rank: 0,
                        dst_rank,
                        block_index,
                        src_page_id: block_index as u32,
                        bytes: 4096,
                    })
                })
                .collect(),
            snapshot_copies: 3,
            total_bytes: 6 * 4096,
            bottleneck_bytes: 2 * 4096,
            estimated_us: 10,
        };
        let assignment = NarrowJoinAssignment {
            announcement: ann,
            narrow_slot: 0,
            narrow_generation: gen0,
            hydration: Some(hyd),
            hydration_src_snapshot_row: Some(17),
        };

        let results: Vec<_> = std::thread::scope(|scope| {
            (0..4usize)
                .map(|r| {
                    let world = Arc::clone(&world);
                    let dm = Arc::clone(&dm);
                    let prompt = prompt.clone();
                    let assignment = assignment.clone();
                    scope.spawn(move || {
                        let (hooks, launches) = make_hooks(&world, r);
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut s = make_serving_with_ring(&world, r, PAGE, 64);
                            let mut epoch = DualModeEpochState::new(
                                Arc::clone(&dm),
                                NarrowGraphMenu {
                                    dense_graphs: vec![(16, "narrow-decode16".to_string())],
                                    resume_graphs: vec![(16, "narrow-resume16".to_string())],
                                    has_narrow_prefill: true,
                                    ..NarrowGraphMenu::default()
                                },
                            );

                            let mut lives = Vec::new();
                            if r == 0 {
                                // Source rank 0 holds the cached prefix at row 17.
                                let lease =
                                    s.kv_pool.as_ref().unwrap().lease(2).expect("source lease");
                                let pids: Vec<i32> =
                                    lease.pages().iter().map(|&p| p as i32).collect();
                                let key = s.prefix_boot.as_ref().unwrap().key(
                                    prompt.clone(),
                                    crate::serve::prefix_render(false, &s.render),
                                );
                                s.cached.push_front(CachedPrefix {
                                    key,
                                    slot: 17,
                                    page_base: 0,
                                    stored_pages: 2,
                                    page_count: 2,
                                    snapshot_pages: 0..0,
                                    pages: pids,
                                    lease: Some(lease),
                                    in_use: false,
                                    shared_readers: 0,
                                    row_reuse_inflight: false,
                                    poisoned: false,
                                    host_origin: None,
                                    writer: None,
                                    arm: crate::prefix_cache::StateArm::Dense,
                                    seq: 1,
                                    last_used: 1,
                                    last_active_ms: 0,
                                    chain: None,
                                    link: None,
                                });
                            } else if r == 1 {
                                // Owner rank 1 was a cold local miss owning all its KV pages.
                                let lease =
                                    s.kv_pool.as_ref().unwrap().lease(3).expect("owner lease");
                                let pages: Vec<i32> =
                                    lease.pages().iter().map(|&p| p as i32).collect();
                                let mut live =
                                    crate::serve::tests::test_live(crate::serve::tests::pair().0);
                                live.lane_uid = 303;
                                live.slot = 0;
                                live.state_slot = s.live_state_slot(0);
                                live.ids = Arc::new(prompt.clone());
                                live.budget = 16;
                                live.exact_end_ok = true;
                                live.pages = pages;
                                live.pool_lease = Some(lease);
                                live.resume.prefix_len = 0;
                                live.resume.prefix_slot = -1;
                                live.resume.snapshot_slot = 18;
                                live.resume.generation = 1;
                                live.prefix_ticket = Some(s.prefix_hook.grant_fresh());
                                s.reserved_snapshots.insert(18);
                                lives.push(live);
                            }

                            // Peer rank 3 refuses `restore1` on slot 0 while ranks 0, 1, 2 succeed!
                            let targets = if r == 3 { &[(3usize, 0i64)][..] } else { &[] };
                            test_inject::with_injected_narrow_join_restore_refusals(
                                targets,
                                || {
                                    s.apply_narrow_joins(
                                        &mut epoch,
                                        std::slice::from_ref(&assignment),
                                        &mut lives,
                                    )
                                    .expect("peer refusal on exact resume must recover cold");
                                },
                            );

                            let launched: Vec<String> = launches
                                .lock()
                                .unwrap()
                                .iter()
                                .map(|(_, _, g)| g.clone())
                                .collect();
                            let owner_info = lives.first().map(|l| {
                                (
                                    l.resume.prefix_len,
                                    l.cache_boundary,
                                    l.resume.generation,
                                    l.reported_cached_tokens(),
                                    l.prefill.as_ref().map_or(0, |st| st.reports.len()),
                                )
                            });
                            let mirror_info = epoch
                                .mirrors
                                .get(&lane_id)
                                .map(|m| (m.consumed_tokens, m.generation, m.pages.len()));
                            let row17_alive = s.cached.iter().any(|e| e.slot == 17 && !e.poisoned);
                            let cached_len = s.cached.len();
                            (
                                r,
                                s.submission,
                                launched,
                                owner_info,
                                mirror_info,
                                row17_alive,
                                cached_len,
                            )
                        })
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|h| h.join().expect("rank thread"))
                .collect()
        });

        assert!(!world.is_aborted());
        let local_graphs = world.dp_ep_step_telemetry().recent_local_graphs;
        assert_eq!(
            local_graphs.iter().filter(|g| g.as_str() == "init1").count(),
            4,
            "all 4 ranks must execute cold init1 fallback after peer restore1 refusal: {local_graphs:?}"
        );
        assert_eq!(
            results[1].6, 0,
            "owner rank 1 must NOT commit a CachedPrefix entry for a peer-refused exact resume"
        );
        // Source rank 0's local row 17 was invalidated AND ParkedCheckpointStore quarantined it!
        assert!(
            !results[0].5,
            "source rank 0 must invalidate row 17 after peer rank 3 refused restore1"
        );
        let peer_sets: Vec<BTreeSet<crate::session_cache::BlockDigest>> = vec![BTreeSet::new(); 4];
        let peer_refs: Vec<&BTreeSet<crate::session_cache::BlockDigest>> =
            peer_sets.iter().collect();
        let lookup = dm
            .lookup_parked_hydration(
                &blocks,
                prompt.len(),
                Some(&prompt),
                4,
                &peer_refs,
                &[64; 4],
                dm.transfer_geometry(PAGE),
                true,
            )
            .expect("lookup");
        assert!(
            lookup.is_none(),
            "quarantined checkpoint must no longer be advertised after peer restore1 refusal"
        );
        // Owner rank 1 must have `cache_boundary == 0`, `prefix_len == 0`, and a cold prefill ladder.
        let (plen, boundary, owner_gen, cached, reports_len) = results[1].3.unwrap();
        assert_eq!(plen, 0);
        assert_eq!(
            boundary, 0,
            "refused exact resume must never publish phantom cache_boundary"
        );
        assert!(owner_gen > gen0);
        assert_eq!(cached, 0);
        assert!(reports_len >= 1, "owner must restage a cold prefill ladder");
        // All 4 ranks share exact same submission & fallback generation.
        let sub0 = results[0].1;
        for (r, sub, _launched, _, mirror_info, _, _) in &results {
            assert_eq!(*sub, sub0, "rank {r} submission synchronized");
            if *r != 1 {
                let (consumed, gen, pages_len) = mirror_info.unwrap();
                assert_eq!(consumed, 0);
                assert_eq!(gen, owner_gen);
                assert!(pages_len >= 2);
            }
        }
    }

    #[test]
    fn narrow_join_state_burst_skips_dependent_snapshot_only_for_refused_slot() {
        let world = make_dp_ep_world(1);
        let (hooks, launches) = make_hooks(&world, 0);
        crate::serve::sim4::with_hooks(hooks, || {
            let mut s = make_serving_with_ring(&world, 0, 16, 32);
            let ops = vec![
                RankLocalStateOp::Restore {
                    slot: 0,
                    state_slot: 1,
                    prefix_slot: 17,
                    generation: 2,
                    consumed: 22,
                    pages: vec![0, 1, 2],
                    prompt: None,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 16,
                    grammar_mask: None,
                    eos_count: 1,
                },
                RankLocalStateOp::Snapshot {
                    slot: 0,
                    src_state_slot: 1,
                    dst_snapshot_slot: 18,
                    generation: 2,
                    consumed: 22,
                    expected_generated: 0,
                    pages: vec![0, 1, 2],
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 16,
                    eos_count: 1,
                },
                RankLocalStateOp::Restore {
                    slot: 1,
                    state_slot: 2,
                    prefix_slot: 19,
                    generation: 2,
                    consumed: 22,
                    pages: vec![3, 4, 5],
                    prompt: None,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 16,
                    grammar_mask: None,
                    eos_count: 1,
                },
                RankLocalStateOp::Snapshot {
                    slot: 1,
                    src_state_slot: 2,
                    dst_snapshot_slot: 20,
                    generation: 2,
                    consumed: 22,
                    expected_generated: 0,
                    pages: vec![3, 4, 5],
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 16,
                    eos_count: 1,
                },
            ];
            let refusals =
                test_inject::with_injected_narrow_join_restore_refusals(&[(0usize, 0i64)], || {
                    s.execute_narrow_join_state_burst(&ops)
                        .expect("refused slot 0 must not fail burst")
                });
            assert_eq!(refusals.len(), 1);
            assert_eq!(refusals[0].slot, 0);
            assert_eq!(refusals[0].prefix_slot, 17);
            assert_eq!(refusals[0].tail_block, 1);
            assert_eq!(refusals[0].tail_rem, 6);
            assert_eq!(refusals[0].tail_page, Some(1));
            let launched: Vec<String> = launches
                .lock()
                .unwrap()
                .iter()
                .map(|(_, _, g)| g.clone())
                .collect();
            assert_eq!(
                launched,
                vec!["restore1", "restore1", "snapshot1"],
                "dependent snapshot1 for refused slot 0 must be skipped while healthy slot 1 executes restore1 + snapshot1"
            );
        });
    }

    #[test]
    fn rank0_owner_local_refusal_does_not_collide_with_healthy_parked_checkpoint_id() {
        // Regression test for `plan_owner_local_prefix_hydration` setting
        // `CheckpointHydrationPlan.checkpoint_id = ann.lane_id`: on Rank 0,
        // `dual_mode_lane_id(0, 1) == 1`, colliding with `ParkedCheckpointStore`'s
        // `checkpoint_id == 1`. Peer ranks must NOT quarantine an unrelated
        // healthy parked checkpoint on an owner-local Rank-0 refusal.
        const PAGE: usize = 16;
        const PREFIX_LEN: usize = 22;
        let world = make_dp_ep_world(4);
        let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
            4, 16,
        )));
        register_mock_peer_memory(&dm, 4);

        let unrelated_prompt: Vec<u32> = (900..932).collect();
        let unrelated_blocks = BlockChain::new(PAGE, [0x33u8; 32], &unrelated_prompt)
            .hashes()
            .to_vec();
        let healthy_cid = dm.register_parked_checkpoint(
            1,
            unrelated_prompt.len(),
            unrelated_blocks.clone(),
            Vec::new(),
            vec![0, 1],
            Some(19),
        );
        assert_eq!(healthy_cid, 1);

        let r0_prompt: Vec<u32> = (100..136).collect();
        let r0_blocks = BlockChain::new(PAGE, [0x33u8; 32], &r0_prompt)
            .hashes()
            .to_vec();
        let lane_id = dual_mode_lane_id(0, 1);
        assert_eq!(
            lane_id, healthy_cid,
            "Rank 0 lane_uid=1 intentionally collides numerically with healthy_cid=1"
        );
        let gen0 = dm.alloc_slot_epoch(0, 1);

        let assignment = NarrowJoinAssignment {
            announcement: NarrowJoinAnnouncement {
                lane_id,
                owner_rank: 0,
                owner_local_slot: 0,
                generation: 1,
                prompt_tokens: Arc::new(r0_prompt.clone()),
                prompt_blocks: Arc::from(r0_blocks.into_boxed_slice()),
                owner_local_prefix_len: PREFIX_LEN,
                owner_local_snapshot_row: Some(17),
                owner_local_prefix_pages: vec![0],
                owner_exact_resume: false,
                sampling: ember_core::stage::Sampling::default(),
                budget: 16,
                eos_count: 1,
                penalties_active: false,
                is_mtp: false,
                has_narrow_prefill: true,
                grammar_mask: None,
            },
            narrow_slot: 0,
            narrow_generation: gen0,
            hydration: Some(CheckpointHydrationPlan {
                checkpoint_id: lane_id,
                source_rank: 0,
                hit_blocks: 1,
                hit_tokens: PREFIX_LEN,
                prefix_reused_pages: 0,
                cached_page_binds: Vec::new(),
                page_copies: (1..4usize)
                    .map(|dst_rank| PeerPageCopy {
                        lane_id,
                        src_rank: 0,
                        dst_rank,
                        block_index: 0,
                        src_page_id: 0,
                        bytes: 4096,
                    })
                    .collect(),
                snapshot_copies: 3,
                total_bytes: 3 * 4096,
                bottleneck_bytes: 4096,
                estimated_us: 10,
            }),
            hydration_src_snapshot_row: Some(17),
        };

        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4usize)
                .map(|r| {
                    let world = Arc::clone(&world);
                    let dm = Arc::clone(&dm);
                    let r0_prompt = r0_prompt.clone();
                    let assignment = assignment.clone();
                    scope.spawn(move || {
                        let (hooks, _launches) = make_hooks(&world, r);
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut s = make_serving_with_ring(&world, r, PAGE, 64);
                            let mut epoch = DualModeEpochState::new(
                                Arc::clone(&dm),
                                NarrowGraphMenu {
                                    dense_graphs: vec![(16, "narrow-decode16".to_string())],
                                    resume_graphs: vec![(16, "narrow-resume16".to_string())],
                                    has_narrow_prefill: true,
                                    ..NarrowGraphMenu::default()
                                },
                            );
                            let mut lives = Vec::new();
                            if r == 0 {
                                let prefix_lease =
                                    s.kv_pool.as_ref().unwrap().lease(1).expect("prefix lease");
                                let pid = prefix_lease.pages()[0];
                                let key = s.prefix_boot.as_ref().unwrap().key(
                                    r0_prompt[..PREFIX_LEN].to_vec(),
                                    crate::serve::prefix_render(false, &s.render),
                                );
                                s.cached.push_front(CachedPrefix {
                                    key,
                                    slot: 17,
                                    page_base: 0,
                                    stored_pages: 1,
                                    page_count: 1,
                                    snapshot_pages: 0..0,
                                    pages: vec![pid as i32],
                                    lease: Some(prefix_lease),
                                    in_use: false,
                                    shared_readers: 1,
                                    row_reuse_inflight: false,
                                    poisoned: false,
                                    host_origin: None,
                                    writer: None,
                                    arm: crate::prefix_cache::StateArm::Dense,
                                    seq: 1,
                                    last_used: 1,
                                    last_active_ms: 0,
                                    chain: None,
                                    link: None,
                                });
                                let suffix_lease =
                                    s.kv_pool.as_ref().unwrap().lease(3).expect("suffix lease");
                                let mut pages = vec![pid as i32];
                                pages.extend(suffix_lease.pages().iter().map(|&p| p as i32));
                                let mut live =
                                    crate::serve::tests::test_live(crate::serve::tests::pair().0);
                                live.lane_uid = 1;
                                live.slot = 0;
                                live.state_slot = s.live_state_slot(0);
                                live.ids = Arc::new(r0_prompt);
                                live.budget = 16;
                                live.pages = pages;
                                live.pool_lease = Some(suffix_lease);
                                live.resume.prefix_len = PREFIX_LEN;
                                live.resume.prefix_slot = 17;
                                live.resume.snapshot_slot = 18;
                                live.resume.generation = 1;
                                live.prefix_ticket = Some(s.prefix_hook.grant_hit());
                                s.reserved_snapshots.insert(18);
                                lives.push(live);
                            }

                            let targets = if r == 0 { &[(0usize, 0i64)][..] } else { &[] };
                            test_inject::with_injected_narrow_join_restore_refusals(
                                targets,
                                || {
                                    s.apply_narrow_joins(
                                        &mut epoch,
                                        std::slice::from_ref(&assignment),
                                        &mut lives,
                                    )
                                    .expect("Rank 0 owner-local refusal must recover cold");
                                },
                            );
                            if r == 0 {
                                assert!(
                                    !s.cached.iter().any(|e| e.slot == 17 && !e.poisoned),
                                    "refused Rank 0 local row 17 must be invalidated"
                                );
                                assert_eq!(lives[0].resume.prefix_len, 0);
                            }
                        })
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("rank thread");
            }
        });

        let peer_sets: Vec<BTreeSet<crate::session_cache::BlockDigest>> = vec![BTreeSet::new(); 4];
        let peer_refs: Vec<&BTreeSet<crate::session_cache::BlockDigest>> =
            peer_sets.iter().collect();
        let lookup = dm
            .lookup_parked_hydration(
                &unrelated_blocks,
                unrelated_prompt.len(),
                Some(&unrelated_prompt),
                4,
                &peer_refs,
                &[64; 4],
                dm.transfer_geometry(PAGE),
                true,
            )
            .expect("lookup");
        let (plan, row) = lookup.expect(
            "unrelated healthy parked checkpoint id=1 on Rank 1 must survive Rank 0 lane_uid=1 refusal",
        );
        assert_eq!(plan.checkpoint_id, healthy_cid);
        assert_eq!(plan.source_rank, 1);
        assert_eq!(row, Some(19));
    }

    #[test]
    fn cross_rank_upgrade_refusal_preserves_owner_healthy_local_prefix_and_static_page_base() {
        // Verifies two invariants on cross-rank hydration refusals:
        // 1. When owner Rank 1 holds a healthy shorter local `CachedPrefix` at row 17
        //    (`prev_local_prefix_len = 16`, `StateArm::Dense`, `host_origin = Some(...)`)
        //    upgraded to Rank 0's longer checkpoint at row 19 (`hit_tokens = 32`), a peer
        //    refusal on Rank 0's checkpoint invalidates Rank 0's row 19 + parked checkpoint
        //    and clears Rank 1's stale `checkpoint_arm`/`host_origin`, while leaving
        //    Rank 1's unrelated healthy local row 17 alive (`!poisoned`).
        // 2. On a non-pooled (`kv_pool = None`) cross-rank hydrated cold local miss
        //    (`prev_local_prefix_len = 0`, `page_base = 42`), Pass 1 preserves `page_base = 42`.
        const PAGE: usize = 16;
        let prompt: Vec<u32> = (600..648).collect(); // 48 tokens
        let blocks = BlockChain::new(PAGE, [0x33u8; 32], &prompt)
            .hashes()
            .to_vec();

        // --- Part 1: Pooled cross-rank upgrade preserves owner's healthy local row 17 ---
        {
            let world = make_dp_ep_world(4);
            let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
                4, 16,
            )));
            register_mock_peer_memory(&dm, 4);
            let parked_cid = dm.register_parked_checkpoint(
                0,
                32,
                blocks[..2].to_vec(),
                Vec::new(),
                vec![0, 1],
                Some(19),
            );
            let lane_id = dual_mode_lane_id(1, 404);
            let gen0 = dm.alloc_slot_epoch(0, 1);
            let assignment = NarrowJoinAssignment {
                announcement: NarrowJoinAnnouncement {
                    lane_id,
                    owner_rank: 1,
                    owner_local_slot: 0,
                    generation: 1,
                    prompt_tokens: Arc::new(prompt.clone()),
                    prompt_blocks: Arc::from(blocks.clone().into_boxed_slice()),
                    owner_local_prefix_len: 16,
                    owner_local_snapshot_row: Some(17),
                    owner_local_prefix_pages: vec![0],
                    owner_exact_resume: false,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 16,
                    eos_count: 1,
                    penalties_active: false,
                    is_mtp: false,
                    has_narrow_prefill: true,
                    grammar_mask: None,
                },
                narrow_slot: 0,
                narrow_generation: gen0,
                hydration: Some(CheckpointHydrationPlan {
                    checkpoint_id: parked_cid,
                    source_rank: 0,
                    hit_blocks: 2,
                    hit_tokens: 32,
                    prefix_reused_pages: 0,
                    cached_page_binds: Vec::new(),
                    page_copies: (1..4usize)
                        .flat_map(|dst_rank| {
                            (0..2usize).map(move |block_index| PeerPageCopy {
                                lane_id,
                                src_rank: 0,
                                dst_rank,
                                block_index,
                                src_page_id: block_index as u32,
                                bytes: 4096,
                            })
                        })
                        .collect(),
                    snapshot_copies: 3,
                    total_bytes: 6 * 4096,
                    bottleneck_bytes: 2 * 4096,
                    estimated_us: 10,
                }),
                hydration_src_snapshot_row: Some(19),
            };

            let out: Vec<_> = std::thread::scope(|scope| {
                (0..4usize)
                    .map(|r| {
                        let world = Arc::clone(&world);
                        let dm = Arc::clone(&dm);
                        let prompt = prompt.clone();
                        let assignment = assignment.clone();
                        scope.spawn(move || {
                            let (hooks, _launches) = make_hooks(&world, r);
                            crate::serve::sim4::with_hooks(hooks, || {
                                let mut s = make_serving_with_ring(&world, r, PAGE, 64);
                                let mut epoch = DualModeEpochState::new(
                                    Arc::clone(&dm),
                                    NarrowGraphMenu {
                                        dense_graphs: vec![(16, "narrow-decode16".to_string())],
                                        resume_graphs: vec![(16, "narrow-resume16".to_string())],
                                        has_narrow_prefill: true,
                                        ..NarrowGraphMenu::default()
                                    },
                                );
                                let mut lives = Vec::new();
                                if r == 0 {
                                    let lease =
                                        s.kv_pool.as_ref().unwrap().lease(2).expect("src lease");
                                    let pids: Vec<i32> =
                                        lease.pages().iter().map(|&p| p as i32).collect();
                                    let key = s.prefix_boot.as_ref().unwrap().key(
                                        prompt[..32].to_vec(),
                                        crate::serve::prefix_render(false, &s.render),
                                    );
                                    s.cached.push_front(CachedPrefix {
                                        key,
                                        slot: 19,
                                        page_base: 0,
                                        stored_pages: 2,
                                        page_count: 2,
                                        snapshot_pages: 0..0,
                                        pages: pids,
                                        lease: Some(lease),
                                        in_use: false,
                                        shared_readers: 0,
                                        row_reuse_inflight: false,
                                        poisoned: false,
                                        host_origin: None,
                                        writer: None,
                                        arm: crate::prefix_cache::StateArm::Dense,
                                        seq: 1,
                                        last_used: 1,
                                        last_active_ms: 0,
                                        chain: None,
                                        link: None,
                                    });
                                } else if r == 1 {
                                    // Owner Rank 1 has an unrelated healthy 16-token local prefix at row 17.
                                    let local_lease =
                                        s.kv_pool.as_ref().unwrap().lease(1).expect("local lease");
                                    let lpid = local_lease.pages()[0];
                                    let key = s.prefix_boot.as_ref().unwrap().key(
                                        prompt[..16].to_vec(),
                                        crate::serve::prefix_render(false, &s.render),
                                    );
                                    s.cached.push_front(CachedPrefix {
                                        key,
                                        slot: 17,
                                        page_base: 0,
                                        stored_pages: 1,
                                        page_count: 1,
                                        snapshot_pages: 0..0,
                                        pages: vec![lpid as i32],
                                        lease: Some(local_lease),
                                        in_use: false,
                                        shared_readers: 1,
                                        row_reuse_inflight: false,
                                        poisoned: false,
                                        host_origin: None,
                                        writer: None,
                                        arm: crate::prefix_cache::StateArm::Dense,
                                        seq: 1,
                                        last_used: 1,
                                        last_active_ms: 0,
                                        chain: None,
                                        link: None,
                                    });
                                    let suffix_lease =
                                        s.kv_pool.as_ref().unwrap().lease(3).expect("suffix lease");
                                    let mut pages = vec![lpid as i32];
                                    pages.extend(suffix_lease.pages().iter().map(|&p| p as i32));
                                    let mut live = crate::serve::tests::test_live(
                                        crate::serve::tests::pair().0,
                                    );
                                    live.lane_uid = 404;
                                    live.slot = 0;
                                    live.state_slot = s.live_state_slot(0);
                                    live.ids = Arc::new(prompt);
                                    live.budget = 16;
                                    live.pages = pages;
                                    live.pool_lease = Some(suffix_lease);
                                    live.resume.prefix_len = 16;
                                    live.resume.prefix_slot = 17;
                                    live.resume.snapshot_slot = 18;
                                    live.resume.generation = 1;
                                    live.checkpoint_arm =
                                        Some(crate::prefix_cache::StateArm::Dense);
                                    live.host_origin = Some([0x77; 32]);
                                    live.prefix_ticket = Some(s.prefix_hook.grant_hit());
                                    s.reserved_snapshots.insert(18);
                                    lives.push(live);
                                }

                                let targets = if r == 3 { &[(3usize, 0i64)][..] } else { &[] };
                                test_inject::with_injected_narrow_join_restore_refusals(
                                    targets,
                                    || {
                                        s.apply_narrow_joins(
                                            &mut epoch,
                                            std::slice::from_ref(&assignment),
                                            &mut lives,
                                        )
                                        .expect("cross-rank upgrade refusal must recover cold");
                                    },
                                );
                                let r0_row19_alive =
                                    s.cached.iter().any(|e| e.slot == 19 && !e.poisoned);
                                let r1_row17_alive =
                                    s.cached.iter().any(|e| e.slot == 17 && !e.poisoned);
                                let owner_cleared = lives.first().map(|l| {
                                    (
                                        l.resume.prefix_len,
                                        l.checkpoint_arm.is_none(),
                                        l.host_origin.is_none(),
                                    )
                                });
                                (r0_row19_alive, r1_row17_alive, owner_cleared)
                            })
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| h.join().expect("rank thread"))
                    .collect()
            });

            assert!(
                !out[0].0,
                "refused source Rank 0 row 19 must be invalidated"
            );
            assert!(
                out[1].1,
                "owner Rank 1 unrelated healthy local row 17 must NOT be invalidated on cross-rank upgrade refusal"
            );
            assert_eq!(
                out[1].2,
                Some((0, true, true)),
                "owner Rank 1 must clear prefix_len, checkpoint_arm, and host_origin on cold fallback"
            );
        }

        // --- Part 2: Non-pooled static-slice cold local miss preserves `resume.page_base` ---
        {
            let world = make_dp_ep_world(4);
            let dm = Arc::new(DualModeWorldState::new(DualModePolicy::for_narrow_lanes(
                4, 16,
            )));
            register_mock_peer_memory(&dm, 4);
            let parked_cid = dm.register_parked_checkpoint(
                0,
                32,
                blocks[..2].to_vec(),
                Vec::new(),
                vec![0, 1],
                Some(19),
            );
            let lane_id = dual_mode_lane_id(1, 505);
            let gen0 = dm.alloc_slot_epoch(0, 1);
            let assignment = NarrowJoinAssignment {
                announcement: NarrowJoinAnnouncement {
                    lane_id,
                    owner_rank: 1,
                    owner_local_slot: 0,
                    generation: 1,
                    prompt_tokens: Arc::new(prompt.clone()),
                    prompt_blocks: Arc::from(blocks.into_boxed_slice()),
                    owner_local_prefix_len: 0,
                    owner_local_snapshot_row: None,
                    owner_local_prefix_pages: Vec::new(),
                    owner_exact_resume: false,
                    sampling: ember_core::stage::Sampling::default(),
                    budget: 16,
                    eos_count: 1,
                    penalties_active: false,
                    is_mtp: false,
                    has_narrow_prefill: true,
                    grammar_mask: None,
                },
                narrow_slot: 0,
                narrow_generation: gen0,
                hydration: Some(CheckpointHydrationPlan {
                    checkpoint_id: parked_cid,
                    source_rank: 0,
                    hit_blocks: 2,
                    hit_tokens: 32,
                    prefix_reused_pages: 0,
                    cached_page_binds: Vec::new(),
                    page_copies: (1..4usize)
                        .flat_map(|dst_rank| {
                            (0..2usize).map(move |block_index| PeerPageCopy {
                                lane_id,
                                src_rank: 0,
                                dst_rank,
                                block_index,
                                src_page_id: block_index as u32,
                                bytes: 4096,
                            })
                        })
                        .collect(),
                    snapshot_copies: 3,
                    total_bytes: 6 * 4096,
                    bottleneck_bytes: 2 * 4096,
                    estimated_us: 10,
                }),
                hydration_src_snapshot_row: Some(19),
            };

            let r1_page_base: Vec<Option<i64>> = std::thread::scope(|scope| {
                (0..4usize)
                    .map(|r| {
                        let world = Arc::clone(&world);
                        let dm = Arc::clone(&dm);
                        let prompt = prompt.clone();
                        let assignment = assignment.clone();
                        scope.spawn(move || {
                            let (hooks, _launches) = make_hooks(&world, r);
                            crate::serve::sim4::with_hooks(hooks, || {
                                let mut s = make_serving_with_ring(&world, r, PAGE, 64);
                                // Non-pooled static-slice mode on owner Rank 1.
                                s.kv_pool = None;
                                let mut epoch = DualModeEpochState::new(
                                    Arc::clone(&dm),
                                    NarrowGraphMenu {
                                        dense_graphs: vec![(16, "narrow-decode16".to_string())],
                                        resume_graphs: vec![(16, "narrow-resume16".to_string())],
                                        has_narrow_prefill: true,
                                        ..NarrowGraphMenu::default()
                                    },
                                );
                                let mut lives = Vec::new();
                                if r == 0 {
                                    let key = s.prefix_boot.as_ref().unwrap().key(
                                        prompt[..32].to_vec(),
                                        crate::serve::prefix_render(false, &s.render),
                                    );
                                    s.cached.push_front(CachedPrefix {
                                        key,
                                        slot: 19,
                                        page_base: 0,
                                        stored_pages: 2,
                                        page_count: 2,
                                        snapshot_pages: 0..0,
                                        pages: vec![0, 1],
                                        lease: None,
                                        in_use: false,
                                        shared_readers: 0,
                                        row_reuse_inflight: false,
                                        poisoned: false,
                                        host_origin: None,
                                        writer: None,
                                        arm: crate::prefix_cache::StateArm::Dense,
                                        seq: 1,
                                        last_used: 1,
                                        last_active_ms: 0,
                                        chain: None,
                                        link: None,
                                    });
                                } else if r == 1 {
                                    let mut live = crate::serve::tests::test_live(
                                        crate::serve::tests::pair().0,
                                    );
                                    live.lane_uid = 505;
                                    live.slot = 0;
                                    live.state_slot = s.live_state_slot(0);
                                    live.ids = Arc::new(prompt);
                                    live.budget = 16;
                                    live.pages = vec![42, 43, 44, 45];
                                    live.resume.prefix_len = 0;
                                    live.resume.prefix_slot = -1;
                                    live.resume.page_base = 42;
                                    live.resume.snapshot_slot = 18;
                                    live.resume.generation = 1;
                                    live.prefix_ticket = Some(s.prefix_hook.grant_fresh());
                                    s.reserved_snapshots.insert(18);
                                    lives.push(live);
                                }
                                let targets = if r == 3 { &[(3usize, 0i64)][..] } else { &[] };
                                test_inject::with_injected_narrow_join_restore_refusals(
                                    targets,
                                    || {
                                        s.apply_narrow_joins(
                                            &mut epoch,
                                            std::slice::from_ref(&assignment),
                                            &mut lives,
                                        )
                                        .expect("static-slice cold miss refusal must recover cold");
                                    },
                                );
                                lives.first().map(|l| l.resume.page_base)
                            })
                        })
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|h| h.join().expect("rank thread"))
                    .collect()
            });

            assert_eq!(
                r1_page_base[1],
                Some(42),
                "non-pooled static-slice cold local miss must preserve resume.page_base across cross-rank refusal recovery"
            );
        }
    }
}
