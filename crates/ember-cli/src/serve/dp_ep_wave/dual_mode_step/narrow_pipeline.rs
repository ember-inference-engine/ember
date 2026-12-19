//! Stream-pipelined rank-local state-transfer bursts (`init*`, `snapshot*`,
//! `restore*`) for live dual-mode `Wide -> Narrow` flips and `NarrowJoin`
//! bursts (`david/ember#998`).
//!
//! At C4–C24, both `commit_rank_phase2` (Phase-2a owner `snapshot*` seals and
//! Phase-2c owner+peer `restore*` hydrations) and multi-lane `apply_narrow_joins`
//! bursts previously executed one `cuStreamSynchronize` plus one synchronous
//! D2H completion-header readback per lane (`2 * M` serial host-GPU stalls per
//! flip or join burst).
//!
//! Because every lane in a Phase-2a, Phase-2c, or `NarrowJoin` wave targets a
//! disjoint physical `slot` (hence disjoint `(frame, slot)` row in
//! `completion_records`) and `self.stream` executes in strict FIFO order, this
//! module packs all `M >= 2` operations into [`Serving::local_state_burst`]
//! (pinned `RoundUploadArena` with VA coalescing and read-only buffer dedup),
//! enqueues all `M` H2D batches + rank-local launches + overlapped
//! `readback::enqueue_ahead` completion-header copies onto `self.stream` with
//! zero intermediate syncs, waits on **one** `cuStreamSynchronize`, and
//! validates every header fail-closed from the already-landed pinned slots.

use std::collections::BTreeSet;
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use super::{
    burst_has_unprotected_frame_collision, parse_prefill_capacity,
    settle_state_transfer_row_no_retry, state_transfer_refusal, Live, Serving,
};
use crate::session::readback::{Ahead, Site};

/// One rank-local state-transfer graph invocation queued into a pipelined
/// dual-mode Phase-2a, Phase-2c, or `NarrowJoin` burst.
pub(super) enum RankLocalStateOp {
    Init {
        slot: i64,
        state_slot: i64,
        generation: i64,
        pages: Vec<i32>,
        /// Full prompt token IDs when sampling penalties are active
        /// (`sampling_has_active_penalties`), so `admission_histogram`
        /// (`PromptHistogram`, source 28) matches Wide admission; `None`
        /// stages all zeros on the default penalty-free path.
        prompt: Option<Arc<Vec<u32>>>,
        sampling: ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<Vec<u32>>,
        eos_count: usize,
    },
    Snapshot {
        slot: i64,
        src_state_slot: i64,
        dst_snapshot_slot: i64,
        generation: i64,
        consumed: usize,
        expected_generated: usize,
        pages: Vec<i32>,
        sampling: ember_core::stage::Sampling,
        budget: u32,
        eos_count: usize,
    },
    Restore {
        slot: i64,
        state_slot: i64,
        prefix_slot: i64,
        generation: i64,
        consumed: usize,
        pages: Vec<i32>,
        /// Full prompt token IDs when a `NarrowJoin` restores a prefix with
        /// active sampling penalties; `None` stages all zeros.
        prompt: Option<Arc<Vec<u32>>>,
        sampling: ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<Vec<u32>>,
        eos_count: usize,
    },
}

impl RankLocalStateOp {
    #[inline]
    fn slot(&self) -> i64 {
        match *self {
            Self::Init { slot, .. } | Self::Snapshot { slot, .. } | Self::Restore { slot, .. } => {
                slot
            }
        }
    }

    #[inline]
    fn pages(&self) -> &[i32] {
        match self {
            Self::Init { pages, .. }
            | Self::Snapshot { pages, .. }
            | Self::Restore { pages, .. } => pages.as_slice(),
        }
    }
}

/// Optional `(slot, pages)` page-table upload argument for a rank-local state
/// transfer (`init*`, `snapshot*`, `restore*`).
///
/// DSV4.1 / ABI-6 maintenance graphs do not bind `page_tables` in their input
/// contracts, yet the device maintenance kernel reads/writes
/// `Tables[slot, endpoint / page_tokens]` whenever `consumed % page_tokens != 0`.
/// Skips emission when `pages` is empty or the graph contract already staged a
/// `"page_tables"` write.
pub(super) fn rank_local_page_table_arg<'a>(
    writes: &[ember_core::stage_contract::LocalStageWrite],
    slot: i64,
    pages: &'a [i32],
) -> Option<(usize, &'a [i32])> {
    if pages.is_empty() || writes.iter().any(|w| w.buffer.as_ref() == "page_tables") {
        return None;
    }
    Some((slot.max(0) as usize, pages))
}

fn rank_local_page_table_target(
    s: &crate::Session,
    writes: &[ember_core::stage_contract::LocalStageWrite],
    slot: i64,
    pages: &[i32],
) -> Result<Option<(u64, usize)>> {
    let Some((row, pages)) = rank_local_page_table_arg(writes, slot, pages) else {
        return Ok(None);
    };
    crate::session::page_table_row_target(s, row, pages)
}

/// Partition op indices into minimal ordered waves whose `slot`s are pairwise
/// disjoint so no two launches inside one pipelined stream burst can ever
/// overwrite each other's `(frame, slot)` row in `completion_records`.
///
/// Each occurrence `c` (0-indexed) of a slot `s` lands in wave `c` (the
/// smallest wave index not yet containing `s`), yielding the exact same
/// partition as greedy first-fit over per-wave sets in O(N) time with a
/// zero-allocation inline `[u32; 512]` fast path for slots in `0..512`.
pub(super) fn partition_disjoint_slot_waves(slots: &[i64]) -> Vec<Vec<usize>> {
    if slots.is_empty() {
        return Vec::new();
    }
    if slots.len() == 1 {
        return vec![vec![0]];
    }
    const INLINE_SLOTS: usize = 512;
    let mut inline_counts = [0u32; INLINE_SLOTS];
    let mut overflow_counts: Option<std::collections::HashMap<i64, usize>> = None;
    let mut waves: Vec<Vec<usize>> = Vec::with_capacity(1);
    for (idx, &slot) in slots.iter().enumerate() {
        let wave_idx = if (0..INLINE_SLOTS as i64).contains(&slot) {
            let count = &mut inline_counts[slot as usize];
            let pos = *count as usize;
            *count += 1;
            pos
        } else {
            let map = overflow_counts.get_or_insert_with(std::collections::HashMap::new);
            let count = map.entry(slot).or_insert(0);
            let pos = *count;
            *count += 1;
            pos
        };
        if wave_idx == waves.len() {
            let cap = if wave_idx == 0 { slots.len() } else { 4 };
            waves.push(Vec::with_capacity(cap));
        }
        waves[wave_idx].push(idx);
    }
    waves
}

/// Structured diagnostic payload for one refused `NarrowJoin` rank-local
/// `restore*` op so the caller can log full state, quarantine/invalidate the
/// source checkpoint, and fall back cleanly to cold `init*` across all `W`
/// ranks without aborting the world.
#[derive(Clone, Debug)]
pub(super) struct NarrowJoinRestoreRefusal {
    pub(super) slot: i64,
    pub(super) state_slot: i64,
    pub(super) prefix_slot: i64,
    pub(super) generation: i64,
    pub(super) consumed: usize,
    pub(super) pages_len: usize,
    pub(super) tail_block: usize,
    pub(super) tail_rem: usize,
    pub(super) tail_page: Option<i32>,
    pub(super) grammar_enabled: bool,
    pub(super) budget: u32,
    pub(super) eos_count: usize,
    pub(super) graph: String,
    pub(super) refusal: String,
}

impl NarrowJoinRestoreRefusal {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        graph: String,
        slot: i64,
        state_slot: i64,
        prefix_slot: i64,
        generation: i64,
        consumed: usize,
        page_tokens: usize,
        pages: &[i32],
        grammar_enabled: bool,
        budget: u32,
        eos_count: usize,
        refusal: String,
    ) -> Self {
        let pt = page_tokens.max(1);
        let tail_block = consumed / pt;
        let tail_rem = consumed % pt;
        let tail_page = pages.get(tail_block).copied();
        Self {
            slot,
            state_slot,
            prefix_slot,
            generation,
            consumed,
            pages_len: pages.len(),
            tail_block,
            tail_rem,
            tail_page,
            grammar_enabled,
            budget,
            eos_count,
            graph,
            refusal,
        }
    }
}

enum PreparedOpMeta {
    Init {
        slot: i64,
        generation: i64,
    },
    Snapshot {
        slot: i64,
        src_state_slot: i64,
        dst_snapshot_slot: i64,
        generation: i64,
        consumed: usize,
        expected_generated: usize,
    },
    Restore {
        slot: i64,
        state_slot: i64,
        prefix_slot: i64,
        generation: i64,
        consumed: usize,
        pages_len: usize,
        tail_block: usize,
        tail_rem: usize,
        tail_page: Option<i32>,
        grammar_enabled: bool,
        budget: u32,
        eos_count: usize,
    },
}

struct PreparedPipelineOp {
    graph: String,
    exec: u64,
    seq: i64,
    frame: usize,
    page_table: Option<(
        u64,
        usize,
        crate::serve::mtp::wave_upload::local_resident::PageTableDiff,
    )>,
    writes: Vec<ember_core::stage_contract::LocalStageWrite>,
    va_entries: Vec<(u64, usize, usize)>,
    header_span: Option<(u64, usize)>,
    meta: PreparedOpMeta,
}

/// Pack `op_count` disjoint rank-local op write batches followed by any
/// post-restore `request_pending_token` `staged_seeds` into `arena`, so
/// `arena.lane_copies(0..op_count)` hold each op's H2D copies and
/// `arena.lane_copies(op_count)` holds the coalesced seed writes when
/// `staged_seeds` is non-empty.
#[cfg(test)]
pub(super) fn pack_pipelined_wave_into_burst_arena<'a, I>(
    arena: &mut super::super::local_rungs::LocalStateBurstArena,
    op_count: usize,
    op_batches: I,
    staged_seeds: &[(u64, [u8; 8])],
    non_uniform_bytes: usize,
    max_uniform_zero: usize,
    max_uniform_ones: usize,
) -> Result<bool>
where
    I: IntoIterator<
        Item = (
            &'a [ember_core::stage_contract::LocalStageWrite],
            &'a [(u64, usize, usize)],
        ),
    >,
{
    pack_pipelined_wave_with_page_tables_into_burst_arena(
        arena,
        op_count,
        op_batches
            .into_iter()
            .map(|(writes, va_entries)| (None, writes, va_entries)),
        staged_seeds,
        non_uniform_bytes,
        max_uniform_zero,
        max_uniform_ones,
    )
}

/// Pack `op_count` disjoint rank-local op write batches (each with an optional
/// fused `page_tables[slot]` row) followed by any post-restore
/// `request_pending_token` `staged_seeds` into `arena`.
#[cfg(test)]
pub(super) fn pack_pipelined_wave_with_page_tables_into_burst_arena<'a, I>(
    arena: &mut super::super::local_rungs::LocalStateBurstArena,
    op_count: usize,
    op_batches: I,
    staged_seeds: &[(u64, [u8; 8])],
    non_uniform_bytes: usize,
    max_uniform_zero: usize,
    max_uniform_ones: usize,
) -> Result<bool>
where
    I: IntoIterator<
        Item = (
            Option<(u64, &'a [i32], usize)>,
            &'a [ember_core::stage_contract::LocalStageWrite],
            &'a [(u64, usize, usize)],
        ),
    >,
{
    pack_pipelined_wave_with_pt_slices_into_burst_arena(
        arena,
        op_count,
        op_batches.into_iter().map(|(pt, writes, va_entries)| {
            let slice = pt.map(|(va, pages, entries)| {
                crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::full(
                    va, pages, entries,
                )
            });
            (slice, writes, va_entries)
        }),
        staged_seeds,
        non_uniform_bytes,
        max_uniform_zero,
        max_uniform_ones,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_pipelined_wave_with_pt_slices_into_burst_arena<'a, I>(
    arena: &mut super::super::local_rungs::LocalStateBurstArena,
    op_count: usize,
    op_batches: I,
    staged_seeds: &[(u64, [u8; 8])],
    non_uniform_bytes: usize,
    max_uniform_zero: usize,
    max_uniform_ones: usize,
) -> Result<bool>
where
    I: IntoIterator<
        Item = (
            Option<crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice<'a>>,
            &'a [ember_core::stage_contract::LocalStageWrite],
            &'a [(u64, usize, usize)],
        ),
    >,
{
    let seed_bytes = staged_seeds.len().saturating_mul(8);
    if !arena.begin_upload_with_uniform(
        non_uniform_bytes.saturating_add(seed_bytes),
        max_uniform_zero,
        max_uniform_ones,
        op_count + usize::from(!staged_seeds.is_empty()),
    )? {
        return Ok(false);
    }
    for (page_table, writes, va_entries) in op_batches {
        arena.pack_lane_payloads_with_pt_slice(
            page_table,
            va_entries,
            |idx| super::super::local_rungs::BurstPayload::from_local_payload(&writes[idx].payload),
            None,
        )?;
    }
    if !staged_seeds.is_empty() {
        let seed_entries: Vec<(u64, usize, usize)> = staged_seeds
            .iter()
            .enumerate()
            .map(|(idx, &(va, _))| (va, idx, 8))
            .collect();
        arena.pack_lane_payloads(
            None,
            &seed_entries,
            |idx| super::super::local_rungs::BurstPayload::Bytes(&staged_seeds[idx].1),
            None,
        )?;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rank_local_init_ctx<'a>(
    plan: &ember_core::plan::LoadPlan,
    contract: &ember_core::GraphContract,
    cache: &'a ember_core::contract::CacheContract,
    eos: &'a [u32],
    state_block_rows: i64,
    slot: i64,
    state_slot: i64,
    generation: i64,
    seq: i64,
    pages: &'a [i32],
    prompt: &'a [u32],
    sampling: &'a ember_core::stage::Sampling,
    budget: u32,
    grammar_mask: Option<&'a [u32]>,
    eos_count: usize,
) -> ember_core::stage_contract::StageCtx<'a> {
    ember_core::stage_contract::StageCtx {
        slot,
        generation,
        seq,
        tokens: &[],
        prompt,
        positions_start: 0,
        consumed: 0,
        snapshot_consumed: 0,
        pending: -1,
        pages,
        state_slot,
        execution_rows: contract
            .state_rows_per_request
            .max(u64::try_from(state_block_rows.max(1)).unwrap_or(1)),
        snapshot_slot: state_slot,
        prefix_slot: -1,
        concurrency: plan.concurrency.max(1),
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        cache: Some(cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: ember_core::stage::IMAGE_TOKEN,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget.max(1),
        eos_ids: eos,
        eos_count: eos_count.min(eos.len()),
        sample: false,
        grammar: grammar_mask.map(|m| (m, true)),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rank_local_restore_ctx<'a>(
    plan: &ember_core::plan::LoadPlan,
    contract: &ember_core::GraphContract,
    cache: &'a ember_core::contract::CacheContract,
    eos: &'a [u32],
    state_block_rows: i64,
    slot: i64,
    state_slot: i64,
    prefix_slot: i64,
    generation: i64,
    seq: i64,
    consumed: usize,
    pages: &'a [i32],
    prompt: &'a [u32],
    sampling: &'a ember_core::stage::Sampling,
    budget: u32,
    grammar_mask: Option<&'a [u32]>,
    eos_count: usize,
) -> ember_core::stage_contract::StageCtx<'a> {
    ember_core::stage_contract::StageCtx {
        slot,
        generation,
        seq,
        tokens: &[],
        prompt,
        positions_start: 0,
        consumed: consumed as i64,
        snapshot_consumed: consumed as i64,
        pending: -1,
        pages,
        state_slot,
        execution_rows: contract
            .state_rows_per_request
            .max(u64::try_from(state_block_rows.max(1)).unwrap_or(1)),
        snapshot_slot: state_slot,
        prefix_slot,
        concurrency: plan.concurrency.max(1),
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        cache: Some(cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: ember_core::stage::IMAGE_TOKEN,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget.max(1),
        eos_ids: eos,
        eos_count: eos_count.min(eos.len()),
        sample: false,
        grammar: grammar_mask.map(|m| (m, true)),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_rank_local_snapshot_ctx<'a>(
    plan: &ember_core::plan::LoadPlan,
    contract: &ember_core::GraphContract,
    cache: &'a ember_core::contract::CacheContract,
    eos: &'a [u32],
    state_block_rows: i64,
    slot: i64,
    src_state_slot: i64,
    dst_snapshot_slot: i64,
    generation: i64,
    seq: i64,
    consumed: usize,
    pages: &'a [i32],
    sampling: &'a ember_core::stage::Sampling,
    budget: u32,
    eos_count: usize,
) -> ember_core::stage_contract::StageCtx<'a> {
    ember_core::stage_contract::StageCtx {
        slot,
        generation,
        seq,
        tokens: &[],
        prompt: &[],
        positions_start: 0,
        consumed: consumed as i64,
        snapshot_consumed: consumed as i64,
        pending: -1,
        pages,
        state_slot: src_state_slot,
        execution_rows: contract
            .state_rows_per_request
            .max(u64::try_from(state_block_rows.max(1)).unwrap_or(1)),
        snapshot_slot: dst_snapshot_slot,
        prefix_slot: -1,
        concurrency: plan.concurrency.max(1),
        lanes: &[],
        compact_request_rows: false,
        padded_submission_rows: false,
        cache: Some(cache),
        image: None,
        images: &[],
        feature_slot: -1,
        feature_offset: 0,
        image_token: ember_core::stage::IMAGE_TOKEN,
        audio: None,
        audio_feature_slot: -1,
        audio_feature_offset: 0,
        audio_token: 0,
        sampling,
        max_new_tokens: budget.max(1),
        eos_ids: eos,
        eos_count: eos_count.min(eos.len()),
        sample: false,
        grammar: None,
    }
}

impl Serving {
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn plan_rank_local_init_stage_for_plan(
        &self,
        plan: &ember_core::plan::LoadPlan,
        contract: &ember_core::GraphContract,
        slot: i64,
        state_slot: i64,
        generation: i64,
        seq: i64,
        pages: &[i32],
        prompt: &[u32],
        sampling: &ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<&[u32]>,
        eos_count: usize,
    ) -> Result<ember_core::stage_contract::Planned> {
        let ctx = build_rank_local_init_ctx(
            plan,
            contract,
            &self.contracts.model.cache,
            &self.eos,
            self.state_block_rows,
            slot,
            state_slot,
            generation,
            seq,
            pages,
            prompt,
            sampling,
            budget,
            grammar_mask,
            eos_count,
        );
        let planned = ember_core::stage_contract::plan_graph(contract, plan, &ctx, 0);
        if let Some(reason) = planned.capacity_refused() {
            bail!("dual-mode rank-local init {}: {reason}", contract.name);
        }
        Ok(planned)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn plan_rank_local_restore_stage_for_plan(
        &self,
        plan: &ember_core::plan::LoadPlan,
        contract: &ember_core::GraphContract,
        slot: i64,
        state_slot: i64,
        prefix_slot: i64,
        generation: i64,
        seq: i64,
        consumed: usize,
        pages: &[i32],
        prompt: &[u32],
        sampling: &ember_core::stage::Sampling,
        budget: u32,
        grammar_mask: Option<&[u32]>,
        eos_count: usize,
    ) -> Result<ember_core::stage_contract::Planned> {
        let ctx = build_rank_local_restore_ctx(
            plan,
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
        let planned = ember_core::stage_contract::plan_graph(contract, plan, &ctx, 0);
        if let Some(reason) = planned.capacity_refused() {
            bail!("dual-mode rank-local restore {}: {reason}", contract.name);
        }
        Ok(planned)
    }

    /// Advance past a leading `init*` or `restore*` rung in an owner lane's
    /// staged prefill ladder after `apply_narrow_joins` executed it explicitly
    /// via `execute_rank_local_state_burst`, keeping trailing ladder sequence
    /// numbers strictly monotonic above `self.submission` in case `WidenImmediate`
    /// drains them directly on the next boundary.
    pub(super) fn skip_leading_owner_local_init_or_restore(&self, lane: &mut Live) {
        let next_seq = self.submission.saturating_add(1).max(1);
        let completion_frames = self.completion_frame_count();
        let graph_index = self.dp_ep_graph_index();
        if let Some(st) = lane.mtp_prefill.as_mut() {
            let start = st.next;
            while st
                .reports
                .get(st.next)
                .is_some_and(|r| graph_index.is_init_or_restore(&r.graph))
            {
                st.next += 1;
            }
            if st.next > start {
                st.bump_trailing_sequences(st.next, next_seq, completion_frames);
            }
        }
        if let Some(st) = lane.prefill.as_mut() {
            let start = st.next;
            while st
                .reports
                .get(st.next)
                .is_some_and(|r| graph_index.is_init_or_restore(&r.graph))
            {
                st.next += 1;
            }
            if st.next > start {
                st.bump_trailing_sequences(st.next, next_seq, completion_frames);
            }
        }
    }

    /// Execute a batch of rank-local `init*` / `snapshot*` / `restore*`
    /// operations on `self.stream`, pipelining every disjoint-slot wave of
    /// `M >= 2` operations behind **one** `cuStreamSynchronize` and overlapped
    /// completion-header read-aheads.
    ///
    /// Falls back transparently to the exact single-operation helpers when
    /// `ops.len() <= 1`, `self.s.session.is_none()`, or pinned arena
    /// allocation declines.
    pub(super) fn execute_rank_local_state_burst(
        &mut self,
        ops: &[RankLocalStateOp],
    ) -> Result<()> {
        self.execute_rank_local_state_burst_inner(None, ops, &[], None)
    }

    /// Execute a `NarrowJoin` batch of rank-local `init*` / `restore*` /
    /// post-restore `snapshot*` ops, collecting per-slot `restore*` refusals
    /// instead of aborting the world and skipping any dependent post-restore
    /// `snapshot*` on a slot whose `restore*` was refused.
    pub(super) fn execute_narrow_join_state_burst(
        &mut self,
        ops: &[RankLocalStateOp],
    ) -> Result<Vec<NarrowJoinRestoreRefusal>> {
        let mut refusals = Vec::new();
        self.execute_rank_local_state_burst_inner(None, ops, &[], Some(&mut refusals))?;
        Ok(refusals)
    }

    /// Execute a Phase-2c batch of rank-local `restore*` operations and fold
    /// post-restore `request_pending_token[slot] = tok` H2D seed writes into
    /// the same pipelined burst behind **one** `cuStreamSynchronize`.
    ///
    /// Falls back transparently to single-op restores followed by
    /// `write_pending_token_seeds` when running without a CUDA session, in
    /// deterministic/shutdown mode, or when the pinned burst arena declines.
    pub(super) fn execute_rank_local_state_burst_with_pending_seeds(
        &mut self,
        epoch: &mut super::DualModeEpochState,
        ops: &[RankLocalStateOp],
        pending_seeds: &[(i64, u32)],
    ) -> Result<()> {
        self.execute_rank_local_state_burst_inner(Some(epoch), ops, pending_seeds, None)
    }

    fn execute_rank_local_state_burst_inner(
        &mut self,
        #[allow(unused_mut)] mut epoch: Option<&mut super::DualModeEpochState>,
        ops: &[RankLocalStateOp],
        pending_seeds: &[(i64, u32)],
        mut refusals: Option<&mut Vec<NarrowJoinRestoreRefusal>>,
    ) -> Result<()> {
        if ops.is_empty() {
            if !pending_seeds.is_empty() {
                if let Some(ep) = epoch {
                    self.write_pending_token_seeds(ep, pending_seeds)?;
                }
            }
            return Ok(());
        }
        let mut refused_slots: BTreeSet<i64> = BTreeSet::new();
        if let Some(ref existing) = refusals {
            for r in existing.iter() {
                refused_slots.insert(r.slot);
            }
        }
        if (ops.len() == 1 && pending_seeds.is_empty())
            || self.s.session.is_none()
            || self.deterministic
            || crate::serve::shutdown::requested()
            || self.local_state_burst.is_unsynced()
        {
            for op in ops {
                if matches!(op, RankLocalStateOp::Snapshot { slot, .. } if refused_slots.contains(slot))
                {
                    continue;
                }
                let before = refusals.as_ref().map_or(0, |v| v.len());
                self.execute_single_rank_local_op(op, refusals.as_deref_mut())?;
                if let Some(ref out) = refusals {
                    for r in &out[before..] {
                        refused_slots.insert(r.slot);
                    }
                }
            }
            if !pending_seeds.is_empty() {
                if let Some(ep) = epoch {
                    self.write_pending_token_seeds(ep, pending_seeds)?;
                }
            }
            return Ok(());
        }
        let slots: Vec<i64> = ops.iter().map(RankLocalStateOp::slot).collect();
        let waves = partition_disjoint_slot_waves(&slots);
        let last_wave = waves.len().saturating_sub(1);
        let mut seeds_flushed = pending_seeds.is_empty();
        for (wave_idx, wave) in waves.into_iter().enumerate() {
            let wave_seeds = if wave_idx == last_wave {
                pending_seeds
            } else {
                &[]
            };
            let active_wave: Vec<usize> = if refused_slots.is_empty() {
                wave
            } else {
                wave.into_iter()
                    .filter(|&idx| {
                        !matches!(
                            &ops[idx],
                            RankLocalStateOp::Snapshot { slot, .. }
                                if refused_slots.contains(slot)
                        )
                    })
                    .collect()
            };
            if active_wave.is_empty() {
                continue;
            }
            if active_wave.len() <= 1 && wave_seeds.is_empty() {
                for idx in active_wave {
                    let before = refusals.as_ref().map_or(0, |v| v.len());
                    self.execute_single_rank_local_op(&ops[idx], refusals.as_deref_mut())?;
                    if let Some(ref out) = refusals {
                        for r in &out[before..] {
                            refused_slots.insert(r.slot);
                        }
                    }
                }
                continue;
            }
            let wave_ops: Vec<&RankLocalStateOp> =
                active_wave.iter().map(|&idx| &ops[idx]).collect();
            let before = refusals.as_ref().map_or(0, |v| v.len());
            if self.try_execute_pipelined_wave(&wave_ops, wave_seeds, refusals.as_deref_mut())? {
                if let Some(ref out) = refusals {
                    for r in &out[before..] {
                        refused_slots.insert(r.slot);
                    }
                }
                if !wave_seeds.is_empty() {
                    #[cfg(test)]
                    if let Some(ep) = &mut epoch {
                        ep.flushed_pending_seeds.extend_from_slice(wave_seeds);
                    }
                    seeds_flushed = true;
                }
            } else {
                for op in wave_ops {
                    if matches!(op, RankLocalStateOp::Snapshot { slot, .. } if refused_slots.contains(slot))
                    {
                        continue;
                    }
                    let op_before = refusals.as_ref().map_or(0, |v| v.len());
                    self.execute_single_rank_local_op(op, refusals.as_deref_mut())?;
                    if let Some(ref out) = refusals {
                        for r in &out[op_before..] {
                            refused_slots.insert(r.slot);
                        }
                    }
                }
            }
        }
        if !seeds_flushed {
            if let Some(ep) = epoch {
                self.write_pending_token_seeds(ep, pending_seeds)?;
            }
        }
        Ok(())
    }

    fn execute_single_rank_local_op(
        &mut self,
        op: &RankLocalStateOp,
        refusals: Option<&mut Vec<NarrowJoinRestoreRefusal>>,
    ) -> Result<()> {
        match op {
            RankLocalStateOp::Init {
                slot,
                state_slot,
                generation,
                pages,
                prompt,
                sampling,
                budget,
                grammar_mask,
                eos_count,
            } => self.execute_rank_local_init_with_prompt(
                *slot,
                *state_slot,
                *generation,
                pages,
                prompt.as_deref().map_or(&[], Vec::as_slice),
                sampling,
                *budget,
                grammar_mask.as_deref(),
                *eos_count,
            ),
            RankLocalStateOp::Snapshot {
                slot,
                src_state_slot,
                dst_snapshot_slot,
                generation,
                consumed,
                expected_generated,
                pages,
                sampling,
                budget,
                eos_count,
            } => self.execute_rank_local_snapshot(
                *slot,
                *src_state_slot,
                *dst_snapshot_slot,
                *generation,
                *consumed,
                *expected_generated,
                pages,
                sampling,
                *budget,
                *eos_count,
            ),
            RankLocalStateOp::Restore {
                slot,
                state_slot,
                prefix_slot,
                generation,
                consumed,
                pages,
                prompt,
                sampling,
                budget,
                grammar_mask,
                eos_count,
            } => self.execute_rank_local_restore_collect_refusal(
                *slot,
                *state_slot,
                *prefix_slot,
                *generation,
                *consumed,
                pages,
                prompt.as_deref().map_or(&[], Vec::as_slice),
                sampling,
                *budget,
                grammar_mask.as_deref(),
                *eos_count,
                false,
                refusals,
            ),
        }
    }

    /// Resolve, pack, launch, single-sync, and validate one disjoint-slot wave
    /// of rank-local ops (optionally folding post-restore `request_pending_token`
    /// seed writes into the same pinned upload arena and single
    /// `cuStreamSynchronize`). Returns `Ok(false)` (with zero GPU work
    /// submitted and `self.submission` untouched) if the pinned burst arena
    /// cannot be locked so the caller falls back cleanly to single-op mode.
    fn try_execute_pipelined_wave(
        &mut self,
        wave: &[&RankLocalStateOp],
        post_pending_seeds: &[(i64, u32)],
        mut refusals: Option<&mut Vec<NarrowJoinRestoreRefusal>>,
    ) -> Result<bool> {
        let m = wave.len();
        let staged_seeds: Vec<(u64, [u8; 8])> = if post_pending_seeds.is_empty() {
            Vec::new()
        } else {
            let session = self.s.session.as_ref().ok_or_else(|| {
                anyhow::anyhow!(
                    "rank {} pipelined pending_token seeds require live CUDA session",
                    self.rank
                )
            })?;
            super::pending_seed::stage_pending_token_seeds(session, self.rank, post_pending_seeds)?
        };
        let base_submission = self.submission;
        let init_name = wave
            .iter()
            .any(|op| matches!(op, RankLocalStateOp::Init { .. }))
            .then(|| {
                self.contracts
                    .model
                    .graphs
                    .iter()
                    .filter(|g| {
                        g.kind == crate::contract_stage::kind::INIT
                            && !ember_core::is_narrow_graph_name(&g.name)
                    })
                    .min_by_key(|g| (parse_prefill_capacity(&g.name), g.name.as_str()))
                    .map(|g| g.name.clone())
                    .context("dual-mode rank-local init burst requires a declared init* graph")
            })
            .transpose()?;
        let snap_name = wave
            .iter()
            .any(|op| matches!(op, RankLocalStateOp::Snapshot { .. }))
            .then(|| {
                self.rank_local_snapshot_graph_name().context(
                    "dual-mode Phase-2a snapshot burst requires a declared snapshot* graph",
                )
            })
            .transpose()?;
        let restore_name = wave
            .iter()
            .any(|op| matches!(op, RankLocalStateOp::Restore { .. }))
            .then(|| {
                crate::contract_stage::restore_graph_name(&self.contracts.model).context(
                    "dual-mode Phase-2c/join restore burst requires a declared restore* graph",
                )
            })
            .transpose()?;

        // Phase 1: Pure CPU preparation — plan contracts via pre-compiled
        // uniform-aware staging tables, build executables, resolve device VAs,
        // and compute exact pinned upload budgets (sharing one slab each for
        // large uniform 0x00 / 0xFF rows) before enqueueing any GPU work.
        let mut prepared: Vec<PreparedPipelineOp> = Vec::with_capacity(m);
        let mut non_uniform_bytes = 0usize;
        let mut max_uniform_zero = 0usize;
        let mut max_uniform_ones = 0usize;
        let mut adm_shadow = self.wave_resident.begin_admission_burst();
        let mut local_shadow = self.wave_resident.begin_local_state_burst();
        for (i, op) in wave.iter().enumerate() {
            let seq = base_submission.saturating_add(i as i64 + 1);
            let item = match op {
                RankLocalStateOp::Init {
                    slot,
                    state_slot,
                    generation,
                    pages,
                    prompt,
                    sampling,
                    budget,
                    grammar_mask,
                    eos_count,
                } => {
                    let graph = init_name.as_ref().expect("checked init_name").clone();
                    let (planned, frame) = {
                        let (graph_idx, compiled) = self
                            .wide_stage
                            .graph_stage(&self.contracts, &self.s.plan, &graph)
                            .with_context(|| {
                                format!("init graph {graph:?} missing from contract")
                            })?;
                        let contract = &self.contracts.model.graphs[graph_idx];
                        let ctx = build_rank_local_init_ctx(
                            &self.s.plan,
                            contract,
                            &self.contracts.model.cache,
                            &self.eos,
                            self.state_block_rows,
                            *slot,
                            *state_slot,
                            *generation,
                            seq,
                            pages,
                            prompt.as_deref().map_or(&[], Vec::as_slice),
                            sampling,
                            *budget,
                            grammar_mask.as_deref(),
                            *eos_count,
                        );
                        (
                            compiled.plan_local_state(contract, &self.s.plan, &ctx),
                            compiled.completion_frame(seq),
                        )
                    };
                    if let Some(reason) = planned.capacity_refused() {
                        bail!("dual-mode rank-local init {graph}: {reason}");
                    }
                    let mut writes = planned.writes;
                    if !planned.grammar_mask {
                        self.append_local_admission_grammar_writes(
                            &mut writes,
                            grammar_mask.as_deref(),
                        );
                    }
                    let exec = self.ensure_built(&graph, false, None, None)?;
                    let page_table = match rank_local_page_table_target(
                        &self.s, &writes, *slot, pages,
                    )? {
                        Some((pt_va, entries)) => {
                            let diff = local_shadow.diff_page_table_row(
                                &self.wave_resident,
                                pt_va,
                                pages,
                                entries,
                            );
                            if let Some(slice) = crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                                pt_va, pages, entries, diff,
                            ) {
                                adm_shadow.invalidate_range(slice.device_va(), slice.len());
                                non_uniform_bytes = non_uniform_bytes.saturating_add(slice.len());
                                Some((pt_va, entries, diff))
                            } else {
                                None
                            }
                        }
                        None => None,
                    };
                    let (va_entries, non_uni, max_zero, max_ones) = self
                        .resolve_local_pipeline_writes_with_shadow(
                            &writes,
                            &mut adm_shadow,
                            &mut local_shadow,
                        )?;
                    non_uniform_bytes = non_uniform_bytes.saturating_add(non_uni);
                    max_uniform_zero = max_uniform_zero.max(max_zero);
                    max_uniform_ones = max_uniform_ones.max(max_ones);
                    PreparedPipelineOp {
                        graph,
                        exec,
                        seq,
                        frame,
                        page_table,
                        writes,
                        va_entries,
                        header_span: None,
                        meta: PreparedOpMeta::Init {
                            slot: *slot,
                            generation: *generation,
                        },
                    }
                }
                RankLocalStateOp::Snapshot {
                    slot,
                    src_state_slot,
                    dst_snapshot_slot,
                    generation,
                    consumed,
                    expected_generated,
                    pages,
                    sampling,
                    budget,
                    eos_count,
                } => {
                    let graph = snap_name.as_ref().expect("checked snap_name").clone();
                    let (planned, frame) = {
                        let (graph_idx, compiled) = self
                            .wide_stage
                            .graph_stage(&self.contracts, &self.s.plan, &graph)
                            .with_context(|| {
                                format!("snapshot graph {graph:?} missing from contract")
                            })?;
                        let contract = &self.contracts.model.graphs[graph_idx];
                        let ctx = build_rank_local_snapshot_ctx(
                            &self.s.plan,
                            contract,
                            &self.contracts.model.cache,
                            &self.eos,
                            self.state_block_rows,
                            *slot,
                            *src_state_slot,
                            *dst_snapshot_slot,
                            *generation,
                            seq,
                            *consumed,
                            pages,
                            sampling,
                            *budget,
                            *eos_count,
                        );
                        (
                            compiled.plan_local_state(contract, &self.s.plan, &ctx),
                            compiled.completion_frame(seq),
                        )
                    };
                    if let Some(reason) = planned.capacity_refused() {
                        bail!("dual-mode pipelined Phase-2a snapshot {graph}: {reason}");
                    }
                    let writes = planned.writes;
                    let exec = self.ensure_built(&graph, false, None, None)?;
                    let page_table = match rank_local_page_table_target(
                        &self.s, &writes, *slot, pages,
                    )? {
                        Some((pt_va, entries)) => {
                            let diff = local_shadow.diff_page_table_row(
                                &self.wave_resident,
                                pt_va,
                                pages,
                                entries,
                            );
                            if let Some(slice) = crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                                pt_va, pages, entries, diff,
                            ) {
                                adm_shadow.invalidate_range(slice.device_va(), slice.len());
                                non_uniform_bytes = non_uniform_bytes.saturating_add(slice.len());
                                Some((pt_va, entries, diff))
                            } else {
                                None
                            }
                        }
                        None => None,
                    };
                    let (va_entries, non_uni, max_zero, max_ones) = self
                        .resolve_local_pipeline_writes_with_shadow(
                            &writes,
                            &mut adm_shadow,
                            &mut local_shadow,
                        )?;
                    non_uniform_bytes = non_uniform_bytes.saturating_add(non_uni);
                    max_uniform_zero = max_uniform_zero.max(max_zero);
                    max_uniform_ones = max_uniform_ones.max(max_ones);
                    let header_span = match crate::session::record_header_span_and_mapped(
                        &self.s, frame, *slot,
                    ) {
                        Ok((src, len, false)) if len > 0 => Some((src, len)),
                        _ => None,
                    };
                    PreparedPipelineOp {
                        graph,
                        exec,
                        seq,
                        frame,
                        page_table,
                        writes,
                        va_entries,
                        header_span,
                        meta: PreparedOpMeta::Snapshot {
                            slot: *slot,
                            src_state_slot: *src_state_slot,
                            dst_snapshot_slot: *dst_snapshot_slot,
                            generation: *generation,
                            consumed: *consumed,
                            expected_generated: *expected_generated,
                        },
                    }
                }
                RankLocalStateOp::Restore {
                    slot,
                    state_slot,
                    prefix_slot,
                    generation,
                    consumed,
                    pages,
                    prompt,
                    sampling,
                    budget,
                    grammar_mask,
                    eos_count,
                } => {
                    let graph = restore_name
                        .as_ref()
                        .expect("checked restore_name")
                        .to_string();
                    let (planned, frame) = {
                        let (graph_idx, compiled) = self
                            .wide_stage
                            .graph_stage(&self.contracts, &self.s.plan, &graph)
                            .with_context(|| {
                                format!("restore graph {graph:?} missing from contract")
                            })?;
                        let contract = &self.contracts.model.graphs[graph_idx];
                        let ctx = build_rank_local_restore_ctx(
                            &self.s.plan,
                            contract,
                            &self.contracts.model.cache,
                            &self.eos,
                            self.state_block_rows,
                            *slot,
                            *state_slot,
                            *prefix_slot,
                            *generation,
                            seq,
                            *consumed,
                            pages,
                            prompt.as_deref().map_or(&[], Vec::as_slice),
                            sampling,
                            *budget,
                            grammar_mask.as_deref(),
                            *eos_count,
                        );
                        (
                            compiled.plan_local_state(contract, &self.s.plan, &ctx),
                            compiled.completion_frame(seq),
                        )
                    };
                    if let Some(reason) = planned.capacity_refused() {
                        bail!("dual-mode rank-local restore {graph}: {reason}");
                    }
                    let mut writes = planned.writes;
                    if !planned.grammar_mask {
                        self.append_local_admission_grammar_writes(
                            &mut writes,
                            grammar_mask.as_deref(),
                        );
                    }
                    let exec = self.ensure_built(&graph, false, None, None)?;
                    let page_table = match rank_local_page_table_target(
                        &self.s, &writes, *slot, pages,
                    )? {
                        Some((pt_va, entries)) => {
                            let diff = local_shadow.diff_page_table_row(
                                &self.wave_resident,
                                pt_va,
                                pages,
                                entries,
                            );
                            if let Some(slice) = crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                                pt_va, pages, entries, diff,
                            ) {
                                adm_shadow.invalidate_range(slice.device_va(), slice.len());
                                non_uniform_bytes = non_uniform_bytes.saturating_add(slice.len());
                                Some((pt_va, entries, diff))
                            } else {
                                None
                            }
                        }
                        None => None,
                    };
                    let (va_entries, non_uni, max_zero, max_ones) = self
                        .resolve_local_pipeline_writes_with_shadow(
                            &writes,
                            &mut adm_shadow,
                            &mut local_shadow,
                        )?;
                    non_uniform_bytes = non_uniform_bytes.saturating_add(non_uni);
                    max_uniform_zero = max_uniform_zero.max(max_zero);
                    max_uniform_ones = max_uniform_ones.max(max_ones);
                    let header_span = match crate::session::record_header_span_and_mapped(
                        &self.s, frame, *slot,
                    ) {
                        Ok((src, len, false)) if len > 0 => Some((src, len)),
                        _ => None,
                    };
                    let pt = self.page_tokens.max(1);
                    let tail_block = *consumed / pt;
                    let tail_rem = *consumed % pt;
                    let tail_page = pages.get(tail_block).copied();
                    PreparedPipelineOp {
                        graph,
                        exec,
                        seq,
                        frame,
                        page_table,
                        writes,
                        va_entries,
                        header_span,
                        meta: PreparedOpMeta::Restore {
                            slot: *slot,
                            state_slot: *state_slot,
                            prefix_slot: *prefix_slot,
                            generation: *generation,
                            consumed: *consumed,
                            pages_len: pages.len(),
                            tail_block,
                            tail_rem,
                            tail_page,
                            grammar_enabled: grammar_mask.is_some(),
                            budget: *budget,
                            eos_count: *eos_count,
                        },
                    }
                }
            };
            prepared.push(item);
        }

        // Guard against mutating `header_slots` while prior DMA is unsynced
        // (`#563`), refuse bursts where a mapped completion table lacks
        // per-launch read-ahead and two ops share a completion frame (a later
        // launch's `_complete` zeroes inactive slots on that frame), then
        // pre-allocate pinned header read-ahead slots BEFORE packing lane
        // payloads or submitting GPU work so an allocation failure falls back
        // before packing and no `cuMemHostAlloc` global sync fires mid-burst
        // (matching `local_rungs.rs`).
        if self.local_state_burst.is_unsynced()
            || burst_has_unprotected_frame_collision(prepared.iter().map(|item| {
                (
                    item.frame,
                    !matches!(item.meta, PreparedOpMeta::Init { .. }),
                    item.header_span.is_some(),
                )
            }))
        {
            return Ok(false);
        }
        if self.local_state_burst.header_slots.len() < m {
            self.local_state_burst.header_slots.resize_with(m, || None);
        }
        for (i, item) in prepared.iter().enumerate() {
            if let Some((_, len)) = item.header_span {
                let want = crate::session::readback::ahead_arena_bytes(len, 0);
                if self.local_state_burst.header_slots[i]
                    .as_ref()
                    .is_none_or(|buf| buf.len() < want)
                {
                    match ember_cuda::Pinned::new(want) {
                        Ok(pinned) => self.local_state_burst.header_slots[i] = Some(pinned),
                        Err(_) => return Ok(false),
                    }
                }
            }
        }
        for &(seed_va, _) in &staged_seeds {
            local_shadow.invalidate_range(seed_va, 8);
        }
        if !pack_pipelined_wave_with_pt_slices_into_burst_arena(
            &mut self.local_state_burst,
            m,
            prepared.iter().zip(wave.iter()).map(|(item, op)| {
                let pt = item.page_table.and_then(|(va, entries, diff)| {
                    crate::serve::mtp::wave_upload::local_resident::PageTableUploadSlice::from_diff(
                        va,
                        op.pages(),
                        entries,
                        diff,
                    )
                });
                (pt, item.writes.as_slice(), item.va_entries.as_slice())
            }),
            &staged_seeds,
            non_uniform_bytes,
            max_uniform_zero,
            max_uniform_ones,
        )? {
            return Ok(false);
        }

        // Phase 2: Pipelined H2D + graph launches + async header read-aheads on
        // `self.stream` with zero intermediate `cuStreamSynchronize`.
        let saved_fp = self.launch_fingerprint.take();
        let saved_gate = self.launch_gate_graph.take();
        self.local_state_burst.mark_unsynced();
        let mut aheads: Vec<Option<Ahead>> = (0..m).map(|_| None).collect();
        let mut enqueued_any = false;

        let enqueue_res = (|| -> Result<()> {
            for (i, item) in prepared.iter().enumerate() {
                let copies = self.local_state_burst.lane_copies(i);
                if !copies.is_empty() {
                    enqueued_any = true;
                    let src = self.local_state_burst.upload_bytes();
                    self.s
                        .cuda
                        .copy_htod_batch_async(self.stream, src, copies)
                        .with_context(|| {
                            format!("dual-mode pipelined state staging for {}", item.graph)
                        })?;
                    self.wave_resident.invalidate_spans(copies);
                }
                if let PreparedOpMeta::Init { slot, .. } | PreparedOpMeta::Restore { slot, .. } =
                    item.meta
                {
                    self.wave_resident
                        .invalidate_sampling_grammar_mask_slot(&self.s.staging, slot);
                }
                self.submission = item.seq;
                enqueued_any = true;
                let _ticket = self.launch_with_engram(item.exec, &item.graph, item.seq, 0, 0)?;
                if let Some((src, len)) = item.header_span {
                    aheads[i] = self.s.readback().enqueue_ahead(
                        Site::CompletionHeader,
                        self.stream,
                        &mut self.local_state_burst.header_slots[i],
                        src,
                        len,
                    )?;
                }
            }
            if !staged_seeds.is_empty() {
                let seed_copies = self.local_state_burst.lane_copies(m);
                if !seed_copies.is_empty() {
                    enqueued_any = true;
                    let src = self.local_state_burst.upload_bytes();
                    self.s
                        .cuda
                        .copy_htod_batch_async(self.stream, src, seed_copies)
                        .with_context(|| {
                            format!(
                                "rank {} write pipelined Phase-2c request_pending_token seeds",
                                self.rank
                            )
                        })?;
                    self.wave_resident.invalidate_spans(seed_copies);
                }
            }
            Ok(())
        })();

        if let Err(err) = enqueue_res {
            self.launch_fingerprint = saved_fp;
            self.launch_gate_graph = saved_gate;
            self.wave_resident.invalidate();
            if enqueued_any && !crate::serve::shutdown::requested() {
                if self.s.cuda.stream_sync(self.stream).is_ok() {
                    self.local_state_burst.mark_synced();
                }
            } else if !enqueued_any {
                self.local_state_burst.mark_synced();
            }
            return Err(err);
        }

        // Phase 3: ONE single `cuStreamSynchronize` drains all `M` ops and
        // every overlapped completion-header read-ahead.
        let sync_res = self.s.cuda.stream_sync(self.stream);
        self.launch_fingerprint = saved_fp;
        self.launch_gate_graph = saved_gate;
        if sync_res.is_ok() {
            self.local_state_burst.mark_synced();
            self.prefill_upload.synced();
            self.wave_resident.commit_admission_burst(adm_shadow);
            self.wave_resident.commit_local_state_burst(local_shadow);
        } else {
            self.wave_resident.invalidate();
        }
        sync_res?;

        // Phase 4: Validate every header fail-closed from the already-landed
        // pinned read-ahead buffers and record every advanced slot epoch.
        // If a later op in this same burst wrote to `item.frame`, Ignition's
        // `_complete` already zeroed `item`'s device row, so Phase 4 must not
        // recopy from device memory when `aheads[i]` was captured.
        let frame_overwritten: Vec<bool> = (0..prepared.len())
            .map(|i| {
                let f = prepared[i].frame;
                prepared[i + 1..].iter().any(|later| later.frame == f)
            })
            .collect();
        for (i, item) in prepared.into_iter().enumerate() {
            let mut slot_buf = self.local_state_burst.header_slots[i].take();
            let validate_res = match item.meta {
                PreparedOpMeta::Init { slot, generation } => {
                    self.record_slot_epoch(slot, generation);
                    Ok(())
                }
                PreparedOpMeta::Snapshot {
                    slot,
                    src_state_slot,
                    dst_snapshot_slot,
                    generation,
                    consumed,
                    expected_generated,
                } => {
                    let resume = crate::contract_stage::Resume {
                        prefix_len: 0,
                        prefix_slot: -1,
                        snapshot_slot: dst_snapshot_slot,
                        generation,
                        page_base: 0,
                    };
                    let facts = ember_core::completion::StateTransferFacts {
                        generation,
                        sequence: item.seq,
                        consumed: consumed as i64,
                        generated: expected_generated as i64,
                    };
                    let had_ahead = aheads[i].is_some();
                    let ahead_opt = aheads[i].take().map(|ahead| (ahead, &mut slot_buf));
                    let allow_device_recopy = !(frame_overwritten[i] && had_ahead);
                    let header = settle_dual_mode_transfer_header(
                        &self.s,
                        self.rank,
                        self.stream,
                        "Phase-2a",
                        &item.graph,
                        crate::contract_stage::kind::SNAPSHOT,
                        item.frame,
                        slot,
                        &resume,
                        facts,
                        false,
                        allow_device_recopy,
                        ahead_opt,
                    )?;
                    if header.status == 3 {
                        Err(anyhow::anyhow!(
                            "dual-mode Phase-2a {} refused slot {slot} \
                             (src_state_slot={src_state_slot}, dst_snapshot_slot={dst_snapshot_slot}, \
                             consumed={consumed}): device status 3, error {}",
                            item.graph,
                            header.error
                        ))
                    } else if let Some(refusal) = state_transfer_refusal(
                        crate::contract_stage::kind::SNAPSHOT,
                        &resume,
                        &header,
                        facts,
                    ) {
                        Err(anyhow::anyhow!(
                            "dual-mode Phase-2a {} refused slot {slot} \
                             (src_state_slot={src_state_slot}, dst_snapshot_slot={dst_snapshot_slot}, \
                             consumed={consumed}): {refusal}",
                            item.graph
                        ))
                    } else {
                        Ok(())
                    }
                }
                PreparedOpMeta::Restore {
                    slot,
                    state_slot,
                    prefix_slot,
                    generation,
                    consumed,
                    pages_len,
                    tail_block,
                    tail_rem,
                    tail_page,
                    grammar_enabled,
                    budget,
                    eos_count,
                } => {
                    let resume = crate::contract_stage::Resume {
                        prefix_len: consumed,
                        prefix_slot,
                        snapshot_slot: state_slot,
                        generation,
                        page_base: 0,
                    };
                    let facts = ember_core::completion::StateTransferFacts {
                        generation,
                        sequence: item.seq,
                        consumed: consumed as i64,
                        generated: 0,
                    };
                    let had_ahead = aheads[i].is_some();
                    let ahead_opt = aheads[i].take().map(|ahead| (ahead, &mut slot_buf));
                    let allow_device_recopy = !(frame_overwritten[i] && had_ahead);
                    let phase = if refusals.is_some() {
                        "NarrowJoin"
                    } else {
                        "Phase-2c"
                    };
                    let settled = settle_dual_mode_transfer_header(
                        &self.s,
                        self.rank,
                        self.stream,
                        phase,
                        &item.graph,
                        crate::contract_stage::kind::RESTORE,
                        item.frame,
                        slot,
                        &resume,
                        facts,
                        false,
                        allow_device_recopy,
                        ahead_opt,
                    );
                    match settled {
                        Ok(header) => {
                            if let Some(refusal) = state_transfer_refusal(
                                crate::contract_stage::kind::RESTORE,
                                &resume,
                                &header,
                                facts,
                            ) {
                                if let Some(out) = refusals.as_deref_mut() {
                                    out.push(NarrowJoinRestoreRefusal {
                                        slot,
                                        state_slot,
                                        prefix_slot,
                                        generation,
                                        consumed,
                                        pages_len,
                                        tail_block,
                                        tail_rem,
                                        tail_page,
                                        grammar_enabled,
                                        budget,
                                        eos_count,
                                        graph: item.graph,
                                        refusal: refusal.to_string(),
                                    });
                                    Ok(())
                                } else {
                                    Err(anyhow::anyhow!(
                                        "dual-mode Phase-2c {} refused slot {slot} \
                                         (prefix_slot={prefix_slot}, state_slot={state_slot}, \
                                         consumed={consumed}): {refusal} [gen={generation}, \
                                         pages_len={pages_len}, tail_block={tail_block}, \
                                         tail_rem={tail_rem}, tail_page={tail_page:?}, \
                                         grammar_enabled={grammar_enabled}, budget={budget}, \
                                         eos_count={eos_count}]",
                                        item.graph
                                    ))
                                }
                            } else {
                                self.record_slot_epoch(slot, generation);
                                Ok(())
                            }
                        }
                        Err(err) => {
                            if let Some(out) = refusals
                                .as_deref_mut()
                                .filter(|_| !crate::serve::shutdown::requested())
                            {
                                out.push(NarrowJoinRestoreRefusal {
                                    slot,
                                    state_slot,
                                    prefix_slot,
                                    generation,
                                    consumed,
                                    pages_len,
                                    tail_block,
                                    tail_rem,
                                    tail_page,
                                    grammar_enabled,
                                    budget,
                                    eos_count,
                                    graph: item.graph,
                                    refusal: format!("{err:#}"),
                                });
                                Ok(())
                            } else {
                                Err(err)
                            }
                        }
                    }
                }
            };
            self.local_state_burst.header_slots[i] = slot_buf;
            validate_res?;
        }
        Ok(true)
    }

    pub(super) fn append_local_admission_grammar_writes(
        &self,
        writes: &mut Vec<ember_core::stage_contract::LocalStageWrite>,
        grammar_mask: Option<&[u32]>,
    ) {
        if let Some(words) = self
            .grammar
            .as_ref()
            .map(|b| b.mask_words)
            .filter(|&w| w > 0)
        {
            if let Some(mask) = grammar_mask {
                let mask_write = crate::grammar_serve::admission_mask_write(0, 0, words, mask);
                writes.push(ember_core::stage_contract::LocalStageWrite {
                    buffer: Arc::from(mask_write.buffer),
                    offset: mask_write.offset,
                    alloc: mask_write.alloc.map(Arc::from),
                    addr: mask_write.addr,
                    payload: ember_core::stage_contract::LocalWritePayload::Bytes(
                        mask_write.data.unwrap_or_default(),
                    ),
                });
                let enabled_write = crate::grammar_serve::admission_enabled_write(0, 0, true);
                let enabled_bytes = enabled_write.data.unwrap_or_default();
                writes.push(ember_core::stage_contract::LocalStageWrite {
                    buffer: Arc::from(enabled_write.buffer),
                    offset: enabled_write.offset,
                    alloc: enabled_write.alloc.map(Arc::from),
                    addr: enabled_write.addr,
                    payload: ember_core::stage_contract::LocalWritePayload::inline(&enabled_bytes),
                });
            } else {
                writes.push(ember_core::stage_contract::LocalStageWrite {
                    buffer: Arc::from("admission_grammar_mask"),
                    offset: 0,
                    alloc: None,
                    addr: 0,
                    payload: ember_core::stage_contract::LocalWritePayload::Uniform {
                        byte: 0xFF,
                        len: words * 4,
                    },
                });
                writes.push(ember_core::stage_contract::LocalStageWrite {
                    buffer: Arc::from("admission_grammar_enabled"),
                    offset: 0,
                    alloc: None,
                    addr: 0,
                    payload: ember_core::stage_contract::LocalWritePayload::Uniform {
                        byte: 0x00,
                        len: 4,
                    },
                });
            }
        }
    }

    fn resolve_local_pipeline_writes_with_shadow(
        &self,
        writes: &[ember_core::stage_contract::LocalStageWrite],
        adm_shadow: &mut crate::serve::mtp::wave_upload::admission_resident::AdmissionBurstShadow,
        local_shadow: &mut crate::serve::mtp::wave_upload::local_resident::LocalStateBurstShadow,
    ) -> Result<(Vec<(u64, usize, usize)>, usize, usize, usize)> {
        resolve_local_writes_with_staging_and_shadow(
            &self.s.staging,
            writes,
            Some(adm_shadow),
            Some((&self.wave_resident, local_shadow)),
        )
    }
}

/// Settle a dual-mode rank-local state-transfer completion header (`snapshot*`
/// or `restore*`), keeping initial fallback copies and recopies stream-ordered
/// on `stream` (`Via::Stream`) with at most one bounded fresh-`Pinned`
/// producer-stream recovery on unlanded sentinel words. If the row still fails
/// with unlanded words, run the failure-only diagnostic probe
/// (`diagnose_completion_row`) before surfacing the error with phase/graph
/// context.
#[allow(clippy::too_many_arguments)]
pub(super) fn settle_dual_mode_transfer_header(
    s: &crate::Session,
    rank: usize,
    stream: u64,
    phase: &str,
    graph: &str,
    kind: u64,
    frame: usize,
    slot: i64,
    resume: &crate::contract_stage::Resume,
    facts: ember_core::completion::StateTransferFacts,
    fast_device_refusal: bool,
    allow_device_recopy: bool,
    ahead: Option<(Ahead, &mut Option<ember_cuda::Pinned>)>,
) -> Result<ember_core::completion::RecordHeader> {
    let allow_recovery = std::cell::Cell::new(stream != 0);
    let first = crate::session::readback::read_record_header_on_stream_or_ahead(
        s,
        frame,
        slot,
        rank,
        stream,
        &allow_recovery,
        ahead,
    );
    if fast_device_refusal {
        if let Some((status, error)) =
            super::restore_header_fast_device_refusal(&first, facts.generation, facts.sequence)
        {
            if resume.prefix_len == 0 {
                let refusal =
                    crate::serve::transfer::StateTransferRefusal::Device { status, error };
                bail!("dual-mode {phase} {graph} refused slot {slot}: {refusal}");
            }
            return first;
        }
    }
    let settled = if allow_device_recopy {
        settle_state_transfer_row_no_retry(kind, resume, facts, first, || {
            crate::session::readback::read_record_header_on_stream_or_ahead(
                s,
                frame,
                slot,
                rank,
                stream,
                &allow_recovery,
                None,
            )
        })
    } else {
        first
    };
    match settled {
        Ok(header) => Ok(header),
        Err(error) => {
            if crate::session::readback::diagnose::completion_unlanded(&error) {
                use crate::session::readback::diagnose::{
                    diagnose_completion_row, CompletionExpected,
                };
                diagnose_completion_row(
                    s,
                    stream,
                    &CompletionExpected {
                        rank,
                        graph,
                        kind,
                        frame,
                        slot,
                        generation: facts.generation,
                        sequence: facts.sequence,
                        consumed: facts.consumed,
                        generated: facts.generated,
                    },
                )
                .with_context(|| format!("diagnosing dual-mode {phase} {graph} after {error:#}"))?;
            }
            Err(error.context(format!(
                "dual-mode {phase} {graph} completion row could not be read"
            )))
        }
    }
}

#[cfg(test)]
fn resolve_local_writes_with_staging(
    staging: &crate::session::StagingIndex,
    writes: &[ember_core::stage_contract::LocalStageWrite],
) -> Result<(Vec<(u64, usize, usize)>, usize, usize, usize)> {
    resolve_local_writes_with_staging_and_shadow(staging, writes, None, None)
}

fn resolve_local_writes_with_staging_and_shadow(
    staging: &crate::session::StagingIndex,
    writes: &[ember_core::stage_contract::LocalStageWrite],
    mut adm_shadow: Option<
        &mut crate::serve::mtp::wave_upload::admission_resident::AdmissionBurstShadow,
    >,
    mut local_shadow: Option<(
        &crate::serve::mtp::wave_upload::WaveResident,
        &mut crate::serve::mtp::wave_upload::local_resident::LocalStateBurstShadow,
    )>,
) -> Result<(Vec<(u64, usize, usize)>, usize, usize, usize)> {
    let mut entries = Vec::with_capacity(writes.len());
    let mut non_uniform_bytes = 0usize;
    let mut max_uniform_zero = 0usize;
    let mut max_uniform_ones = 0usize;
    for (idx, w) in writes.iter().enumerate() {
        let len = w.len();
        let va = staging.staging_va_parts(w.alloc.as_deref(), &w.buffer, w.offset, len, w.addr)?;
        if len > 0 {
            if let Some(shadow) = adm_shadow.as_deref_mut() {
                if !shadow.filter_local_write(&w.buffer, va, &w.payload) {
                    continue;
                }
            }
            if let Some((resident, lshadow)) = local_shadow.as_mut() {
                if !lshadow.filter_local_write(resident, &w.buffer, va, &w.payload) {
                    continue;
                }
            }
            match &w.payload {
                ember_core::stage_contract::LocalWritePayload::Uniform { byte: 0x00, .. }
                    if len >= super::super::local_rungs::UNIFORM_ALWAYS_DEDUP_BYTES =>
                {
                    max_uniform_zero = max_uniform_zero.max(len);
                }
                ember_core::stage_contract::LocalWritePayload::Uniform { byte: 0xFF, .. }
                    if len >= super::super::local_rungs::UNIFORM_ALWAYS_DEDUP_BYTES =>
                {
                    max_uniform_ones = max_uniform_ones.max(len);
                }
                _ => {
                    non_uniform_bytes = non_uniform_bytes.saturating_add(len);
                }
            }
            entries.push((va, idx, len));
        }
    }
    Ok((
        entries,
        non_uniform_bytes,
        max_uniform_zero,
        max_uniform_ones,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_disjoint_slot_waves_packs_unique_slots_into_one_wave_and_splits_duplicates() {
        // C16 Wide->Narrow or NarrowJoin: all 16 disjoint narrow_slots collapse into 1 wave!
        let c16: Vec<i64> = (0..16).collect();
        let waves = partition_disjoint_slot_waves(&c16);
        assert_eq!(waves.len(), 1);
        assert_eq!(waves[0], (0..16).collect::<Vec<_>>());

        // Duplicate slots split cleanly into disjoint waves preserving relative order.
        let dup = vec![0, 1, 2, 1, 3, 0, 1];
        let waves = partition_disjoint_slot_waves(&dup);
        assert_eq!(waves, vec![vec![0, 1, 2, 4], vec![3, 5], vec![6]]);
        for w in &waves {
            let mut seen = BTreeSet::new();
            for &idx in w {
                assert!(seen.insert(dup[idx]), "duplicate slot in same wave");
            }
        }
    }

    #[test]
    fn execute_rank_local_state_burst_advances_submission_and_epochs_for_mixed_ops() {
        use std::sync::{atomic::AtomicBool, Arc, Mutex};
        use std::time::Duration;

        let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &world,
        );
        serving.generation = 1;
        let launches = Arc::new(Mutex::new(Vec::new()));
        let hooks = crate::serve::sim4::Hooks {
            world: Arc::clone(&world),
            rank: 0,
            ordinal: 0,
            launches: Arc::clone(&launches),
            prefill_delay: Duration::ZERO,
            decode_delay: Arc::new(|_| Duration::ZERO),
            refuse_next_state: std::cell::Cell::new(false),
            perturbation: None,
            perturb_calls: std::cell::Cell::new(0),
            perturb_fired: Arc::new(AtomicBool::new(false)),
        };
        for (name, kind) in [
            ("init1", crate::contract_stage::kind::INIT),
            ("snapshot1", crate::contract_stage::kind::SNAPSHOT),
            ("restore1", crate::contract_stage::kind::RESTORE),
        ] {
            serving
                .contracts
                .model
                .graphs
                .push(ember_core::GraphContract {
                    name: name.to_string(),
                    kind,
                    state_rows_per_request: 1,
                    draft_cursor_lag: None,
                    pending_token: None,
                    inputs: Vec::new(),
                });
        }
        let ops = vec![
            RankLocalStateOp::Init {
                slot: 0,
                state_slot: 1,
                generation: 5,
                pages: vec![1, 2],
                prompt: None,
                sampling: ember_core::stage::Sampling::default(),
                budget: 32,
                grammar_mask: None,
                eos_count: 0,
            },
            RankLocalStateOp::Restore {
                slot: 1,
                state_slot: 2,
                prefix_slot: 10,
                generation: 7,
                consumed: 32,
                pages: vec![3, 4],
                prompt: None,
                sampling: ember_core::stage::Sampling::default(),
                budget: 64,
                grammar_mask: None,
                eos_count: 0,
            },
            RankLocalStateOp::Snapshot {
                slot: 2,
                src_state_slot: 3,
                dst_snapshot_slot: 11,
                generation: 9,
                consumed: 48,
                expected_generated: 4,
                pages: vec![5, 6, 7],
                sampling: ember_core::stage::Sampling::default(),
                budget: 64,
                eos_count: 0,
            },
        ];
        crate::serve::sim4::with_hooks(hooks, || {
            serving
                .execute_rank_local_state_burst(&ops)
                .expect("mixed burst succeeds");
        });
        assert_eq!(serving.submission, 3);
        assert_eq!(serving.generations.get(&0).copied(), Some(5));
        assert_eq!(serving.generations.get(&1).copied(), Some(7));
    }

    fn admission_test_plan(vocab: u64) -> ember_core::plan::LoadPlan {
        let hist_bytes = vocab * 4;
        let alloc_size = hist_bytes + 64;
        ember_core::plan::LoadPlan {
            reservations: Vec::new(),
            allocations: vec![ember_core::plan::Allocation {
                name: "state".to_string(),
                va: 0x1000_0000,
                size: alloc_size,
                declared: alloc_size,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency: 32,
            state_pool_bytes: 0,
            scheduler_buffers: 2,
            buffers: vec![
                ember_core::plan::BufferBinding {
                    name: "admission_histogram".to_string(),
                    dtype: "int32".to_string(),
                    shape: vec![1, vocab],
                    capacity: hist_bytes,
                    device: Some("state".to_string()),
                    offset: Some(0),
                    arena_selector: None,
                },
                ember_core::plan::BufferBinding {
                    name: "admission_parameters".to_string(),
                    dtype: "float32".to_string(),
                    shape: vec![1, 6],
                    capacity: 24,
                    device: Some("state".to_string()),
                    offset: Some(hist_bytes),
                    arena_selector: None,
                },
            ],
            violations: Vec::new(),
            notes: Vec::new(),
        }
    }

    #[test]
    fn narrow_rank_local_init_and_restore_stage_prompt_histogram_when_penalties_active() {
        use ember_core::stage_contract::indexing;

        let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
        let serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &world,
        );
        let vocab = 8u64;
        let plan = admission_test_plan(vocab);
        let mk_contract = |name: &str, kind: u64| ember_core::GraphContract {
            name: name.to_string(),
            kind,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                ember_core::ContractInput {
                    name: "admission_parameters".to_string(),
                    source: 23,
                    indexing: indexing::SCALAR,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
                ember_core::ContractInput {
                    name: "admission_histogram".to_string(),
                    source: 28,
                    indexing: indexing::ACTIVE_ROW,
                    value_offset: 0,
                    padding: 0,
                    tensor: None,
                },
            ],
        };
        let init_c = mk_contract("init1", crate::contract_stage::kind::INIT);
        let restore_c = mk_contract("restore1", crate::contract_stage::kind::RESTORE);
        let prompt = Arc::new(vec![2u32, 0, 2, 5, 2, 99]); // 99 is OOV -> ignored
        let expected_counts: Vec<u8> = [1i32, 0, 3, 0, 0, 1, 0, 0]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let zero_counts = vec![0u8; (vocab * 4) as usize];

        let write_bytes = |planned: &ember_core::stage_contract::Planned, buf: &str| -> Vec<u8> {
            planned
                .writes
                .iter()
                .find(|w| w.buffer == buf)
                .and_then(|w| w.data.clone())
                .unwrap_or_else(|| panic!("{buf} write present"))
        };

        // Default DSV41 package sampling (no active penalties): default path
        // passes empty prompt slice and keeps an all-zero histogram (Class A).
        let dsv41_default = ember_core::stage::Sampling {
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: -1,
        };
        assert!(!super::super::sampling_has_active_penalties(&dsv41_default));
        let default_prompt: &[u32] = if super::super::sampling_has_active_penalties(&dsv41_default)
        {
            prompt.as_slice()
        } else {
            &[]
        };
        let init_default = serving
            .plan_rank_local_init_stage_for_plan(
                &plan,
                &init_c,
                0,
                1,
                1,
                1,
                &[0],
                default_prompt,
                &dsv41_default,
                8192,
                None,
                1,
            )
            .expect("default init stages");
        let restore_default = serving
            .plan_rank_local_restore_stage_for_plan(
                &plan,
                &restore_c,
                0,
                1,
                2,
                2,
                2,
                4,
                &[0],
                default_prompt,
                &dsv41_default,
                8192,
                None,
                1,
            )
            .expect("default restore stages");
        assert_eq!(
            write_bytes(&init_default, "admission_histogram"),
            zero_counts
        );
        assert_eq!(
            write_bytes(&restore_default, "admission_histogram"),
            zero_counts
        );

        // Active repetition / presence / frequency penalties: NarrowJoin stages
        // the full prompt histogram identically to Wide `plan_graph(..., prompt)`.
        for penalized in [
            ember_core::stage::Sampling {
                repeat_penalty: 1.05,
                ..dsv41_default.clone()
            },
            ember_core::stage::Sampling {
                presence_penalty: 0.2,
                ..dsv41_default.clone()
            },
            ember_core::stage::Sampling {
                frequency_penalty: 0.1,
                ..dsv41_default.clone()
            },
        ] {
            assert!(super::super::sampling_has_active_penalties(&penalized));
            let init_pen = serving
                .plan_rank_local_init_stage_for_plan(
                    &plan,
                    &init_c,
                    0,
                    1,
                    3,
                    3,
                    &[0],
                    prompt.as_slice(),
                    &penalized,
                    8192,
                    None,
                    1,
                )
                .expect("penalized init stages");
            let restore_pen = serving
                .plan_rank_local_restore_stage_for_plan(
                    &plan,
                    &restore_c,
                    0,
                    1,
                    2,
                    4,
                    4,
                    4,
                    &[0],
                    prompt.as_slice(),
                    &penalized,
                    8192,
                    None,
                    1,
                )
                .expect("penalized restore stages");
            assert_eq!(
                write_bytes(&init_pen, "admission_histogram"),
                expected_counts
            );
            assert_eq!(
                write_bytes(&restore_pen, "admission_histogram"),
                expected_counts
            );
            let params = write_bytes(&init_pen, "admission_parameters");
            assert_eq!(&params[12..16], &penalized.repeat_penalty.to_le_bytes());
            assert_eq!(&params[16..20], &penalized.presence_penalty.to_le_bytes());
            assert_eq!(&params[20..24], &penalized.frequency_penalty.to_le_bytes());
        }
    }

    /// CPU cost of staging `admission_histogram` at DSV41 vocabulary size
    /// (`129_280` i32 bins = `517,120` B) for default penalty-free (`&[]`) vs
    /// active-penalty prompts. Run with:
    /// `cargo test --release -p ember-cli --bin ember narrow_init_prompt_histogram_cost -- --ignored --nocapture`.
    #[test]
    #[ignore = "CPU cost measurement; run with --release --ignored --nocapture"]
    fn narrow_init_prompt_histogram_cost() {
        use ember_core::stage_contract::indexing;

        let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
        let serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &world,
        );
        let vocab = 129_280u64;
        let plan = admission_test_plan(vocab);
        let init_c = ember_core::GraphContract {
            name: "init1".to_string(),
            kind: crate::contract_stage::kind::INIT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![ember_core::ContractInput {
                name: "admission_histogram".to_string(),
                source: 28,
                indexing: indexing::ACTIVE_ROW,
                value_offset: 0,
                padding: 0,
                tensor: None,
            }],
        };
        let default_s = ember_core::stage::Sampling {
            seed: 0,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: -1,
        };
        let pen_s = ember_core::stage::Sampling {
            repeat_penalty: 1.05,
            ..default_s.clone()
        };
        let rounds = 400usize;
        for (label, len, sampling) in [
            ("default_empty", 0usize, &default_s),
            ("penalized_1k", 1_000, &pen_s),
            ("penalized_16k", 16_384, &pen_s),
            ("penalized_45k", 45_000, &pen_s),
        ] {
            let prompt: Vec<u32> = (0..len)
                .map(|i| ((i.wrapping_mul(2_654_435_761)) as u32) % (vocab as u32))
                .collect();
            let mut samples_ns = Vec::with_capacity(rounds);
            let mut acc = 0u64;
            for r in 0..rounds {
                let start = std::time::Instant::now();
                let planned = serving
                    .plan_rank_local_init_stage_for_plan(
                        &plan,
                        &init_c,
                        0,
                        1,
                        r as i64,
                        r as i64,
                        &[0],
                        &prompt,
                        sampling,
                        8192,
                        None,
                        1,
                    )
                    .expect("init stage");
                let elapsed = start.elapsed().as_nanos() as u64;
                if let Some(bytes) = planned.writes[0].data.as_ref() {
                    acc = acc.wrapping_add(u64::from(bytes[0]) + bytes.len() as u64);
                }
                samples_ns.push(elapsed);
            }
            samples_ns.sort_unstable();
            let p50 = samples_ns[rounds / 2] as f64 / 1_000.0;
            let p95 = samples_ns[(rounds * 95) / 100] as f64 / 1_000.0;
            println!("narrow_init_prompt_histogram_cost {label}: p50={p50:.2} us p95={p95:.2} us (acc {acc})");
        }
    }

    fn dsv41_burst_fixture(
        concurrency: u64,
    ) -> (
        Serving,
        ember_core::plan::LoadPlan,
        crate::session::StagingIndex,
        ember_core::stage::Sampling,
        ember_core::stage::Sampling,
        Vec<u32>,
    ) {
        use ember_core::stage_contract::indexing;

        let vocab = 129_280u64;
        let mask_words = 4_040u64;
        let hist_bytes = vocab * 4;
        let mask_row_bytes = mask_words * 4;
        let mut buffers = Vec::with_capacity(224);
        // Include 180 KV/cache plane buffers matching DSV4.1's real scheduler
        // table cardinality so linear `plan.buffers` scans vs compiled indexing
        // reflect real DSV4.1 package geometry.
        for layer in 0..90u64 {
            for kind in ["key", "value"] {
                buffers.push(ember_core::plan::BufferBinding {
                    name: format!("cache.layer{layer}.{kind}"),
                    dtype: "bf16".to_string(),
                    shape: vec![2048, 576],
                    capacity: 2048 * 576 * 2,
                    device: None,
                    offset: None,
                    arena_selector: None,
                });
            }
        }
        let mut off = 0u64;
        let mut push_buf = |name: &str, dtype: &str, shape: Vec<u64>, cap: u64| {
            buffers.push(ember_core::plan::BufferBinding {
                name: name.to_string(),
                dtype: dtype.to_string(),
                shape,
                capacity: cap,
                device: Some("state".to_string()),
                offset: Some(off),
                arena_selector: None,
            });
            off += cap;
        };
        push_buf("live_rows", "int32", vec![1], 4);
        push_buf("admission_histogram", "int32", vec![1, vocab], hist_bytes);
        push_buf("admission_parameters", "float32", vec![1, 6], 24);
        push_buf(
            "admission_grammar_mask",
            "int32",
            vec![concurrency, mask_words],
            concurrency * mask_row_bytes,
        );
        push_buf(
            "admission_grammar_enabled",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf(
            "state_source_slots",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "state_destination_slots",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "state_operation",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf(
            "state_expected_consumed",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf("request_slots", "int64", vec![concurrency], concurrency * 8);
        push_buf(
            "request_generations",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "request_state_rows",
            "int64",
            vec![concurrency, 1],
            concurrency * 8,
        );
        push_buf(
            "consumed_tokens",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "request_pending_token",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf(
            "sample_enabled",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf("query_lengths", "int32", vec![concurrency], concurrency * 4);
        push_buf(
            "sampling_seeds",
            "int64",
            vec![concurrency],
            concurrency * 8,
        );
        push_buf(
            "sampling_top_k",
            "int32",
            vec![concurrency],
            concurrency * 4,
        );
        push_buf(
            "page_tables",
            "int32",
            vec![concurrency, 128],
            concurrency * 128 * 4,
        );
        push_buf(
            "sampling_grammar_mask",
            "int32",
            vec![concurrency, mask_words],
            concurrency * mask_row_bytes,
        );
        push_buf("admission_eos_tokens", "int32", vec![1, 8], 32);
        push_buf("admission_eos_count", "int32", vec![1], 4);
        push_buf("admission_budget", "int32", vec![1], 4);
        push_buf("submission_sequence", "int64", vec![1], 8);
        push_buf("frame_index", "int32", vec![1], 4);
        push_buf(
            "completion_records",
            "int64",
            vec![2, concurrency, 8],
            2 * concurrency * 64,
        );

        let plan = ember_core::plan::LoadPlan {
            reservations: Vec::new(),
            allocations: vec![ember_core::plan::Allocation {
                name: "state".to_string(),
                va: 0x4000_0000,
                size: off,
                declared: off,
                storage: String::new(),
                extents: 0,
                stored: 0,
                arena: 0,
                memory: ember_core::manifest::Memory::Device,
            }],
            model_bytes: 0,
            stored_bytes: 0,
            modules: 0,
            kernels: 0,
            graphs: 0,
            concurrency,
            state_pool_bytes: 0,
            scheduler_buffers: buffers.len(),
            buffers,
            violations: Vec::new(),
            notes: Vec::new(),
        };

        let mk_in = |name: &str, source: u64, indexing: u64, value_offset: i64, padding: i64| {
            ember_core::ContractInput {
                name: name.to_string(),
                source,
                indexing,
                value_offset,
                padding,
                tensor: None,
            }
        };
        let init_c = ember_core::GraphContract {
            name: "init1".to_string(),
            kind: crate::contract_stage::kind::INIT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                mk_in("live_rows", 4, indexing::SCALAR, 0, 0),
                mk_in("admission_histogram", 28, indexing::ACTIVE_ROW, 0, 0),
                mk_in("admission_parameters", 23, indexing::ACTIVE_ROW, 0, 0),
                mk_in("admission_grammar_mask", 29, indexing::REQUEST_ROW, 0, -1),
                mk_in(
                    "admission_grammar_enabled",
                    30,
                    indexing::SUBMISSION_ROW,
                    0,
                    0,
                ),
                mk_in("state_source_slots", 1, indexing::SUBMISSION_ROW, -1, -1),
                mk_in(
                    "state_destination_slots",
                    16,
                    indexing::SUBMISSION_ROW,
                    0,
                    -1,
                ),
                mk_in("state_operation", 1, indexing::SUBMISSION_ROW, 1, 0),
                mk_in("request_slots", 2, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("request_generations", 3, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("request_state_rows", 15, indexing::REQUEST_ROW, 0, 0),
                mk_in("admission_eos_tokens", 26, indexing::ACTIVE_ROW, 0, -1),
                mk_in("admission_eos_count", 27, indexing::SCALAR, 0, 0),
                mk_in("admission_budget", 25, indexing::SCALAR, 0, 0),
            ],
        };
        let restore_c = ember_core::GraphContract {
            name: "restore1".to_string(),
            kind: crate::contract_stage::kind::RESTORE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                mk_in("live_rows", 4, indexing::SCALAR, 0, 0),
                mk_in("admission_histogram", 28, indexing::ACTIVE_ROW, 0, 0),
                mk_in("admission_parameters", 23, indexing::ACTIVE_ROW, 0, 0),
                mk_in("admission_grammar_mask", 29, indexing::REQUEST_ROW, 0, -1),
                mk_in(
                    "admission_grammar_enabled",
                    30,
                    indexing::SUBMISSION_ROW,
                    0,
                    0,
                ),
                mk_in("state_source_slots", 17, indexing::SUBMISSION_ROW, 0, -1),
                mk_in(
                    "state_destination_slots",
                    16,
                    indexing::SUBMISSION_ROW,
                    0,
                    -1,
                ),
                mk_in("state_operation", 1, indexing::SUBMISSION_ROW, 2, 0),
                mk_in(
                    "state_expected_consumed",
                    20,
                    indexing::SUBMISSION_ROW,
                    0,
                    0,
                ),
                mk_in("request_slots", 2, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("request_generations", 3, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("page_tables", 14, indexing::REQUEST_ROW, 0, -1),
            ],
        };
        let snapshot_c = ember_core::GraphContract {
            name: "snapshot1".to_string(),
            kind: crate::contract_stage::kind::SNAPSHOT,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: None,
            inputs: vec![
                mk_in("live_rows", 4, indexing::SCALAR, 0, 0),
                mk_in("state_source_slots", 16, indexing::SUBMISSION_ROW, 0, -1),
                mk_in(
                    "state_destination_slots",
                    18,
                    indexing::SUBMISSION_ROW,
                    0,
                    -1,
                ),
                mk_in("state_operation", 1, indexing::SUBMISSION_ROW, 3, 0),
                mk_in(
                    "state_expected_consumed",
                    20,
                    indexing::SUBMISSION_ROW,
                    0,
                    0,
                ),
                mk_in("request_slots", 2, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("request_generations", 3, indexing::SUBMISSION_ROW, 0, 0),
            ],
        };
        let narrow_decode_c = ember_core::GraphContract {
            name: "narrow-decode16".to_string(),
            kind: crate::contract_stage::kind::DECODE,
            state_rows_per_request: 1,
            draft_cursor_lag: None,
            pending_token: Some("request_pending_token".to_string()),
            inputs: vec![
                mk_in("live_rows", 4, indexing::SCALAR, 0, 0),
                mk_in("request_slots", 2, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("request_generations", 3, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("consumed_tokens", 19, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("request_pending_token", 8, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("sample_enabled", 6, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("query_lengths", 5, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("sampling_seeds", 22, indexing::SUBMISSION_ROW, 0, 0),
                mk_in("sampling_top_k", 24, indexing::SUBMISSION_ROW, 0, -1),
                mk_in("request_state_rows", 15, indexing::REQUEST_ROW, 0, 0),
                mk_in("page_tables", 14, indexing::REQUEST_ROW, 0, -1),
                mk_in("sampling_grammar_mask", 29, indexing::REQUEST_ROW, 0, -1),
            ],
        };

        let world = crate::rank_group::RankWorld::new(vec![0]).expect("world");
        let mut serving = crate::serve::sim4::sim::sim_serving(
            &crate::serve::sim4::sim::SimConfig::default(),
            0,
            &world,
        );
        let mut dir = ember_core::Manifest::parse(include_bytes!(
            "../../../../../../fixtures/gb202-manifest.bin"
        ))
        .expect("manifest")
        .directory()
        .expect("directory");
        dir.scheduler = None;
        let staging = crate::session::StagingIndex::new(&plan, &dir);
        serving.eos = vec![1, 2];
        serving.contracts.model.graphs = vec![init_c, restore_c, snapshot_c, narrow_decode_c];
        let default_s = ember_core::stage::Sampling {
            seed: 42,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            top_k: -1,
        };
        let pen_s = ember_core::stage::Sampling {
            repeat_penalty: 1.05,
            ..default_s.clone()
        };
        let grammar_mask = vec![0x55AA_55AAu32; mask_words as usize];
        (serving, plan, staging, default_s, pen_s, grammar_mask)
    }

    fn hash_burst_vram_images(
        arena: &super::super::local_rungs::LocalStateBurstArena,
        lanes: usize,
    ) -> [u8; 32] {
        use sha2::{Digest, Sha256};

        let src = arena.upload_bytes();
        let mut hasher = Sha256::new();
        for lane in 0..lanes {
            let mut spans: Vec<(u64, usize, usize)> = arena.lane_copies(lane).to_vec();
            spans.sort_unstable_by_key(|&(va, _, _)| va);
            let disjoint = spans.windows(2).all(|w| {
                w[0].0
                    .checked_add(w[0].2 as u64)
                    .is_some_and(|e| e <= w[1].0)
            });
            hasher.update((lane as u64).to_le_bytes());
            if disjoint {
                // Coalescing-invariant digest: identical contiguous VRAM byte runs
                // hash identically regardless of how H2D copy descriptors split them.
                let mut cursor: Option<u64> = None;
                for (va, off, len) in spans {
                    if len == 0 {
                        continue;
                    }
                    if cursor != Some(va) {
                        hasher.update([0xFFu8]);
                        hasher.update(va.to_le_bytes());
                    }
                    hasher.update(&src[off..off + len]);
                    cursor = Some(va + len as u64);
                }
            } else {
                let mut img: std::collections::BTreeMap<u64, u8> =
                    std::collections::BTreeMap::new();
                for &(va, off, len) in arena.lane_copies(lane) {
                    for (j, &b) in src[off..off + len].iter().enumerate() {
                        img.insert(va + j as u64, b);
                    }
                }
                let mut cursor: Option<u64> = None;
                for (va, b) in img {
                    if cursor != Some(va) {
                        hasher.update([0xFFu8]);
                        hasher.update(va.to_le_bytes());
                    }
                    hasher.update([b]);
                    cursor = Some(va + 1);
                }
            }
        }
        hasher.finalize().into()
    }

    fn run_uncompiled_burst_pack(
        serving: &mut Serving,
        plan: &ember_core::plan::LoadPlan,
        staging: &crate::session::StagingIndex,
        ops: &[RankLocalStateOp],
        base_seq: i64,
    ) -> (usize, usize) {
        let m = ops.len();
        let mut all_writes: Vec<Vec<ember_core::frame::FrameWrite>> = Vec::with_capacity(m);
        let mut all_entries: Vec<Vec<(u64, usize, usize)>> = Vec::with_capacity(m);
        let mut total_bytes = 0usize;
        for (i, op) in ops.iter().enumerate() {
            let seq = base_seq + i as i64 + 1;
            let (graph, ctx) = match op {
                RankLocalStateOp::Init {
                    slot,
                    state_slot,
                    generation,
                    pages,
                    prompt,
                    sampling,
                    budget,
                    grammar_mask,
                    eos_count,
                } => {
                    let contract = serving
                        .contracts
                        .model
                        .graphs
                        .iter()
                        .find(|g| g.name == "init1")
                        .cloned()
                        .expect("init1");
                    let ctx = build_rank_local_init_ctx(
                        plan,
                        &contract,
                        &serving.contracts.model.cache,
                        &serving.eos,
                        serving.state_block_rows,
                        *slot,
                        *state_slot,
                        *generation,
                        seq,
                        pages,
                        prompt.as_deref().map_or(&[], Vec::as_slice),
                        sampling,
                        *budget,
                        grammar_mask.as_deref(),
                        *eos_count,
                    );
                    (contract, ctx)
                }
                RankLocalStateOp::Restore {
                    slot,
                    state_slot,
                    prefix_slot,
                    generation,
                    consumed,
                    pages,
                    prompt,
                    sampling,
                    budget,
                    grammar_mask,
                    eos_count,
                } => {
                    let contract = serving
                        .contracts
                        .model
                        .graphs
                        .iter()
                        .find(|g| g.name == "restore1")
                        .cloned()
                        .expect("restore1");
                    let ctx = build_rank_local_restore_ctx(
                        plan,
                        &contract,
                        &serving.contracts.model.cache,
                        &serving.eos,
                        serving.state_block_rows,
                        *slot,
                        *state_slot,
                        *prefix_slot,
                        *generation,
                        seq,
                        *consumed,
                        pages,
                        prompt.as_deref().map_or(&[], Vec::as_slice),
                        sampling,
                        *budget,
                        grammar_mask.as_deref(),
                        *eos_count,
                    );
                    (contract, ctx)
                }
                RankLocalStateOp::Snapshot {
                    slot,
                    src_state_slot,
                    dst_snapshot_slot,
                    generation,
                    consumed,
                    pages,
                    sampling,
                    budget,
                    eos_count,
                    ..
                } => {
                    let contract = serving
                        .contracts
                        .model
                        .graphs
                        .iter()
                        .find(|g| g.name == "snapshot1")
                        .cloned()
                        .expect("snapshot1");
                    let ctx = build_rank_local_snapshot_ctx(
                        plan,
                        &contract,
                        &serving.contracts.model.cache,
                        &serving.eos,
                        serving.state_block_rows,
                        *slot,
                        *src_state_slot,
                        *dst_snapshot_slot,
                        *generation,
                        seq,
                        *consumed,
                        pages,
                        sampling,
                        *budget,
                        *eos_count,
                    );
                    (contract, ctx)
                }
            };
            let planned = ember_core::stage_contract::plan_graph(&graph, plan, &ctx, 0);
            assert!(planned.capacity_refused().is_none());
            let mut entries = Vec::with_capacity(planned.writes.len());
            for (idx, w) in planned.writes.iter().enumerate() {
                let va = staging.staging_va(w).expect("staging va");
                let len = w.data.as_ref().map_or(w.len, Vec::len);
                if len > 0 {
                    total_bytes += len;
                    entries.push((va, idx, len));
                }
            }
            all_writes.push(planned.writes);
            all_entries.push(entries);
        }
        assert!(serving
            .local_state_burst
            .begin_upload(total_bytes, m)
            .expect("begin_upload"));
        for i in 0..m {
            serving
                .local_state_burst
                .pack_lane_with(
                    None,
                    &all_entries[i],
                    |idx| all_writes[i][idx].data.as_deref(),
                    None,
                )
                .expect("pack_lane_with");
        }
        (serving.local_state_burst.upload_bytes().len(), total_bytes)
    }

    fn run_compiled_burst_pack(
        serving: &mut Serving,
        plan: &ember_core::plan::LoadPlan,
        staging: &crate::session::StagingIndex,
        ops: &[RankLocalStateOp],
        base_seq: i64,
    ) -> (usize, usize) {
        let m = ops.len();
        let mut all_writes: Vec<Vec<ember_core::stage_contract::LocalStageWrite>> =
            Vec::with_capacity(m);
        let mut all_entries: Vec<Vec<(u64, usize, usize)>> = Vec::with_capacity(m);
        let mut non_uniform = 0usize;
        let mut max_zero = 0usize;
        let mut max_ones = 0usize;
        for (i, op) in ops.iter().enumerate() {
            let seq = base_seq + i as i64 + 1;
            let planned = match op {
                RankLocalStateOp::Init {
                    slot,
                    state_slot,
                    generation,
                    pages,
                    prompt,
                    sampling,
                    budget,
                    grammar_mask,
                    eos_count,
                } => {
                    let (idx, compiled) = serving
                        .wide_stage
                        .graph_stage(&serving.contracts, plan, "init1")
                        .expect("init1");
                    let contract = &serving.contracts.model.graphs[idx];
                    let ctx = build_rank_local_init_ctx(
                        plan,
                        contract,
                        &serving.contracts.model.cache,
                        &serving.eos,
                        serving.state_block_rows,
                        *slot,
                        *state_slot,
                        *generation,
                        seq,
                        pages,
                        prompt.as_deref().map_or(&[], Vec::as_slice),
                        sampling,
                        *budget,
                        grammar_mask.as_deref(),
                        *eos_count,
                    );
                    compiled.plan_local_state(contract, plan, &ctx)
                }
                RankLocalStateOp::Restore {
                    slot,
                    state_slot,
                    prefix_slot,
                    generation,
                    consumed,
                    pages,
                    prompt,
                    sampling,
                    budget,
                    grammar_mask,
                    eos_count,
                } => {
                    let (idx, compiled) = serving
                        .wide_stage
                        .graph_stage(&serving.contracts, plan, "restore1")
                        .expect("restore1");
                    let contract = &serving.contracts.model.graphs[idx];
                    let ctx = build_rank_local_restore_ctx(
                        plan,
                        contract,
                        &serving.contracts.model.cache,
                        &serving.eos,
                        serving.state_block_rows,
                        *slot,
                        *state_slot,
                        *prefix_slot,
                        *generation,
                        seq,
                        *consumed,
                        pages,
                        prompt.as_deref().map_or(&[], Vec::as_slice),
                        sampling,
                        *budget,
                        grammar_mask.as_deref(),
                        *eos_count,
                    );
                    compiled.plan_local_state(contract, plan, &ctx)
                }
                RankLocalStateOp::Snapshot {
                    slot,
                    src_state_slot,
                    dst_snapshot_slot,
                    generation,
                    consumed,
                    pages,
                    sampling,
                    budget,
                    eos_count,
                    ..
                } => {
                    let (idx, compiled) = serving
                        .wide_stage
                        .graph_stage(&serving.contracts, plan, "snapshot1")
                        .expect("snapshot1");
                    let contract = &serving.contracts.model.graphs[idx];
                    let ctx = build_rank_local_snapshot_ctx(
                        plan,
                        contract,
                        &serving.contracts.model.cache,
                        &serving.eos,
                        serving.state_block_rows,
                        *slot,
                        *src_state_slot,
                        *dst_snapshot_slot,
                        *generation,
                        seq,
                        *consumed,
                        pages,
                        sampling,
                        *budget,
                        *eos_count,
                    );
                    compiled.plan_local_state(contract, plan, &ctx)
                }
            };
            assert!(planned.capacity_refused().is_none());
            let (entries, nu, mz, mo) = resolve_local_writes_with_staging(staging, &planned.writes)
                .expect("resolve local writes");
            non_uniform += nu;
            max_zero = max_zero.max(mz);
            max_ones = max_ones.max(mo);
            all_writes.push(planned.writes);
            all_entries.push(entries);
        }
        assert!(serving
            .local_state_burst
            .begin_upload_with_uniform(non_uniform, max_zero, max_ones, m)
            .expect("begin_upload_with_uniform"));
        for i in 0..m {
            serving
                .local_state_burst
                .pack_lane_payloads(
                    None,
                    &all_entries[i],
                    |idx| {
                        super::super::local_rungs::BurstPayload::from_local_payload(
                            &all_writes[i][idx].payload,
                        )
                    },
                    None,
                )
                .expect("pack_lane_payloads");
        }
        (
            serving.local_state_burst.upload_bytes().len(),
            non_uniform
                .saturating_add(max_zero)
                .saturating_add(max_ones),
        )
    }

    #[test]
    fn compiled_local_state_burst_matches_uncompiled_plan_graph_vram_image() {
        let (mut serving, plan, staging, default_s, pen_s, grammar_mask) = dsv41_burst_fixture(32);
        let pen_prompt = Arc::new(vec![0u32, 7, 7, 1024, 129_279, 999_999]);
        let mut ops = Vec::with_capacity(16);
        for lane in 0..16i64 {
            match lane % 4 {
                0 => ops.push(RankLocalStateOp::Init {
                    slot: lane,
                    state_slot: lane + 1,
                    generation: lane + 10,
                    pages: vec![lane as i32, lane as i32 + 1],
                    prompt: (lane == 0).then(|| Arc::clone(&pen_prompt)),
                    sampling: if lane == 0 {
                        pen_s.clone()
                    } else {
                        default_s.clone()
                    },
                    budget: 4096,
                    grammar_mask: (lane == 4).then(|| grammar_mask.clone()),
                    eos_count: 2,
                }),
                1 => ops.push(RankLocalStateOp::Restore {
                    slot: lane,
                    state_slot: lane + 1,
                    prefix_slot: 64 + lane,
                    generation: lane + 20,
                    consumed: 256,
                    pages: vec![10, 11, 12, 13],
                    prompt: None,
                    sampling: default_s.clone(),
                    budget: 4096,
                    grammar_mask: None,
                    eos_count: 2,
                }),
                2 => ops.push(RankLocalStateOp::Snapshot {
                    slot: lane,
                    src_state_slot: lane + 1,
                    dst_snapshot_slot: 96 + lane,
                    generation: lane + 30,
                    consumed: 128,
                    expected_generated: 4,
                    pages: vec![20, 21],
                    sampling: default_s.clone(),
                    budget: 4096,
                    eos_count: 2,
                }),
                _ => ops.push(RankLocalStateOp::Init {
                    slot: lane,
                    state_slot: lane + 1,
                    generation: lane + 40,
                    pages: vec![lane as i32],
                    prompt: None,
                    sampling: default_s.clone(),
                    budget: 4096,
                    grammar_mask: None,
                    eos_count: 2,
                }),
            }
        }
        let (_, uncompiled_budget) =
            run_uncompiled_burst_pack(&mut serving, &plan, &staging, &ops, 100);
        let expected_sha = hash_burst_vram_images(&serving.local_state_burst, ops.len());
        let (staged_bytes, compiled_budget) =
            run_compiled_burst_pack(&mut serving, &plan, &staging, &ops, 100);
        let actual_sha = hash_burst_vram_images(&serving.local_state_burst, ops.len());
        assert_eq!(
            actual_sha, expected_sha,
            "compiled uniform local state burst must produce 100% byte-identical VRAM writes"
        );
        // Only 1 penalized lane allocates a distinct histogram; all 11 remaining
        // default init/restore lanes share ONE 517 KiB zero slab + ONE 16 KiB 0xFF slab.
        assert!(
            staged_bytes < 1_200_000 && compiled_budget < uncompiled_budget / 5,
            "expected <1.2 MiB staged bytes and >5x smaller pinned budget, got staged={staged_bytes} compiled_budget={compiled_budget} uncompiled_budget={uncompiled_budget}"
        );
    }

    fn run_dsv41_burst_bench_arm(use_compiled: bool) {
        use sha2::{Digest, Sha256};

        let (mut serving, plan, staging, default_s, pen_s, grammar_mask) = dsv41_burst_fixture(32);
        let build_init_wave = |lanes: usize| -> Vec<RankLocalStateOp> {
            (0..lanes as i64)
                .map(|slot| RankLocalStateOp::Init {
                    slot,
                    state_slot: slot + 1,
                    generation: slot + 1,
                    pages: vec![slot as i32, slot as i32 + 1],
                    prompt: None,
                    sampling: default_s.clone(),
                    budget: 8192,
                    grammar_mask: None,
                    eos_count: 2,
                })
                .collect()
        };
        let pen_prompt = Arc::new(
            (0..1024usize)
                .map(|i| ((i.wrapping_mul(2_654_435_761)) as u32) % 129_280)
                .collect::<Vec<_>>(),
        );
        let c16_init = build_init_wave(16);
        let c32_init = build_init_wave(32);
        let mut c16_mixed = Vec::with_capacity(16);
        for slot in 0..16i64 {
            match slot % 4 {
                0 => c16_mixed.push(RankLocalStateOp::Init {
                    slot,
                    state_slot: slot + 1,
                    generation: slot + 10,
                    pages: vec![slot as i32, slot as i32 + 1],
                    prompt: (slot == 0).then(|| Arc::clone(&pen_prompt)),
                    sampling: if slot == 0 {
                        pen_s.clone()
                    } else {
                        default_s.clone()
                    },
                    budget: 8192,
                    grammar_mask: (slot == 4).then(|| grammar_mask.clone()),
                    eos_count: 2,
                }),
                1 => c16_mixed.push(RankLocalStateOp::Restore {
                    slot,
                    state_slot: slot + 1,
                    prefix_slot: 64 + slot,
                    generation: slot + 20,
                    consumed: 512,
                    pages: vec![0, 1, 2, 3, 4, 5, 6, 7],
                    prompt: None,
                    sampling: default_s.clone(),
                    budget: 8192,
                    grammar_mask: None,
                    eos_count: 2,
                }),
                2 => c16_mixed.push(RankLocalStateOp::Snapshot {
                    slot,
                    src_state_slot: slot + 1,
                    dst_snapshot_slot: 96 + slot,
                    generation: slot + 30,
                    consumed: 256,
                    expected_generated: 4,
                    pages: vec![0, 1, 2, 3],
                    sampling: default_s.clone(),
                    budget: 8192,
                    eos_count: 2,
                }),
                _ => c16_mixed.push(RankLocalStateOp::Init {
                    slot,
                    state_slot: slot + 1,
                    generation: slot + 40,
                    pages: vec![slot as i32],
                    prompt: None,
                    sampling: default_s.clone(),
                    budget: 8192,
                    grammar_mask: None,
                    eos_count: 2,
                }),
            }
        }

        // Warm compiled cache once on candidate arm (mirrors steady-state server).
        if use_compiled {
            let _ = run_compiled_burst_pack(&mut serving, &plan, &staging, &c16_mixed, 0);
        }

        let workloads: [(&str, &[RankLocalStateOp], usize); 3] = [
            ("dsv41_c16_init_burst_default", &c16_init, 60),
            ("dsv41_c32_init_burst_default", &c32_init, 40),
            ("dsv41_c16_mixed_init_restore_snapshot", &c16_mixed, 60),
        ];
        for (label, ops, iters) in workloads {
            let mut last_sha = [0u8; 32];
            let mut last_bytes = 0usize;
            let mut last_budget = 0usize;
            let mut times_ns = Vec::with_capacity(iters);
            for r in 0..iters {
                let start = std::time::Instant::now();
                let (staged, budget) = if use_compiled {
                    run_compiled_burst_pack(&mut serving, &plan, &staging, ops, (r as i64) * 64)
                } else {
                    run_uncompiled_burst_pack(&mut serving, &plan, &staging, ops, (r as i64) * 64)
                };
                let ns = start.elapsed().as_nanos() as u64;
                if r == 0 {
                    last_sha = hash_burst_vram_images(&serving.local_state_burst, ops.len());
                    last_bytes = staged;
                    last_budget = budget;
                }
                times_ns.push(ns);
            }
            times_ns.sort_unstable();
            let p50_us = times_ns[iters / 2] as f64 / 1_000.0;
            let p95_us = times_ns[(iters * 95) / 100] as f64 / 1_000.0;
            let hex: String = last_sha.iter().map(|b| format!("{b:02x}")).collect();
            println!(
                "BENCH {label} p50_us={p50_us:.3} p95_us={p95_us:.3} staged_bytes={last_bytes} budget_bytes={last_budget} sha256={hex}"
            );
        }

        // Workload 4: 16-lane Narrow dense cohort staging (`launch_narrow_cohort_graph`).
        let lane_pages: Vec<Vec<i32>> = (0..16i32)
            .map(|i| (0..32i32).map(|p| i * 32 + p).collect())
            .collect();
        let lane_tokens: Vec<[u32; 1]> = (0..16).map(|i| [100 + i as u32]).collect();
        let lanes: Vec<ember_core::stage_contract::Lane<'_>> = (0..16)
            .map(|i| ember_core::stage_contract::Lane {
                slot: i as i64,
                generation: 10 + i as i64,
                consumed: 512 + i as i64,
                pending: 200 + i as i64,
                tokens: &lane_tokens[i],
                pages: &lane_pages[i],
                state_slot: 1 + i as i64,
                seed: 42 + i as u64,
                top_k: -1,
                sample: true,
                eos_count: 2,
            })
            .collect();
        if use_compiled {
            let _ = serving
                .wide_stage
                .graph_stage(&serving.contracts, &plan, "narrow-decode16");
        }
        let iters = 200usize;
        let mut times_ns = Vec::with_capacity(iters);
        let mut cohort_hasher = Sha256::new();
        for r in 0..iters {
            let seq = 1000 + r as i64;
            let start = std::time::Instant::now();
            let planned = if use_compiled {
                let (idx, compiled) = serving
                    .wide_stage
                    .graph_stage(&serving.contracts, &plan, "narrow-decode16")
                    .expect("narrow-decode16");
                let contract = &serving.contracts.model.graphs[idx];
                let ctx = ember_core::stage_contract::StageCtx {
                    slot: 0,
                    generation: 10,
                    seq,
                    tokens: &[],
                    prompt: &[],
                    positions_start: 0,
                    consumed: 512,
                    snapshot_consumed: 512,
                    pending: 200,
                    pages: &lane_pages[0],
                    state_slot: 1,
                    execution_rows: 1,
                    snapshot_slot: 1,
                    prefix_slot: -1,
                    concurrency: 16,
                    lanes: &lanes,
                    compact_request_rows: false,
                    padded_submission_rows: true,
                    cache: Some(&serving.contracts.model.cache),
                    image: None,
                    images: &[],
                    feature_slot: -1,
                    feature_offset: 0,
                    image_token: ember_core::stage::IMAGE_TOKEN,
                    audio: None,
                    audio_feature_slot: -1,
                    audio_feature_offset: 0,
                    audio_token: 0,
                    sampling: &default_s,
                    max_new_tokens: 8192,
                    eos_ids: &serving.eos,
                    eos_count: 2,
                    sample: true,
                    grammar: None,
                };
                compiled.plan_graph_skip_resident_masks(
                    contract,
                    &plan,
                    &ctx,
                    0,
                    ember_core::stage_contract::SlotMask::EMPTY,
                )
            } else {
                let contract = serving
                    .contracts
                    .model
                    .graphs
                    .iter()
                    .find(|g| g.name == "narrow-decode16")
                    .cloned()
                    .expect("narrow-decode16");
                let ctx = ember_core::stage_contract::StageCtx {
                    slot: 0,
                    generation: 10,
                    seq,
                    tokens: &[],
                    prompt: &[],
                    positions_start: 0,
                    consumed: 512,
                    snapshot_consumed: 512,
                    pending: 200,
                    pages: &lane_pages[0],
                    state_slot: 1,
                    execution_rows: 1,
                    snapshot_slot: 1,
                    prefix_slot: -1,
                    concurrency: 16,
                    lanes: &lanes,
                    compact_request_rows: false,
                    padded_submission_rows: true,
                    cache: Some(&serving.contracts.model.cache),
                    image: None,
                    images: &[],
                    feature_slot: -1,
                    feature_offset: 0,
                    image_token: ember_core::stage::IMAGE_TOKEN,
                    audio: None,
                    audio_feature_slot: -1,
                    audio_feature_offset: 0,
                    audio_token: 0,
                    sampling: &default_s,
                    max_new_tokens: 8192,
                    eos_ids: &serving.eos,
                    eos_count: 2,
                    sample: true,
                    grammar: None,
                };
                ember_core::stage_contract::plan_graph(&contract, &plan, &ctx, 0)
            };
            let ns = start.elapsed().as_nanos() as u64;
            if r == 0 {
                for w in &planned.writes {
                    cohort_hasher.update(w.buffer.as_bytes());
                    cohort_hasher.update(w.offset.to_le_bytes());
                    cohort_hasher.update(w.addr.to_le_bytes());
                    if let Some(d) = w.data.as_ref() {
                        cohort_hasher.update(d);
                    }
                }
            }
            times_ns.push(ns);
        }
        times_ns.sort_unstable();
        let p50_us = times_ns[iters / 2] as f64 / 1_000.0;
        let p95_us = times_ns[(iters * 95) / 100] as f64 / 1_000.0;
        let hex: String = cohort_hasher
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        println!(
            "BENCH dsv41_c16_narrow_dense_cohort_stage p50_us={p50_us:.3} p95_us={p95_us:.3} staged_bytes=0 budget_bytes=0 sha256={hex}"
        );
    }

    #[test]
    #[ignore = "CPU cost measurement; run with --release --ignored --nocapture"]
    fn dsv41_local_state_burst_bench_baseline() {
        run_dsv41_burst_bench_arm(false);
    }

    #[test]
    #[ignore = "CPU cost measurement; run with --release --ignored --nocapture"]
    fn dsv41_local_state_burst_bench_candidate() {
        run_dsv41_burst_bench_arm(true);
    }

    #[test]
    fn partition_disjoint_slot_waves_randomized_differential_parity() {
        // Frozen verbatim pre-change greedy BTreeSet reference from commit 14482bb4.
        fn legacy_partition_disjoint_slot_waves(slots: &[i64]) -> Vec<Vec<usize>> {
            let mut waves: Vec<Vec<usize>> = Vec::new();
            let mut wave_slots: Vec<BTreeSet<i64>> = Vec::new();
            for (idx, &slot) in slots.iter().enumerate() {
                if let Some(pos) = wave_slots.iter().position(|used| !used.contains(&slot)) {
                    wave_slots[pos].insert(slot);
                    waves[pos].push(idx);
                } else {
                    let mut set = BTreeSet::new();
                    set.insert(slot);
                    wave_slots.push(set);
                    waves.push(vec![idx]);
                }
            }
            waves
        }

        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
        }

        let explicit: Vec<Vec<i64>> = vec![
            vec![],
            vec![0],
            vec![-1],
            vec![
                i64::MIN,
                i64::MAX,
                i64::MIN,
                511,
                512,
                0,
                511,
                512,
                i64::MAX,
            ],
            vec![7; 32],
            (0..64).collect(),
        ];
        for slots in &explicit {
            assert_eq!(
                partition_disjoint_slot_waves(slots),
                legacy_partition_disjoint_slot_waves(slots),
                "explicit mismatch slots={slots:?}"
            );
        }

        let mut rng = SplitMix64(0x51a7_cafe_beef_0005);
        for trial in 0..500usize {
            let len = (rng.next() % 128) as usize;
            let mode = trial % 4;
            let slots: Vec<i64> = (0..len)
                .map(|_| match mode {
                    0 => (rng.next() % 16) as i64,
                    1 => (rng.next() % 512) as i64,
                    2 => {
                        let v = (rng.next() % 32) as i64;
                        if rng.next().is_multiple_of(2) {
                            -v - 1
                        } else {
                            512 + v
                        }
                    }
                    _ => {
                        let pool = [i64::MIN, -1, 0, 1, 511, 512, 10_000, i64::MAX];
                        pool[(rng.next() as usize) % pool.len()]
                    }
                })
                .collect();
            assert_eq!(
                partition_disjoint_slot_waves(&slots),
                legacy_partition_disjoint_slot_waves(&slots),
                "randomized mismatch trial={trial}"
            );
        }
    }

    /// Host-specific, non-gating CPU microbenchmark for `partition_disjoint_slot_waves`
    /// across unique `C256`, duplicate-heavy `C256` (8 waves), and wide-ID `C512` inputs.
    #[test]
    #[ignore = "host-specific non-gating CPU A/B benchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_partition_disjoint_slot_waves_ab() {
        use std::time::Instant;

        let unique_256: Vec<i64> = (0..256).collect();
        let dup_256: Vec<i64> = (0..256).map(|i| (i * 13) % 32).collect();
        let wide_512: Vec<i64> = (0..512i64)
            .map(|i| {
                let v = (i * 29) % 64;
                if i % 3 == 0 {
                    10_000 + v
                } else if i % 7 == 0 {
                    -1 - v
                } else {
                    v
                }
            })
            .collect();

        let fold_waves = |mut crc: u64, waves: &[Vec<usize>]| -> u64 {
            crc = crc.wrapping_mul(0x1000_0000_01b3) ^ waves.len() as u64;
            for w in waves {
                crc = crc.wrapping_mul(0x1000_0000_01b3) ^ w.len() as u64;
                for &idx in w {
                    crc = crc.wrapping_mul(0x1000_0000_01b3) ^ idx as u64;
                }
            }
            crc
        };

        let t0 = Instant::now();
        let mut crc_u = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..8000 {
            let waves = partition_disjoint_slot_waves(&unique_256);
            crc_u = fold_waves(crc_u, &waves);
        }
        let u_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("BENCH slot_waves_unique_c256: {u_ms:.3} ms (8000 iters, crc=0x{crc_u:016x})");

        let t1 = Instant::now();
        let mut crc_d = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..8000 {
            let waves = partition_disjoint_slot_waves(&dup_256);
            crc_d = fold_waves(crc_d, &waves);
        }
        let d_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!("BENCH slot_waves_dup_c256: {d_ms:.3} ms (8000 iters, crc=0x{crc_d:016x})");

        let t2 = Instant::now();
        let mut crc_w = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..4000 {
            let waves = partition_disjoint_slot_waves(&wide_512);
            crc_w = fold_waves(crc_w, &waves);
        }
        let w_ms = t2.elapsed().as_secs_f64() * 1e3;
        println!("BENCH slot_waves_wide_c512: {w_ms:.3} ms (4000 iters, crc=0x{crc_w:016x})");
    }

    /// `c141694` regression: rank-local `init*` / `snapshot*` / `restore*`
    /// bursts must stage `page_tables[slot]` whenever `pages` is non-empty and
    /// the maintenance graph contract omits `"page_tables"`, so unaligned
    /// endpoints (`consumed % page_tokens != 0`) resolve their tail KV page
    /// instead of reading `-1` (`status 3, error 72`) or a stale page id.
    #[test]
    fn rank_local_page_table_arg_and_burst_packing_emit_slot_row() {
        use ember_core::stage_contract::{LocalStageWrite, LocalWritePayload};

        let pages = [10i32, 11, 12];
        let cmd_write = LocalStageWrite {
            buffer: Arc::from("state_commands"),
            offset: 0,
            alloc: None,
            addr: 0,
            payload: LocalWritePayload::inline(&[1, 2, 3, 4]),
        };
        assert_eq!(
            rank_local_page_table_arg(std::slice::from_ref(&cmd_write), 3, &pages),
            Some((3, pages.as_slice())),
            "non-empty pages without contract page_tables write must stage page_tables[slot]"
        );
        assert_eq!(
            rank_local_page_table_arg(std::slice::from_ref(&cmd_write), 3, &[]),
            None,
            "empty pages omit page_tables upload"
        );
        let contract_pt_write = LocalStageWrite {
            buffer: Arc::from("page_tables"),
            offset: 0,
            alloc: None,
            addr: 0,
            payload: LocalWritePayload::Bytes(vec![0; 12]),
        };
        assert_eq!(
            rank_local_page_table_arg(&[cmd_write.clone(), contract_pt_write], 3, &pages),
            None,
            "must not duplicate page_tables when graph contract already binds it"
        );

        let mut arena = super::super::super::local_rungs::LocalStateBurstArena::default();
        let pt_va = 0x1000_0000u64;
        let cmd_va = 0x2000_0000u64;
        let seed_va = 0x3000_0000u64;
        let entries = 5usize;
        let writes = vec![cmd_write];
        let va_entries = vec![(cmd_va, 0usize, 4usize)];
        let seeds = vec![(seed_va, 42i64.to_le_bytes())];
        let packed = pack_pipelined_wave_with_page_tables_into_burst_arena(
            &mut arena,
            1,
            std::iter::once((
                Some((pt_va, pages.as_slice(), entries)),
                writes.as_slice(),
                va_entries.as_slice(),
            )),
            &seeds,
            entries * 4 + 4,
            0,
            0,
        )
        .expect("packing must succeed");
        assert!(packed, "burst arena must pack page_table + writes + seed");

        let lane_copies = arena.lane_copies(0);
        let bytes = arena.upload_bytes();
        let pt_copy = lane_copies
            .iter()
            .find(|&&(va, _, len)| va == pt_va && len == entries * 4)
            .expect("lane 0 copies must contain the page_tables[slot] row");
        let pt_slice = &bytes[pt_copy.1..pt_copy.1 + pt_copy.2];
        let decoded: Vec<i32> = pt_slice
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(
            decoded,
            vec![10, 11, 12, -1, -1],
            "page_tables row must carry pages followed by -1 trailing sentinels"
        );
        let cmd_copy = lane_copies
            .iter()
            .find(|&&(va, _, len)| va == cmd_va && len == 4)
            .expect("lane 0 copies must retain state_commands write");
        assert_eq!(&bytes[cmd_copy.1..cmd_copy.1 + cmd_copy.2], &[1, 2, 3, 4]);
    }
}
