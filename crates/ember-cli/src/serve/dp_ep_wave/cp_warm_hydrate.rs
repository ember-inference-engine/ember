//! Warm-prefix (`prompt_start > 0`) Wide `CP4-EP4` / `DP2-CP2-EP4` BAR1 P2P
//! prefix hydration (`Refs #2516`).
//!
//! Live Super swarm telemetry (`swarm-20261218`: `6,852` turns, `45.18M`
//! uncached tokens) shows **54.3%** of all uncached prefill tokens (`24.53M`
//! tokens across `1,332` turns) arrive as warm turns (`prompt_start > 0`) with
//! `>= 8,192` uncached tokens — and **29.1%** (`13.15M` tokens across `324`
//! turns) have `>= 16,384` uncached tokens atop a `~10k–17k` cached system
//! prompt. Previously, every warm turn was locked out of Wide `CP4`/`DP2-CP2`
//! because helper ranks did not hold `[0..prompt_start)` in their KV pools.
//!
//! This module reuses the battle-tested BAR1 P2P + digest-dedup + `snapshot*`/
//! `restore*` primitives already proven in `wide_rebalance.rs` (`dual_mode`):
//! 1. **ROI + VRAM fail-closed gate:** only hydrates warm prompts with
//!    `>= 8,192` (`CP2`/`CP4`) uncached tokens, prefix `<= 1,048,576` tokens,
//!    strictly VRAM-resident owner prefix pages (never Host-NUMA VMM page IDs
//!    or slots with unsettled async VMM promotions), and `>= 5×` estimated
//!    compute savings over worst-case PCIe Gen4 P2P fanout + `snapshot*`/
//!    `restore*` overhead.
//! 2. **Owner seal (`execute_rank_local_snapshot`):** seals the owner's live
//!    slot (SWA rolling window, Engram history, partial tail KV page) into one
//!    conflict-free temporary transfer row (`src_tx_snap_row`), `stream_sync`s
//!    before publishing `CpWarmPrefixHydration`, and holds `src_tx_snap_row`
//!    until `vote_group_ready` completes so every helper read finishes safely.
//! 3. **Helper hydration (`execute_wide_rebalance_p2p` + `execute_rank_local_restore_with_prompt`):**
//!    deduplicates any prefix pages already in the helper's local `SessionCache`
//!    or `peer_block_cache` via local GDDR7 D2D (`0` PCIe bytes for shared
//!    system prompts), pulls missing prefix pages + the `3.04 MB` sealed state
//!    row over BAR1 P2P, executes fail-closed `restore*`, and releases
//!    `dst_tx_snap_row` immediately before voting ready.
//! 4. **Zero-cost continuation:** once Chunk 0 commits, `CpWorldRelay` records
//!    `[0..prompt_end)` across the CP group so all subsequent chunks run with
//!    `0 ms` P2P overhead using `#2575` continuity + multi-chunk CP Engram
//!    lookahead.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use anyhow::{Context, Result};

use super::*;
use crate::dual_mode::rebalance::{
    execute_wide_rebalance_p2p, plan_digest_deduped_lane_pages, DigestDedupMode,
    ResolvedMigrationTransfer, WideRebalanceTransferReport,
};
use crate::dual_mode::transfer::{CudaPeerBackend, PeerCopyBackend, PeerMemoryTable};
use crate::prefix_cache::CacheSalt;
use crate::rank_group::cp_prefill::{
    CpOwnerChunk, CpWarmPrefixHydration, SUPER_PCIE_GEN4_PEER_GB_S,
};
use crate::session_cache::{BlockChain, BlockDigest};

/// Minimum remaining uncached prefill tokens required to amortize warm-prefix
/// BAR1 P2P hydration on `DP2-CP2` (`1` helper).
pub(super) const CP_WARM_MIN_REMAINING_CP2_TOKENS: usize = 8_192;
/// Minimum remaining uncached prefill tokens required to amortize warm-prefix
/// BAR1 P2P hydration on `CP4-EP4` (`3` helpers). `8,192` matches the active-
/// decode ITL-capped `cp4_prefill8192` chunk and unlocks `8k..16k` warm swarm
/// turns (`+8.83M` tokens / `27.7% -> 47.3%` of fleet uncached prefill), while
/// [`cp_warm_prefix_passes_roi`] strictly enforces `>= 5×` net compute savings
/// over worst-case 3-helper PCIe Gen4 P2P fanout.
pub(super) const CP_WARM_MIN_REMAINING_CP4_TOKENS: usize = 8_192;
/// Maximum warm prefix length (`1M` tokens) eligible for one-shot Wide CP
/// helper hydration, matching the 1M-context serving envelope. The PCIe ROI
/// gate below remains authoritative for whether a given prefix/suffix pair is
/// worth hydrating; this ceiling only bounds a single transfer and the helper
/// KV lease footprint.
pub(super) const CP_WARM_MAX_PREFIX_TOKENS: usize = 1 << 20;
/// Per-helper page ceiling advertised to the CP owner for warm-prefix
/// hydration: one full [`CP_WARM_MAX_PREFIX_TOKENS`] prefix plus the largest
/// offered chunk.
#[must_use]
pub(super) fn cp_warm_max_hydration_pages(page_tokens: usize, max_tokens: usize) -> usize {
    CP_WARM_MAX_PREFIX_TOKENS
        .saturating_add(max_tokens)
        .div_ceil(page_tokens.max(1))
}
/// Fixed host + kernel overhead (µs) for owner `snapshot*` + helper `restore*`
/// + stream synchronization.
const CP_WARM_FIXED_OVERHEAD_US: f64 = 300.0;
/// Minimum net speedup ROI ratio (`estimated_cp_savings_us / p2p_us >= 5.0`).
const CP_WARM_MIN_ROI_FACTOR: f64 = 5.0;
/// Conservative lower-bound long-context compute savings (µs/token) on 4× RTX
/// PRO 6000 Blackwell (`CP4`: ~70% off ~30 µs/tok -> 20 µs/tok; `CP2`: ~45% ->
/// 12 µs/tok).
const CP4_SAVINGS_US_PER_TOK: f64 = 20.0;
const CP2_SAVINGS_US_PER_TOK: f64 = 12.0;

/// Pure breakeven gate verifying that hydrating `prefix_tokens` onto
/// `cp_group - 1` helper GPUs over `28.1 GB/s` PCIe Gen4 P2P delivers at least
/// `5×` net compute savings across `remaining_tokens`.
#[must_use]
pub(super) fn cp_warm_prefix_passes_roi(
    prefix_tokens: usize,
    remaining_tokens: usize,
    cp_group: usize,
    page_tokens: usize,
    kv_page_bytes: usize,
    state_row_bytes: usize,
) -> bool {
    if prefix_tokens == 0
        || prefix_tokens > CP_WARM_MAX_PREFIX_TOKENS
        || page_tokens == 0
        || kv_page_bytes == 0
        || state_row_bytes == 0
    {
        return false;
    }
    let (min_remaining, savings_per_tok) = match cp_group {
        4 => (CP_WARM_MIN_REMAINING_CP4_TOKENS, CP4_SAVINGS_US_PER_TOK),
        2 => (CP_WARM_MIN_REMAINING_CP2_TOKENS, CP2_SAVINGS_US_PER_TOK),
        _ => return false,
    };
    if remaining_tokens < min_remaining {
        return false;
    }
    let prefix_pages = prefix_tokens.div_ceil(page_tokens);
    let helpers = cp_group - 1;
    let per_helper_bytes =
        (prefix_pages as f64) * (kv_page_bytes as f64) + (state_row_bytes as f64);
    let owner_egress_bytes = per_helper_bytes * (helpers as f64);
    let p2p_us =
        owner_egress_bytes / (SUPER_PCIE_GEN4_PEER_GB_S * 1_000.0) + CP_WARM_FIXED_OVERHEAD_US;
    let estimated_savings_us = (remaining_tokens as f64) * savings_per_tok;
    p2p_us * CP_WARM_MIN_ROI_FACTOR <= estimated_savings_us
}

/// Return the live `PeerMemoryTable` iff this rank has every prerequisite for
/// warm-prefix Wide CP BAR1 P2P hydration: an active `DualModeEpochState`, a
/// validated world-sized `PeerMemoryTable`, a CUDA session (or mock test
/// backend), and declared `snapshot*` + `restore*` graphs.
pub(super) fn serving_warm_cp_memory(
    serving: &Serving,
    world: &RankWorld,
    dual_epoch: Option<&dual_mode_step::DualModeEpochState>,
) -> Option<Arc<PeerMemoryTable>> {
    let _epoch = dual_epoch?;
    let dm = world.dual_mode()?;
    let memory = dm.peer_memory_table()?;
    if memory.world_size() != world.degree()
        || memory.total_page_bytes() == 0
        || memory.state_row_bytes() == 0
    {
        return None;
    }
    #[cfg(test)]
    let has_backend = serving.s.session.is_some() || dm.test_backend().is_some();
    #[cfg(not(test))]
    let has_backend = serving.s.session.is_some();
    if !has_backend {
        return None;
    }
    if serving.rank_local_snapshot_graph_name().is_none()
        || crate::contract_stage::restore_graph_name(&serving.contracts.model).is_none()
    {
        return None;
    }
    Some(memory)
}

/// Return `true` iff any slot backing `lane`'s warm prefix (`lane.slot`,
/// `lane.resume.prefix_slot`, `lane.early_prefix_slot`, or
/// `lane.resume.snapshot_slot`) still has an unsettled async Host-VMM -> VRAM
/// promotion event on `vmm_runtime`.
///
/// Mirrors `#2578`'s fail-closed BAR1 P2P DMA fence so sibling ranks never read
/// VRAM pages before `vmm_copy_stream`'s promotion event completes.
#[inline]
fn warm_cp_lane_has_unsettled_vmm_promotion(
    vmm_runtime: Option<&crate::session::vmm_controller::VmmTierRuntime>,
    lane: &Live,
) -> bool {
    let Some(rt) = vmm_runtime else {
        return false;
    };
    let mut is_unsettled = |slot: i64| slot >= 0 && rt.is_slot_promotion_unsettled(slot);
    is_unsettled(lane.slot)
        || is_unsettled(lane.resume.prefix_slot)
        || lane.early_prefix_slot.is_some_and(&mut is_unsettled)
        || is_unsettled(lane.resume.snapshot_slot)
}

/// Return `Some(prefix_pages)` iff warm owner `lane` at `rep.prompt_start > 0`
/// is eligible for BAR1 P2P Wide CP hydration onto `cp_group` ranks.
///
/// Fails closed if the boundary was previously refused (`warm_cp_refused`), if
/// `lane` already generated output, if any prefix page is missing or resides on
/// Host-NUMA VMM (`>= vram_limit`), if any backing slot has an unsettled async
/// VMM promotion, or if the PCIe P2P ROI gate rejects.
#[allow(clippy::too_many_arguments)]
pub(super) fn can_owner_warm_hydrate_cp_lane(
    serving: &Serving,
    memory: &PeerMemoryTable,
    lane: &Live,
    rep: &crate::contract_stage::Report,
    cp_group: usize,
    remaining_tokens: usize,
    warm_cp_refused: &BTreeSet<(u64, usize)>,
) -> Option<usize> {
    let vmm_runtime = serving
        .s
        .session
        .as_ref()
        .and_then(|s| s.vmm_runtime.as_ref());
    can_owner_warm_hydrate_cp_lane_with_vmm(
        serving,
        vmm_runtime,
        memory,
        lane,
        rep,
        cp_group,
        remaining_tokens,
        warm_cp_refused,
    )
}

#[allow(clippy::too_many_arguments)]
fn can_owner_warm_hydrate_cp_lane_with_vmm(
    serving: &Serving,
    vmm_runtime: Option<&crate::session::vmm_controller::VmmTierRuntime>,
    memory: &PeerMemoryTable,
    lane: &Live,
    rep: &crate::contract_stage::Report,
    cp_group: usize,
    remaining_tokens: usize,
    warm_cp_refused: &BTreeSet<(u64, usize)>,
) -> Option<usize> {
    let prompt_start = rep.prompt_start;
    if prompt_start == 0
        || lane.generated != 0
        || warm_cp_refused.contains(&(lane.lane_uid, prompt_start))
        || warm_cp_lane_has_unsettled_vmm_promotion(vmm_runtime, lane)
    {
        return None;
    }
    let page_tokens = serving.page_tokens.max(1);
    if !cp_warm_prefix_passes_roi(
        prompt_start,
        remaining_tokens,
        cp_group,
        page_tokens,
        memory.total_page_bytes(),
        memory.state_row_bytes(),
    ) {
        return None;
    }
    let prefix_pages = prompt_start.div_ceil(page_tokens);
    if lane.pages.len() < prefix_pages {
        return None;
    }
    let vram_limit = serving.vmm_vram_page_limit();
    let all_vram = lane.pages[..prefix_pages].iter().all(|&p| {
        u32::try_from(p)
            .ok()
            .is_some_and(|pid| vram_limit.is_none_or(|limit| pid < limit))
    });
    if !all_vram {
        return None;
    }
    Some(prefix_pages)
}

/// Temporary transfer snapshot row held across warm-prefix Wide CP BAR1 P2P
/// hydration, distinguishing a regular hot-ring reservation (released from
/// `reserved_snapshots`) from a borrowed carved overflow `transfer_row`
/// (returned via `overflow_release_scratch` without disturbing its permanent
/// boot-time reservation in `reserved_snapshots`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WarmCpTxRow {
    row: usize,
    borrowed_overflow_scratch: Option<i64>,
}

impl WarmCpTxRow {
    pub(super) fn release(self, serving: &mut Serving) {
        if self.borrowed_overflow_scratch.is_some() {
            serving.release_wide_rebalance_transfer_rows(&[], self.borrowed_overflow_scratch);
        } else {
            serving.release_wide_rebalance_transfer_rows(&[self.row], None);
        }
    }
}

/// Owner-side preparation for warm-prefix Wide CP hydration:
/// 1. Reserves one conflict-free temporary transfer snapshot row on `serving`
///    (falling back to borrowing the idle carved overflow `transfer_row` when
///    all hot snapshot ring rows are pinned under high concurrency).
/// 2. Seals `lives[lane_idx]`'s live continuation state (SWA, Engram history,
///    and any partial tail page) via fail-closed `execute_rank_local_snapshot`
///    (`sync_stream_watched` also establishes cross-rank GPU ordering behind
///    any prior same-rank VMM promotion fenced on `serving.stream`).
/// 3. Computes whole-block `BlockDigest`s for `[0..prompt_start)` so helpers
///    can deduplicate locally resident prefix pages via GDDR7 D2D.
///
/// On `Ok((hydration, tx_row))`, the caller MUST hold `tx_row` reserved across
/// `vote_group_ready` (so all helper BAR1 P2P reads finish before reuse) and
/// release it unconditionally on every clean exit path via `tx_row.release(serving)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn seal_owner_warm_cp_prefix(
    serving: &mut Serving,
    lives: &[Live],
    lane_idx: usize,
    prompt_start: usize,
    eos_count: usize,
    memory: &PeerMemoryTable,
    dm_epoch: &mut dual_mode_step::DualModeEpochState,
) -> Result<(CpWarmPrefixHydration, WarmCpTxRow)> {
    let page_tokens = serving.page_tokens.max(1);
    let prefix_pages = prompt_start.div_ceil(page_tokens);
    let (
        slot,
        state_slot,
        generation,
        cache_salt,
        src_pages_i32,
        src_pages_u32,
        sampling,
        budget,
        ids,
    ) = {
        let lane = lives
            .get(lane_idx)
            .context("warm CP owner lane index out of range")?;
        let vmm_runtime = serving
            .s
            .session
            .as_ref()
            .and_then(|s| s.vmm_runtime.as_ref());
        anyhow::ensure!(
            !warm_cp_lane_has_unsettled_vmm_promotion(vmm_runtime, lane),
            "warm CP owner lane {} has an unsettled VMM promotion (slot={}, prefix_slot={})",
            lane.lane_uid,
            lane.slot,
            lane.resume.prefix_slot
        );
        anyhow::ensure!(
            lane.pages.len() >= prefix_pages,
            "warm CP owner lane {} has {} pages < required {prefix_pages}",
            lane.lane_uid,
            lane.pages.len()
        );
        let vram_limit = serving.vmm_vram_page_limit();
        let mut src_u32 = Vec::with_capacity(prefix_pages);
        for &p in &lane.pages[..prefix_pages] {
            let pid = u32::try_from(p)
                .map_err(|_| anyhow::anyhow!("warm CP owner negative page id {p}"))?;
            if let Some(limit) = vram_limit {
                anyhow::ensure!(
                    pid < limit,
                    "warm CP owner page {pid} resides on Host-NUMA VMM (>= {limit})"
                );
            }
            src_u32.push(pid);
        }
        (
            lane.slot,
            lane.state_slot,
            lane.resume.generation,
            lane.cache_salt,
            lane.pages[..prefix_pages].to_vec(),
            src_u32,
            lane.sampling.clone(),
            lane.budget,
            Arc::clone(&lane.ids),
        )
    };
    let src_slot =
        usize::try_from(slot).map_err(|_| anyhow::anyhow!("warm CP owner negative slot {slot}"))?;
    let state_pool_rows = memory.rank_memory(serving.rank).map(|m| m.state_pool.rows);
    let mut reserved_tx_rows = Vec::with_capacity(1);
    let mut borrowed_overflow_scratch = None;
    let src_tx_snap_row = serving.alloc_wide_rebalance_transfer_snapshot_row(
        lives,
        dm_epoch,
        &[],
        state_pool_rows,
        &mut reserved_tx_rows,
        &mut borrowed_overflow_scratch,
    )?;
    let tx_row = WarmCpTxRow {
        row: src_tx_snap_row,
        borrowed_overflow_scratch,
    };

    if let Err(err) = serving.execute_rank_local_snapshot(
        slot,
        state_slot,
        src_tx_snap_row as i64,
        generation,
        prompt_start,
        0,
        &src_pages_i32,
        &sampling,
        budget,
        eos_count,
    ) {
        tx_row.release(serving);
        return Err(err);
    }

    let whole_blocks = prompt_start / page_tokens;
    let block_digests = if whole_blocks > 0 {
        let whole_tokens = whole_blocks.saturating_mul(page_tokens).min(ids.len());
        let domain = CacheSalt::dual_mode_domain(cache_salt);
        BlockChain::new(page_tokens, domain, &ids[..whole_tokens])
            .hashes()
            .to_vec()
    } else {
        Vec::new()
    };

    Ok((
        CpWarmPrefixHydration {
            src_rank: serving.rank,
            src_slot,
            src_tx_snap_row,
            src_pages: src_pages_u32,
            block_digests,
        },
        tx_row,
    ))
}

/// Resolve helper-local VRAM pages matching `whole_block_digests` from the
/// refreshed `dm_epoch.digests` (`SessionCache`) and `peer_block_cache`,
/// strictly excluding newly leased destination pages and Host-NUMA VMM pages.
/// Local GDDR7 D2D copies execute on this rank's own compute stream
/// (`serving.stream`), which is already `cuStreamWaitEvent`-ordered behind any
/// same-rank async VMM promotion.
fn resolve_helper_local_vram_dedup_pages(
    serving: &Serving,
    digests: &mut crate::dual_mode::digest_cache::DualModeDigestCache,
    whole_block_digests: &[BlockDigest],
    dst_leased_pages: &BTreeSet<u32>,
) -> BTreeMap<BlockDigest, u32> {
    if whole_block_digests.is_empty() {
        return BTreeMap::new();
    }
    let vram_limit = serving.vmm_vram_page_limit();
    let page_tokens = serving.page_tokens.max(1);
    digests.sync_vmm_tier_state(vram_limit, serving.vmm_migration_epoch());
    digests.refresh_cached_with_peer(&serving.cached, &serving.peer_block_cache, page_tokens);
    let is_vram_usable =
        |p: &u32| !dst_leased_pages.contains(p) && vram_limit.is_none_or(|limit| *p < limit);
    let mut out = BTreeMap::new();
    for &d in whole_block_digests {
        if out.contains_key(&d) {
            continue;
        }
        let pid = digests
            .lookup_cached_block_page(d)
            .filter(is_vram_usable)
            .or_else(|| {
                serving
                    .peer_block_cache
                    .lookup_page(d)
                    .filter(is_vram_usable)
            });
        if let Some(pid) = pid {
            out.insert(d, pid);
        }
    }
    out
}

/// Helper-side BAR1 P2P + local GDDR7 D2D dedup + `restore*` hydration for a
/// warm owner chunk (`prompt_start > 0`).
///
/// Unconditionally releases its temporary `dst_tx_snap_row` before returning
/// (on both `Ok` and `Err`).
/// Failure returned by [`hydrate_helper_warm_cp_prefix`], distinguishing
/// normal recoverable rollback (`dma_unsynced == false`) from a failed async
/// DMA stream drain where destination buffers (`dst_tx_snap_row`, KV pages)
/// and owner `src_tx_snap_row` MUST stay withheld fail-closed (`dma_unsynced == true`).
#[derive(Debug)]
pub(super) struct WarmCpHydrationError {
    pub(super) err: anyhow::Error,
    pub(super) dma_unsynced: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hydrate_helper_warm_cp_prefix(
    serving: &mut Serving,
    lives: &[Live],
    memory: &PeerMemoryTable,
    dm_epoch: &mut dual_mode_step::DualModeEpochState,
    slot: i64,
    state_slot: i64,
    generation: i64,
    staging_pages: &[i32],
    chunk: &CpOwnerChunk,
    warm: &CpWarmPrefixHydration,
) -> std::result::Result<WideRebalanceTransferReport, WarmCpHydrationError> {
    #[cfg(test)]
    {
        let mock = dm_epoch.dual_mode.test_backend();
        hydrate_helper_warm_cp_prefix_with_backend(
            serving,
            lives,
            memory,
            dm_epoch,
            slot,
            state_slot,
            generation,
            staging_pages,
            chunk,
            warm,
            mock.as_deref(),
        )
    }
    #[cfg(not(test))]
    {
        hydrate_helper_warm_cp_prefix_with_backend::<CudaPeerBackend<'_>>(
            serving,
            lives,
            memory,
            dm_epoch,
            slot,
            state_slot,
            generation,
            staging_pages,
            chunk,
            warm,
            None,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn hydrate_helper_warm_cp_prefix_with_backend<B: PeerCopyBackend>(
    serving: &mut Serving,
    lives: &[Live],
    memory: &PeerMemoryTable,
    dm_epoch: &mut dual_mode_step::DualModeEpochState,
    slot: i64,
    state_slot: i64,
    generation: i64,
    staging_pages: &[i32],
    chunk: &CpOwnerChunk,
    warm: &CpWarmPrefixHydration,
    test_backend: Option<&B>,
) -> std::result::Result<WideRebalanceTransferReport, WarmCpHydrationError> {
    let recoverable = |err: anyhow::Error| WarmCpHydrationError {
        err,
        dma_unsynced: false,
    };
    let page_tokens = serving.page_tokens.max(1);
    let prefix_pages = chunk.prompt_start.div_ceil(page_tokens);
    if warm.src_pages.len() != prefix_pages || staging_pages.len() < prefix_pages {
        return Err(recoverable(anyhow::anyhow!(
            "warm CP helper prefix page mismatch: src={} staging={} expected={prefix_pages}",
            warm.src_pages.len(),
            staging_pages.len()
        )));
    }
    if warm.src_rank == serving.rank {
        return Err(recoverable(anyhow::anyhow!(
            "warm CP helper rank {} cannot hydrate from itself",
            serving.rank
        )));
    }
    let dst_slot = usize::try_from(slot)
        .map_err(|_| recoverable(anyhow::anyhow!("warm CP helper negative slot {slot}")))?;
    let mut dst_all_u32 = Vec::with_capacity(staging_pages.len());
    for &p in staging_pages {
        dst_all_u32.push(u32::try_from(p).map_err(|_| {
            recoverable(anyhow::anyhow!("warm CP helper negative staging page {p}"))
        })?);
    }
    let dst_prefix_u32 = &dst_all_u32[..prefix_pages];
    let state_pool_rows = memory.rank_memory(serving.rank).map(|m| m.state_pool.rows);
    let mut reserved_tx_rows = Vec::with_capacity(1);
    let mut borrowed_overflow_scratch = None;
    let dst_tx_snap_row = serving
        .alloc_wide_rebalance_transfer_snapshot_row(
            lives,
            dm_epoch,
            &dst_all_u32,
            state_pool_rows,
            &mut reserved_tx_rows,
            &mut borrowed_overflow_scratch,
        )
        .map_err(recoverable)?;
    let dst_tx = WarmCpTxRow {
        row: dst_tx_snap_row,
        borrowed_overflow_scratch,
    };

    // Track whether async `cuMemcpyPeerAsync` / `cuMemcpyDtoDAsync` copies have
    // been enqueued onto `serving.stream` without a subsequent `stream_sync`.
    // Cleared only after `execute_rank_local_restore_with_prompt` returns `Ok`
    // (which unconditionally syncs `serving.stream`).
    let mut stream_needs_drain = false;
    let res = (|| -> Result<WideRebalanceTransferReport> {
        let dst_leased_set: BTreeSet<u32> = dst_all_u32.iter().copied().collect();
        let dst_resident_pages = resolve_helper_local_vram_dedup_pages(
            serving,
            &mut dm_epoch.digests,
            &warm.block_digests,
            &dst_leased_set,
        );
        let page_plan = plan_digest_deduped_lane_pages(
            chunk.lane_uid,
            warm.src_rank,
            serving.rank,
            &warm.src_pages,
            &warm.block_digests,
            dst_prefix_u32,
            &dst_resident_pages,
            DigestDedupMode::LocalD2dIntoLease,
        )?;
        let tx = ResolvedMigrationTransfer {
            lane_id: chunk.lane_uid,
            src_rank: warm.src_rank,
            src_slot: warm.src_slot,
            dst_rank: serving.rank,
            dst_slot,
            src_tx_snap_row: warm.src_tx_snap_row,
            dst_tx_snap_row,
            penalties_active: false,
            page_plan,
        };
        let report = if let Some(mock) = test_backend {
            stream_needs_drain = true;
            execute_wide_rebalance_p2p(serving.rank, &[tx], memory, serving.stream, mock)?
        } else if serving.s.session.is_some() {
            stream_needs_drain = true;
            let backend = CudaPeerBackend::new(serving.rank, &serving.s.cuda);
            execute_wide_rebalance_p2p(serving.rank, &[tx], memory, serving.stream, &backend)?
        } else {
            anyhow::bail!("warm CP helper has neither CUDA session nor test PeerCopyBackend");
        };

        // Helpers never sample (`sample: false`, non-terminal CP chunks only),
        // so pass `&[]` via `execute_rank_local_restore` to skip building a
        // full-vocab `PromptHistogram` over the warm prefix on CPU.
        serving.execute_rank_local_restore(
            slot,
            state_slot,
            dst_tx_snap_row as i64,
            generation,
            chunk.prompt_start,
            &staging_pages[..prefix_pages],
            &chunk.sampling,
            chunk.budget,
            None,
            chunk.eos_count,
            true,
        )?;
        stream_needs_drain = false;
        Ok(report)
    })();

    match res {
        Ok(report) => {
            dst_tx.release(serving);
            Ok(report)
        }
        Err(err) => {
            if stream_needs_drain {
                // Drain every enqueued async BAR1 P2P / local D2D copy on `serving.stream`
                // BEFORE releasing `dst_tx_snap_row`, returning destination KV pages to
                // `kv_pool`, or voting `ready = false` (which lets the owner release
                // `src_tx_snap_row`).
                let drain_res = if let Some(mock) = test_backend {
                    mock.stream_sync(serving.rank, serving.stream)
                } else if serving.s.session.is_some() {
                    if crate::serve::shutdown::requested() {
                        Err(anyhow::anyhow!(
                            "shutdown requested while warm-CP async DMA was in flight on stream"
                        ))
                    } else {
                        CudaPeerBackend::new(serving.rank, &serving.s.cuda)
                            .stream_sync(serving.rank, serving.stream)
                    }
                } else {
                    Ok(())
                };
                if let Err(sync_err) = drain_res {
                    // Fail-closed: withhold `dst_tx_snap_row` permanently and mark the
                    // context dead so neither helper nor owner can reuse DMA buffers
                    // while async GPU transfers may still be running.
                    serving.context_dead = true;
                    serving.abandoned_launch = true;
                    let err = err.context(format!(
                        "warm CP helper stream_sync drain failed (buffers withheld fail-closed): {sync_err:#}"
                    ));
                    return Err(WarmCpHydrationError {
                        err,
                        dma_unsynced: true,
                    });
                }
                if test_backend.is_some() || serving.s.session.is_some() {
                    serving.note_overflow_stream_synced();
                }
            }
            dst_tx.release(serving);
            Err(recoverable(err))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::*;
    use crate::dual_mode::live::NarrowGraphMenu;
    use crate::dual_mode::transfer::test_vram::MockVramPeerBackend;
    use crate::dual_mode::transfer::{PeerMemoryTable, PeerRankMemory, PeerRowPool};
    use crate::rank_group::cp_prefill::CpPrefillTopology;
    use crate::rank_group::DpEpRankStepReport;
    use crate::serve::dp_ep_wave::cp_wide_exec::WideCpHelperPool;
    use crate::serve::dp_ep_wave::dual_mode_step::DualModeEpochState;
    use crate::serve::sim4::sim::{sim_serving, SimConfig};
    use crate::serve::tests::{pair, pending_prefill_ladder, test_live};
    use crate::serve::NetConn;
    use crate::session::KvPlane;

    fn make_warm_cp_world_and_vram(
        world_size: usize,
        pool_pages: u64,
        state_rows: usize,
    ) -> (
        Arc<RankWorld>,
        Arc<PeerMemoryTable>,
        Arc<MockVramPeerBackend>,
    ) {
        let world =
            RankWorld::with_gate_timeout((0..world_size as i32).collect(), Duration::from_secs(5))
                .expect("world");
        let contract = ember_core::ParallelismContract::dp_ep(
            world_size,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpCodec::Mxfp8,
            ember_core::EpExpertLayout::Interleaved,
            false,
        )
        .expect("dp_ep")
        .with_dp_ep_narrow_lanes(8)
        .expect("dual-mode narrow cap")
        .with_cp_prefill(Some(
            ember_core::CpPrefillContract::new(16_384, &[2, 4], true).expect("cp"),
        ))
        .expect("with cp");
        world.install_parallelism(contract).expect("install");

        let ranks: Vec<PeerRankMemory> = (0..world_size)
            .map(|r| PeerRankMemory {
                rank: r,
                context: 0x1000 + r as u64,
                kv_planes: vec![
                    KvPlane::single_segment(0x1000_0000 * (r as u64 + 1), 128, pool_pages),
                    KvPlane::single_segment(0x2000_0000 * (r as u64 + 1), 64, pool_pages),
                ],
                state_pool: PeerRowPool {
                    base_va: 0x3000_0000 * (r as u64 + 1),
                    row_stride: 256,
                    rows: state_rows,
                },
                state_block_rows: 1,
                histogram_pool: None,
            })
            .collect();
        let dm = world.dual_mode().expect("dual mode");
        let mut installed = None;
        for mem in ranks {
            installed = dm
                .register_peer_memory(mem)
                .expect("register peer rank memory");
        }
        let table = installed.expect("peer memory table built");
        let backend = Arc::new(MockVramPeerBackend::from_memory(&table));
        dm.install_test_backend(Arc::clone(&backend));
        (world, table, backend)
    }

    fn seed_warm_cp_graphs(serving: &mut Serving) {
        let mk = |name: &str, kind: u64| ember_core::GraphContract {
            name: name.to_string(),
            kind,
            inputs: Vec::new(),
            draft_cursor_lag: None,
            pending_token: None,
            state_rows_per_request: 1,
        };
        serving.contracts.model.graphs = vec![
            mk("init1", crate::contract_stage::kind::INIT),
            mk("snapshot1", crate::contract_stage::kind::SNAPSHOT),
            mk("restore1", crate::contract_stage::kind::RESTORE),
            mk("prefill4096", crate::contract_stage::kind::PREFILL),
            mk(
                "terminal_prefill4096",
                crate::contract_stage::kind::TERMINAL_PREFILL,
            ),
            mk("cp2_prefill4096", crate::contract_stage::kind::PREFILL),
            mk("cp2_prefill8192", crate::contract_stage::kind::PREFILL),
            mk("cp4_prefill4096", crate::contract_stage::kind::PREFILL),
            mk("cp4_prefill8192", crate::contract_stage::kind::PREFILL),
            mk("cp4_prefill16384", crate::contract_stage::kind::PREFILL),
        ];
    }

    fn make_warm_lane(
        conn: std::net::TcpStream,
        uid: u64,
        slot: i64,
        prefix_tokens: usize,
        uncached_chunks_4k: usize,
        pages: Vec<i32>,
    ) -> Live {
        let total = prefix_tokens + uncached_chunks_4k * 4096;
        let mut lane = test_live(NetConn::new(conn));
        lane.lane_uid = uid;
        lane.slot = slot;
        lane.state_slot = 1 + slot;
        lane.resume.generation = 7;
        lane.resume.prefix_len = prefix_tokens;
        lane.ids = Arc::new((0..total as u32).map(|i| 10_000 + i).collect());
        lane.pages = pages;
        let mut st = pending_prefill_ladder(prefix_tokens, total);
        st.reports = (0..uncached_chunks_4k)
            .map(|i| {
                let is_last = i + 1 == uncached_chunks_4k;
                crate::contract_stage::Report {
                    graph: if is_last {
                        "terminal_prefill4096".to_string()
                    } else {
                        "prefill4096".to_string()
                    },
                    bytes: 0,
                    skipped: Vec::new(),
                    sample: is_last,
                    pending_input: false,
                    prompt_start: prefix_tokens + i * 4096,
                    prompt_end: prefix_tokens + (i + 1) * 4096,
                    frame: (i + 1) % 16,
                    sequence: (i + 1) as i64,
                    boundary: None,
                }
            })
            .collect();
        st.next = 0;
        lane.prefill = Some(Box::new(st));
        lane
    }

    #[test]
    fn warm_cp_roi_gate_accepts_high_roi_warm_turns_through_1m_and_rejects_short_or_oversize_prefixes(
    ) {
        // Real DSV4.1 Flash geometry: 128-tok pages, ~192 KB/page (~1.5 KB/tok), 3.04 MB state row.
        let pt = 128;
        let page_bytes = 192 * 1024;
        let state_bytes = 3 * 1024 * 1024;

        // 10k warm prefix + 16k uncached on CP4 (~148x ROI) -> PASS.
        assert!(cp_warm_prefix_passes_roi(
            10_240,
            16_384,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // 64k warm prefix + 16k uncached on CP4 (~29x ROI) -> PASS.
        assert!(cp_warm_prefix_passes_roi(
            65_536,
            16_384,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // 128k warm prefix + 16k uncached on CP4 (~15x ROI) -> PASS.
        assert!(cp_warm_prefix_passes_roi(
            131_072,
            16_384,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // 64k warm prefix + 8k uncached on CP2 (~25x ROI) -> PASS.
        assert!(cp_warm_prefix_passes_roi(
            65_536,
            8_192,
            2,
            pt,
            page_bytes,
            state_bytes
        ));

        // 10k warm prefix + 8k uncached on CP4 (~126x ROI) -> PASS.
        assert!(cp_warm_prefix_passes_roi(
            10_240,
            8_192,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // Tiny 4k uncached suffix -> FAIL (stay 1-GPU).
        assert!(!cp_warm_prefix_passes_roi(
            10_240,
            4_096,
            2,
            pt,
            page_bytes,
            state_bytes
        ));
        assert!(!cp_warm_prefix_passes_roi(
            10_240,
            4_096,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // 140k warm prefix + 32k uncached on CP4 (~28x ROI) -> PASS: the
        // former 128k ceiling must no longer lock warm DSH turns out.
        assert!(cp_warm_prefix_passes_roi(
            140_000,
            32_768,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // Full 1M prefix + 64k uncached on CP4 (~7.6x ROI) -> PASS.
        assert!(cp_warm_prefix_passes_roi(
            1_048_576,
            65_536,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // Same 1M prefix + 32k uncached on CP2 (~6.8x ROI) -> PASS.
        assert!(cp_warm_prefix_passes_roi(
            1_048_576,
            32_768,
            2,
            pt,
            page_bytes,
            state_bytes
        ));
        // 1M prefix with only an 8k suffix: inside the length ceiling, but the
        // PCIe ROI gate rejects the transfer (< 1x) and keeps the work 1-GPU.
        assert!(!cp_warm_prefix_passes_roi(
            1_048_576,
            8_192,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // Prefix above the 1M ceiling -> FAIL even with a long suffix.
        assert!(!cp_warm_prefix_passes_roi(
            1_048_577,
            262_144,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
        // Cold start (0 prefix) -> handled by cold path, not warm ROI.
        assert!(!cp_warm_prefix_passes_roi(
            0,
            32_768,
            4,
            pt,
            page_bytes,
            state_bytes
        ));
    }

    #[test]
    fn warm_cp_helper_page_ceiling_covers_full_1m_prefix_plus_chunk() {
        // Real DSV4.1 geometry: 128-token pages, 8k CP chunk -> 8,192 prefix
        // pages + 64 chunk pages. The old 128k ceiling advertised only 1,088.
        assert_eq!(cp_warm_max_hydration_pages(128, 8_192), 8_256);
        assert_eq!(cp_warm_max_hydration_pages(128, 4_096), 8_224);
        // Every offered chunk fits even at a one-token page and with 1M tokens.
        assert_eq!(cp_warm_max_hydration_pages(1, 1), 1_048_577);
    }

    #[test]
    fn owner_warm_hydrate_rejects_host_vmm_prefix_pages_and_refused_boundaries() {
        let (world, table, _backend) = make_warm_cp_world_and_vram(4, 256, 32);
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        seed_warm_cp_graphs(&mut serving);
        let pool = ember_core::PagePool::with_tiers(
            128,
            256,
            ember_core::KvHygiene::default(),
            ember_core::PageAllocPolicy::default(),
        );
        serving.kv_pool = Some(pool);

        let (_peer, conn) = pair();
        // 10,240-token prefix = 80 pages; pages 0..80 are strictly in VRAM (< 128).
        let vram_pages: Vec<i32> = (0..80).collect();
        let mut lane = make_warm_lane(conn, 501, 0, 10_240, 6, vram_pages);
        let mut refused = BTreeSet::new();
        assert_eq!(
            can_owner_warm_hydrate_cp_lane(
                &serving,
                &table,
                &lane,
                &lane.prefill.as_ref().unwrap().reports[0],
                4,
                20_480,
                &refused
            ),
            Some(80)
        );

        // Recording `(lane_uid, prompt_start)` in `warm_cp_refused` fails closed.
        refused.insert((501, 10_240));
        assert_eq!(
            can_owner_warm_hydrate_cp_lane(
                &serving,
                &table,
                &lane,
                &lane.prefill.as_ref().unwrap().reports[0],
                4,
                20_480,
                &refused
            ),
            None
        );
        refused.clear();

        // If any prefix page lives in Host-NUMA VMM (>= vram_capacity = 128), fail closed!
        lane.pages[79] = 128;
        assert_eq!(
            can_owner_warm_hydrate_cp_lane(
                &serving,
                &table,
                &lane,
                &lane.prefill.as_ref().unwrap().reports[0],
                4,
                20_480,
                &refused
            ),
            None
        );
    }

    #[test]
    fn four_rank_warm_prefix_cp4_hydrates_bit_exact_with_local_dedup_and_zero_p2p_on_chunk1() {
        let (world, table, backend) = make_warm_cp_world_and_vram(4, 512, 64);
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };

        // Prefix = 10,240 tokens (80 pages), uncached = 7 x 4,096 = 28,672 tokens
        // (Chunk 0 = cp4_prefill16384 [10240..26624), Chunk 1 = cp4_prefill8192 [26624..34816),
        //  tail = terminal_prefill4096 [34816..38912)).
        let prefix_tokens = 10_240usize;
        let prefix_pages = 80usize;
        let prefix_ids: Vec<u32> = (0..prefix_tokens as u32).map(|i| 10_000 + i).collect();

        // Populate Rank 0's VRAM pages 0..80 with unique per-(page, plane) byte patterns.
        let page_pattern = |page: usize, plane: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|i| ((page * 31 + plane * 97 + i * 13) & 0xFF) as u8)
                .collect()
        };
        for p in 0..prefix_pages {
            for (plane_idx, plane_len) in [(0usize, 128usize), (1usize, 64usize)] {
                let (va, ctx, bytes) = table
                    .kv_run_va(0, plane_idx, p as u32, 1)
                    .expect("r0 kv page va");
                assert_eq!(bytes, plane_len);
                backend.write_bytes(ctx, va, &page_pattern(p, plane_idx, plane_len));
            }
        }
        // Pre-seed Rank 1's local `SessionCache` with the first 40 prefix pages (pages 0..40)
        // holding identical bytes -> Rank 1 must deduplicate 40/80 pages via local GDDR7 D2D!
        for p in 0..40usize {
            for (plane_idx, plane_len) in [(0usize, 128usize), (1usize, 64usize)] {
                let (va, ctx, _) = table
                    .kv_run_va(1, plane_idx, p as u32, 1)
                    .expect("r1 cached kv va");
                backend.write_bytes(ctx, va, &page_pattern(p, plane_idx, plane_len));
            }
        }
        // Seed Rank 0's snapshot transfer row pattern (any snapshot ring row in 33..64).
        let snap_pattern: Vec<u8> = (0..256usize)
            .map(|i| ((i * 7 + 0x5A) & 0xFF) as u8)
            .collect();
        for row in 33..64usize {
            let (va, ctx, len) = table.state_row_va(0, row).expect("r0 state row");
            assert_eq!(len, 256);
            backend.write_bytes(ctx, va, &snap_pattern);
        }

        let peer_copies_before = backend.peer_copy_count();
        let outcomes: Vec<(Vec<String>, usize, usize, usize, usize)> = std::thread::scope(
            |scope| {
                let mut handles = Vec::new();
                for rank in 0..4usize {
                    let world_r = Arc::clone(&world);
                    let cfg_r = cfg.clone();
                    let table_r = Arc::clone(&table);
                    let backend_r = Arc::clone(&backend);
                    let prefix_ids_r = prefix_ids.clone();
                    let snap_pat_r = snap_pattern.clone();
                    handles.push(scope.spawn(move || {
                    let launches = Arc::new(Mutex::new(Vec::new()));
                    let hooks = crate::serve::sim4::Hooks {
                        world: Arc::clone(&world_r),
                        rank,
                        ordinal: 0,
                        launches: Arc::clone(&launches),
                        prefill_delay: Duration::ZERO,
                        decode_delay: Arc::new(|_| Duration::ZERO),
                        refuse_next_state: std::cell::Cell::new(false),
                        perturbation: None,
                        perturb_calls: std::cell::Cell::new(0),
                        perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    };
                    let mut final_free = 0usize;
                    let mut pool_cap = 0usize;
                    let mut reserved_after = 0usize;
                    let mut verified_pages = 0usize;
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        serving.slot_lo = 33;
                        serving.slot_hi = 63;
                        seed_warm_cp_graphs(&mut serving);
                        let pool = ember_core::PagePool::new(512);
                        pool_cap = pool.capacity();
                        serving.kv_pool = Some(pool.clone());
                        let mut dm_epoch = DualModeEpochState::new(
                            world_r.dual_mode_arc().expect("dm"),
                            NarrowGraphMenu::default(),
                        );
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut warm_refused = BTreeSet::new();
                        let mut lives: Vec<Live> = Vec::new();
                        let mut first_seen = crate::serve::dp_ep_wave::prefill_select::FastU64Map::default();
                        let mut _peers = Vec::new();

                        if rank == 0 {
                            let lease = pool.lease(prefix_pages).expect("owner prefix lease");
                            let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
                            let (peer, conn) = pair();
                            _peers.push(peer);
                            let mut lane = make_warm_lane(conn, 8800, 0, prefix_tokens, 7, pages);
                            lane.pool_lease = Some(lease);
                            lives.push(lane);
                            first_seen.insert(8800, 0);
                        } else if rank == 1 {
                            // Install 40-page resident cached prefix on Rank 1 for local D2D dedup!
                            let cached_lease = pool.lease(40).expect("r1 cached lease");
                            let cached_pages: Vec<i32> =
                                cached_lease.pages().iter().map(|&p| p as i32).collect();
                            serving.cached.push_back(crate::serve::CachedPrefix {
                                key: crate::prefix_cache::PackageIdentity::new(
                                    crate::prefix_cache::PrefixIdentity {
                                        tokens: prefix_ids_r[..40 * 128].into(),
                                        render: crate::prefix_cache::RenderIdentity {
                                            style: 0,
                                            thinking: false,
                                        },
                                        images: Vec::new(),
                                        page_tokens: 128,
                                    },
                                ),
                                slot: 60,
                                page_base: 0,
                                pages: cached_pages,
                                lease: Some(cached_lease),
                                stored_pages: 40,
                                page_count: 40,
                                snapshot_pages: 0..0,
                                in_use: false,
                                shared_readers: 0,
                                row_reuse_inflight: false,
                                poisoned: false,
                                host_origin: None,
                                writer: None,
                                seq: 1,
                                last_used: 1,
                                last_active_ms: 0,
                                arm: crate::prefix_cache::StateArm::Speculative,
                                chain: None,
                                link: None,
                            });
                        }

                        // Step 1: Warm CP4 `cp4_prefill16384` [10240..26624) -> BAR1 P2P + dedup!
                        // Step 2: Continuation CP4 `cp4_prefill8192` [26624..34816) -> 0 P2P!
                        for step in 1..=2u64 {
                            let mut report = DpEpRankStepReport::default();
                            report.generation = 1;
                            report.continuous = true;
                            let _ = serving.dp_ep_prefill_offers(
                                &lives,
                                &BTreeSet::new(),
                                &refused,
                                true,
                                8192,
                                &mut first_seen,
                                step,
                                &mut report,
                            );
                            serving.prepare_wide_cp_prefill_report(
                                &world_r,
                                Some(&dm_epoch),
                                &lives,
                                &refused,
                                &warm_refused,
                                &helpers,
                                &first_seen,
                                step,
                                step.saturating_sub(1),
                                &mut report,
                            );
                            let (decision, _) = world_r
                                .dp_ep_agree_step(rank, report)
                                .expect("agree warm CP step");
                            let cp_plan = decision
                                .cp_prefill
                                .as_deref()
                                .expect("warm CP4 must be elected");
                            assert_eq!(cp_plan.topology, CpPrefillTopology::Cp4AllRanks);
                            if step == 1 {
                                assert_eq!(cp_plan.graph, "cp4_prefill16384");
                            } else {
                                assert_eq!(cp_plan.graph, "cp4_prefill8192");
                            }
                            serving.launch_fingerprint = Some(decision.fingerprint);
                            serving.launch_gate_graph = None;
                            let ctx = PrefillSelectContext::continuous_with(&first_seen, step);
                            serving
                                .dp_ep_run_wide_cp_step(
                                    &world_r,
                                    Some(&mut dm_epoch),
                                    cp_plan,
                                    decision.world_step,
                                    &mut lives,
                                    &mut helpers,
                                    &mut refused,
                                    &mut warm_refused,
                                    ctx,
                                )
                                .expect("warm CP step succeeds");

                            assert!(
                                serving.reserved_snapshots.is_empty(),
                                "rank {rank} step {step} leaked tx_snap_row"
                            );

                            if step == 1 && rank > 0 {
                                // Verify all 80 hydrated prefix pages on helper match Rank 0 bit-for-bit!
                                let key = crate::rank_group::cp_prefill::CpHelperLeaseKey {
                                    owner_rank: 0,
                                    lane_uid: 8800,
                                };
                                let h_pages = helpers
                                    .mirror_pages_for_test(key)
                                    .expect("helper mirror pages");
                                assert_eq!(h_pages.len(), 80 + 128);
                                for (logical_p, &dst_pid) in h_pages[..prefix_pages].iter().enumerate() {
                                    for (plane_idx, plane_len) in [(0usize, 128usize), (1usize, 64usize)] {
                                        let (va, ctx_h, _) = table_r
                                            .kv_run_va(rank, plane_idx, dst_pid as u32, 1)
                                            .expect("helper kv va");
                                        let got = backend_r.read_bytes(ctx_h, va, plane_len);
                                        assert_eq!(
                                            got,
                                            page_pattern(logical_p, plane_idx, plane_len),
                                            "rank {rank} page {logical_p} plane {plane_idx} mismatch"
                                        );
                                    }
                                    verified_pages += 1;
                                }
                                // Verify transfer state row on helper received Rank 0's snapshot bytes!
                                let any_state_matched = (33..64usize).any(|row| {
                                    let (va, ctx_h, len) = table_r.state_row_va(rank, row).unwrap();
                                    backend_r.read_bytes(ctx_h, va, len) == snap_pat_r
                                });
                                assert!(
                                    any_state_matched,
                                    "rank {rank} must have received sealed snapshot state row via BAR1 P2P"
                                );
                            }
                        }

                        if rank == 0 {
                            let st = lives[0].prefill.as_ref().unwrap();
                            assert_eq!(st.next, 6, "6 x 4096 non-terminal rungs consumed via warm CP4");
                            assert_eq!(st.reports[st.next].graph, "terminal_prefill4096");
                        }
                        helpers.release_all(&mut serving, &world_r);
                        serving.cached.clear();
                        lives.clear();
                        reserved_after = serving.reserved_snapshots.len();
                        final_free = pool.free_pages();
                    });
                    let graphs: Vec<String> = launches
                        .lock()
                        .unwrap()
                        .iter()
                        .map(|r| r.2.clone())
                        .collect();
                    (graphs, final_free, pool_cap, reserved_after, verified_pages)
                }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("rank thread panicked"))
                    .collect()
            },
        );

        assert!(
            backend.peer_copy_count() > peer_copies_before,
            "BAR1 P2P copies must have executed during Step 1 warm hydration"
        );
        for (rank, (graphs, free_after, cap, reserved_after, verified_pages)) in
            outcomes.into_iter().enumerate()
        {
            assert_eq!(
                graphs,
                vec![
                    "cp4_prefill16384".to_string(),
                    "cp4_prefill8192".to_string()
                ],
                "rank {rank} lockstep warm CP4 launch sequence"
            );
            assert_eq!(free_after, cap, "rank {rank} leaked KV pages");
            assert_eq!(reserved_after, 0, "rank {rank} leaked tx_snap_row");
            if rank > 0 {
                assert_eq!(verified_pages, prefix_pages);
            }
        }
        let tel = world.dp_ep_step_telemetry();
        assert_eq!(tel.cp4_prefill_steps, 2);
        assert_eq!(tel.cp_prefill_tokens, 16_384 + 8_192);
    }

    #[test]
    fn warm_prefix_helper_failure_rolls_back_without_blacklisting_cold_cp_graphs() {
        let (world, _table, _backend) = make_warm_cp_world_and_vram(4, 512, 64);
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let prefix_tokens = 10_240usize;
        let prefix_pages = 80usize;
        let fp = crate::rank_group::dp_ep_step_fingerprint(
            6,
            1,
            "cp4_prefill16384",
            &[4096, 4096, 4096, 4096],
        );
        let plan = crate::rank_group::cp_prefill::CpWavePlan {
            topology: CpPrefillTopology::Cp4AllRanks,
            graph: "cp4_prefill16384".to_string(),
            cp_group_size: 4,
            capacity: 16_384,
            zigzag: true,
            per_rank_owner: vec![Some(0); 4],
            per_rank_cp_rank: vec![0, 1, 2, 3],
            per_rank_chunk_tokens: vec![16_384; 4],
            per_rank_local_tokens: vec![4096; 4],
        };

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let world_r = Arc::clone(&world);
                let cfg_r = cfg.clone();
                let plan_r = plan.clone();
                handles.push(scope.spawn(move || {
                    let launches = Arc::new(Mutex::new(Vec::new()));
                    let hooks = crate::serve::sim4::Hooks {
                        world: Arc::clone(&world_r),
                        rank,
                        ordinal: 0,
                        launches: Arc::clone(&launches),
                        prefill_delay: Duration::ZERO,
                        decode_delay: Arc::new(|_| Duration::ZERO),
                        refuse_next_state: std::cell::Cell::new(false),
                        perturbation: None,
                        perturb_calls: std::cell::Cell::new(0),
                        perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    };
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        serving.slot_lo = 33;
                        serving.slot_hi = 63;
                        seed_warm_cp_graphs(&mut serving);
                        // Rank 3 has only 32 pages (< 208 needed for 10k prefix + 16k chunk):
                        // warm hydration must fail closed and fall back to zero-live WITHOUT
                        // adding `cp4_prefill16384` to `refused_upcast`!
                        let cap = if rank == 3 { 32 } else { 512 };
                        let pool = ember_core::PagePool::new(cap);
                        serving.kv_pool = Some(pool.clone());
                        let mut dm_epoch = DualModeEpochState::new(
                            world_r.dual_mode_arc().expect("dm"),
                            NarrowGraphMenu::default(),
                        );
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut warm_refused = BTreeSet::new();
                        let mut lives = Vec::new();
                        let mut first_seen = crate::serve::dp_ep_wave::prefill_select::FastU64Map::default();
                        let mut _peer = None;
                        if rank == 0 {
                            let lease = pool.lease(prefix_pages).expect("owner lease");
                            let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
                            let (peer, conn) = pair();
                            _peer = Some(peer);
                            let mut lane = make_warm_lane(conn, 9900, 0, prefix_tokens, 6, pages);
                            lane.pool_lease = Some(lease);
                            lives.push(lane);
                            first_seen.insert(9900, 0);
                        }
                        serving.launch_fingerprint = Some(fp);
                        serving.launch_gate_graph = None;
                        let ctx = PrefillSelectContext::continuous_with(&first_seen, 1);
                        serving
                            .dp_ep_run_wide_cp_step(
                                &world_r,
                                Some(&mut dm_epoch),
                                &plan_r,
                                1,
                                &mut lives,
                                &mut helpers,
                                &mut refused,
                                &mut warm_refused,
                                ctx,
                            )
                            .expect("lockstep fallback succeeds");
                        assert!(
                            refused.is_empty(),
                            "rank {rank} warm hydration decline must NOT blacklist cold CP graphs in refused_upcast"
                        );
                        assert!(
                            serving.reserved_snapshots.is_empty(),
                            "rank {rank} must release tx_snap_row on rollback"
                        );
                        assert_eq!(helpers.active_lease_pages(), 0);
                        if rank == 0 {
                            assert!(
                                warm_refused.contains(&(9900, prefix_tokens)),
                                "owner must record refused warm boundary to avoid retry loops"
                            );
                            assert_eq!(lives[0].prefill.as_ref().unwrap().next, 0);
                        }
                        lives.clear();
                        assert_eq!(pool.free_pages(), cap, "zero KV pages leaked");
                    });
                }));
            }
            for h in handles {
                h.join().expect("rank thread panicked");
            }
        });
    }

    #[test]
    fn cp2_to_cp4_upjump_reuses_intact_pair_mirror_with_zero_p2p_while_hydrating_new_helpers() {
        let (world, table, backend) = make_warm_cp_world_and_vram(4, 512, 64);
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };

        let prefix_pages = 64usize; // 8,192 tokens
        let page_pattern = |logical_page: usize, plane: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|b| ((logical_page * 29 + plane * 19 + b) & 0xFF).wrapping_add(1) as u8)
                .collect()
        };
        // Seed owner Rank 0's KV pages 0..64 (`[0..8192)`) and snapshot ring rows
        // so Ranks 2 & 3 verify bit-exact BAR1 P2P hydration when Wave 2 upjumps
        // from `CP2` ({0, 1}) to `CP4` ({0, 1, 2, 3}).
        for p in 0..prefix_pages {
            for (plane_idx, plane_len) in [(0usize, 128usize), (1usize, 64usize)] {
                let (va, ctx, bytes) = table
                    .kv_run_va(0, plane_idx, p as u32, 1)
                    .expect("r0 kv va");
                assert_eq!(bytes, plane_len);
                backend.write_bytes(ctx, va, &page_pattern(p, plane_idx, plane_len));
            }
        }
        let snap_pattern: Vec<u8> = (0..256usize)
            .map(|i| ((i * 11 + 0xB7) & 0xFF) as u8)
            .collect();
        for row in 33..64usize {
            let (va, ctx, len) = table.state_row_va(0, row).expect("r0 state row");
            assert_eq!(len, 256);
            backend.write_bytes(ctx, va, &snap_pattern);
        }

        // Write a distinct sentinel into Rank 1's pages 0..64 so we prove Rank 1
        // reused its intact Wave-1 CP2 mirror in place with ZERO P2P overwrites!
        let r1_sentinel_plane0 = vec![0xAAu8; 128];
        for p in 0..prefix_pages {
            let (va, ctx, _) = table.kv_run_va(1, 0, p as u32, 1).expect("r1 kv va");
            backend.write_bytes(ctx, va, &r1_sentinel_plane0);
        }

        let peer_copies_before = backend.peer_copy_count();
        let r1_reused_in_place = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let r2_r3_verified = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for rank in 0..4usize {
                let world_r = Arc::clone(&world);
                let cfg_r = cfg.clone();
                let table_r = Arc::clone(&table);
                let backend_r = Arc::clone(&backend);
                let snap_pat_r = snap_pattern.clone();
                let r1_sentinel_r = r1_sentinel_plane0.clone();
                let r1_reused = Arc::clone(&r1_reused_in_place);
                let r2_r3_ok = Arc::clone(&r2_r3_verified);
                handles.push(scope.spawn(move || {
                    let launches = Arc::new(Mutex::new(Vec::new()));
                    let hooks = crate::serve::sim4::Hooks {
                        world: Arc::clone(&world_r),
                        rank,
                        ordinal: 0,
                        launches: Arc::clone(&launches),
                        prefill_delay: Duration::ZERO,
                        decode_delay: Arc::new(|_| Duration::ZERO),
                        refuse_next_state: std::cell::Cell::new(false),
                        perturbation: None,
                        perturb_calls: std::cell::Cell::new(0),
                        perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    };
                    crate::serve::sim4::with_hooks(hooks, || {
                        let mut serving = sim_serving(&cfg_r, rank, &world_r);
                        serving.begin_wave(1);
                        serving.slot_lo = 33;
                        serving.slot_hi = 63;
                        seed_warm_cp_graphs(&mut serving);
                        let pool = ember_core::PagePool::new(512);
                        serving.kv_pool = Some(pool.clone());
                        let mut dm_epoch = DualModeEpochState::new(
                            world_r.dual_mode_arc().expect("dm"),
                            NarrowGraphMenu::default(),
                        );
                        let mut helpers = WideCpHelperPool::default();
                        let mut refused = BTreeSet::new();
                        let mut warm_refused = BTreeSet::new();
                        let mut lives: Vec<Live> = Vec::new();
                        let mut first_seen = crate::serve::dp_ep_wave::prefill_select::FastU64Map::default();
                        let mut _peers = Vec::new();
                        let mut last_world_step = 0u64;
                        let mut r1_wave1_pages: Vec<i32> = Vec::new();

                        if rank == 0 {
                            // 40k cold prompt (`10 x 4096` = 9 non-terminal + 1 terminal).
                            let lease = pool.lease(320).expect("r0 lease");
                            let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
                            let (peer, conn) = pair();
                            _peers.push(peer);
                            let mut lane = make_warm_lane(conn, 7001, 0, 0, 10, pages);
                            lane.pool_lease = Some(lease);
                            lives.push(lane);
                            first_seen.insert(7001, 0);
                        } else if rank == 2 {
                            // 12k cold prompt (`3 x 4096`): forces 2-pair `DP2-CP2-EP4`
                            // on Wave 1 (`cp2_prefill8192`), then retires before Wave 2 so
                            // Ranks {2, 3} become idle and Wave 2 upjumps to `CP4`!
                            let lease = pool.lease(96).expect("r2 lease");
                            let pages: Vec<i32> = lease.pages().iter().map(|&p| p as i32).collect();
                            let (peer, conn) = pair();
                            _peers.push(peer);
                            let mut lane = make_warm_lane(conn, 7002, 0, 0, 3, pages);
                            lane.pool_lease = Some(lease);
                            lives.push(lane);
                            first_seen.insert(7002, 0);
                        }

                        let key0 = crate::rank_group::cp_prefill::CpHelperLeaseKey {
                            owner_rank: 0,
                            lane_uid: 7001,
                        };

                        for step in 1..=2u64 {
                            if step == 2 && rank == 2 {
                                lives.clear();
                            }
                            helpers.reconcile_and_prune(
                                &mut serving,
                                &world_r,
                                &lives,
                                last_world_step,
                            );
                            let mut report = DpEpRankStepReport::default();
                            report.generation = 1;
                            report.continuous = true;
                            let _ = serving.dp_ep_prefill_offers(
                                &lives,
                                &BTreeSet::new(),
                                &refused,
                                true,
                                8192,
                                &mut first_seen,
                                step,
                                &mut report,
                            );
                            serving.prepare_wide_cp_prefill_report(
                                &world_r,
                                Some(&dm_epoch),
                                &lives,
                                &refused,
                                &warm_refused,
                                &helpers,
                                &first_seen,
                                step,
                                last_world_step,
                                &mut report,
                            );
                            let (decision, _) = world_r
                                .dp_ep_agree_step(rank, report)
                                .expect("agree wave");
                            last_world_step = decision.world_step;
                            let cp_plan = decision
                                .cp_prefill
                                .as_deref()
                                .expect("expected CP wave");
                            if step == 1 {
                                assert_eq!(cp_plan.topology, CpPrefillTopology::Dp2Cp2Pairs);
                                assert_eq!(cp_plan.graph, "cp2_prefill8192");
                            } else {
                                assert_eq!(cp_plan.topology, CpPrefillTopology::Cp4AllRanks);
                                assert_eq!(cp_plan.graph, "cp4_prefill16384");
                            }
                            serving.launch_fingerprint = Some(decision.fingerprint);
                            serving.launch_gate_graph = None;
                            let ctx = PrefillSelectContext::continuous_with(&first_seen, step);
                            serving
                                .dp_ep_run_wide_cp_step(
                                    &world_r,
                                    Some(&mut dm_epoch),
                                    cp_plan,
                                    decision.world_step,
                                    &mut lives,
                                    &mut helpers,
                                    &mut refused,
                                    &mut warm_refused,
                                    ctx,
                                )
                                .expect("CP step succeeds");
                            assert!(serving.reserved_snapshots.is_empty());
                            assert!(refused.is_empty());
                            if step == 1 && rank == 1 {
                                r1_wave1_pages = helpers
                                    .mirror_pages_for_test(key0)
                                    .expect("r1 wave1 mirror")
                                    .to_vec();
                                assert_eq!(r1_wave1_pages.len(), prefix_pages);
                            }
                        }

                        if rank == 0 {
                            let pf = lives[0].prefill.as_ref().unwrap();
                            assert_eq!(pf.reports[pf.next].prompt_start, 24_576);
                        } else {
                            assert_eq!(
                                helpers.active_lease_pages(),
                                192,
                                "rank {rank} must mirror full [0..24576) = 192 pages after CP2->CP4 upjump"
                            );
                            let dst_pages = helpers
                                .mirror_pages_for_test(key0)
                                .expect("helper mirror pages");
                            if rank == 1 {
                                assert_eq!(
                                    &dst_pages[..prefix_pages],
                                    r1_wave1_pages.as_slice(),
                                    "Rank 1 must keep its exact Wave-1 page IDs in place"
                                );
                                for &pid in &dst_pages[..prefix_pages] {
                                    let (va, ctx_h, _) = table_r
                                        .kv_run_va(1, 0, pid as u32, 1)
                                        .expect("r1 kv va");
                                    assert_eq!(
                                        backend_r.read_bytes(ctx_h, va, 128),
                                        r1_sentinel_r,
                                        "Rank 1 prefix page {pid} must NOT be overwritten by BAR1 P2P"
                                    );
                                }
                                r1_reused.store(true, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                for (logical_p, &dst_pid) in
                                    dst_pages[..prefix_pages].iter().enumerate()
                                {
                                    for (plane_idx, plane_len) in
                                        [(0usize, 128usize), (1usize, 64usize)]
                                    {
                                        let (va, ctx_h, _) = table_r
                                            .kv_run_va(rank, plane_idx, dst_pid as u32, 1)
                                            .expect("helper kv va");
                                        assert_eq!(
                                            backend_r.read_bytes(ctx_h, va, plane_len),
                                            page_pattern(logical_p, plane_idx, plane_len),
                                            "rank {rank} hydrated prefix page {logical_p} plane {plane_idx} mismatch"
                                        );
                                    }
                                }
                                let any_state_matched = (33..64usize).any(|row| {
                                    let (va, ctx_h, len) = table_r.state_row_va(rank, row).unwrap();
                                    backend_r.read_bytes(ctx_h, va, len) == snap_pat_r
                                });
                                assert!(
                                    any_state_matched,
                                    "rank {rank} must receive sealed snapshot state row via BAR1 P2P"
                                );
                                r2_r3_ok.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                        helpers.release_all(&mut serving, &world_r);
                        lives.clear();
                        assert_eq!(pool.free_pages(), 512);
                    });
                }));
            }
            for h in handles {
                h.join().expect("rank thread clean");
            }
        });

        assert!(
            r1_reused_in_place.load(std::sync::atomic::Ordering::Relaxed),
            "Rank 1 must reuse its intact [0..8192) CP2 mirror in place with zero BAR1 P2P"
        );
        assert_eq!(
            r2_r3_verified.load(std::sync::atomic::Ordering::Relaxed),
            2,
            "Both Ranks 2 and 3 must hydrate [0..8192) bit-exact over BAR1 P2P on CP2->CP4 upjump"
        );
        // Exactly 2 helpers (Ranks 2 & 3) x (2 KV planes + 1 state row) = 6 coalesced P2P copies
        // (would be 9 if Rank 1 had redundantly re-hydrated!).
        assert_eq!(
            backend.peer_copy_count() - peer_copies_before,
            6,
            "BAR1 P2P must copy ONLY to Ranks 2 & 3 (6 ops), never already-mirrored Rank 1"
        );
    }

    /// Combined regression for real swarm warm turns (`99.9%` arrive while active
    /// decoders are parked on sibling GPUs):
    /// 1. `cp_warm_helper_vram_pages` deducts `decode_reserve` (`max(64, 4*D)`)
    ///    so tight helper ranks never starve active decoders.
    /// 2. With all 4 ranks holding active parked decoders on slot 0, Rank 0's
    ///    warm turn (`prompt_start = 10,240`, `remaining = 16,384`) elects
    ///    ITL-capped `cp4_prefill8192` on Wave 1 (hydrating `[0..10240)` over
    ///    BAR1 P2P onto disjoint slot 1), yields `decode1` on Wave 2 while
    ///    preserving all 3 hydrated helper mirrors, and runs Wave 3
    ///    `cp4_prefill8192` (`[18432..26624)`) with ZERO additional BAR1 P2P!
    #[test]
    fn warm_prefix_cp4_coexists_with_active_decoders_and_protects_decode_vram_reserve() {
        let (world, table, backend) = make_warm_cp_world_and_vram(4, 512, 64);
        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let prefix_tokens = 10_240usize;
        let prefix_pages = 80usize;
        let page_pattern = |logical_p: usize, plane: usize, len: usize| -> Vec<u8> {
            (0..len)
                .map(|b| (((logical_p * 37) ^ (plane * 73) ^ b) & 0xFF) as u8)
                .collect()
        };
        let snap_pattern = vec![0xD7u8; 256];

        // 1. Unit check: helper with active parked decoder deducts 64-page decode reserve
        //    from `cp_warm_helper_vram_pages`.
        {
            let mut srv = sim_serving(&cfg, 1, &world);
            seed_warm_cp_graphs(&mut srv);
            let pool = ember_core::PagePool::new(200);
            srv.kv_pool = Some(pool);
            let dm_epoch = DualModeEpochState::new(
                world.dual_mode_arc().expect("dm"),
                NarrowGraphMenu::default(),
            );
            let (_p, c) = pair();
            let mut dec = test_live(NetConn::new(c));
            dec.slot = 0;
            let helpers = WideCpHelperPool::default();
            let mut rep = DpEpRankStepReport::default();
            rep.generation = 1;
            rep.continuous = true;
            rep.decode_lanes = 1;
            srv.prepare_wide_cp_prefill_report(
                &world,
                Some(&dm_epoch),
                &[dec],
                &BTreeSet::new(),
                &BTreeSet::new(),
                &helpers,
                &crate::serve::dp_ep_wave::prefill_select::FastU64Map::default(),
                1,
                0,
                &mut rep,
            );
            assert!(rep.cp_prefill_enabled);
            assert_eq!(
                rep.cp_warm_helper_vram_pages,
                200 - 64,
                "warm helper VRAM capacity must deduct 64-page decode reserve"
            );
        }

        // 2. Full 4-rank lockstep warm CP4 + parked decoders on all 4 ranks.
        let p2p_after_wave1 = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let peer_copies_before = backend.peer_copy_count();
        let outcomes: Vec<(Vec<(DpEpStepKind, String)>, usize, usize)> =
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for rank in 0..4usize {
                    let world_r = Arc::clone(&world);
                    let cfg_r = cfg.clone();
                    let table_r = Arc::clone(&table);
                    let backend_r = Arc::clone(&backend);
                    let snap_pat_r = snap_pattern.clone();
                    let p2p_w1 = Arc::clone(&p2p_after_wave1);
                    handles.push(scope.spawn(move || {
                        let launches = Arc::new(Mutex::new(Vec::new()));
                        let hooks = crate::serve::sim4::Hooks {
                            world: Arc::clone(&world_r),
                            rank,
                            ordinal: 0,
                            launches: Arc::clone(&launches),
                            prefill_delay: Duration::ZERO,
                            decode_delay: Arc::new(|_| Duration::ZERO),
                            refuse_next_state: std::cell::Cell::new(false),
                            perturbation: None,
                            perturb_calls: std::cell::Cell::new(0),
                            perturb_fired: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                        };
                        let mut decisions = Vec::new();
                        let mut final_free = 0usize;
                        let mut pool_cap = 0usize;
                        crate::serve::sim4::with_hooks(hooks, || {
                            let mut serving = sim_serving(&cfg_r, rank, &world_r);
                            serving.begin_wave(1);
                            serving.slot_lo = 33;
                            serving.slot_hi = 63;
                            seed_warm_cp_graphs(&mut serving);
                            let pool = ember_core::PagePool::new(512);
                            pool_cap = pool.capacity();
                            serving.kv_pool = Some(pool.clone());
                            let mut dm_epoch = DualModeEpochState::new(
                                world_r.dual_mode_arc().expect("dm"),
                                NarrowGraphMenu::default(),
                            );
                            let mut helpers = WideCpHelperPool::default();
                            let mut refused = BTreeSet::new();
                            let mut warm_refused = BTreeSet::new();
                            let mut first_seen =
                                crate::serve::dp_ep_wave::prefill_select::FastU64Map::default();
                            let mut lives = Vec::new();
                            let mut _peers = Vec::new();

                            // Every rank holds a live parked decoder on slot 0.
                            let (dp, dc) = pair();
                            _peers.push(dp);
                            let mut dec_lane = test_live(NetConn::new(dc));
                            dec_lane.slot = 0;
                            lives.push(dec_lane);

                            if rank == 0 {
                                let lease = pool.lease(prefix_pages).expect("owner prefix lease");
                                let pages: Vec<i32> =
                                    lease.pages().iter().map(|&p| p as i32).collect();
                                for (logical_p, &phys) in pages.iter().enumerate() {
                                    for (plane_idx, plane_len) in
                                        [(0usize, 128usize), (1usize, 64usize)]
                                    {
                                        let (va, ctx_h, _) = table_r
                                            .kv_run_va(0, plane_idx, phys as u32, 1)
                                            .expect("r0 kv va");
                                        backend_r.write_bytes(
                                            ctx_h,
                                            va,
                                            &page_pattern(logical_p, plane_idx, plane_len),
                                        );
                                    }
                                }
                                let (s_va, s_ctx, s_len) =
                                    table_r.state_row_va(0, 35).expect("r0 state va");
                                assert_eq!(s_len, snap_pat_r.len());
                                backend_r.write_bytes(s_ctx, s_va, &snap_pat_r);

                                let (peer, conn) = pair();
                                _peers.push(peer);
                                // 4 non-terminal + 1 terminal 4096-token chunks (= 16,384 non-terminal uncached)
                                // starting at warm prefix 10,240.
                                let mut lane =
                                    make_warm_lane(conn, 7701, 1, prefix_tokens, 5, pages);
                                lane.resume.prefix_slot = 35;
                                lane.pool_lease = Some(lease);
                                lives.push(lane);
                                first_seen.insert(7701, 0);
                            }

                            let mut prefill_streak = 0usize;
                            let mut last_world_step = 0u64;
                            for step in 1..=3u64 {
                                helpers.reconcile_and_prune(
                                    &mut serving,
                                    &world_r,
                                    &lives,
                                    last_world_step,
                                );
                                let mut report = DpEpRankStepReport::default();
                                report.generation = 1;
                                report.continuous = true;
                                report.prefill_streak = prefill_streak;
                                report.decode_lanes = 1;
                                report.decode_tokens = 1;
                                report.decode_graph = Some("decode1".to_string());
                                let _ = serving.dp_ep_prefill_offers(
                                    &lives,
                                    &BTreeSet::new(),
                                    &refused,
                                    true,
                                    8192,
                                    &mut first_seen,
                                    step,
                                    &mut report,
                                );
                                serving.prepare_wide_cp_prefill_report(
                                    &world_r,
                                    Some(&dm_epoch),
                                    &lives,
                                    &refused,
                                    &warm_refused,
                                    &helpers,
                                    &first_seen,
                                    step,
                                    last_world_step,
                                    &mut report,
                                );
                                let (decision, _) =
                                    world_r.dp_ep_agree_step(rank, report).expect("agree wave");
                                last_world_step = decision.world_step;
                                decisions.push((decision.kind, decision.graph.clone()));
                                prefill_streak = decision.next_prefill_streak(prefill_streak);

                                if let Some(cp_plan) = decision.cp_prefill.as_deref() {
                                    assert_eq!(decision.hetero_parked_decode, 4);
                                    serving.launch_fingerprint = Some(decision.fingerprint);
                                    serving.launch_gate_graph = None;
                                    let ctx =
                                        PrefillSelectContext::continuous_with(&first_seen, step);
                                    serving
                                        .dp_ep_run_wide_cp_step(
                                            &world_r,
                                            Some(&mut dm_epoch),
                                            cp_plan,
                                            decision.world_step,
                                            &mut lives,
                                            &mut helpers,
                                            &mut refused,
                                            &mut warm_refused,
                                            ctx,
                                        )
                                        .expect("warm decode-coexisting CP step succeeds");
                                    assert!(refused.is_empty());
                                    if step == 1 && rank == 0 {
                                        p2p_w1.store(
                                            backend_r.peer_copy_count(),
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                    }
                                } else {
                                    helpers.reconcile_and_prune(
                                        &mut serving,
                                        &world_r,
                                        &lives,
                                        last_world_step,
                                    );
                                }
                                assert_eq!(lives[0].slot, 0);
                                assert!(lives[0].prefill.is_none());
                            }
                            if rank > 0 {
                                // 80 warm prefix + 64 wave-1 + 64 wave-3 = 208 pages mirrored on slot 1!
                                assert_eq!(helpers.active_lease_pages(), prefix_pages + 64 + 64);
                            }
                            helpers.release_all(&mut serving, &world_r);
                            lives.clear();
                            final_free = pool.free_pages();
                        });
                        (decisions, final_free, pool_cap)
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("rank thread clean"))
                    .collect()
            });

        let expected = vec![
            (DpEpStepKind::Prefill, "cp4_prefill8192".to_string()),
            (DpEpStepKind::Decode, "decode1".to_string()),
            (DpEpStepKind::Prefill, "cp4_prefill8192".to_string()),
        ];
        for (rank, (decisions, free_after, cap)) in outcomes.into_iter().enumerate() {
            assert_eq!(
                decisions, expected,
                "rank {rank} warm decode-coexisting wave sequence"
            );
            assert_eq!(free_after, cap, "rank {rank} leaked KV pages");
        }
        let w1_copies = p2p_after_wave1.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            w1_copies > peer_copies_before,
            "Wave 1 must hydrate warm prefix over BAR1 P2P"
        );
        assert_eq!(
            backend.peer_copy_count(),
            w1_copies,
            "Wave 3 continuation after interleaved decode1 must perform ZERO additional BAR1 P2P"
        );
    }

    #[test]
    fn warm_cp_owner_gate_fails_closed_while_vmm_promotion_is_unsettled() {
        use crate::session::vmm_controller::{VmmTierRuntime, VmmTierRuntimeConfig};
        use crate::session::vmm_migrate::tests::MockVmmBackend;
        use crate::session::vmm_tier::VmmPlaneDescriptor;
        use ember_core::{KvHygiene, PageAllocPolicy, PagePool, PageTier};

        let (world, memory, _) = make_warm_cp_world_and_vram(4, 256, 48);
        let pool = PagePool::with_tiers(128, 64, KvHygiene::Off, PageAllocPolicy::Buddy);
        let planes = vec![VmmPlaneDescriptor {
            name: "layer0.latent".to_string(),
            va: 0x1000_0000,
            page_bytes: 4096,
            total_pages: 192,
            pinned_in_vram: false,
            vmm_vram_bytes: 0,
            vmm_host_chunk_bytes: 0,
        }];
        let mut backend = MockVmmBackend::new(&planes);
        backend.auto_ready_events = false;
        let mut runtime = VmmTierRuntime::new_mock_with_events(
            planes,
            128,
            64,
            7,
            vec![700, 701],
            Some(&pool),
            VmmTierRuntimeConfig::default(),
        )
        .expect("mock vmm runtime");

        let mut lease = pool.lease_in_tier(PageTier::HostVmm, 2).unwrap();
        let (_, ev) = runtime
            .migrate_lease_async(&pool, &mut lease, &[0], PageTier::Vram, &mut backend)
            .expect("promote page");
        let ev = ev.expect("promotion event");
        runtime.note_latest_event_promoted_slots(&[35]);
        assert!(runtime.is_slot_promotion_unsettled(35));

        let cfg = SimConfig {
            official_contract: true,
            page_tokens: 128,
            ..Default::default()
        };
        let mut serving = sim_serving(&cfg, 0, &world);
        seed_warm_cp_graphs(&mut serving);
        serving.kv_pool = Some(pool.clone());

        let prefix_tokens = 10_240usize;
        let prefix_pages = prefix_tokens / 128; // 80 VRAM pages (< 128)
        let (peer, conn) = pair();
        let _keep = peer;
        let mut lane = make_warm_lane(
            conn,
            9001,
            1,
            prefix_tokens,
            3,
            (0..prefix_pages as i32).collect(),
        );
        lane.resume.prefix_slot = 35;
        let refused = BTreeSet::new();

        // 1. Unsettled promotion on `resume.prefix_slot == 35` MUST fail closed.
        assert_eq!(
            can_owner_warm_hydrate_cp_lane_with_vmm(
                &serving,
                Some(&runtime),
                &memory,
                &lane,
                &lane.prefill.as_ref().expect("warm prefill").reports[0],
                4,
                8_192,
                &refused,
            ),
            None,
            "unsettled VMM promotion on prefix_slot must reject warm CP BAR1 P2P"
        );

        // 2. Unsettled promotion on `lane.slot == 35` (even with cleared prefix_slot)
        //    MUST also fail closed.
        lane.resume.prefix_slot = -1;
        lane.slot = 35;
        assert_eq!(
            can_owner_warm_hydrate_cp_lane_with_vmm(
                &serving,
                Some(&runtime),
                &memory,
                &lane,
                &lane.prefill.as_ref().expect("warm prefill").reports[0],
                4,
                8_192,
                &refused,
            ),
            None,
            "unsettled VMM promotion on lane.slot must reject warm CP BAR1 P2P"
        );
        lane.slot = 1;
        lane.resume.prefix_slot = 35;

        // 3. Once the VMM promotion event completes and settles via `poll_retirements`,
        //    the warm CP owner gate admits immediately.
        backend.ready_events.insert(ev);
        assert_eq!(runtime.poll_retirements(&mut backend).unwrap(), 1);
        assert!(!runtime.is_slot_promotion_unsettled(35));
        assert_eq!(
            can_owner_warm_hydrate_cp_lane_with_vmm(
                &serving,
                Some(&runtime),
                &memory,
                &lane,
                &lane.prefill.as_ref().expect("warm prefill").reports[0],
                4,
                8_192,
                &refused,
            ),
            Some(prefix_pages),
            "settled VMM promotion must immediately re-enable warm CP hydration"
        );
    }

    struct FaultInjectingWarmPeerBackend {
        inner: Arc<MockVramPeerBackend>,
        peer_copies: std::sync::atomic::AtomicUsize,
        stream_syncs: std::sync::atomic::AtomicUsize,
        fail_peer_after: Option<usize>,
        fail_stream_sync: bool,
    }

    impl PeerCopyBackend for FaultInjectingWarmPeerBackend {
        fn copy_peer_async(
            &self,
            dst_rank: usize,
            stream: u64,
            dst_va: u64,
            dst_ctx: u64,
            src_va: u64,
            src_ctx: u64,
            bytes: usize,
        ) -> Result<()> {
            let n = self
                .peer_copies
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_peer_after.is_some_and(|limit| n >= limit) {
                anyhow::bail!("injected mid-P2P copy failure after {n} async copies");
            }
            self.inner
                .copy_peer_async(dst_rank, stream, dst_va, dst_ctx, src_va, src_ctx, bytes)
        }

        fn copy_dtod_async(
            &self,
            rank: usize,
            stream: u64,
            dst_va: u64,
            src_va: u64,
            bytes: usize,
        ) -> Result<()> {
            self.inner
                .copy_dtod_async(rank, stream, dst_va, src_va, bytes)
        }

        fn copy_htod_async(
            &self,
            dst_rank: usize,
            stream: u64,
            dst_va: u64,
            dst_ctx: u64,
            src_host_va: u64,
            bytes: usize,
        ) -> Result<()> {
            self.inner
                .copy_htod_async(dst_rank, stream, dst_va, dst_ctx, src_host_va, bytes)
        }

        fn stream_sync(&self, rank: usize, stream: u64) -> Result<()> {
            self.stream_syncs
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if self.fail_stream_sync {
                anyhow::bail!("injected stream_sync failure on rank {rank} stream {stream}");
            }
            self.inner.stream_sync(rank, stream)
        }

        fn event_record(&self, rank: usize, event: u64, stream: u64) -> Result<()> {
            self.inner.event_record(rank, event, stream)
        }

        fn stream_wait_event(&self, rank: usize, stream: u64, event: u64) -> Result<()> {
            self.inner.stream_wait_event(rank, stream, event)
        }
    }

    #[test]
    fn helper_error_after_p2p_enqueue_drains_stream_and_fails_closed_when_sync_fails() {
        use std::sync::atomic::Ordering;

        let (world, memory, mock_vram) = make_warm_cp_world_and_vram(4, 256, 32);
        let dm = world.dual_mode_arc().expect("dual mode");
        let pool = ember_core::PagePool::new(256);
        let mut serving = sim_serving(
            &SimConfig {
                max_batch: 16,
                page_tokens: 128,
                ..SimConfig::default()
            },
            1,
            &world,
        );
        serving.rank = 1;
        serving.page_tokens = 128;
        serving.kv_pool = Some(pool.clone());
        serving.stream = 0x5150;
        serving.session_cache = true;
        serving.test_world = Some(Arc::clone(&world));
        seed_warm_cp_graphs(&mut serving);

        let mut dm_epoch = DualModeEpochState::new(Arc::clone(&dm), NarrowGraphMenu::default());
        let prefix_tokens = 512usize; // 4 pages
        let ids: Arc<Vec<u32>> = Arc::new((0..8_704u32).map(|i| 20_000 + i).collect());
        let domain = CacheSalt::dual_mode_domain(None);
        let digests = BlockChain::new(128, domain, &ids[..prefix_tokens])
            .hashes()
            .to_vec();
        let warm = CpWarmPrefixHydration {
            src_rank: 0,
            src_slot: 0,
            src_tx_snap_row: 20,
            src_pages: vec![0, 1, 2, 3],
            block_digests: digests,
        };
        let chunk = CpOwnerChunk {
            lane_uid: 777,
            ids,
            prompt_start: prefix_tokens,
            prompt_end: prefix_tokens + 8_192,
            owner_generation: 7,
            sampling: ember_core::stage::Sampling::default(),
            budget: 64,
            eos_count: 0,
            execution_rows: 1,
            cohort_seq: 1,
            next_cp_lookahead: None,
            warm_hydration: Some(warm.clone()),
        };
        let staging_pages = vec![10i32, 11, 12, 13];

        // 1. Mid-P2P failure after enqueuing 1 async copy: MUST call `stream_sync`
        //    before releasing `dst_tx_snap_row` (`dma_unsynced == false`).
        let mid_p2p_backend = FaultInjectingWarmPeerBackend {
            inner: Arc::clone(&mock_vram),
            peer_copies: std::sync::atomic::AtomicUsize::new(0),
            stream_syncs: std::sync::atomic::AtomicUsize::new(0),
            fail_peer_after: Some(1),
            fail_stream_sync: false,
        };
        let err1 = hydrate_helper_warm_cp_prefix_with_backend(
            &mut serving,
            &[],
            &memory,
            &mut dm_epoch,
            1,
            2,
            11,
            &staging_pages,
            &chunk,
            &warm,
            Some(&mid_p2p_backend),
        )
        .expect_err("mid-P2P error must propagate");
        assert!(
            !err1.dma_unsynced,
            "successful stream_sync drain must clear dma_unsynced"
        );
        assert_eq!(
            mid_p2p_backend.stream_syncs.load(Ordering::SeqCst),
            1,
            "mid-P2P failure after async enqueue must drain stream_sync once"
        );
        assert!(
            serving.reserved_snapshots.is_empty(),
            "drained error must release dst_tx_snap_row cleanly"
        );
        assert!(!serving.context_dead && !serving.abandoned_launch);

        // 2. All P2P copies enqueue cleanly, then `execute_rank_local_restore_with_prompt`
        //    fails BEFORE its stream_sync (missing `restore1` graph): MUST STILL call
        //    `stream_sync` before releasing `dst_tx_snap_row`!
        let saved_graphs = serving.contracts.model.graphs.clone();
        serving
            .contracts
            .model
            .graphs
            .retain(|g| g.name != "restore1");
        let post_p2p_backend = FaultInjectingWarmPeerBackend {
            inner: Arc::clone(&mock_vram),
            peer_copies: std::sync::atomic::AtomicUsize::new(0),
            stream_syncs: std::sync::atomic::AtomicUsize::new(0),
            fail_peer_after: None,
            fail_stream_sync: false,
        };
        let err2 = hydrate_helper_warm_cp_prefix_with_backend(
            &mut serving,
            &[],
            &memory,
            &mut dm_epoch,
            1,
            2,
            12,
            &staging_pages,
            &chunk,
            &warm,
            Some(&post_p2p_backend),
        )
        .expect_err("missing restore1 must fail after P2P enqueue");
        assert!(!err2.dma_unsynced);
        assert!(
            post_p2p_backend.peer_copies.load(Ordering::SeqCst) >= 3,
            "all coalesced KV-plane + state-row P2P copies should have been enqueued before restore1 failed"
        );
        assert_eq!(
            post_p2p_backend.stream_syncs.load(Ordering::SeqCst),
            2,
            "P2P completion sync + error-path drain sync must both run before release"
        );
        assert!(serving.reserved_snapshots.is_empty());
        assert!(!serving.context_dead && !serving.abandoned_launch);
        serving.contracts.model.graphs = saved_graphs;

        // 3. `stream_sync` itself fails after async DMA enqueue: MUST fail closed
        //    (`dma_unsynced == true`), withhold `dst_tx_snap_row` in `reserved_snapshots`,
        //    and mark `context_dead && abandoned_launch`!
        let sync_fail_backend = FaultInjectingWarmPeerBackend {
            inner: Arc::clone(&mock_vram),
            peer_copies: std::sync::atomic::AtomicUsize::new(0),
            stream_syncs: std::sync::atomic::AtomicUsize::new(0),
            fail_peer_after: Some(1),
            fail_stream_sync: true,
        };
        let err3 = hydrate_helper_warm_cp_prefix_with_backend(
            &mut serving,
            &[],
            &memory,
            &mut dm_epoch,
            1,
            2,
            13,
            &staging_pages,
            &chunk,
            &warm,
            Some(&sync_fail_backend),
        )
        .expect_err("failed stream_sync drain must fail closed");
        assert!(
            err3.dma_unsynced,
            "failed stream_sync drain must flag dma_unsynced = true"
        );
        assert_eq!(sync_fail_backend.stream_syncs.load(Ordering::SeqCst), 1);
        assert_eq!(
            serving.reserved_snapshots.len(),
            1,
            "failed stream_sync drain must keep dst_tx_snap_row withheld fail-closed"
        );
        assert!(
            serving.context_dead && serving.abandoned_launch,
            "failed stream_sync drain must mark context_dead and abandoned_launch"
        );
    }

    #[test]
    fn warm_cp_borrows_carved_overflow_transfer_row_when_hot_ring_pinned_and_gates_when_unavailable(
    ) {
        use crate::prefix_cache::{PackageIdentity, PrefixIdentity, RenderIdentity, StateArm};
        use crate::serve::snapshot_overflow::SnapshotOverflow;
        use crate::serve::CachedPrefix;

        // Reproduce DSV4.1 Flash's 7 hot snapshot ring rows `[257..=263]` +
        // 1 carved overflow transfer row `264` (`state_pool_rows == 265`).
        let (world, memory, mock_vram) = make_warm_cp_world_and_vram(4, 256, 265);
        let dm = world.dual_mode_arc().expect("dual mode");

        let setup_pinned_7_row_ring = |rank: usize, with_overflow: bool| {
            let mut serving = sim_serving(
                &SimConfig {
                    page_tokens: 128,
                    ..Default::default()
                },
                rank,
                &world,
            );
            seed_warm_cp_graphs(&mut serving);
            serving.max_batch = 256;
            serving.page_tokens = 128;
            serving.slot_lo = 257;
            serving.slot_hi = 263;
            serving.kv_pool = Some(ember_core::PagePool::with_tiers(
                256,
                512,
                ember_core::KvHygiene::default(),
                ember_core::PageAllocPolicy::default(),
            ));
            let transfer_row = 264i64;
            if with_overflow {
                serving.reserved_snapshots.insert(transfer_row);
                serving.overflow = Some(
                    SnapshotOverflow::new(16, 16, 264, &[transfer_row], 256)
                        .expect("overflow tier"),
                );
            }
            for (idx, slot) in (257i64..=263i64).enumerate() {
                serving.cached.push_back(CachedPrefix {
                    key: PackageIdentity::new(PrefixIdentity {
                        tokens: vec![(8000 + idx) as u32; 128].into(),
                        render: RenderIdentity {
                            style: 0,
                            thinking: false,
                        },
                        images: Vec::new(),
                        page_tokens: 128,
                    }),
                    slot,
                    page_base: idx as i64,
                    pages: vec![idx as i32],
                    lease: None,
                    stored_pages: 1,
                    page_count: 1,
                    snapshot_pages: 0..0,
                    in_use: true,
                    shared_readers: 1,
                    row_reuse_inflight: false,
                    poisoned: false,
                    host_origin: None,
                    writer: None,
                    seq: (idx + 1) as u64,
                    last_used: (idx + 1) as u64,
                    last_active_ms: 0,
                    arm: StateArm::Speculative,
                    chain: None,
                    link: None,
                });
            }
            serving
        };

        let mut owner = setup_pinned_7_row_ring(0, true);
        let mut helper = setup_pinned_7_row_ring(1, true);
        owner.begin_wave(1);
        helper.begin_wave(1);
        let mut owner_epoch = dual_mode_step::DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );
        let mut helper_epoch = dual_mode_step::DualModeEpochState::new(
            Arc::clone(&dm),
            crate::dual_mode::live::NarrowGraphMenu::default(),
        );

        let (_peer, conn) = pair();
        let prefix_tokens = 10_240usize; // 80 pages
        let lane = make_warm_lane(conn, 7001, 0, prefix_tokens, 6, (0..80).collect());
        let lives = vec![lane];

        // 1. With all 7 hot ring rows pinned and carved overflow transfer_row 264 idle:
        //    - Owner advertises warm CP4 candidates; helper advertises warm helper VRAM > 0.
        let helpers_pool = WideCpHelperPool::default();
        let refused_upcast = BTreeSet::new();
        let warm_refused = BTreeSet::new();
        let first_seen = crate::serve::dp_ep_wave::prefill_select::FastU64Map::default();
        let mut owner_rep = DpEpRankStepReport::default();
        owner.prepare_wide_cp_prefill_report(
            &world,
            Some(&owner_epoch),
            &lives,
            &refused_upcast,
            &warm_refused,
            &helpers_pool,
            &first_seen,
            1,
            0,
            &mut owner_rep,
        );
        assert!(
            !owner_rep.cp4_prefill_candidates.is_empty(),
            "owner with idle carved overflow transfer_row must still advertise warm CP4"
        );
        let mut helper_rep = DpEpRankStepReport::default();
        helper.prepare_wide_cp_prefill_report(
            &world,
            Some(&helper_epoch),
            &[],
            &refused_upcast,
            &warm_refused,
            &helpers_pool,
            &first_seen,
            1,
            0,
            &mut helper_rep,
        );
        assert!(
            helper_rep.cp_warm_helper_vram_pages > 0,
            "helper with idle carved overflow transfer_row must advertise warm VRAM"
        );

        // 2. Owner seals and helper hydrates using borrowed transfer_row 264, then
        //    both restore overflow scratch availability AND preserve permanent boot reservation.
        let (hydration, owner_tx) = seal_owner_warm_cp_prefix(
            &mut owner,
            &lives,
            0,
            prefix_tokens,
            1,
            &memory,
            &mut owner_epoch,
        )
        .expect("owner seal must borrow carved overflow transfer_row 264");
        assert_eq!(hydration.src_tx_snap_row, 264);
        assert_eq!(owner_tx.borrowed_overflow_scratch, Some(264));
        assert!(!owner.overflow.as_ref().unwrap().scratch_available());

        let chunk = CpOwnerChunk {
            lane_uid: 7001,
            ids: Arc::clone(&lives[0].ids),
            prompt_start: prefix_tokens,
            prompt_end: prefix_tokens + 4096,
            owner_generation: 7,
            sampling: ember_core::stage::Sampling::default(),
            budget: 64,
            eos_count: 1,
            execution_rows: 1,
            cohort_seq: 1,
            next_cp_lookahead: None,
            warm_hydration: Some(hydration.clone()),
        };
        let staging_pages: Vec<i32> = (0..112).collect();
        hydrate_helper_warm_cp_prefix_with_backend(
            &mut helper,
            &[],
            &memory,
            &mut helper_epoch,
            1,
            2,
            10,
            &staging_pages,
            &chunk,
            &hydration,
            Some(mock_vram.as_ref()),
        )
        .expect("helper hydrate must borrow carved overflow transfer_row 264");
        assert!(
            helper.overflow.as_ref().unwrap().scratch_available(),
            "helper must release borrowed overflow scratch after hydrate"
        );
        assert!(
            helper.reserved_snapshots.contains(&264),
            "helper release must preserve permanent boot-time transfer_row reservation"
        );
        owner_tx.release(&mut owner);
        assert!(owner.overflow.as_ref().unwrap().scratch_available());
        assert!(owner.reserved_snapshots.contains(&264));

        // 3. Without overflow scratch (overflow-less boot with all 7 hot rows pinned):
        //    both owner and helper gate warm CP OFF before world election (0 wasted waves).
        let owner_no_ov = setup_pinned_7_row_ring(0, false);
        let helper_no_ov = setup_pinned_7_row_ring(1, false);
        let mut owner_no_ov_rep = DpEpRankStepReport::default();
        owner_no_ov.prepare_wide_cp_prefill_report(
            &world,
            Some(&owner_epoch),
            &lives,
            &refused_upcast,
            &warm_refused,
            &helpers_pool,
            &first_seen,
            1,
            0,
            &mut owner_no_ov_rep,
        );
        assert!(
            owner_no_ov_rep.cp4_prefill_candidates.is_empty(),
            "owner with 0 available tx rows must suppress warm CP before election"
        );
        let mut helper_no_ov_rep = DpEpRankStepReport::default();
        helper_no_ov.prepare_wide_cp_prefill_report(
            &world,
            Some(&helper_epoch),
            &[],
            &refused_upcast,
            &warm_refused,
            &helpers_pool,
            &first_seen,
            1,
            0,
            &mut helper_no_ov_rep,
        );
        assert_eq!(
            helper_no_ov_rep.cp_warm_helper_vram_pages, 0,
            "helper with 0 available tx rows must advertise 0 warm VRAM pages"
        );
    }
}
